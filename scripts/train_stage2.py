#!/usr/bin/env python
"""Phase 4 Stage 2 (every arm): sentence-level LLM training from an arm's intermediate checkpoint, then evaluation.

    <bit env>/python scripts/train_stage2.py --name A_ssl_s42 --arm A --init <phoneme BEST> [--seed 42]
        [--epochs 150] [--eval-every 5] [--label-fraction 1.0] [--limit N] [--no-train] [--llm NAME] [--prompt TEXT]
    <bit env>/python scripts/train_stage2.py --name B_rand_bit4a --arm B --eval-only <BIT sentence BEST>

--llm / --prompt (LLM-swap side question, docs/DESIGN.md §8): a decoder from configs/llms.yaml instead
of BIT's Aero-1-Audio, and a prompt instead of BIT's ("#" marks the neural tokens; "#" alone = no prompt, which also
drops the prompt-only null). Without them nothing changes.

--ablation (retraining ablations, docs/RETRAINING_ABLATIONS.md): a configs/ablations.yaml entry that changes only
what reaches the projector and LLM (frozen encoder, phoneme bottleneck, phoneme erasure). Without it nothing changes.

--temporal-smoothing (docs/TEMPORAL_SMOOTHING.md): a configs/temporal_smoothing.yaml entry that low-passes and
decimates the input features of every split before the encoder. Without it nothing changes (no run.json key either).

--anti-phoneme (docs/ANTI_PHONEME.md): a configs/anti_phoneme.yaml entry; an adversary on the encoder's read-in output
tries to tell which sound of the current word is happening, and the encoder is penalised when it can. Without it
nothing changes (no run.json key either).

--init: arm A = CTC phoneme checkpoint, B / B-long = checkpoints/ssl_human/BEST_core, C / E = Stage 1 checkpoint
(encoder + projector), "none" = random init. Model, data, LoRA, loss (CE + BIT's contrastive term), optimizer and
epochs are BIT's sentence stage as in 4a (configs/bit_baseline.yaml), the same for every arm, except that
training sees each trial as evaluation does (no batch-padding effects; stage2.fix_padding, DESIGN.md §2).
Selection: free-generation (greedy) WER on BIT-val every --eval-every epochs; BIT-test is never used for a choice.
After training, BEST is evaluated: BIT-val and BIT-test, greedy and nucleus, plus null controls on BIT-test.

Outputs: checkpoints/stage2/<name>/BEST (BIT's format, slimmed after evaluation: slim.safetensors holds everything
but the frozen base LLM), results/stage2/<name>/
{run.json, log.jsonl, summary.json, decodes/<split>_<decoding>_<condition>.csv + .meta.json}. Score the decodes with
scripts/evaluate_decodes.py (project venv). Code: src/bit_experiments/stage2.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments import joint_data, stage1, stage2  # noqa: E402
from bit_experiments.performance import configure_collators, configure_runtime, enable_gradient_checkpointing  # noqa: E402

DATASET = "brandman_2024_text"
SUPPORTED_DATASETS = joint_data.DATASET_CHOICES


def load_dataset(config, fraction: float, seed: int, limit: int | None):
    """train.py's load_brain2text_dataset (BIT), then the label fraction and the smoke-test limit."""
    from registry import dataset_registry

    data_config = config.data
    dataset_name = config.method.dataset_kwargs.dataset_name
    cache_path = data_config.get("dataset_cache")
    if cache_path:
        from bit_experiments.t12_data import load_cache

        ds = load_cache(cache_path, splits=data_config.get("cache_splits", ("train", "val", "test")))
    else:
        data_config["dataset"]["data_dir"] = f"{config.dirs.data_dir}/{dataset_name}"
        module = __import__(dataset_registry[dataset_name], fromlist=["load_data"])
        ds = module.load_data(**data_config.dataset)
    ds.pop("holdout", None)  # no labels; never used
    all_days = [int(r.get("day_idx", -1)) for s in ("train", "val", "test") if s in ds for r in ds[s]]
    config["_n_days_full"] = max(all_days) + 1 if max(all_days, default=-1) >= 0 else 1
    if limit:
        ds = {k: v[:limit] for k, v in ds.items()}
    return label_dataset(ds, data_config, fraction, seed)


def label_dataset(ds, data_config, fraction, seed):
    from transformers import AutoTokenizer
    from bit_experiments.text_llm import create_llm_labels

    tokenizer = AutoTokenizer.from_pretrained(data_config.tokenizer_path, add_bos_token=False, add_eos_token=False)
    ds = create_llm_labels(ds, tokenizer, data_config.prompt)
    return stage2.subsample_train(ds, fraction, seed), tokenizer


def joint_dataloaders(trainer):
    from torch.utils.data import ConcatDataset, DataLoader
    from utils.datasets import GroupBatchSampler, SpikingDatasetForDecoding

    config = trainer.config
    for split in ("train", "val"):
        train = split == "train"
        wrappers = []
        for idx, (p, name) in enumerate(joint_data.DATASETS.items()):
            rows = ([row for row in trainer.dataset["train"] if int(row["dataset_name"]) == idx]
                    if train else trainer.dataset[f"val_{p}"])
            kwargs = dict(config.method.dataset_kwargs, dataset_name=name)
            wrappers.append(SpikingDatasetForDecoding({split: rows}, split, length=config.data[f"{split}_len"],
                                                      **kwargs))
        dataset = ConcatDataset(wrappers)
        batch = config.training
        sampler = GroupBatchSampler(dataset, batch.train_batch_size if train else batch.test_batch_size,
                                    shuffle=train or batch.shuffle_test_dataloader,
                                    drop_last=train and batch.drop_last_train_dataloader, seed=config.seed)
        setattr(trainer, f"{split}_dataset", dataset)
        # configure_collators installs the same reference/optimized collator as the single-participant path.
        setattr(trainer, f"{split}_dataloader", DataLoader(dataset, batch_sampler=sampler, pin_memory=True))


def init_sidecars(init, requested, *, allow_drop=False):
    """Return the sidecars to transfer. A changed preset gets a fresh initialization."""
    if init is None:
        return set()
    path = init / "meta.json"
    meta = json.loads(path.read_text()) if path.is_file() else {}
    run = meta.get("run", meta)
    transfer = set()
    for name, preset in requested.items():
        record = run.get(name)
        sidecar = init / f"{name}.bin"
        if record is None and not sidecar.is_file():
            continue
        saved = record.get("preset") if isinstance(record, dict) else record
        differs = preset is None or (record is not None and saved != preset)
        if not differs and name == "temporal_frontend" and sidecar.is_file():
            # This sidecar embeds its preset even when legacy metadata is absent.
            disk_preset = torch.load(sidecar, map_location="cpu", weights_only=True)["preset"]
            differs = disk_preset != preset
        if differs:
            if allow_drop:
                continue
            flag = "--" + name.replace("_", "-")
            raise ValueError(f"{sidecar}: {flag} must match the init preset, or pass --allow-drop-init-sidecars")
        if not sidecar.is_file():
            raise FileNotFoundError(f"{sidecar}: Stage-1 metadata records a trained {name}")
        transfer.add(name)
    return transfer


def load_init_day_adapter(adapter, path, *, allow_drop):
    # Legacy day_adapter.bin stores only tensors. The tensor layout is the
    # remaining compatibility check when the source has no preset metadata.
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = adapter.state_dict()
    if state.keys() != expected.keys() or any(state[k].shape != v.shape for k, v in expected.items()):
        if allow_drop:
            return False
        raise ValueError(f"{path}: day_adapter state differs from the requested --day-adapter preset")
    adapter.load_state_dict(state, strict=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", required=True, help="A | B | B-long | C | D | E (metadata only; the recipe is shared)")
    ap.add_argument("--init", "--init-from", default="none", help="intermediate checkpoint dir, or none (random init)")
    ap.add_argument("--allow-drop-init-sidecars", action="store_true", default=argparse.SUPPRESS,
                    help="discard trained init sidecars when their requested preset differs or is omitted")
    ap.add_argument("--eval-only", help="evaluate this trained sentence checkpoint (model.safetensors) instead")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, help="default: BIT's (150, configs/bit_baseline.yaml)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--label-fraction", type=float, default=1.0)
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--null-decodings", nargs="*", default=["greedy"], help="decodings for the null controls (none: skip)")
    ap.add_argument("--no-train", action="store_true", help="build, load the init, evaluate at step 0 (smoke tests)")
    ap.add_argument("--llm", help="a configs/llms.yaml entry (DESIGN.md §8); default: BIT's Aero-1-Audio")
    ap.add_argument("--prompt", help='LLM prompt, "#" = the neural tokens ("#" alone: no prompt); default: BIT\'s')
    ap.add_argument("--ablation", help="a configs/ablations.yaml entry (docs/RETRAINING_ABLATIONS.md); default: none")
    ap.add_argument("--temporal-smoothing", default=argparse.SUPPRESS,
                    help="a configs/temporal_smoothing.yaml entry (docs/TEMPORAL_SMOOTHING.md); default: none")
    ap.add_argument("--anti-phoneme", default=argparse.SUPPRESS,
                    help="a configs/anti_phoneme.yaml entry (docs/ANTI_PHONEME.md); default: none")
    ap.add_argument("--encoder-augment", default=argparse.SUPPRESS,
                    help="a configs/encoder_upgrades.yaml augment preset (E1, docs/E2E_ROADMAP.md); default: none")
    ap.add_argument("--day-adapter", default=argparse.SUPPRESS,
                    help="a configs/encoder_upgrades.yaml day_adapter preset (E2, docs/E2E_ROADMAP.md); default: none")
    ap.add_argument("--temporal-frontend", default=argparse.SUPPRESS,
                    help="temporal_frontend preset from configs/encoder_upgrades.yaml (E5a)")
    ap.add_argument("--aux-ctc", default=argparse.SUPPRESS,
                    help="a configs/encoder_upgrades.yaml subword_ctc preset (E3 joint aux CTC); default: none")
    ap.add_argument("--kl-anchor", type=float, default=argparse.SUPPRESS, metavar="LAMBDA",
                    help="P3 text-only causal KL weight during Stage 2 diffusion training (default: off)")
    ap.add_argument("--runtime", choices=("reference", "optimized"), default="reference",
                    help="runtime overhead reductions; reference restores the previous workload (same recipe)")
    ap.add_argument("--selective-ar-head", action="store_true",
                    help="experimental Qwen2/Aero AR head on supervised tokens only; needs --runtime optimized")
    ap.add_argument("--dataset", choices=SUPPORTED_DATASETS, default=argparse.SUPPRESS,
                    help="BIT dataset name (default: brandman_2024_text; T12: willett_2023_text)")
    joint_data.add_e4_arguments(ap)
    ap.add_argument("--data-dir", default=argparse.SUPPRESS,
                    help="override config.dirs.data_dir (parent of <dataset>/)")
    ap.add_argument("--dataset-cache", default=argparse.SUPPRESS,
                    help="pre-extracted HDF5 dataset cache (e.g. data/processed/t12_b2t24_cache.h5)")
    ap.add_argument("--checkpoint-dir", default=argparse.SUPPRESS,
                    help="override checkpoint root (default: checkpoints/stage2)")
    ap.add_argument("--out-dir", default=argparse.SUPPRESS,
                    help="override results root (default: results/stage2)")
    ap.add_argument("--gradient-checkpointing", action="store_true", default=argparse.SUPPRESS,
                    help="enable use_reentrant=False activation checkpointing on the LLM decoder")
    ap.add_argument("--save-last-every-eval", action="store_true", default=argparse.SUPPRESS,
                    help="refresh LAST accelerator state on every eval (for preemptible Colab runtimes)")
    ap.add_argument("--slim-checkpoints", action="store_true", default=argparse.SUPPRESS,
                    help="save trainable weights + optimizer only (~240 MB vs 8.5 GB full LLM dump) for BEST/LAST")
    ap.add_argument("--resume", action="store_true", default=argparse.SUPPRESS,
                    help="resume training from <checkpoint-dir>/<name>/LAST if present (implies deferred trainer)")
    ap.add_argument("--val-only", action="store_true", default=argparse.SUPPRESS,
                    help="evaluate only on BIT-val at end of training (keep BIT-test strictly untouched during exploration)")
    args = ap.parse_args()
    kl_anchor = getattr(args, "kl_anchor", None)
    if kl_anchor is not None and (not math.isfinite(kl_anchor) or kl_anchor < 0):
        ap.error("--kl-anchor must be finite and nonnegative")
    if args.selective_ar_head and args.runtime != "optimized":
        ap.error("--selective-ar-head needs --runtime optimized; validate on the training GPU before a long run")
    if args.prompt is not None and args.prompt.count("#") != 1:
        ap.error('--prompt needs exactly one "#" (where the neural tokens go)')
    checkpoint_spec = {}
    if args.eval_only:
        path = Path(args.eval_only)
        if not path.is_absolute():
            path = (ROOT / path) if (ROOT / path).exists() else BIT / path
        args.eval_only = str(path)
        if (path / "e4.json").exists():
            checkpoint_spec = json.loads((path / "e4.json").read_text())
            for key, value in checkpoint_spec["options"].items():
                if getattr(args, key, None) is None and value is not None:
                    setattr(args, key, value)
    selected = getattr(args, "dataset", checkpoint_spec.get("dataset", DATASET))
    joint = selected == joint_data.JOINT
    joint_model = checkpoint_spec.get("dataset", selected) == joint_data.JOINT
    e4 = joint or getattr(args, "e4_decontaminated", False) or bool(checkpoint_spec)
    digest = joint_data.manifest_digest(joint_data.manifest_path(args)) if e4 else None
    if checkpoint_spec and checkpoint_spec["manifest_sha256"] != digest:
        ap.error("evaluation manifest differs from the Stage-2 checkpoint")
    dataset_name = joint_data.bit_dataset_name(selected)
    data_dir = getattr(args, "data_dir", None)
    dataset_cache = getattr(args, "dataset_cache", None)
    ckpt_root = Path(getattr(args, "checkpoint_dir", ROOT / "checkpoints" / "stage2"))
    if not ckpt_root.is_absolute():
        ckpt_root = ROOT / ckpt_root
    out_root = Path(getattr(args, "out_dir", ROOT / "results" / "stage2"))
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    grad_ckpt = getattr(args, "gradient_checkpointing", False)
    save_last_every_eval = getattr(args, "save_last_every_eval", False)
    slim_checkpoints = getattr(args, "slim_checkpoints", False)
    resume = getattr(args, "resume", False)
    val_only = getattr(args, "val_only", False)
    t0 = time.time()
    out = out_root / args.name
    run_ckpt = ckpt_root / args.name
    last_ckpt = run_ckpt / "LAST"
    has_resumable_last = (last_ckpt / "epoch.pth").exists() and (
        (last_ckpt / stage2.SLIM_OPTIMIZER).exists() or (last_ckpt / "model.safetensors").exists()
    )
    can_resume = resume and has_resumable_last and not (out / "summary.json").exists()
    if resume and (out / "summary.json").exists() and not args.eval_only and not args.no_train:
        print(f"[stage2] {args.name}: summary.json already exists at {out / 'summary.json'}; skipping.", flush=True)
        return 0
    exists = (run_ckpt.is_dir() and any(run_ckpt.iterdir())) or (out / "summary.json").exists()
    stale_unstarted = resume and not (out / "summary.json").exists() and not (run_ckpt / "BEST").exists() and not has_resumable_last
    if exists and not args.eval_only and not args.no_train and not can_resume and not stale_unstarted:
        # a finished run's BEST/slim.safetensors would be evaluated (and kept) instead of the new model
        ap.error(f"a run named {args.name!r} already exists ({run_ckpt} / {out}): remove both or pick a new --name")
    init = None if args.init == "none" or args.eval_only else ROOT / args.init
    if init == ROOT / "BEST_core" and not init.is_dir():
        init = ROOT / "checkpoints" / "ssl_human" / "BEST_core"
    ctc_transfer = e4 and joint_data.check_ctc_init(init, digest, require_joint=joint_model)
    day_adapt = getattr(args, "day_adapter", None)
    frontend_preset = getattr(args, "temporal_frontend", None)
    aux_ctc_preset = getattr(args, "aux_ctc", None)
    requested = {"day_adapter": day_adapt, "temporal_frontend": frontend_preset}
    allow_drop = getattr(args, "allow_drop_init_sidecars", False)
    transfer = init_sidecars(init, requested, allow_drop=allow_drop)
    if ctc_transfer and joint_model:
        required = [f"{name}.bin" for name, preset in requested.items() if preset and not allow_drop]
        if aux_ctc_preset:
            required.extend(("ctc_head.bin", "subword_vocab.json"))
        for filename in required:
            if not (init / filename).is_file():
                raise FileNotFoundError(init / filename)
    aux_ctc_tok = None
    if aux_ctc_preset and not args.eval_only:
        from bit_experiments import subword_ctc

        ctc_cfg = subword_ctc.ctc_entry(aux_ctc_preset)
        if init is not None:
            vocab = init / "subword_vocab.json"
            if vocab.is_file():
                aux_ctc_tok = subword_ctc.load_tokenizer(vocab)
                if aux_ctc_tok.kind != ctc_cfg["tokenizer"] or aux_ctc_tok.vocab_size != ctc_cfg["vocab_size"]:
                    raise ValueError(f"{vocab}: tokenizer differs from --aux-ctc {aux_ctc_preset}")
            elif (init / "ctc_head.bin").is_file():
                raise FileNotFoundError(f"{vocab}: required to transfer the auxiliary CTC head")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(BIT)  # BIT opens configs/ by relative path

    import importlib.util
    import types

    stub_deepspeed = "deepspeed" not in sys.modules and importlib.util.find_spec("deepspeed") is None
    if stub_deepspeed:
        # BIT's trainer.py imports deepspeed at top level but Stage 2 always runs with ds_config=None.
        sys.modules["deepspeed"] = types.ModuleType("deepspeed")

    try:
        from models.trainer import Trainer
    finally:
        if stub_deepspeed:
            del sys.modules["deepspeed"]  # Accelerate probes the real package during unwrap_model.
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    model_dataset = DATASET if joint_model else dataset_name
    config = stage1.bit_sentence_config(model_dataset) if model_dataset != DATASET else stage1.bit_sentence_config()
    # The model uses BIT's joint read-in table even when evaluating only one participant.
    config["method"]["dataset_kwargs"]["dataset_name"] = dataset_name
    config["seed"] = args.seed
    config["savestring"] = args.name
    config["dirs"]["checkpoint_dir"] = str(ckpt_root)
    if data_dir is not None:
        p = Path(data_dir)
        config["dirs"]["data_dir"] = str(p if p.is_absolute() else ROOT / p)
    if dataset_cache is not None:
        p = Path(dataset_cache)
        config["data"]["dataset_cache"] = str(p if p.is_absolute() else ROOT / p)
    if val_only and config["data"].get("dataset_cache"):
        config["data"]["cache_splits"] = ("train", "val")
    config["log_to_wandb"] = False
    if args.epochs:
        config["training"]["num_epochs"] = args.epochs
    config["training"]["eval_every"] = args.eval_every
    config["training"]["save_every"] = None  # BEST and LAST only (each a full 8.5 GB copy until slimmed below)
    config["method"]["metric_kwargs"]["metric_name"] = "WER"  # = free-generation greedy WER on BIT-val (below)
    if args.llm:
        from bit_experiments import text_llm

        text_llm.use_llm(config, args.llm)
    if kl_anchor and not (args.no_train or args.eval_only) and config.model.model_class != "BCI_DiffusionLLM":
        ap.error("--kl-anchor needs a diffusion --llm")
    if args.prompt is not None:
        config["data"]["prompt"] = args.prompt
    llm = args.llm or "aero-1-audio"
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX[dataset_name])
    if e4:
        rows, counts = joint_data.load_training_splits(args, selected, checkpoint_spec.get("day_counts"))
        dataset, tokenizer = label_dataset(rows, config.data, args.label_fraction, args.seed)
        n_days = counts if joint_model else counts[tuple(joint_data.DATASETS)[dataset_idx]]
    else:
        dataset, tokenizer = load_dataset(config, args.label_fraction, args.seed, args.limit)
        if "_n_days_full" in config:
            n_days = int(config.pop("_n_days_full"))
        else:
            n_days = max(1, 1 + max((int(row.get("day_idx", -1)) for rows in dataset.values() for row in rows),
                                    default=-1))
    smoothing = getattr(args, "temporal_smoothing", None)
    if smoothing:  # the input of every split, before the encoder (and before the Trainer sees the data)
        from bit_experiments import temporal_smoothing

        smoothing_report = temporal_smoothing.apply_to_dataset(
            dataset, smoothing, args.seed, patch_size=config["model"]["encoder"]["encoder"]["embedder"]["patch_size"])
    anti = getattr(args, "anti_phoneme", None)
    if anti:  # the training split's frame targets (arm A's alignment, the label cache), before the Trainer is built
        from bit_experiments import anti_phoneme, phoneme_frames

        if joint:
            ap.error("--anti-phoneme needs participant-specific alignment caches for joint training")
        if args.label_fraction < 1:
            ap.error("--anti-phoneme needs the full training split (labels are aligned by order)")
        anti_cache = phoneme_frames.load_labels(ROOT / anti_phoneme.entry(anti)["labels"])[0]["train"]
        if e4:
            indices = [row["trial_id"] for row in dataset["train"]]
            anti_cache = {k: [values[i] for i in indices] for k, values in anti_cache.items()}
        elif args.limit:
            anti_cache = {k: v[:args.limit] for k, v in anti_cache.items()}
        anti_labels = anti_phoneme.attach_labels(dataset["train"], anti_cache, phoneme_frames.n_patches)
    train_sentences = [r["sentence"] for r in dataset["train"]]
    enc_aug = getattr(args, "encoder_augment", None)
    if aux_ctc_preset and aux_ctc_tok is None and not args.eval_only:
        aux_ctc_tok = subword_ctc.build_tokenizer(ctc_cfg["tokenizer"], vocab_size=ctc_cfg["vocab_size"],
                                                  train_sentences=train_sentences)
    log = open(out / "log.jsonl", "a")

    class Stage2Trainer(Trainer):
        """BIT's Trainer; the encoder (and projector) are loaded after the model is built; evaluate() returns
        free-generation WER as the selection metric."""

        def set_model(self, model, extra_model_kwargs=None):
            super().set_model(model, extra_model_kwargs)
            self.padding_report = stage2.fix_padding(self.model)  # every run, also eval-only (DESIGN.md §2)
            self.init_report = stage2.load_init(self.model, init) if not args.eval_only else {"init": None}
            if ctc_transfer and joint_model and not self.init_report["read_in_loaded"]:
                raise RuntimeError(f"{init}: joint CTC transfer requires both complete read-ins")
            if enc_aug:
                from bit_experiments import encoder_augment

                self.init_report["encoder_augment"] = encoder_augment.install_augment(self.model, enc_aug)
            if day_adapt:
                from bit_experiments import day_adapter

                d_rep = day_adapter.install_day_adapter(
                    self.model, day_adapt, num_days=n_days, dataset_idx=dataset_idx
                )
                d_rep["loaded_from_init"] = False
                if "day_adapter" in transfer:
                    init_da = init / "day_adapter.bin"
                    ad = day_adapter.find_day_adapter(self.model)
                    d_rep["loaded_from_init"] = load_init_day_adapter(ad, init_da, allow_drop=allow_drop)
                self.init_report["day_adapter"] = d_rep
            if frontend_preset:
                from bit_experiments import temporal_frontend

                frontend_init = init if "temporal_frontend" in transfer else None
                self.init_report["temporal_frontend"] = temporal_frontend.install_from_init(
                    self.model, frontend_preset, None if joint_model else dataset_idx, frontend_init
                )
            if aux_ctc_preset and not args.eval_only:
                from bit_experiments import subword_ctc

                init_ctc_head = (init / "ctc_head.bin") if init is not None else None
                self.init_report["aux_ctc"] = subword_ctc.install_aux_ctc_with_llm_tokenizer(
                    self.model, aux_ctc_preset, aux_ctc_tok, tokenizer, init_head_path=init_ctc_head
                )
            if args.ablation:  # after the init is loaded, before the optimizer is built (it sees the new projector)
                from bit_experiments import neural_ablations

                self.init_report["ablation"] = neural_ablations.apply(
                    self.model, args.ablation, None if args.eval_only else init, args.seed)
            if anti:  # after the init (and any ablation); the adversary stays outside the model's parameters
                self.init_report["anti_phoneme"] = (None if args.eval_only else
                                                    anti_phoneme.install(self.model, anti, args.seed))
            self.runtime_report = configure_runtime(self.model, args.runtime)
            if args.selective_ar_head:
                from bit_experiments.selective_ar import install_selective_ar_head

                self.runtime_report["selective_ar_head"] = install_selective_ar_head(self.model)
            if kl_anchor and not (args.eval_only or args.no_train):
                from bit_experiments.prior_anchor import install_prior_anchor

                install_prior_anchor(self.model, kl_anchor)
            if grad_ckpt:
                self.runtime_report["gradient_checkpointing"] = enable_gradient_checkpointing(self.model)

        def build_dataloaders(self):
            if joint:
                joint_dataloaders(self)
            else:
                super().build_dataloaders()
            configure_collators(self, args.runtime)

        def save_checkpoint(self, save_name, epoch, save_to_path=None):
            super().save_checkpoint(save_name, epoch, save_to_path)
            if e4 and self.accelerator.is_main_process:
                subdir = f"EPOCH{epoch}" if save_name == "EPOCH" else save_name
                directory = Path(save_to_path) if save_to_path else Path(self.checkpoint_dir) / subdir
                options = {k: getattr(args, k, None) for k in ("llm", "prompt", "encoder_augment", "day_adapter",
                                                                "temporal_frontend", "ablation", "temporal_smoothing")}
                spec = {"dataset": selected, "manifest_sha256": digest, "day_counts": counts, "options": options}
                (directory / "e4.json").write_text(json.dumps(spec, indent=1))

        def train(self):
            if args.runtime == "reference" and not save_last_every_eval and not slim_checkpoints and not can_resume:
                return super().train()
            from bit_experiments.training_runtime import train_stage2_deferred

            start_global_step = 1
            best_metric = -float("inf")
            if can_resume:
                if (last_ckpt / stage2.SLIM_OPTIMIZER).exists():
                    unwrapped = self.accelerator.unwrap_model(self.model)
                    stage2.load_slim_resume_state(
                        unwrapped, last_ckpt, optimizer=self.optimizer, lr_scheduler=self.lr_scheduler
                    )
                else:
                    self.accelerator.load_state(str(last_ckpt))
                saved_epoch = int(torch.load(last_ckpt / "epoch.pth", map_location="cpu", weights_only=True))
                meta_path = last_ckpt / "resume_meta.json"
                if meta_path.exists():
                    rm = json.loads(meta_path.read_text())
                    best_metric = float(rm.get("best_metric", best_metric))
                    start_global_step = int(rm.get("global_step", start_global_step))
                    self.n_evals = int(rm.get("n_evals", saved_epoch // args.eval_every))
                else:
                    self.n_evals = saved_epoch // args.eval_every
                self.start_epoch = saved_epoch + 1
                print(f"[stage2] resumed from {last_ckpt}: epoch {self.start_epoch}, "
                      f"best_metric={best_metric:.4f}, global_step={start_global_step}", flush=True)

            def _write_resume_meta(epoch: int, best_metric: float, global_step: int) -> None:
                if self.accelerator.is_main_process:
                    meta_tmp = last_ckpt / ".resume_meta.json.tmp"
                    meta_tmp.write_text(json.dumps(
                        {"epoch": epoch, "best_metric": best_metric, "global_step": global_step,
                         "n_evals": getattr(self, "n_evals", 0)}, indent=1))
                    os.replace(meta_tmp, last_ckpt / "resume_meta.json")

            return train_stage2_deferred(
                self,
                save_last_every_eval=save_last_every_eval,
                slim_checkpoints=slim_checkpoints,
                start_global_step=start_global_step,
                best_metric=best_metric,
                on_save_last=_write_resume_meta if (save_last_every_eval or resume) else None,
            )

        def evaluate(self, additional_metric_fns=None, eval_train_set=False):
            loss, metrics, gt, preds = super().evaluate(additional_metric_fns, eval_train_set)
            model = self.accelerator.unwrap_model(self.model)
            scores = {}
            for split in val_splits:
                hyps = stage2.generate(model, splits[split], collate, tokenizer, "greedy", device=self.accelerator.device)
                scores[split] = stage2.score(refs[split], hyps, seen[split])
            metrics["WER"] = float(np.mean([score["wer"] for score in scores.values()]))
            if joint:
                record = {f"{s}_{k}": v for s, score in scores.items() for k, v in score.items()}
                record["val_macro_wer"] = metrics["WER"]
            else:
                record = {"val_free_greedy": scores["val"]}
            log.write(json.dumps({"epoch": self._epoch(), "val_loss_tf": loss, **record,
                                  "minutes": round((time.time() - t0) / 60, 2)}) + "\n")
            log.flush()
            if anti:
                stats = model.__dict__.get("_anti_phoneme")
                if stats is not None:
                    log.write(json.dumps({"eval": self.n_evals, "anti_phoneme": stats.pop_stats()}) + "\n")
                    log.flush()
            unseen = "" if joint else f" (unseen {scores['val']['wer_unseen']:.4f})"
            print(f"[stage2] val loss {loss:.4f} | free-generation WER {metrics['WER']:.4f}{unseen}", flush=True)
            model.train()
            return loss, metrics, gt, preds

        def _epoch(self):
            self.n_evals = getattr(self, "n_evals", 0) + 1
            return self.n_evals * args.eval_every

    trainer = Stage2Trainer(config, dataset=dataset, metric_fns={}, extra_model_kwargs={"features": "all"},
                            eval_mode=bool(args.eval_only))
    model = trainer.accelerator.unwrap_model(trainer.model)
    if args.runtime == "optimized":
        from bit_experiments.exact_data import exact_pad_collate_fn as pad_collate_fn
    collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **config.method.dataloader_kwargs)
    val_splits = [f"val_{p}" for p in joint_data.DATASETS] if joint else ["val"]
    test_splits = [] if val_only else ([f"test_{p}" for p in joint_data.DATASETS] if joint else ["test"])
    splits = {}
    for s in val_splits + test_splits:
        name = joint_data.DATASETS[s.split("_")[1]] if joint else dataset_name
        splits[s] = SpikingDatasetForDecoding(dataset, s, **dict(config.method.dataset_kwargs, dataset_name=name))
    refs = {s: [r["sentence"] for r in dataset[s]] for s in splits}
    seen = {s: stage2.seen_mask(refs[s], train_sentences) for s in splits}
    run = {"args": vars(args), "init_report": trainer.init_report, "padding": trainer.padding_report,
           "runtime": trainer.runtime_report,
           "n": {s: len(v) for s, v in dataset.items()},
           "n_seen": {s: int(m.sum()) for s, m in seen.items()}, "config": json.loads(json.dumps(config, default=str)),
           "torch": torch.__version__}
    if smoothing:
        run["temporal_smoothing"] = smoothing_report
    if anti:
        run["anti_phoneme"] = {"entry": anti, "labels": anti_labels}
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))
    print(json.dumps({"init": run["init_report"].get("init"), "n": run["n"],
                      "encoder_loaded": run["init_report"].get("encoder", {}).get("loaded"),
                      "read_in_loaded": run["init_report"].get("read_in_loaded"),
                      "projector_loaded": "projector" in run["init_report"],
                      "day_adapter_loaded": run["init_report"].get("day_adapter", {}).get("loaded_from_init"),
                      "aux_ctc_head_loaded": run["init_report"].get("aux_ctc", {}).get("head_loaded_from_init")}), flush=True)

    ckpt = Path(args.eval_only) if args.eval_only else Path(config.dirs.checkpoint_dir) / args.name / "BEST"
    if not args.eval_only and not args.no_train:
        trainer.train()
    if args.eval_only or not args.no_train:
        run["eval_checkpoint"] = {"dir": str(ckpt), "load": stage2.load_model_state(model, ckpt)}
        if args.ablation:
            from bit_experiments import neural_ablations

            run["eval_checkpoint"]["ablation"] = neural_ablations.verify(model)
        (out / "run.json").write_text(json.dumps(run, indent=1, default=str))
    device = trainer.accelerator.device

    summary = {"name": args.name, "arm": args.arm, "seed": args.seed, "llm": llm, "checkpoint": str(ckpt),
               "val_only": bool(val_only), "results": {}}
    eval_splits = val_splits + test_splits
    has_prompt = bool((np.asarray(dataset[val_splits[0]][0]["labels"]) == -100).any())  # "#" alone: nothing to condition on
    jobs = [(s, d, "real") for s in eval_splits for d in stage2.DECODINGS]
    if not val_only:
        jobs += [(s, d, c) for s in test_splits for d in args.null_decodings for c in stage2.CONDITIONS[1:]
                 if has_prompt or c != "null_prompt_only"]
    for split, decoding, condition in jobs:
        hyps = stage2.generate(model, splits[split], collate, tokenizer, decoding, condition, seed=args.seed,
                               device=device)
        key = f"{split}_{decoding}_{condition}"
        summary["results"][key] = stage2.score(refs[split], hyps, seen[split])
        meta = {"model": f"stage2 {args.name}", "arm": args.arm, "seed": args.seed, "split": f"{selected if joint else dataset_name}:{split}",
                "decoding": decoding, "condition": condition, "init": str(init), "checkpoint": str(ckpt),
                "label_fraction": args.label_fraction, "llm": llm, "prompt": config.data.prompt}
        if args.ablation:
            meta["ablation"] = args.ablation
        if smoothing:
            meta["temporal_smoothing"] = smoothing
        if anti:
            meta["anti_phoneme"] = anti
        trial_ids = [row["trial_id"] for row in dataset[split]] if e4 else None
        stage2.write_decodes(out / "decodes" / f"{key}.csv", refs[split], hyps, seen[split], meta, trial_ids=trial_ids)
        print(f"[stage2] {key}: {json.dumps(summary['results'][key])}", flush=True)
    if joint:
        greedy = {s: summary["results"][f"{s}_greedy_real"] for s in val_splits}
        summary["val_macro_wer"] = float(np.mean([score["wer"] for score in greedy.values()]))
        if args.eval_only or args.no_train:
            record = {f"{s}_{k}": v for s, score in greedy.items() for k, v in score.items()}
            log.write(json.dumps({**record, "val_macro_wer": summary["val_macro_wer"]}) + "\n")
    log.close()
    if not args.eval_only and not args.no_train:  # keep BEST without the frozen base LLM; LAST is a full duplicate
        summary["slim"] = stage2.slim_checkpoint(model, ckpt)
        shutil.rmtree(ckpt.parent / "LAST", ignore_errors=True)
    summary["minutes"] = round((time.time() - t0) / 60, 2)
    if torch.cuda.is_available():
        summary["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
