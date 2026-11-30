#!/usr/bin/env python
"""Train or evaluate a text-only Aero corrector on hard Stage-1 character CTC transcripts."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/bit")]
from bit_experiments import char_bottleneck as cb
from bit_experiments import day_adapter, encoder_augment, joint_data, stage1, stage2, subword_ctc, temporal_frontend
from bit_experiments.performance import enable_gradient_checkpointing
from bit_experiments.text_llm import llm_entry
from train_stage1_ctc import collate_ctc, load_stage1_ctc_checkpoint
from train_stage2 import init_sidecars


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--name")
    ap.add_argument("--init", type=Path, help="Stage-1 character CTC BEST directory")
    ap.add_argument("--dataset-cache", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/char_bottleneck")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/char_bottleneck")
    ap.add_argument("--hf-root", type=Path, help="directory containing the pinned Aero snapshot")
    ap.add_argument("--llm", choices=(cb.DIFFUSION, cb.AR))
    lock = ap.add_mutually_exclusive_group()
    lock.add_argument("--val-only", action="store_true", help="keep the default test lock")
    lock.add_argument("--allow-test", action="store_true", help="also decode test with the selected model")
    ap.add_argument("--zero-shot", action="store_true", help="score frozen Aero first (alone unless --epochs is given)")
    ap.add_argument("--allow-diffusion-zero-shot", action="store_true", help="score diffusion with the untrained mask row")
    ap.add_argument("--eval-only", type=Path, metavar="BEST.pt", help="restore the saved recipe and score held-out splits")
    ap.add_argument("--eval-batch-size", type=int, default=1, help="greedily decode equal-length prompts together")
    ap.add_argument("--dump-only", action="store_true", help="dump Stage-1 transcripts and stop before loading Aero")
    ap.add_argument("--train-draws", type=int, default=4, help="K draws per trial, rotated over epochs")
    ap.add_argument("--noise-scale", type=float, default=1., help="multiplier for b2t_default white-noise SD")
    ap.add_argument("--target-train-cer", type=float, help="calibrate on a seeded train subset against this fixed CER")
    ap.add_argument("--max-cer-gap", type=float, default=0.04)
    ap.add_argument("--allow-uncalibrated", action="store_true", help="continue despite a missed train CER target")
    ap.add_argument("--ctc-batch-size", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--slim-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    args.val_only = not args.allow_test
    if args.eval_batch_size < 1:
        ap.error("--eval-batch-size must be positive")
    if args.eval_only:
        if args.resume or args.zero_shot or args.dump_only or args.epochs is not None:
            ap.error("--eval-only is a standalone operation")
        return args
    if not args.name or not args.init:
        ap.error("--name and --init are required for training or Stage-1 dumps")
    args.dataset_cache = args.dataset_cache or ROOT / "data/processed/t15_b2t25_cache.h5"
    args.llm = args.llm or cb.DIFFUSION
    if args.zero_shot and args.llm == cb.DIFFUSION and not args.allow_diffusion_zero_shot:
        ap.error("diffusion has an untrained mask embedding; supply --allow-diffusion-zero-shot or use --llm aero-1-audio")
    if args.epochs is None:
        args.epochs = 0 if args.zero_shot or args.dump_only else 150
    if min(args.train_draws, args.micro_batch, args.grad_accum, args.eval_every, args.ctc_batch_size) < 1:
        ap.error("draws, batch sizes, accumulation and evaluation interval must be positive")
    if args.epochs < 0 or (not args.epochs and not (args.zero_shot or args.dump_only)):
        ap.error("supply positive --epochs or select --zero-shot / --dump-only")
    if args.dump_only and (args.epochs or args.zero_shot):
        ap.error("--dump-only is a standalone Stage-1 operation")
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in (args.noise_scale, args.target_train_cer, args.max_cer_gap)):
        ap.error("noise scale, target CER and maximum CER gap must be finite and nonnegative")
    return args


def load_stage1(directory, dataset, device):
    from utils.datasets import DATASET_TO_IDX

    run = json.loads((directory / "meta.json").read_text())["run"]
    joint = run["dataset"] == joint_data.JOINT
    if dataset not in joint_data.DATASETS.values() or (not joint and joint_data.bit_dataset_name(run["dataset"]) != dataset):
        raise ValueError(f"{directory}: dataset {run['dataset']} incompatible with cache {dataset}")
    idx = DATASET_TO_IDX[dataset]
    config = stage1.bit_sentence_config(joint_data.bit_dataset_name(run["dataset"]))
    config["model"]["encoder"]["encoder"] = torch.load(directory / "encoder_config.pth", weights_only=True, map_location="cpu")
    ndt, _ = stage1.build_encoder(config)
    enc = ndt.encoder
    enc.smooth_and_noise = stage2.PadMaskedSmoothing(enc.smooth_and_noise)
    encoder_augment.install_augment(ndt, "b2t_default")
    augment = enc.smooth_and_noise
    presets = {k: (run.get(k) or {}).get("preset") for k in ("day_adapter", "temporal_frontend")}
    transfer = init_sidecars(directory, presets)
    if "day_adapter" in transfer:
        day_adapter.install_day_adapter(ndt, presets["day_adapter"], run["num_days"], idx)
    if "temporal_frontend" in transfer:
        temporal_frontend.install_temporal_frontend(ndt, presets["temporal_frontend"], None if joint else idx)
    tok = subword_ctc.load_tokenizer(directory / "subword_vocab.json")
    if tok.kind != "char":
        raise ValueError("a character CTC checkpoint is required")
    head = nn.Sequential(nn.LayerNorm(enc.hidden_size), nn.Linear(enc.hidden_size, tok.vocab_size))
    load_stage1_ctc_checkpoint(directory, ndt, head)
    return enc.to(device), head.to(device), tok, augment, idx


def stage1_transcripts(args, device, out):
    with h5py.File(args.dataset_cache, "r") as cache:
        enc, head, tok, aug, idx = load_stage1(args.init, cache.attrs["dataset"], device)

        def decode(split, **kwargs):
            return cb.decode_draws(cache[split], enc, head, tok, collate_ctc, dataset_idx=idx, device=device,
                                   batch_size=args.ctc_batch_size, seed=args.seed, **kwargs)

        val, = decode("val")
        cb.write_csv(out / "val.csv", val)
        calibration = []
        scale = args.noise_scale
        sd = aug.white_noise_sd
        if args.target_train_cer is not None:
            n = len(cache["train/sentence"])
            ids = np.sort(np.random.default_rng(args.seed).choice(n, min(128, n), replace=False))
            for multiplier in (0., 0.5, 1., 2., 4., 8., 12.):
                candidate = args.noise_scale * multiplier
                aug.white_noise_sd = sd * candidate
                sample, = decode("train", stochastic=True, indices=ids)
                calibration.append({"scale": candidate, "train_cer": cb.decode_cer(sample)})
            scale = min(calibration, key=lambda c: abs(c["train_cer"] - args.target_train_cer))["scale"]
        aug.white_noise_sd = sd * scale
        train = decode("train", stochastic=True, draws=args.train_draws)
        for i, rows in enumerate(train):
            cb.write_csv(out / f"train_{i}.csv", rows)
        splits = {"val": val}
        if args.allow_test:
            splits["test"], = decode("test")
            cb.write_csv(out / "test.csv", splits["test"])
    report = {"train_decode_cer": cb.decode_cer(r for draw in train for r in draw), "val_decode_cer": cb.decode_cer(val),
              "train_cer_by_draw": [cb.decode_cer(draw) for draw in train], "noise_scale_used": scale,
              "calibration": calibration, "n_train_trials": len(train[0]), "n_val_trials": len(val)}
    return train, splits, report


def check_calibration(args, report):
    target = args.target_train_cer
    if target is None or args.allow_uncalibrated:
        return
    best = min(report["calibration"], key=lambda c: abs(c["train_cer"] - target))["train_cer"]
    actual = report["train_decode_cer"]
    if max(abs(best - target), abs(actual - target)) > args.max_cer_gap:
        raise ValueError(f"train CER target {target:.5f}, nearest calibration {best:.5f}, "
                         f"pooled dump {actual:.5f} exceed --max-cer-gap {args.max_cer_gap:g}; "
                         "inspect run.json or pass --allow-uncalibrated")


def atomic_text(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def save_weights(path, weights):
    tmp = path.with_suffix(".tmp")
    torch.save(weights, tmp)
    tmp.replace(path)


def fit(args, model, tokenizer, train, val, config, device, ckpt, out):
    opt_cfg = config.optimizer
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=opt_cfg.lr, weight_decay=opt_cfg.wd, eps=opt_cfg.eps)
    n = len(train[0])
    effective_batch = args.micro_batch * args.grad_accum
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=opt_cfg.lr, pct_start=opt_cfg.warmup_pct,
                                                     div_factor=opt_cfg.div_factor,
                                                     total_steps=args.epochs * math.ceil(n / effective_batch))
    prompts = [[cb.prompt_ids(tokenizer, row.hyp) for row in draw] for draw in train]
    targets = [tokenizer.encode(row.ref + tokenizer.eos_token, add_special_tokens=False) for row in train[0]]
    last = ckpt / "LAST.pt"
    history, best, start = [], {}, 1
    if args.resume and last.is_file():
        state = torch.load(last, weights_only=True, map_location="cpu")
        restore(model, state["weights"], args.slim_checkpoints)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, start = state["history"], state["best"], state["epoch"] + 1
        del state
    for epoch in range(start, args.epochs + 1):
        model.train()
        torch.manual_seed(args.seed + epoch)
        order = np.random.default_rng(args.seed + epoch).permutation(n)
        # One random stream per trial and epoch, independent of micro-batch boundaries.
        generator = torch.Generator().manual_seed(args.seed + epoch)
        trial_seeds = torch.randint(2**48, (n,), generator=generator).tolist()
        loss_sum = torch.zeros((), device=device)
        for start_idx in range(0, n, effective_batch):
            group = order[start_idx:start_idx + effective_batch]
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(group), args.micro_batch):
                trials = group[j:j + args.micro_batch]
                examples = [(prompts[(i + epoch - 1) % len(train)][i], targets[i]) for i in trials]
                ids, labels = cb.training_batch(examples, tokenizer.eos_token_id, getattr(model, "block_size", 1))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = model.sentence_loss(ids, labels, [trial_seeds[i] for i in trials])
                loss.backward()  # Stage 2 sums target CE across each effective batch.
                loss_sum += loss.detach()
            optimizer.step()
            scheduler.step()
        rec = {"epoch": epoch, "ce_per_trial": loss_sum.item() / n}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            pred = cb.correct(model, tokenizer, val, device, args.eval_batch_size)
            rec["val_greedy_real"] = metrics(pred)
            wer = rec["val_greedy_real"]["wer"]
            if not best or wer < best["wer"]:
                best = {"epoch": epoch, "wer": wer, "weights": {
                    k: v.detach().cpu().clone() for k, v in stage2.slim_state(model).items()}}
        history.append(rec)
        weights = stage2.slim_state(model) if args.slim_checkpoints else model.state_dict()
        save_weights(last, dict(weights=weights, best=best, epoch=epoch, optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), history=history))
        atomic_text(out / "log.jsonl", "".join(json.dumps(row) + "\n" for row in history))
        print(json.dumps(rec), flush=True)
    restore(model, best["weights"], slim=True)
    best["recipe_sha256"] = hashlib.sha256((ckpt / "recipe.json").read_bytes()).hexdigest()
    save_weights(ckpt / "BEST.pt", best)
    return best["epoch"], history


def restore(model, weights, slim):
    if slim and weights.keys() != stage2.slim_state(model).keys():
        raise ValueError("checkpoint LoRA keys differ from model")
    model.load_state_dict(weights, strict=not slim)


def metrics(rows):
    refs, hyps = [r.ref for r in rows], [r.hyp for r in rows]
    return stage2.score(refs, hyps)


def evaluate(model, tokenizer, splits, device, out, batch_size=1):
    results = {}
    for split, rows in splits.items():
        preds = cb.correct(model, tokenizer, rows, device, batch_size) if model is not None else rows
        key = f"{split}_greedy_real"
        cb.write_csv(out / f"{key}.csv", preds)
        results[key] = metrics(preds)
    return results


def cache_order(path, splits):
    """Identify labels, trial order and day mapping without depending on the cache copy's timestamp."""
    digests = {}
    with h5py.File(path, "r") as cache:
        for split in splits:
            group = cache[split]
            order = hashlib.sha256(json.dumps(group["sentence"].asstr()[:].tolist()).encode())
            for field in ("offsets", "day_idx"):
                order.update(group[field][:].astype("<i8").tobytes())
            digests[split] = order.hexdigest()
    return digests


def stage1_hashes(directory):
    names = {"ctc_head.bin", "encoder.bin", "encoder_config.pth", "meta.json",
             "day_adapter.bin", "temporal_frontend.bin", "subword_vocab.json"}
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir()) if p.name in names}


def aero_entry(name, hf_root):
    entry = llm_entry(name)
    if hf_root is not None:
        entry = dict(entry, path=str(Path(hf_root) / Path(entry["local_dir"]).name))
    return entry


def run(args, out, ckpt):
    from transformers import AutoTokenizer

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    recipe = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("resume", "out_dir", "checkpoint_dir", "eval_only", "allow_uncalibrated")}
    entry = aero_entry(args.llm, args.hf_root)
    split_names = ("val", "test") if args.allow_test else ("val",)
    recipe.update(trial_rng_version=1, prompt=cb.PROMPT, revision=entry["revision"], cache_order=cache_order(
        args.dataset_cache, ("train", *split_names)))
    config = None if args.dump_only else stage1.bit_sentence_config()
    if config is not None:
        recipe.update(lora=dict(config.method.model_kwargs.lora), optimizer=dict(config.optimizer))
    recipe["stage1_sha256"] = stage1_hashes(args.init)
    record = out / "run.json"
    checkpoint_recipe = ckpt / "recipe.json"
    for path in (record, checkpoint_recipe):
        if path.exists() and (not args.resume or json.loads(path.read_text())["recipe"] != recipe):
            raise ValueError(f"{path}: existing run requires --resume with the same recipe or a fresh --name")
    if (ckpt / "LAST.pt").exists() and not checkpoint_recipe.exists():
        raise ValueError(f"{ckpt}: cannot identify the existing checkpoint")
    if args.resume and (out / "summary.json").exists():
        return
    if not checkpoint_recipe.exists():
        atomic_text(checkpoint_recipe, json.dumps({"recipe": recipe}, indent=2))
    stage1_dir = out / "stage1_decodes"
    if record.exists():
        meta = json.loads(record.read_text())

        def read_rows(filename):
            path = stage1_dir / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["transcript_sha256"][filename]:
                raise ValueError(f"{path}: saved transcripts changed")
            with path.open(newline="") as stream:
                return [cb.Transcript(int(r["trial_id"]), r["ref"], r["hyp"]) for r in csv.DictReader(stream)]

        train = [read_rows(f"train_{i}.csv") for i in range(args.train_draws)]
        splits = {s: read_rows(s + ".csv") for s in split_names}
    else:
        train, splits, report = stage1_transcripts(args, device, stage1_dir)
        files = [f"train_{i}.csv" for i in range(args.train_draws)] + [f"{s}.csv" for s in split_names]
        meta = dict(recipe=recipe, **report, transcript_sha256={
            name: hashlib.sha256((stage1_dir / name).read_bytes()).hexdigest() for name in files})
        atomic_text(record, json.dumps(meta, indent=2))
    check_calibration(args, meta)
    summary = {"val_only": args.val_only, "allow_uncalibrated": args.allow_uncalibrated}
    history = []
    if args.dump_only:
        summary["results"] = evaluate(None, None, splits, device, out / "decodes")
    else:
        tokenizer = AutoTokenizer.from_pretrained(entry["path"], add_bos_token=False, add_eos_token=False)
        if args.zero_shot:
            model = cb.build_corrector(entry, config, device, trainable=False)
            output = out / ("zero_shot/decodes" if args.epochs else "decodes")
            summary["zero_shot"] = evaluate(model, tokenizer, splits, device, output, args.eval_batch_size)
            summary["results"] = summary["zero_shot"]
            del model
        if args.epochs:
            torch.manual_seed(args.seed)
            model = cb.build_corrector(entry, config, device, trainable=True)
            if args.gradient_checkpointing:
                enable_gradient_checkpointing(model)
            summary["best_epoch"], history = fit(args, model, tokenizer, train, splits["val"], config, device, ckpt, out)
            summary["results"] = evaluate(model, tokenizer, splits, device, out / "decodes", args.eval_batch_size)
    atomic_text(out / "log.jsonl", "".join(json.dumps(r) + "\n" for r in (history or [summary])))
    atomic_text(out / "summary.json", json.dumps(summary, indent=2))


def eval_checkpoint(args):
    from transformers import AutoTokenizer

    checkpoint = args.eval_only
    recipe_file = checkpoint.parent / "recipe.json"
    recipe_bytes = recipe_file.read_bytes()
    recipe = json.loads(recipe_bytes)["recipe"]
    best = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if not {"epoch", "wer", "weights"}.issubset(best):
        raise ValueError("--eval-only requires a validation-selected BEST checkpoint")
    if "recipe_sha256" in best and best["recipe_sha256"] != hashlib.sha256(recipe_bytes).hexdigest():
        raise ValueError("checkpoint and training recipe do not match")
    entry = aero_entry(recipe["llm"], args.hf_root or recipe.get("hf_root"))
    if args.llm and args.llm != recipe["llm"]:
        raise ValueError("--llm differs from checkpoint recipe")
    if entry["revision"] != recipe["revision"] or recipe["prompt"] != cb.PROMPT:
        raise ValueError("Aero revision or prompt differs from checkpoint recipe")
    init = args.init or Path(recipe["init"])
    if stage1_hashes(init) != recipe["stage1_sha256"]:
        raise ValueError("Stage-1 checkpoint differs from training recipe")
    cache_path = args.dataset_cache or Path(recipe["dataset_cache"])
    names = ("val", "test") if args.allow_test else ("val",)
    order = cache_order(cache_path, names)
    if any(key in recipe["cache_order"] and digest != recipe["cache_order"][key] for key, digest in order.items()):
        raise ValueError("evaluation cache differs from training recipe")

    out = args.out_dir / (args.name or recipe["name"]) / ("eval_val_test" if args.allow_test else "eval_val")
    if out.exists():
        raise FileExistsError(f"{out}: choose a fresh evaluation --name")
    device = torch.device(args.device)
    with h5py.File(cache_path, "r") as cache:
        enc, head, tok, _, idx = load_stage1(init, cache.attrs["dataset"], device)
        splits = {s: cb.decode_draws(cache[s], enc, head, tok, collate_ctc, dataset_idx=idx, device=device,
                                     batch_size=recipe["ctc_batch_size"], seed=recipe["seed"])[0] for s in names}
    del enc, head
    config = stage1.bit_sentence_config()
    config.method.model_kwargs.lora = recipe["lora"]
    model = cb.build_corrector(entry, config, device, trainable=True)
    restore(model, best["weights"], slim=True)
    tokenizer = AutoTokenizer.from_pretrained(entry["path"], add_bos_token=False, add_eos_token=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        results = evaluate(model, tokenizer, splits, device, work / "decodes", args.eval_batch_size)
        summary = dict(results=results, best_epoch=best["epoch"], val_only=args.val_only,
                       checkpoint=str(checkpoint.resolve()), cache_order=order)
        atomic_text(work / "summary.json", json.dumps(summary, indent=2))
        work.rename(out)


def main(argv=None):
    args = parse_args(argv)
    if args.eval_only:
        eval_checkpoint(args)
        return 0
    out, ckpt = args.out_dir / args.name, args.checkpoint_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    with (ckpt / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, out, ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
