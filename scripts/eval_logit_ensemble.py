#!/usr/bin/env python
"""E9 validation benchmark for multi-seed diffusion checkpoints on one shared LLM.

python scripts/eval_logit_ensemble.py --runs B_ssl_aero-1-audio-diffusion_s{42,43,44} \
    --split val --combine logprob_mean --out results/e9/val
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import eval_prior_swap as p1
from bit_experiments import stage1, stage2
from bit_experiments.logit_ensemble import build_shared_seeds, ensemble_denoise_trial
from bit_experiments.textmetrics import normalize


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--allow-test-once", action="store_true")
    ap.add_argument("--threshold", type=float, help="Default: the runs' shared threshold")
    ap.add_argument("--combine", choices=("prob_mean", "logprob_mean"), default="logprob_mean")
    ap.add_argument("--dataset-cache", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/mnt/bigd/bit-e2e/data/raw"))
    ap.add_argument("--hf-root", type=Path, default=Path("/home/molin/bit-rescore/models/hf"))
    ap.add_argument("--ckpt-root", type=Path, default=Path("/home/molin/bit-rescore/models/stage2"))
    ap.add_argument("--results-root", type=Path, default=p1.ROOT / "results/stage2")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    ap.add_argument("--threads", type=int, default=2)
    return ap


def validate_args(args):
    p1.validate_args(args)
    if len(set(args.runs)) != len(args.runs) or len(args.runs) < 2:
        raise SystemExit("--runs requires at least two distinct runs")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise SystemExit("--threshold must be between 0 and 1")
    if args.dataset_cache is not None and not args.dataset_cache.is_file():
        raise SystemExit(f"Missing --dataset-cache {args.dataset_cache}")


def run_paths(name, args):
    directory = args.results_root / name
    # Seeds 43/44 have archived eval-only metadata/decodes and an unsuffixed BEST.
    if not (directory / "run.json").is_file():
        directory = args.results_root / f"{name}_evalonly-v3"
    run = json.loads((directory / "run.json").read_text())
    source = run["args"].get("eval_only")
    ckpt_name = Path(source).parent.name if source else directory.name
    if name not in (directory.name, ckpt_name):
        raise ValueError(f"{directory} describes a different checkpoint: {ckpt_name}")
    checkpoint = args.ckpt_root / ckpt_name / (Path(source).name if source else "BEST")
    return run, checkpoint, directory / "decodes" / f"{args.split}_greedy_real.csv"


def reference_frame(path, refs):
    df = pd.read_csv(path, keep_default_na=False).set_index("trial", verify_integrity=True).sort_index()
    if list(df.index) != list(range(len(refs))) or list(map(normalize, df.reference)) != list(map(normalize, refs)):
        raise ValueError(f"Reference trials do not match the dataset order in {path}")
    return df


def reproduction(frame, host):
    exact = float((frame.decoded.to_numpy() == host.decoded.to_numpy()).mean())
    here = stage2.score(frame.reference, frame.decoded)["wer"]
    original = stage2.score(host.reference, host.decoded)["wer"]
    return dict(exact_vs_run=exact, here_wer=here, run_wer=original, delta_pp=100 * (here - original),
                passed=exact >= .90 and abs(here - original) <= .005)


def dispatch_frontend(run, dataset_name, model):
    """Restore inference-time frontend installations from the Stage 2 training entry point."""
    from utils.datasets import DATASET_TO_IDX

    args = run["args"]
    if args.get("encoder_augment"):
        from bit_experiments.encoder_augment import install_augment
        install_augment(model, args["encoder_augment"])
    if args.get("day_adapter"):
        from bit_experiments.day_adapter import install_day_adapter
        install_day_adapter(model, args["day_adapter"], run["init_report"]["day_adapter"]["num_days"],
                            DATASET_TO_IDX[dataset_name])
    if args.get("temporal_frontend"):
        from bit_experiments.temporal_frontend import install_from_init
        install_from_init(model, args["temporal_frontend"], DATASET_TO_IDX[dataset_name], None)


def evaluate(args, seeds, datasets, decoder, tokenizer, host_frames, train_sentences, summary):
    device = decoder.device
    names = args.runs
    thresholds = [float(seed.model.sampler["threshold"]) for seed in seeds]
    threshold = thresholds[0] if args.threshold is None else args.threshold
    if args.threshold is None and len(set(thresholds)) != 1:
        raise ValueError("Pass --threshold when seeds have different native thresholds")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train_vocab = p1.build_train_vocab_from_sentences(train_sentences)
    summary.update(threshold=threshold, native_thresholds=dict(zip(names, thresholds)), reproduction={},
                   seeds={}, bootstrap_resamples=p1.N_BOOT, n_trials=len(host_frames[0]))
    refs = host_frames[0].reference.tolist()
    seen = stage2.seen_mask(refs, train_sentences)

    def decode(indices, thr, label):
        started = perf_counter()
        rows = []
        members = [seeds[i] for i in indices]
        for trial, ref in enumerate(refs):
            inputs = [decoder.inputs(datasets[i], trial) for i in indices]
            ids, passes = ensemble_denoise_trial(members, inputs, threshold=thr, combine=args.combine,
                                                 max_new_tokens=stage2.GREEDY["max_new_tokens"])
            rows.append((trial, ref, tokenizer.decode(ids, skip_special_tokens=True), bool(seen[trial]), passes))
        frame = pd.DataFrame(rows, columns=["trial", "reference", "decoded", "seen_in_train", "passes"])
        frame.to_csv(out / f"{args.split}_{label}.csv", index=False)
        metrics = p1.per_trial_metrics(frame, train_vocab, tokenizer)
        rec = p1.summarize_metrics(metrics, frame.passes.to_numpy())
        rec["seconds"] = perf_counter() - started
        print(f"{label}: WER {rec['wer']:.2%}, {rec['seconds']:.1f}s", flush=True)
        return frame, rec, metrics["wer"]

    def publish(lines):
        summary["evaluation_seconds"] = perf_counter() - started
        summary["wall_seconds"] = summary["setup_seconds"] + summary["evaluation_seconds"]
        summary["peak_cuda_allocated_gib"] = (torch.cuda.max_memory_allocated(device) / 2**30
                                              if device.type == "cuda" else None)
        summary["peak_cuda_reserved_gib"] = (torch.cuda.max_memory_reserved(device) / 2**30
                                             if device.type == "cuda" else None)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        lines += ["", f"Total wall time was {summary['wall_seconds']:.1f} s, including "
                  f"{summary['setup_seconds']:.1f} s for setup."]
        if device.type == "cuda":
            lines.append(f"Peak CUDA memory including setup was {summary['peak_cuda_allocated_gib']:.2f} GiB "
                         f"allocated and {summary['peak_cuda_reserved_gib']:.2f} GiB reserved.")
        (out / "report.md").write_text("\n".join(lines) + "\n")

    started = perf_counter()
    lines = [f"# E9 diffusion ensemble on {summary['dataset']} {args.split}", "",
             f"{len(refs)} paired trials, {args.combine}, confidence threshold {threshold:g}.", "",
             "| Rule 1 at the native threshold | Exact decode agreement | Here WER | Archived WER | Result |",
             "|---|---:|---:|---:|---|"]
    native = []
    for i, name in enumerate(names):
        frame, rec, wer = decode([i], thresholds[i], f"{name}_native")
        gate = reproduction(frame, host_frames[i])
        summary["reproduction"][name] = gate
        lines.append(f"| {name} | {gate['exact_vs_run']:.2%} | {gate['here_wer']:.2%} | "
                     f"{gate['run_wer']:.2%} | {'Pass' if gate['passed'] else 'Fail'} |")
        if not gate["passed"]:
            summary["status"] = "failed_rule1"
            publish(lines)
            return 3
        native.append((rec, wer))

    baselines = []
    for i, (name, (rec, wer)) in enumerate(zip(names, native)):
        if threshold != thresholds[i]:
            _, rec, wer = decode([i], threshold, f"{name}_matched")
        summary["seeds"][name] = rec
        baselines.append(wer)
    _, ens, wer = decode(range(len(seeds)), threshold, "ensemble")
    summary["ensemble"] = ens
    # Every seed has the same per-trial reference denominator. Averaging its
    # errors first gives the mean corpus WER in *each* paired bootstrap draw.
    mean = np.mean(baselines, axis=0)
    summary["seed_mean_wer"] = float(mean[:, 0].sum() / max(1., mean[:, 1].sum()))
    summary["vs_seeds"] = {name: p1.paired_ratio_boot(base, wer) for name, base in zip(names, baselines)}
    summary["vs_seed_mean"] = p1.paired_ratio_boot(mean, wer)
    lines += ["", f"Ensemble WER was **{ens['wer']:.2%}** with {ens['mean_passes']:.2f} mean denoising passes.",
              "", "WER differences are ensemble minus comparator in percentage points. "
              "Intervals use 10,000 paired trial resamples (seed 0).", "",
              "| Comparator | WER | Difference (pp) | 95% CI (pp) |", "|---|---:|---:|---:|"]
    comparisons = [(n, summary["seeds"][n]["wer"], summary["vs_seeds"][n]) for n in names]
    comparisons.append(("Seed mean", summary["seed_mean_wer"], summary["vs_seed_mean"]))
    for name, rate, diff in comparisons:
        lo, hi = diff["ci95"]
        lines.append(f"| {name} | {rate:.2%} | {diff['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    summary["status"] = "complete"
    publish(lines)
    return 0


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    validate_args(args)
    from bit_experiments.text_llm import llm_entry
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    start = perf_counter()
    torch.set_num_threads(args.threads)
    device = p1.nb.resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    records = [run_paths(name, args) for name in args.runs]
    runs, ckpts, host_paths = zip(*records)
    entries = [llm_entry(run["args"]["llm"]) for run in runs]
    if len({(entry["repo_id"], entry["revision"]) for entry in entries}) != 1:
        raise ValueError("Cannot share LLM weights across different pinned base revisions")
    if len({path.resolve() for path in ckpts}) != len(ckpts):
        raise ValueError("--runs includes multiple aliases of the same checkpoint")
    for path in host_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required Rule 1 reference: {path}")
    cache = args.dataset_cache.resolve() if args.dataset_cache else None
    data_root, hf_root = args.data_root.resolve(), args.hf_root.resolve()
    with stage1.in_bit_dir():
        configs, dataset_names = zip(*(p1.rebuilt_run_config(r, data_root, hf_root, dataset_cache=cache)
                                       for r in runs))
        first, dataset_name = configs[0], dataset_names[0]
        for cfg, ds_name in zip(configs, dataset_names):
            if (ds_name != dataset_name or cfg.data != first.data
                    or cfg.method.dataset_kwargs != first.method.dataset_kwargs
                    or cfg.method.dataloader_kwargs != first.method.dataloader_kwargs):
                raise ValueError("Seeds must use the same dataset, tokenizer, prompt and collate settings")
        data, tok = p1.load_run_splits(first, dataset_name, ["train", args.split], dataset_cache=cache)
    for run in runs:
        for split in ("train", args.split):
            if len(data[split]) != run["n"][split]:
                raise ValueError(f"{run['args']['name']}: {split} size differs from run.json")
    refs = [r["sentence"] for r in data[args.split]]
    hosts = [reference_frame(path, refs) for path in host_paths]
    seeds = build_shared_seeds(configs, ckpts, device,
                               configure_frontend=lambda i, m: dispatch_frontend(runs[i], dataset_name, m))
    datasets = []
    for run, cfg in zip(runs, configs):
        trial_data = {args.split: data[args.split]}
        if run["args"].get("temporal_smoothing"):
            from bit_experiments.temporal_smoothing import apply_to_dataset
            apply_to_dataset(trial_data, run["args"]["temporal_smoothing"], run["args"]["seed"],
                             patch_size=cfg.model.encoder.encoder.embedder.patch_size)
        datasets.append(SpikingDatasetForDecoding(trial_data, args.split, **cfg.method.dataset_kwargs))
    model = seeds[0].model
    decoder = p1.nb.Decoder(model, tok, device, "bf16", {})
    decoder.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **first.method.dataloader_kwargs)
    summary = dict(runs=args.runs, checkpoints=[str(k.resolve()) for k in ckpts], dataset=dataset_name,
                   dataset_cache=str(cache) if cache else first.data.get("dataset_cache"), split=args.split,
                   combine=args.combine, device=str(device), setup_seconds=perf_counter() - start,
                   shared_snapshot=first.method.model_kwargs.llm_path, base_revision=entries[0]["revision"],
                   base_repo=entries[0]["repo_id"], allow_test_once=args.allow_test_once,
                   reference_csvs=dict(zip(args.runs, map(str, host_paths))))
    return evaluate(args, seeds, datasets, decoder, tok, hosts, [r["sentence"] for r in data["train"]], summary)


if __name__ == "__main__":
    raise SystemExit(main())
