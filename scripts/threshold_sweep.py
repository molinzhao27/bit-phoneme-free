#!/usr/bin/env python
"""Confidence-threshold sweep for a trained block-diffusion Stage 2 run (eval only; user, 2026-11-22).

    <bit env>/python scripts/threshold_sweep.py --run B_ssl_aero-1-audio-diffusion_s42 [--thresholds 0.9 0.95 0.99 1.0]
        [--splits val] [--data-root DIR] [--hf-root DIR] [--ckpt-root DIR] [--results-root DIR] [--out DIR] [--limit N]

Question: does giving the trained diffusion decoder more passes over the same neural evidence lower WER? (A cheap check
before any looped-diffusion idea: if more decode-time compute doesn't help, extra depth probably isn't what's missing.)
The sampler (Fast-dLLM v2 sub-block confidence decoding) commits, per forward pass, every masked position of the current
sub-block whose proposal probability is > threshold, and at least the most confident one. Raising the threshold
commits fewer tokens per pass, so more passes; 1.0 = one token per pass. Same weights, greedy, the run's own sub-block
size; only the threshold changes. Training masked random ratios per block, so every setting is in distribution.

The model is rebuilt exactly as scripts/nbest_decode.py builds it (eval-only, BIT's config, fix_padding, BEST, audio
tower dropped), so it runs on the 12 GB PC with the rescoring copy's paths.

Rules, fixed before any run:
  1. Reproduction: the run's own threshold (0.9) decoded here must match the run's own val decodes >= 90% exactly and
     within 0.5 pp WER (the PC did 97.2% for this run in the rescoring side test). Otherwise stop: report nothing.
  2. Comparisons are within this machine: every threshold vs this machine's own 0.9 decodes, val only, paired trial
     bootstrap (10,000 resamples of trials; WER = summed errors / summed reference words).
  3. "More passes help" if the best threshold beats 0.9 by >= 0.5 pp WER on val with the 95% CI excluding 0. Then test
     is decoded once, at 0.9 and at that threshold only. Otherwise "flat": decode-time passes aren't the bottleneck.
  Reported alongside: mean forward passes per trial (the compute each setting spends), exact-sentence rate.

Outputs: <out>/<split>_greedy_t<threshold>.csv (trial, reference, decoded, seen_in_train, passes) + summary.json.
Default <out>: results/stage2/<run>/threshold_sweep.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nbest_decode", ROOT / "scripts" / "nbest_decode.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)  # puts src/ and external/bit on sys.path

from bit_experiments import stage2  # noqa: E402
from bit_experiments.textmetrics import word_errors  # noqa: E402

N_BOOT = 10_000
MIN_GAIN_PP = 0.5


def tag(t: float) -> str:
    return f"{t:g}"


def decode_split(dec, ds, refs, seen, threshold: float, limit, log):
    """Greedy decodes at one threshold, with the number of forward passes per trial (from the sampler's trace)."""
    model = dec.model
    own = model.sampler["threshold"]
    n = len(ds) if limit is None else min(limit, len(ds))
    rows, t0 = [], time.time()
    model.sampler["threshold"] = threshold
    try:
        for i in range(n):
            model.trace = []
            try:
                hyp = dec.greedy(dec.inputs(ds, i))["candidate"]
                passes = sum(1 for rec in model.trace for ev in rec["events"] if "m" in ev)
            finally:
                model.trace = None
            rows.append({"trial": i, "reference": refs[i], "decoded": hyp, "seen_in_train": seen[i], "passes": passes})
            if (i + 1) in (20,) or (i + 1) % 100 == 0:
                el = time.time() - t0
                log(f"t={tag(threshold)}: {i + 1}/{n} in {el / 60:.1f} min ({el / (i + 1):.2f} s/trial); "
                    f"ETA {el / (i + 1) * (n - i - 1) / 60:.0f} min")
    finally:
        model.sampler["threshold"] = own
    return pd.DataFrame(rows), round(time.time() - t0, 1)


def errors(df: pd.DataFrame) -> np.ndarray:
    return np.array([word_errors(r, h) for r, h in zip(df.reference, df.decoded.astype(str))])


def paired_boot(e_a: np.ndarray, e_b: np.ndarray, seed: int = 0) -> dict:
    """WER(b) - WER(a) in pp, paired over trials."""
    rng = np.random.default_rng(seed)
    n = len(e_a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    words = e_a[:, 1][idx].sum(1)
    d = 100 * (e_b[:, 0][idx].sum(1) - e_a[:, 0][idx].sum(1)) / words
    point = 100 * (e_b[:, 0].sum() - e_a[:, 0].sum()) / e_a[:, 1].sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta_pp": float(point), "ci95": [float(lo), float(hi)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.9, 0.95, 0.99, 1.0])
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--hf-root", type=Path, default=ROOT / "checkpoints" / "hf")
    ap.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints" / "stage2")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    paths = {k: Path(getattr(args, k)).resolve() for k in ("data_root", "hf_root", "ckpt_root", "results_root")}
    cfg = yaml.safe_load(nb.CONFIG.read_text())["candidates"]  # greedy max_new_tokens and dtype, as stage2.generate
    results_dir = paths["results_root"] / args.run
    run_json = json.loads((results_dir / "run.json").read_text())
    ckpt = (paths["ckpt_root"] / args.run / "BEST").resolve()
    out = (args.out or results_dir / "threshold_sweep").resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(nb.BIT)

    import torch

    torch.set_num_threads(args.threads)
    device = nb.resolve_device(args.device)
    t0 = time.time()
    config = nb.rebuilt_config(run_json, paths["data_root"], paths["hf_root"])
    dataset, tokenizer = nb.load_splits(config, args.splits)
    for s in args.splits:
        if len(dataset[s]) != run_json["n"][s]:
            raise SystemExit(f"{s}: {len(dataset[s])} trials here, {run_json['n'][s]} in run.json")
    model, info = nb.build(run_json, ckpt, config, device, keep_tower=False)
    if not hasattr(model, "denoising_ce"):
        raise SystemExit(f"{args.run} is not a diffusion run")
    own = float(model.sampler["threshold"])
    nb.say(f"{args.run} on {device}, loaded in {time.time() - t0:.0f} s ({info['load']}); sampler {model.sampler}")
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    dec = nb.Decoder(model, tokenizer, device, cfg["dtype"], cfg)
    dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **config.method.dataloader_kwargs)
    thresholds = [own] + [t for t in args.thresholds if t != own]  # the run's own first: reproduction check

    summary = {"run": args.run, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda"
               else None, "sampler": {k: v for k, v in model.sampler.items()}, "own_threshold": own,
               "limit": args.limit, "rules": "see the script docstring (fixed before any run)", "splits": {}}
    if (out / "summary.json").exists():  # keep other splits' results from earlier runs
        summary["splits"] = json.loads((out / "summary.json").read_text()).get("splits", {})
    for s in args.splits:
        ds = SpikingDatasetForDecoding(dataset, s, **config.method.dataset_kwargs)
        refs = [r["sentence"] for r in dataset[s]]
        seen = nb.seen_flags(results_dir, s, refs)
        res, errs = {}, {}
        for t in thresholds:
            f = out / f"{s}_greedy_t{tag(t)}.csv"
            n_want = len(ds) if args.limit is None else min(args.limit, len(ds))
            if f.exists() and len(pd.read_csv(f)) == n_want:
                df, sec = pd.read_csv(f, keep_default_na=False), None
                nb.say(f"{s} t={tag(t)}: reusing {f.name}")
            else:
                df, sec = decode_split(dec, ds, refs, seen, t, args.limit, nb.say)
                df.to_csv(f, index=False)
            e = errors(df)
            errs[t] = e
            res[tag(t)] = {"wer": float(e[:, 0].sum() / e[:, 1].sum()), "exact": float((e[:, 0] == 0).mean()),
                           "mean_passes": float(df.passes.mean()), "seconds": sec, "n": len(df)}
            nb.say(f"{s} t={tag(t)}: WER {100 * res[tag(t)]['wer']:.2f}%, passes/trial {df.passes.mean():.1f}")
            if t == own:
                host = pd.read_csv(results_dir / "decodes" / f"{s}_greedy_real.csv", keep_default_na=False)
                host = host.iloc[: len(df)]
                exact = float(np.mean(host.decoded.astype(str).values == df.decoded.astype(str).values))
                host_wer = stage2.score(host.reference.tolist(), host.decoded.astype(str).tolist())["wer"]
                ok = exact >= 0.90 and abs(res[tag(t)]["wer"] - host_wer) <= 0.005
                res["reproduction"] = {"exact_vs_run": exact, "run_wer": host_wer,
                                       "delta_pp": 100 * (res[tag(t)]["wer"] - host_wer), "passed": ok}
                nb.say(f"{s} reproduction: exact {exact:.4f}, run WER {100 * host_wer:.2f}% -> "
                       f"{'passed' if ok else 'FAILED (rule 1: stop)'}")
                if not ok:
                    summary["splits"][s] = res
                    (out / "summary.json").write_text(json.dumps(summary, indent=1))
                    return 3
        for t in thresholds:
            if t != own:
                res[tag(t)]["vs_own"] = paired_boot(errs[own], errs[t])
        if s == "val":
            others = [t for t in thresholds if t != own]
            best = min(others, key=lambda t: res[tag(t)]["vs_own"]["delta_pp"]) if others else None
            if best is not None:
                b = res[tag(best)]["vs_own"]
                helps = b["delta_pp"] <= -MIN_GAIN_PP and b["ci95"][1] < 0
                res["reading"] = {"best_threshold": best, "best_vs_own": b,
                                  "outcome": "more passes help: decode test at own and best" if helps else "flat"}
                nb.say(f"val reading: best t={tag(best)} {b['delta_pp']:+.2f} pp {b['ci95']} -> "
                       f"{res['reading']['outcome']}")
        summary["splits"][s] = res
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
