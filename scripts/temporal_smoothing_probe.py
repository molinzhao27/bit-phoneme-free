#!/usr/bin/env python
"""Window-level phoneme probes on the temporally smoothed T15 input (docs/TEMPORAL_SMOOTHING.md §2;
bit_experiments.window_probe). BIT's environment. No encoder is involved: the features are the input itself, so it
runs on CPU (tens of minutes) or a GPU (minutes; --device cuda).

    <bit env>/python scripts/temporal_smoothing_probe.py [--entries smooth-300ms [smooth-1s smooth-2s]] [--seed 42]
        [--context 2] [--labels data/processed/phoneme_frames] [--device auto] [--max-train-windows 100000]
        [--limit N] [--out results/temporal_smoothing]

- Data: BIT's T15 loader as train_stage2.py calls it (train, BIT-val, BIT-test), unsmoothed, then each entry's
  transform with --seed (the runs' seed, 42), so the windows and phases are the ones training uses. Each split's
  digest of phases and lengths is written next to the results; the run's run.json temporal_smoothing report has the
  same digests (smoothing_report.py compares them).
- Labels: the phoneme_frames cache of prepare_ablations.py's `labels` step (CTC forced alignment with arm A's
  model). Its trial count, sentences and frame counts must match the data.
- Fit on train (a seeded subsample of at most --max-train-windows windows), L2 / early stopping on val, scored on
  test. Targets `dominant` and `bag`, features `smoothed` and `unsmoothed` (window_probe's docstring), linear and MLP.

Outputs: <out>/probe_<entry>_s<seed>.json and probe_<entry>_s<seed>.md (chance, majority-class rate, unsmoothed
baseline, smoothed).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import temporal_smoothing as ts  # noqa: E402
from bit_experiments import window_probe as wp  # noqa: E402

SPLITS = ("train", "val", "test")
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def say(msg: str) -> None:
    print(f"[smoothing_probe] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def check_labels(ds: dict, labels: dict) -> None:
    for s in SPLITS:
        lab, recs = labels[s]["labels"], ds[s]
        if len(lab) != len(recs):
            raise ValueError(f"label cache has {len(lab)} {s} trials, the data {len(recs)}")
        if labels[s]["sentences"] != [r["sentence"] for r in recs]:
            raise ValueError(f"label cache {s} sentences differ from the data's (another dataset or order?)")
        bad = [j for j, (l, r) in enumerate(zip(lab, recs)) if len(l) != pf.n_patches(len(r["spikes"]))]
        if bad:
            raise ValueError(f"{s}: {len(bad)} trials whose frame count differs from the label cache (first {bad[0]})")


def probe_entry(ds: dict, labels: dict, name: str, seed: int, context: int, max_train: int, max_val: int,
                device, n_boot: int, min_labelled: float, bag_min_bins: int) -> dict:
    e = ts.entry(name)
    data, counts = {}, {}
    for s in SPLITS:
        n_lab = sum(int((np.asarray(x) >= 0).sum()) for x in labels[s]["labels"])  # frames; windows are fewer
        approx = n_lab * ts.PATCH / ts.window_bins(e)
        cap = {"train": max_train, "val": max_val}.get(s)
        keep = 1.0 if cap is None else min(1.0, cap / max(1.0, approx))
        rng = np.random.default_rng([seed, SPLIT_CODE[s]])
        data[s] = wp.build_split(ds[s], labels[s]["labels"], e, seed, context, keep, rng,
                                 min_labelled=min_labelled, bag_min_bins=bag_min_bins)
        counts[s] = {"windows": data[s]["n_windows"], "usable": data[s]["n_usable"], "used": int(len(data[s]["trial"])),
                     "keep_prob": keep, "digest": ts.split_digest(ds[s], e, seed)}
        say(f"{name} {s}: {counts[s]['used']} of {counts[s]['usable']} usable windows "
            f"({counts[s]['windows']} in all); dims smoothed {data[s]['smoothed'].shape[1]}, "
            f"unsmoothed {data[s]['unsmoothed'].shape[1]}")
    t0 = time.time()
    res = wp.run_probes(data, seed=seed, device=device, n_boot=n_boot)
    return {"entry": e, "seed": seed, "context": context, "min_labelled": min_labelled, "bag_min_bins": bag_min_bins,
            "splits": counts, "results": res, "seconds": round(time.time() - t0, 1)}


def markdown(rep: dict) -> str:
    e, r = rep["entry"], rep["results"]
    d, b = r["dominant"], r["bag"]
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    lines = [f"# Window-level phoneme probe: {e['name']} ({e['window_ms']} ms, {e['filter']}, seed {rep['seed']}, "
             f"context ±{rep['context']} windows)", "",
             f"Test windows: {rep['splits']['test']['used']}. Dominant class: chance {pct(d['baselines']['chance'])}%, "
             f"majority class {pct(d['baselines']['majority'])}%. Bag: chance AUC 0.5, 0 bits; "
             f"{b['baselines']['mean_bag_size_test']:.2f} classes per window.", "",
             "| target | features | probe | accuracy % [95% CI] | balanced % | bits/window [95% CI] |",
             "|---|---|---|---|---|---|"]
    for f in ("unsmoothed", "smoothed"):
        for p in ("linear", "mlp"):
            s = d[f][p]
            lines.append(f"| dominant | {f} | {p} | {pct(s['accuracy'])} [{pct(s['accuracy_ci'][0])}, "
                         f"{pct(s['accuracy_ci'][1])}] | {pct(s['balanced_accuracy'])} | {s['info_bits']:.2f} "
                         f"[{s['info_bits_ci'][0]:.2f}, {s['info_bits_ci'][1]:.2f}] |")
    lines += ["", "| target | features | probe | macro AUC | bits/window [95% CI] |", "|---|---|---|---|---|"]
    for f in ("unsmoothed", "smoothed"):
        for p in ("linear", "mlp"):
            s = b[f][p]
            lines.append(f"| bag | {f} | {p} | {s['macro_auc']:.3f} | {s['info_bits']:.2f} "
                         f"[{s['info_bits_ci'][0]:.2f}, {s['info_bits_ci'][1]:.2f}] |")
    lines += ["", "`unsmoothed` = the same windows with the centre window at 100 ms resolution "
              "(it contains `smoothed`)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entries", nargs="+", default=["smooth-300ms"])
    ap.add_argument("--seed", type=int, default=42, help="the runs' --seed (it sets the per-trial phases)")
    ap.add_argument("--context", type=int, default=2, help="windows on each side")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "processed" / "phoneme_frames")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train-windows", type=int, default=100_000)
    ap.add_argument("--max-val-windows", type=int, default=50_000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-labelled", type=float, default=0.5)
    ap.add_argument("--bag-min-bins", type=int, default=3)
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "temporal_smoothing")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    from bit_experiments import stage1

    config = stage1.bit_sentence_config()
    ds = pf.load_t15(config, args.limit)
    labels, meta = pf.load_labels(args.labels)
    if args.limit:
        labels = {s: {k: v[:args.limit] for k, v in d.items()} for s, d in labels.items()}
    check_labels(ds, labels)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.entries:
        rep = probe_entry(ds, labels, name, args.seed, args.context, args.max_train_windows, args.max_val_windows,
                          device, args.n_boot, args.min_labelled, args.bag_min_bins)
        rep["labels"] = {"file": str(Path(meta["file"]).relative_to(ROOT)) if Path(meta["file"]).is_relative_to(ROOT)
                         else Path(meta["file"]).name, "sha256": meta["sha256"]}
        rep["limit"], rep["device"] = args.limit, str(device)
        stem = args.out / f"probe_{name}_s{args.seed}"
        stem.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
        stem.with_suffix(".md").write_text(markdown(rep))
        say(f"{name}: -> {stem}.json")
        print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
