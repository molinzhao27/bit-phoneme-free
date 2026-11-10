#!/usr/bin/env python
"""B1a: when each array carries phoneme information (docs/MECH_INTERP.md §6f; rules fixed there before any run).

    ~/envs/bit-mac/bin/python scripts/mechinterp_b1_timing.py [--features data/processed/mechinterp_features]
        [--out results/mechinterp/phase1/b1]

Input: the encoder's input features on BIT-val (smoothed 20 ms bins, patched 5 x 512 per 100 ms frame, from
scripts/mechinterp_features.py) and arm A's frame labels (labels_val.npz). For each array (configs/eval_ablations.yaml,
128 features) and lag l in -1000..+1000 ms (40 ms steps): predictor = the array's mean over the 5 bins starting l ms
after the frame's first bin; target = the frame's phoneme (39 classes, labelled non-SIL frames with a full +-1 s of
data on both sides). Linear multinomial probe (bit_experiments.mechinterp_part1), 5-fold CV by trial; L2 chosen in each
training fold at l = 0 (inner split by trial) and kept for every lag (warm-started along the lags). Bits = held-out
log-loss gain over the training fold's prior. Trial bootstrap (2,000 draws, shared by the arrays) of the curves, the
half-max centroids and their differences.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import mechinterp_part1 as p1  # noqa: E402

LAGS_MS = np.arange(-1000, 1001, 40)
BIN_MS, WIDTH, PATCH, N_FEAT = 20, 5, 5, 512
MARGIN = 10  # frames (1 s) of data needed on both sides
RULES = {"lags_ms": LAGS_MS.tolist(), "n_folds": 5, "fold_seed": 0, "inner_seed": 100, "n_boot": 2000, "boot_seed": 7,
         "primary": ["55b", "v6v"]}


def say(msg):
    print(f"[b1_timing] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def arrays() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "eval_ablations.yaml").read_text())
    return {a: np.r_[slice(*v["tx"]), slice(*v["sbp"])] for a, v in cfg["arrays"].items()}


def build(features: Path):
    z = np.load(features / "input" / "val.npz")
    lab = np.load(features / "labels_val.npz", allow_pickle=True)
    X, y, trial, frame = z["input"], lab["y"].astype(np.int64), lab["trial"].astype(np.int64), lab["frame"]
    if len(X) != len(y) or X.shape[1] != PATCH * N_FEAT:
        raise ValueError(f"features {X.shape} vs labels {y.shape}")
    n_trials = int(trial.max()) + 1
    bins, rows, tri = [], [], []
    for t in range(n_trials):
        idx = np.flatnonzero(trial == t)
        if not np.array_equal(frame[idx], np.arange(len(idx))):
            raise ValueError(f"trial {t}: frames not 0..n-1 in order")
        bins.append(X[idx].astype(np.float32).reshape(len(idx) * PATCH, N_FEAT))  # bin-major patches (ndt.patch_data)
        p = np.arange(len(idx))
        keep = (y[idx] >= 0) & (y[idx] < p1.N_PHON) & (p >= MARGIN) & (p <= len(idx) - MARGIN - 1)
        rows.append(idx[keep])
        tri.append(np.full(keep.sum(), t))
    return bins, np.concatenate(rows), np.concatenate(tri), y, frame, n_trials


def lagged(bins, rows, frame, trial, chans) -> np.ndarray:
    """[N, n_lags, 128] window means of the array's channels."""
    out = np.zeros((len(rows), len(LAGS_MS), len(chans)), np.float32)
    lag_bins = LAGS_MS // BIN_MS
    for t in np.unique(trial):
        sel = np.flatnonzero(trial == t)
        b = bins[t][:, chans]
        start = PATCH * frame[rows[sel]]
        for i, lb in enumerate(lag_bins):
            out[sel, i] = mi.window_means(b, start + lb, WIDTH)
    return out


def probe_lags(Xl, y, trial, fold_of_trial):
    """Held-out ll per lag [n_lags, N] and the training-fold prior ll [N]; lambda per fold at lag 0."""
    N, L, _ = Xl.shape
    ll, ll_prior, lams = np.zeros((L, N)), np.zeros(N), []
    fold = fold_of_trial[trial]
    yt = torch.from_numpy(y)
    i0 = int(np.flatnonzero(LAGS_MS == 0)[0])
    order = [i0] + list(range(i0 + 1, L)) + list(range(i0 - 1, -1, -1))  # warm starts move outward from lag 0
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        rng = np.random.default_rng(RULES["inner_seed"] + int(f))
        tr_trials = np.unique(trial[tr])
        inner = np.isin(trial[tr], rng.choice(tr_trials, int(round(0.2 * len(tr_trials))), replace=False))
        ll_prior[te] = np.log(p1.class_prior(y[tr], p1.N_PHON)[y[te]])
        fits = {}
        for i in order:
            Xtr, Xte = p1.standardise(Xl[tr, i], Xl[te, i])
            if i == i0:
                fit, lam, _ = p1.select_and_fit(Xtr, yt[tr], inner, p1.N_PHON,
                                                lambda lam, D=Xtr.shape[1]: torch.full((D,), lam), None)
                lams.append(lam)
            else:
                prev = fits[i - 1] if i > i0 else fits[i + 1]
                fit = p1.fit_logreg(Xtr, yt[tr], p1.N_PHON, torch.full((Xtr.shape[1],), lams[-1]), prev)
            fits[i] = fit
            lp = p1.log_probs(fit, Xte).numpy()
            ll[i, te] = lp[np.arange(te.sum()), y[te]]
    return ll, ll_prior, lams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "mechinterp_features")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "b1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-trials", type=int, default=0, help="smoke: use only the first n trials")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    bins, rows, trial, y_all, frame, n_trials = build(args.features)
    if args.max_trials:
        keep = trial < args.max_trials
        rows, trial, n_trials = rows[keep], trial[keep], args.max_trials
    y = y_all[rows]
    say(f"{len(rows)} frames from {n_trials} trials; lags {LAGS_MS[0]}..{LAGS_MS[-1]} ms")
    fold_of_trial = p1.trial_folds(n_trials, RULES["n_folds"], RULES["fold_seed"])
    counts = p1.bootstrap_counts(n_trials, RULES["n_boot"], RULES["boot_seed"])
    n_tr = p1.per_trial_sums(np.ones(len(y)), trial, n_trials)
    res, boot_cent, boot_curves = {}, {}, {}
    for name, chans in arrays().items():
        t0 = time.time()
        Xl = lagged(bins, rows, frame, trial, chans)
        ll, ll_prior, lams = probe_lags(Xl, y, trial, fold_of_trial)
        bits_tr = np.stack([p1.per_trial_sums((ll[i] - ll_prior) / p1.LN2, trial, n_trials) for i in range(len(LAGS_MS))])
        curve = bits_tr.sum(1) / n_tr.sum()
        boot = (counts @ bits_tr.T) / (counts @ n_tr)[:, None]          # [B, n_lags]
        cent_b = np.array([mi.halfmax_centroid(b, LAGS_MS) for b in boot])
        boot_cent[name], boot_curves[name] = cent_b, boot
        res[name] = {"curve_bits": curve.tolist(), "curve_ci": [p1.ci(boot[:, i]) for i in range(len(LAGS_MS))],
                     "peak_lag_ms": int(LAGS_MS[int(np.argmax(curve))]), "peak_bits": float(curve.max()),
                     "peak_lag_ci": p1.ci(LAGS_MS[np.argmax(boot, 1)].astype(float)),
                     "centroid_ms": mi.halfmax_centroid(curve, LAGS_MS), "centroid_ci": p1.ci(cent_b),
                     "lambdas": lams, "acc_lag0": None, "minutes": round((time.time() - t0) / 60, 1)}
        say(f"{name}: peak {res[name]['peak_bits']:.3f} bits at {res[name]['peak_lag_ms']} ms, centroid "
            f"{res[name]['centroid_ms']:.0f} ms {res[name]['centroid_ci']}, {res[name]['minutes']} min")
    names = list(res)
    diffs = {f"{a} - {b}": {"mean": res[a]["centroid_ms"] - res[b]["centroid_ms"],
                            "ci": p1.ci(boot_cent[a] - boot_cent[b])}
             for i, a in enumerate(names) for b in names[i + 1:]}
    pa, pb = RULES["primary"]
    d = {"mean": res[pa]["centroid_ms"] - res[pb]["centroid_ms"], "ci": p1.ci(boot_cent[pa] - boot_cent[pb])}
    verdict = "earlier" if d["ci"][1] < 0 else ("later" if d["ci"][0] > 0 else "not separated")
    out = {"rules": RULES, "n_frames": int(len(rows)), "n_trials": int(n_trials), "arrays": res,
           "centroid_differences": diffs, "primary": {"contrast": f"{pa} - {pb}", **d, "verdict": f"{pa} {verdict}"}}
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"_smoke{args.max_trials}" if args.max_trials else ""
    (args.out / f"timing{tag}.json").write_text(json.dumps(out, indent=1))
    L = ["# B1a: when each array carries phoneme information", "", "Rules: docs/MECH_INTERP.md §6f.", "",
         f"{len(rows)} frames, {n_trials} BIT-val trials. Lag = window start relative to the frame (arm A's alignment).",
         "", f"**Primary ({pa} − {pb}, half-max centroid): {d['mean']:+.0f} ms [{d['ci'][0]:+.0f}, {d['ci'][1]:+.0f}] → "
         f"{pa} {verdict}.**", "", "| Array | Peak bits | Peak lag (ms) [CI] | Centroid (ms) [CI] | Bits at 0 ms |",
         "|---|---|---|---|---|"]
    i0 = int(np.flatnonzero(LAGS_MS == 0)[0])
    for a, r in res.items():
        L.append(f"| {a} | {r['peak_bits']:.3f} | {r['peak_lag_ms']} {r['peak_lag_ci']} | {r['centroid_ms']:.0f} "
                 f"[{r['centroid_ci'][0]:.0f}, {r['centroid_ci'][1]:.0f}] | {r['curve_bits'][i0]:.3f} |")
    L += ["", "Centroid differences (ms): " + "; ".join(f"{k} {v['mean']:+.0f} [{v['ci'][0]:+.0f}, {v['ci'][1]:+.0f}]"
                                                       for k, v in diffs.items())]
    (args.out / f"timing{tag}.md").write_text("\n".join(L) + "\n")
    say(out["primary"])


if __name__ == "__main__":
    main()
