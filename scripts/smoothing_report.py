#!/usr/bin/env python
"""Readout of the temporal-smoothing ablation (docs/TEMPORAL_SMOOTHING.md §5), from saved decodes. CPU, seconds;
project venv or BIT's env.

    python scripts/smoothing_report.py [--entry smooth-300ms]
        [--probe results/temporal_smoothing/probe_smooth-300ms_s42.json] [--run-dir NAME=PATH ...] [--split test]
        [--n-boot 2000] [--out results/stage2/temporal_smoothing_<tag>]

Runs: the four baselines (bit_experiments.temporal_smoothing.BASELINES) and their smoothed runs (<baseline> with the
entry's tag), from <run>/decodes/<split>_greedy_{real,null_shuffled,null_prompt_only}.csv. Runs without decodes yet
are listed and left out; every statistic that needs them is skipped. All runs must have decoded the same trials.
Paired trial bootstrap: the same resamples for every run and statistic.

- Per run: WER (real, null shuffled, prompt only); the grounding gap G = WER(null shuffled) - WER(real); derailed
  sentences (sentence WER >= 1).
- Per cell (arm x decoder), smoothed vs baseline: the cost WER(smoothed) - WER(baseline); the change in G; the
  grounding kept G(smoothed) / G(baseline).
- Does diffusion still help? Per arm, diffusion's gain WER(AR) - WER(diffusion) at baseline and under smoothing, and
  its change = the AR-vs-diffusion difference-in-differences (= AR's cost - diffusion's cost); the same for the
  grounding kept (diffusion's - AR's).
- Does contrastive alignment still help? Per decoder, C's gain WER(B) - WER(C) at baseline and under smoothing, and
  its change (= B's cost - C's cost).
- Probes: the window-level phoneme probe of the entry (temporal_smoothing_probe.py), and whether its windows are the
  training runs' (the per-split digests against each smoothed run's run.json).
Writes <out>.json and <out>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import temporal_smoothing as ts  # noqa: E402
from bit_experiments.textmetrics import word_errors  # noqa: E402

CONDITIONS = ("real", "null_shuffled", "null_prompt_only")


def load_run(path: Path, split: str) -> dict | None:
    """{condition: (refs, errors [T], words [T])}, or None without the real decodes."""
    out = {}
    for cond in CONDITIONS:
        f = Path(path) / "decodes" / f"{split}_greedy_{cond}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, keep_default_na=False).sort_values("trial")
        err = np.array([word_errors(r, h) for r, h in zip(d.reference, d.decoded)], dtype=float).reshape(-1, 2)
        out[cond] = (d.reference.tolist(), err[:, 0], err[:, 1])
    return out if "real" in out else None


def ci(x) -> list[float]:
    return [float(v) for v in np.percentile(np.asarray(x), [2.5, 97.5])]


def stats(e: dict, n: np.ndarray, idx: np.ndarray | None) -> dict:
    take = (lambda a: a.sum()) if idx is None else (lambda a: a[idx].sum(1))
    words = take(n)
    s = {c: take(v) / words for c, v in e.items()}
    if "null_shuffled" in s:
        s["gap"] = s["null_shuffled"] - s["real"]
    return s


def with_ci(point, boot) -> dict:
    return {"value": float(point), "ci": ci(boot)}


def report(entry: str, results: Path, dirs: dict, split: str, n_boot: int, seed: int,
           probe: Path | None) -> dict:
    e = ts.entry(entry)
    cells = {cell: {"baseline": b, "smoothed": ts.smoothed_name(b, e["tag"])} for cell, b in ts.BASELINES.items()}
    names = [r for c in cells.values() for r in (c["baseline"], c["smoothed"])]
    runs, missing = {}, []
    for r in names:
        d = load_run(Path(dirs.get(r, results / r)), split)
        if d is None:
            missing.append(r)
        else:
            runs[r] = d
    rep = {"entry": entry, "window_ms": e["window_ms"], "split": split, "n_boot": n_boot, "missing": missing,
           "runs": {}, "cells": {}, "diffusion_gain": {}, "alignment_gain": {}}
    if runs:
        first = next(iter(runs))
        refs, n = runs[first]["real"][0], runs[first]["real"][2]
        for r, d in runs.items():
            for cond, (rf, _, _) in d.items():
                if rf != refs:
                    raise ValueError(f"{r} {cond}: references differ from {first}'s (not the same {split} trials)")
        errs = {r: {c: v[1] for c, v in d.items()} for r, d in runs.items()}
        idx = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
        point = {r: stats(v, n, None) for r, v in errs.items()}
        boot = {r: stats(v, n, idx) for r, v in errs.items()}
        rep["n_trials"] = int(len(n))
        for r in runs:
            rep["runs"][r] = {k: with_ci(point[r][k], boot[r][k]) for k in point[r]} | {
                "derailed": float(((errs[r]["real"] / np.maximum(n, 1)) >= 1).mean())}

        def have(*rs):
            return all(r in runs for r in rs)

        def kept(r_s, r_b, b=None):
            src = point if b is None else boot
            return src[r_s]["gap"] / src[r_b]["gap"]

        cost_b, kept_b = {}, {}
        for (arm, dec), c in cells.items():
            b, s = c["baseline"], c["smoothed"]
            if not have(b, s):
                continue
            cost_b[(arm, dec)] = boot[s]["real"] - boot[b]["real"]
            cell = {"baseline": b, "smoothed": s,
                    "cost": with_ci(point[s]["real"] - point[b]["real"], cost_b[(arm, dec)])}
            if "gap" in point[s] and "gap" in point[b]:
                kept_b[(arm, dec)] = kept(s, b, True)
                cell["gap_change"] = with_ci(point[s]["gap"] - point[b]["gap"], boot[s]["gap"] - boot[b]["gap"])
                cell["grounding_kept"] = with_ci(kept(s, b), kept_b[(arm, dec)])
            rep["cells"][f"{arm} {dec}"] = cell
        for arm in ("B", "C"):
            ar, df = cells[(arm, "AR")], cells[(arm, "diffusion")]
            g = {}
            for cond in ("baseline", "smoothed"):
                if have(ar[cond], df[cond]):
                    g[cond] = with_ci(point[ar[cond]]["real"] - point[df[cond]]["real"],
                                      boot[ar[cond]]["real"] - boot[df[cond]]["real"])
            if (arm, "AR") in cost_b and (arm, "diffusion") in cost_b:
                p_ar = point[ar["smoothed"]]["real"] - point[ar["baseline"]]["real"]
                p_df = point[df["smoothed"]]["real"] - point[df["baseline"]]["real"]
                g["change"] = with_ci(p_ar - p_df, cost_b[(arm, "AR")] - cost_b[(arm, "diffusion")])
                if (arm, "AR") in kept_b and (arm, "diffusion") in kept_b:
                    g["grounding_kept_diff"] = with_ci(
                        kept(df["smoothed"], df["baseline"]) - kept(ar["smoothed"], ar["baseline"]),
                        kept_b[(arm, "diffusion")] - kept_b[(arm, "AR")])
            rep["diffusion_gain"][arm] = g
        for dec in ("AR", "diffusion"):
            bb, cc = cells[("B", dec)], cells[("C", dec)]
            g = {}
            for cond in ("baseline", "smoothed"):
                if have(bb[cond], cc[cond]):
                    g[cond] = with_ci(point[bb[cond]]["real"] - point[cc[cond]]["real"],
                                      boot[bb[cond]]["real"] - boot[cc[cond]]["real"])
            if ("B", dec) in cost_b and ("C", dec) in cost_b:
                p_b = point[bb["smoothed"]]["real"] - point[bb["baseline"]]["real"]
                p_c = point[cc["smoothed"]]["real"] - point[cc["baseline"]]["real"]
                g["change"] = with_ci(p_b - p_c, cost_b[("B", dec)] - cost_b[("C", dec)])
            rep["alignment_gain"][dec] = g
    if probe is not None and Path(probe).exists():
        p = json.loads(Path(probe).read_text())
        rep["probe"] = {"file": str(probe), "seed": p["seed"], "context": p["context"],
                        "dominant": p["results"]["dominant"], "bag": p["results"]["bag"],
                        "splits": p["splits"], "windows_match_runs": {}}
        for c in cells.values():
            f = Path(dirs.get(c["smoothed"], results / c["smoothed"])) / "run.json"
            if f.exists():
                tsr = json.loads(f.read_text()).get("temporal_smoothing") or {}
                rep["probe"]["windows_match_runs"][c["smoothed"]] = all(
                    tsr.get("splits", {}).get(s, {}).get("digest") == v["digest"] for s, v in p["splits"].items())
    return rep


def markdown(rep: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    pp = lambda d: f"{100 * d['value']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"  # noqa: E731
    rt = lambda d: f"{d['value']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"  # noqa: E731
    lines = [f"# Temporal smoothing {rep['entry']} ({rep['window_ms']} ms): readout ({rep['split']}, greedy; "
             f"{rep.get('n_trials', 0)} trials, paired bootstrap, {rep['n_boot']} resamples)", ""]
    if rep["missing"]:
        lines += [f"Not decoded yet (left out): {', '.join(rep['missing'])}.", ""]
    lines += ["| run | WER real | null shuffled | prompt only | grounding gap G [95% CI] | derailed |",
              "|---|---|---|---|---|---|"]
    for r, s in rep["runs"].items():
        g = f"{pct(s['gap']['value'])} [{pct(s['gap']['ci'][0])}, {pct(s['gap']['ci'][1])}]" if "gap" in s else ""
        null = pct(s["null_shuffled"]["value"]) if "null_shuffled" in s else ""
        prompt = pct(s["null_prompt_only"]["value"]) if "null_prompt_only" in s else ""
        lines.append(f"| {r} | {pct(s['real']['value'])} | {null} | {prompt} | {g} | "
                     f"{pct(s['derailed'])}% |")
    lines += ["", "| cell | cost (pp) [95% CI] | G change (pp) [95% CI] | grounding kept [95% CI] |",
              "|---|---|---|---|"]
    for k, c in rep["cells"].items():
        lines.append(f"| {k} | {pp(c['cost'])} | {pp(c['gap_change']) if 'gap_change' in c else ''} | "
                     f"{rt(c['grounding_kept']) if 'grounding_kept' in c else ''} |")
    lines += ["", "Diffusion's gain, WER(AR) - WER(diffusion), pp; change = AR's cost - diffusion's cost "
              "(the AR-vs-diffusion difference-in-differences):", "",
              "| arm | baseline | smoothed | change | grounding kept, diffusion - AR |", "|---|---|---|---|---|"]
    for arm, g in rep["diffusion_gain"].items():
        lines.append(f"| {arm} | {pp(g['baseline']) if 'baseline' in g else ''} | "
                     f"{pp(g['smoothed']) if 'smoothed' in g else ''} | {pp(g['change']) if 'change' in g else ''} | "
                     f"{rt(g['grounding_kept_diff']) if 'grounding_kept_diff' in g else ''} |")
    lines += ["", "Contrastive alignment's gain, WER(B) - WER(C), pp; change = B's cost - C's cost:", "",
              "| decoder | baseline | smoothed | change |", "|---|---|---|---|"]
    for dec, g in rep["alignment_gain"].items():
        lines.append(f"| {dec} | {pp(g['baseline']) if 'baseline' in g else ''} | "
                     f"{pp(g['smoothed']) if 'smoothed' in g else ''} | {pp(g['change']) if 'change' in g else ''} |")
    if "probe" in rep:
        p = rep["probe"]
        d, b = p["dominant"], p["bag"]
        lines += ["", f"Window-level phoneme probe (test; context ±{p['context']} windows; seed {p['seed']}). "
                  f"Dominant class: chance {pct(d['baselines']['chance'])}%, "
                  f"majority class {pct(d['baselines']['majority'])}%. Bag: chance AUC 0.5, 0 bits.", "",
                  "| features | dominant, linear | dominant, MLP | bag AUC, linear | bag AUC, MLP | bag bits, MLP |",
                  "|---|---|---|---|---|---|"]
        for f in ("unsmoothed", "smoothed"):
            if f in d:
                lines.append(f"| {f} | {pct(d[f]['linear']['accuracy'])}% ({d[f]['linear']['info_bits']:.2f} bits) | "
                             f"{pct(d[f]['mlp']['accuracy'])}% ({d[f]['mlp']['info_bits']:.2f} bits) | "
                             f"{b[f]['linear']['macro_auc']:.3f} | {b[f]['mlp']['macro_auc']:.3f} | "
                             f"{b[f]['mlp']['info_bits']:.2f} |")
        if p["windows_match_runs"]:
            lines += ["", "Probe windows = the runs' windows (phase and length digests): " + ", ".join(
                f"{r} {'yes' if ok else 'NO'}" for r, ok in p["windows_match_runs"].items())]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", default="smooth-300ms")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "stage2")
    ap.add_argument("--run-dir", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--probe", type=Path, help="default: results/temporal_smoothing/probe_<entry>_s42.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    tag = ts.entry(args.entry)["tag"]
    probe = args.probe or ROOT / "results" / "temporal_smoothing" / f"probe_{args.entry}_s42.json"
    rep = report(args.entry, args.results, dict(x.split("=", 1) for x in args.run_dir), args.split, args.n_boot,
                 args.seed, probe)
    out = args.out or ROOT / "results" / "stage2" / f"temporal_smoothing_{tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    md = markdown(rep)
    out.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
