#!/usr/bin/env python
"""Summarize Stage 1 phoneme-free CTC runs (E3a/E3b + E1 augment + E2 day adapters).

    .venv/bin/python scripts/e2e_stage1_report.py <stage1_ctc_root> [--baseline <name>]

Reads `<run>/summary.json` and `<run>/val_decodes.csv` (and `test_decodes.csv`), printing a Markdown table
with optional paired trial-bootstrap 95% CIs against `--baseline`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.subword_ctc import char_errors  # noqa: E402
from bit_experiments.textmetrics import word_errors  # noqa: E402


def _load_errors(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    c_errs, w_errs = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            c_errs.append(char_errors(row["reference"], row["decoded"]))
            w_errs.append(word_errors(row["reference"], row["decoded"]))
    return np.asarray(c_errs, dtype=np.float64), np.asarray(w_errs, dtype=np.float64)


def _paired_ci(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Paired trial bootstrap of corpus rate(a) - rate(b) in percentage points."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ra = err_a[idx, 0].sum(axis=1) / np.maximum(1.0, err_a[idx, 1].sum(axis=1))
    rb = err_b[idx, 0].sum(axis=1) / np.maximum(1.0, err_b[idx, 1].sum(axis=1))
    diff = (ra - rb) * 100.0
    point = (err_a[:, 0].sum() / max(1.0, err_a[:, 1].sum()) - err_b[:, 0].sum() / max(1.0, err_b[:, 1].sum())) * 100.0
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--dataset", default=None, help="filter runs by dataset (e.g. willett_2023_text or brandman_2024_text)")
    args = ap.parse_args()

    runs = sorted(p.parent for p in args.root.glob("*/summary.json"))
    if args.dataset:
        runs = [r for r in runs if json.loads((r / "summary.json").read_text()).get("dataset") == args.dataset]
    if not runs:
        print(f"No finished runs found under {args.root}")
        return 0

    base_val_c = base_test_c = base_test_w = None
    if args.baseline:
        bp = args.root / args.baseline / "val_decodes.csv"
        tp = args.root / args.baseline / "test_decodes.csv"
        if bp.exists():
            base_val_c, _ = _load_errors(bp)
        if tp.exists():
            base_test_c, base_test_w = _load_errors(tp)

    hdr = "| Run | Tok | Aug | Day | Ep | Val CER | Val Unseen CER | Val WER | Test CER | Test WER | Min |"
    sep = "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    if base_val_c is not None:
        hdr += " Δ Val CER [95% CI] | Δ Test CER [95% CI] | Δ Test WER [95% CI] |"
        sep += "---:|---:|---:|"
    print(hdr)
    print(sep)

    for r in runs:
        s = json.loads((r / "summary.json").read_text())
        tok = f"{s['tokenizer']['kind']}({s['tokenizer']['vocab_size']})"
        aug = s["encoder_augment"]["preset"] if s.get("encoder_augment") else "none"
        day = s["day_adapter"]["preset"] if s.get("day_adapter") else "none"
        v, t = s["val"], s["test"]
        line = (
            f"| {r.name} | {tok} | {aug} | {day} | {s['best_epoch']} | "
            f"{v['cer']*100:.2f}% | {v.get('cer_unseen', float('nan'))*100:.2f}% | {v['wer']*100:.2f}% | "
            f"{t['cer']*100:.2f}% | {t['wer']*100:.2f}% | {s['minutes']:.1f} |"
        )
        if base_val_c is not None:
            vp = r / "val_decodes.csv"
            tp = r / "test_decodes.csv"
            if vp.exists() and r.name != args.baseline:
                vc, _ = _load_errors(vp)
                if len(vc) == len(base_val_c):
                    pt, lo, hi = _paired_ci(vc, base_val_c)
                    line += f" {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
                else:
                    line += " n/a |"
                if tp.exists() and base_test_c is not None:
                    tc, tw = _load_errors(tp)
                    if len(tc) == len(base_test_c):
                        ptc, loc, hic = _paired_ci(tc, base_test_c)
                        ptw, low, hiw = _paired_ci(tw, base_test_w)
                        line += f" {ptc:+.2f} [{loc:+.2f}, {hic:+.2f}] | {ptw:+.2f} [{low:+.2f}, {hiw:+.2f}] |"
                    else:
                        line += " n/a | n/a |"
                else:
                    line += " — | — |"
            else:
                line += " — | — | — |"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
