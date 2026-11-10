#!/usr/bin/env python
"""Phoneme and silence durations in T15 attempted speech, and what a smoothing window holds (docs/TEMPORAL_SMOOTHING.md
§2), from the phoneme_frames label cache (CTC forced alignment with arm A's model, 100 ms frames; prepare_ablations.py
`labels`). CPU, seconds.

    python scripts/phoneme_durations.py [--labels data/processed/phoneme_frames]
    # -> results/temporal_smoothing/phoneme_durations.json

Durations are on the 100 ms frame grid, and blank frames near a label count as that label (the cache's margin), so
they are approximate; phonemes per second of trial does not depend on the alignment. Windows are cut on the same
100 ms grid from the trial start (the smoothing transform works on 20 ms bins with a per-trial phase).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import phoneme_frames as pf  # noqa: E402

FRAME_MS = 100
SIL = 40  # vocab id
WINDOWS_MS = (300, 1000, 2000)


def summary(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90))}


def split_stats(d: dict) -> dict:
    ph_ms, sil_ms, rate, rate_speech, s_per_word, trial_s, n_ph = [], [], [], [], [], [], []
    win = {w: {"distinct": [], "multi": []} for w in WINDOWS_MS}
    for lab, tok, seq, sent in zip(d["labels"], d["tokens"], d["phonemes"], d["sentences"]):
        if not (lab >= 0).any():  # unaligned
            continue
        seq = np.asarray(seq)
        for i in np.unique(tok[tok >= 0]):
            (sil_ms if seq[i] == SIL else ph_ms).append(int((tok == i).sum()) * FRAME_MS)
        t = len(lab) * FRAME_MS / 1000
        k = int((seq != SIL).sum())
        trial_s.append(t)
        n_ph.append(k)
        rate.append(k / t)
        rate_speech.append(k / max(((lab >= 0) & (lab != SIL)).sum() * FRAME_MS / 1000, 1e-9))
        s_per_word.append(t / max(1, len(sent.split())))
        for w, rec in win.items():
            f = w // FRAME_MS
            for a in range(0, len(lab), f):
                tk, lb = tok[a:a + f], lab[a:a + f]
                n = len(np.unique(tk[(tk >= 0) & (lb != SIL)]))
                rec["distinct"].append(n)
                rec["multi"].append(n >= 2)
    return {"phoneme_ms": summary(ph_ms), "silence_ms": summary(sil_ms), "n_phoneme_segments": len(ph_ms),
            "phonemes_per_s_trial": summary(rate), "phonemes_per_s_speech": summary(rate_speech),
            "s_per_word": summary(s_per_word), "trial_s": summary(trial_s), "phonemes_per_trial": summary(n_ph),
            "share_phonemes_shorter_than_ms": {w: float(np.mean(np.asarray(ph_ms) < w)) for w in WINDOWS_MS},
            "windows": {w: {"mean_distinct_phonemes": float(np.mean(r["distinct"])),
                            "share_with_2plus_phonemes": float(np.mean(r["multi"]))} for w, r in win.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "processed" / "phoneme_frames")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "temporal_smoothing" / "phoneme_durations.json")
    args = ap.parse_args()
    data, meta = pf.load_labels(args.labels)
    out = {"labels": {"sha256": meta["sha256"], "margin": meta["margin"]}, "frame_ms": FRAME_MS,
           "splits": {s: split_stats(data[s]) for s in ("train", "test") if s in data}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["splits"]["test"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
