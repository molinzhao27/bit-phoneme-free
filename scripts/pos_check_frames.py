#!/usr/bin/env python
"""Part-of-speech check, step 1 (docs/POS_CHECK.md): 100 ms frame means of the raw input for train and BIT-val, in
the frame-label cache's trial order, with each trial's raw sentence label (case and punctuation kept, for tagging).

    <bit env>/python scripts/pos_check_frames.py --data-dir data/raw/brandman_2024_text --labels data/processed/phoneme_frames
        --out results/pos_check/frames.npz

Reads the hdf5 files one at a time (BIT's loader keeps every trial at 20 ms in memory); reproduces its order (sessions
sorted by date, trials in file order, the validation file split in half with seed 42) and stops unless every trial's
normalized sentence and frame count equal the cache's. BIT-test is not read into the output.
"""
from __future__ import annotations

import argparse
import os
import string
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import phoneme_frames as pf  # noqa: E402


def norm(y: str) -> str:
    return y.translate(str.maketrans("", "", string.punctuation.replace("'", ""))).lower().strip()


def read_split(root: Path, split: str):
    sessions = sorted((f.name for f in os.scandir(root) if f.is_dir()), key=lambda s: tuple(s.split(".")[1:4]))
    frames, raw = [], []
    for s in sessions:
        f = root / s / f"data_{split}.hdf5"
        if not f.is_file():
            continue
        with h5py.File(f, "r") as h:
            for k in list(h.keys()):
                x = h[k]["input_features"][:].astype(np.float32)
                n = pf.n_patches(len(x))
                pad = np.full((n * pf.PATCH, x.shape[1]), np.nan, np.float32)
                pad[: len(x)] = x
                frames.append(np.nanmean(pad.reshape(n, pf.PATCH, -1), 1).astype(np.float16))
                y = h[k].attrs["sentence_label"][:]
                raw.append(y.decode() if isinstance(y, bytes) else str(y))
    return frames, raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels, meta = pf.load_labels(args.labels)
    root = args.data_dir / "hdf5_data_final"
    out = {}
    for split in ("train", "val"):
        frames, raw = read_split(root, split)
        if split == "val":  # BIT's split_val: first half of a seed-42 permutation is BIT-val
            perm = np.random.RandomState(42).permutation(len(frames))[: len(frames) // 2]
            frames, raw = [frames[i] for i in perm], [raw[i] for i in perm]
        want = labels[split]
        assert len(frames) == len(want["sentences"]), (split, len(frames), len(want["sentences"]))
        bad = [i for i, (r, s) in enumerate(zip(raw, want["sentences"])) if norm(r) != s]
        badn = [i for i, (f, l) in enumerate(zip(frames, want["labels"])) if len(f) != len(l)]
        if bad or badn:
            raise SystemExit(f"{split}: {len(bad)} sentence and {len(badn)} frame-count mismatches with the cache "
                             f"(first: {bad[:3]} {badn[:3]})")
        print(split, len(frames), "trials,", sum(map(len, frames)), "frames: order and frame counts match", flush=True)
        out[f"{split}/frames"] = np.concatenate(frames)
        out[f"{split}/offsets"] = np.concatenate([[0], np.cumsum([len(f) for f in frames])])
        out[f"{split}/raw_sentences"] = np.asarray(raw, dtype=object)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, labels_file=str(meta["file"]), **out)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
