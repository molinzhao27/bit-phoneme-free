#!/usr/bin/env python
"""B2 (docs/MECH_INTERP.md §6f2): encoder features of Kunz T15 behaviour trials. One host job, CPU is fine.

    <bit env>/python scripts/mechinterp_kunz_features.py --kunz data/processed/kunz_b2t --runs ssl A_ctc B_ssl_s42 ...
        [--out results/mechinterp/kunz_features]

Input: the converted trials (ops/mechinterp/kunz_to_b2t.py; <kunz>/<norm>/*_b2t.npz, one file per behaviour). Each
run is loaded as scripts/run_probes_foils.py loads it (same checkpoint, input pipeline, eval mode) and run on every
trial alone (bit_experiments.phoneme_frames.run_encoder). Output per norm and run: <out>/<norm>/<run>.npz with, for
every 100 ms frame of every trial (files in name order, trials in file order), the encoder output `final` (float16),
plus `posterior` for A_ctc; `offsets` into the frame axis and the file / trial index of every trial.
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
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

import mechinterp_features as mf  # noqa: E402
import run_probes_foils as rpf  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402


def say(msg):
    print(f"[kunz_features] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kunz", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--norms", nargs="+", default=["b2t", "ref"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "kunz_features")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(args.config.read_text())
    for norm in args.norms:
        files = sorted(f for f in (args.kunz / norm).glob("*_b2t.npz") if not f.name.startswith("._"))
        recs, file_idx, trial_idx = [], [], []
        for fi, f in enumerate(files):
            z = np.load(f)
            off = z["offsets"]
            for t in range(len(off) - 1):
                recs.append({"spikes": z["features"][off[t]:off[t + 1]].astype(np.float32)})
                file_idx.append(fi), trial_idx.append(t)
        n = [pf.n_patches(len(r["spikes"])) for r in recs]
        say(f"{norm}: {len(files)} files, {len(recs)} trials, {sum(n)} frames")
        (args.out / norm).mkdir(parents=True, exist_ok=True)
        for name in args.runs:
            t0 = time.time()
            src = rpf.make_source(name, cfg, stage1.bit_sentence_config(), cfg["seed"])
            if src.kind == "input":
                raise ValueError("the input is read from the converted files directly")
            parts = {}
            for j, reps in pf.run_encoder(src.encode, recs, cfg["batch_size"], "cpu", None):
                reps = dict(reps)
                if "encoder" in reps:
                    reps["final"] = reps.pop("encoder")
                for r in ("final", "posterior"):
                    if r in reps:
                        parts.setdefault(r, [None] * len(recs))[j] = reps[r].astype(np.float16)
            arrays = {r: np.concatenate(v) for r, v in parts.items()}
            for r, a in arrays.items():
                if len(a) != sum(n):
                    raise RuntimeError(f"{name}/{norm}/{r}: {len(a)} frames, expected {sum(n)}")
            np.savez(args.out / norm / f"{name}.npz", offsets=np.r_[0, np.cumsum(n)], file_idx=np.asarray(file_idx),
                     trial=np.asarray(trial_idx), files=np.asarray([f.name for f in files]),
                     encoder_digest=np.asarray(str(mf.na.state_digest(mf.find_encoder(src).state_dict()))), **arrays)
            say(f"{norm}/{name}: {list(arrays)} {time.time() - t0:.0f} s")
            del src
    (args.out / "info.json").write_text(json.dumps({"runs": args.runs, "norms": args.norms,
                                                     "kunz": str(args.kunz)}, indent=1))


if __name__ == "__main__":
    main()
