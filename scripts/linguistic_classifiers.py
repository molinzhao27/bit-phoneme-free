#!/usr/bin/env python
"""Small classifiers for linguistic levels on frozen encoders (docs/LINGUISTIC_CLASSIFIERS.md). Serves tier 2's probes
(phonetic vs semantic content), and picks the target of the linguistic arm. One CPU or GPU job, in BIT's environment.

    <bit env>/python scripts/linguistic_classifiers.py [--sources ssl A_ssl_s42 ...] [--device auto] [--limit N] \
        [--out results/linguistic]
    python scripts/linguistic_classifiers.py --report [--out results/linguistic]        # any environment

Per source and representation: 10-segment pooled features of every trial (kept in features_dir, so a rerun skips the
encoder), then bit_experiments.linguistic.fit_representation for every label. Outputs:
results/linguistic/<source>__<rep>.json, results/linguistic/labels.json, and with --report summary.json and SUMMARY.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import linguistic as li  # noqa: E402


def say(msg: str) -> None:
    print(f"[linguistic] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def pooled_features(name: str, reps: list[str], cfg: dict, ds: dict, device, n_seg: int, keep: bool) -> dict:
    """{rep: [n_trials, n_seg * d]} over train, val, test in order, from the encoder or from an earlier job's file.
    keep: read and write that file; off for --limit, whose cut features must not reach a full run."""
    import torch

    import run_probes_foils as rpf
    from bit_experiments import neural_ablations as na
    from bit_experiments import phoneme_frames as pf
    from bit_experiments import probes, stage1

    path = na.resolve(cfg["features_dir"]) / f"{name}.npz"
    if keep and path.exists():
        with np.load(path) as f:
            return {r: f[r] for r in reps}
    pcfg = yaml.safe_load((ROOT / cfg["probes_config"]).read_text())
    src = rpf.make_source(name, pcfg, stage1.bit_sentence_config(), pcfg["seed"]).to(device)
    dtype = torch.bfloat16 if device.type == "cuda" else None
    out = {r: [] for r in reps}
    for split in ("train", "val", "test"):
        got: dict = {r: {} for r in reps}
        for j, feats in pf.run_encoder(src.encode, ds[split], cfg["batch_size"], device, dtype):
            for r in reps:
                got[r][j] = probes.segment_pool(feats[r], n_seg).astype(np.float32)
        for r in reps:
            out[r].append(np.stack([got[r][j] for j in range(len(ds[split]))]))
    out = {r: np.concatenate(v) for r, v in out.items()}
    if keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{r: v.astype(np.float16) for r, v in out.items()})
    return out


def report(args, cfg: dict) -> int:
    results = {}
    for p in sorted(args.out.glob("*__*.json")):
        source, rep = p.stem.split("__")
        results[f"{source}/{rep}"] = json.loads(p.read_text())
    s = li.summarise(results, cfg)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1))
    (args.out / "SUMMARY.md").write_text(li.summary_markdown(s, cfg))
    say(f"wrote {args.out / 'SUMMARY.md'}: target {s['target']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "linguistic_classifiers.yaml")
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "linguistic")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.report:
        return report(args, cfg)

    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "external" / "bit"))
    from bit_experiments import neural_ablations as na
    from bit_experiments import phoneme_frames as pf
    from bit_experiments import stage1

    t0 = time.time()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    ds = pf.load_t15(stage1.bit_sentence_config(), args.limit)
    cache = pf.load_labels(na.resolve(cfg["labels"]))[0]
    splits = ("train", "val", "test")
    sentences = [r["sentence"] for s in splits for r in ds[s]]
    phonemes = [p for s in splits for p in cache[s]["phonemes"][:len(ds[s])]]
    if sentences != [t for s in splits for t in cache[s]["sentences"][:len(ds[s])]]:
        raise ValueError("label cache sentences differ from the dataset's")
    n_train = len(ds["train"])
    block = np.array([int(r["day_idx"]) * 1000 + int(r["block_idx"]) for s in splits for r in ds[s]])
    split = np.array([s for s in splits for _ in ds[s]])
    seen = set(sentences[:n_train])
    n_words = np.array([len(s.split()) for s in sentences], float)
    n_bins = np.array([len(r["spikes"]) for s in splits for r in ds[s]], float)
    meta = {"block": block, "split": split, "n_words": n_words, "covariates": np.column_stack([n_words, n_bins]),
            "unseen": np.array([s not in seen for s in sentences]), "blocks": np.unique(block[split == "test"])}
    lexicon = li.word_phonemes(sentences[:n_train], phonemes[:n_train])
    labels = li.build_labels(sentences, cfg, sentences[:n_train], lexicon)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps({lab.name: {"level": lab.level, "n_train": int((lab.y[:n_train] >= 0).sum()),
                                                                 "positive_train": int((lab.y[:n_train] == 1).sum())}
                                                      for lab in labels}, indent=1))
    say(f"{len(sentences)} trials, {len(labels)} labels, device {device} ({time.time() - t0:.0f} s)")
    for name in args.sources or list(cfg["sources"]):
        reps = cfg["sources"][name]
        t = time.time()
        feats = pooled_features(name, reps, cfg, ds, device, cfg["classifier"]["n_segments"], args.limit is None)
        say(f"{name}: features ({time.time() - t:.0f} s)")
        for rep in reps:
            t = time.time()
            res = li.fit_representation(feats[rep], labels, meta, cfg)
            (args.out / f"{name}__{rep}.json").write_text(json.dumps(res))
            say(f"{name}/{rep}: fitted ({time.time() - t:.0f} s)")
    say(f"all done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
