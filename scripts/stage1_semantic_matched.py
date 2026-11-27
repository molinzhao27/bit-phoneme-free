#!/usr/bin/env python
"""Six-way sentence choice from Arm C Stage 1's embedding with matched distractors (docs/ARM_C.md §6): is the pick
carried by sentence length or by shared wording? Descriptive. Sources as in stage1_semantic_report.py.

    .venv/bin/python scripts/stage1_semantic_matched.py --npz stage1_semantic.npz

Distractors come from the 8,565 distinct train / val / test sentences (never the intended one):
  random       any five
  words        same number of words
  words_chars  same number of words, the 20 nearest in characters, five drawn
  first2       same number of words and the same first two words (trials with >= 5 such sentences)
  overlap      same number of words, the five with the highest word overlap (Jaccard) with the intended sentence
  meaning      the five nearest in an independent sentence-embedding model (all-mpnet-base-v2)
Also: top-1 among every sentence with the same number of words.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DRAWS, N_BOOT = 100, 10000


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "arm_c" / "semantic")
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    sem_z = np.load(args.npz.with_name(args.npz.stem + "_mpnet.npz"), allow_pickle=True)
    strings = [str(s) for s in z["strings"]]
    assert [str(s) for s in sem_z["strings"]] == strings
    zt, sem, rows = unit(z["zt"]), sem_z["emb"], z["test_rows"]
    corpus = np.unique(np.concatenate([z["train_rows"], z["val_rows"], rows]))
    col = {r: j for j, r in enumerate(corpus)}
    tc = np.array([col[r] for r in rows])
    words = [strings[r].split() for r in corpus]
    nw = np.array([len(w) for w in words])
    nc = np.array([len(strings[r]) for r in corpus])
    sets = [set(w) for w in words]
    first2 = np.array([" ".join(w[:2]) for w in words])
    sem_c = sem[corpus]
    rng = np.random.default_rng(0)

    pools, fixed = {k: [] for k in ("random", "words", "words_chars", "first2")}, {"overlap": [], "meaning": []}
    for i, t in enumerate(tc):
        same = np.flatnonzero((nw == nw[t]) & (np.arange(len(corpus)) != t))
        pools["random"].append(np.delete(np.arange(len(corpus)), t))
        pools["words"].append(same)
        pools["words_chars"].append(same[np.argsort(np.abs(nc[same] - nc[t]), kind="stable")[:20]])
        pools["first2"].append(same[first2[same] == first2[t]])
        jac = np.array([len(sets[t] & sets[j]) / len(sets[t] | sets[j]) for j in same])
        fixed["overlap"].append(same[np.argsort(-jac, kind="stable")[:5]])
        s = sem_c @ sem_c[t]
        s[t] = -np.inf
        fixed["meaning"].append(np.argsort(-s)[:5])

    sources = {"stage1_neural": unit(z["zn_test"])} | {str(n): zt[r] for n, r in zip(z["hyp_names"], z["hyp_rows"])}
    out = {"n_test": len(rows), "n_corpus": len(corpus), "chance_6way": 1 / 6,
           "mean_same_words_pool": float(np.mean([len(p) + 1 for p in pools["words"]])), "sources": {}}

    def summarise(p, ok):  # p: per-trial hit probability; ok: trials with enough distractors
        p = p[ok]
        idx = rng.integers(0, len(p), (N_BOOT, len(p)))
        lo, hi = np.percentile(p[idx].mean(1), [2.5, 97.5])
        return {"acc": float(p.mean()), "ci": [float(lo), float(hi)], "n": int(ok.sum())}

    for name, zs in sources.items():
        sims = zs @ zt[corpus].T
        own = sims[np.arange(len(tc)), tc]
        r = {}
        for kind, pl in pools.items():
            ok = np.array([len(p) >= 5 for p in pl])
            p = np.zeros(len(tc))
            for i in np.flatnonzero(ok):
                d = np.stack([rng.choice(pl[i], 5, replace=False) for _ in range(DRAWS)])
                p[i] = (sims[i, d].max(1) < own[i]).mean()
            r[kind] = summarise(p, ok)
        for kind, pl in fixed.items():
            ok = np.array([len(p) >= 5 for p in pl])
            p = np.array([float(sims[i, pl[i]].max() < own[i]) if ok[i] else 0.0 for i in range(len(tc))])
            r[kind] = summarise(p, ok)
        top = np.array([float(sims[i, pools["words"][i]].max() < own[i]) if len(pools["words"][i]) else 1.0
                        for i in range(len(tc))])
        r["top1_same_words"] = summarise(top, np.ones(len(tc), bool))
        out["sources"][name] = r
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "matched.json").write_text(json.dumps(out, indent=1))
    kinds = ["random", "words", "words_chars", "first2", "overlap", "meaning", "top1_same_words"]
    print(f"same-word-count pool: {out['mean_same_words_pool']:.0f} sentences on average")
    print("| source | " + " | ".join(kinds) + " |\n|---|" + "---|" * len(kinds))
    for n, r in out["sources"].items():
        print(f"| {n} | " + " | ".join(f"{100 * r[k]['acc']:.1f} [{100 * r[k]['ci'][0]:.0f}, {100 * r[k]['ci'][1]:.0f}]"
                                          + (f" (n={r[k]['n']})" if r[k]['n'] < len(rows) else "") for k in kinds) + " |")
    i = int(np.flatnonzero([len(p) >= 5 for p in pools["first2"]])[3])
    print("example:", strings[corpus[tc[i]]], "| overlap:", [strings[corpus[j]] for j in fixed["overlap"][i]],
          "| meaning:", [strings[corpus[j]] for j in fixed["meaning"][i]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
