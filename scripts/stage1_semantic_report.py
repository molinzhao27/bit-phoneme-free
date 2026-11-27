#!/usr/bin/env python
"""Arm C Stage 1 scored the way a sentence-embedding ("semantic intent") decoder is scored, next to the same scores for
text decoded by the Stage 2 runs (docs/ARM_C.md §6). Descriptive: no claim rule; BIT-test, one Stage 1 seed.

    .venv/bin/python scripts/stage1_semantic_report.py --npz stage1_semantic.npz [--out results/arm_c/semantic]

Sources: `stage1_neural` = Stage 1's pooled neural embedding (512-d shared space); every other source is a run's decoded
sentence passed through the text side (layer-14 mean pool -> Stage 1's text head), i.e. "decode words, then embed".
  cosine     source vs the intended sentence's text embedding in the shared space; shuffled = pairs with another sentence
  lookup     nearest corpus sentence (all distinct train / val / test sentences) in the shared space, with the intended
             sentence in the corpus and with it left out; scored by exact hit, layer-14 cosine to the intended sentence
             (permuted chance), WER and BERTScore
  categories 6 k-means clusters of the train sentences in an independent sentence-embedding model (all-mpnet-base-v2); neural: nearest cluster prototype (zero-shot)
             and a logistic regression fitted on BIT-val trials; text: the decoded sentence's own cluster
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

from bit_experiments import evaluation as ev  # noqa: E402
from bit_experiments import textmetrics  # noqa: E402

N_BOOT, N_PERM, K = 10000, 200, 6


def ci(x: np.ndarray, rng) -> list[float]:
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def stat(x: np.ndarray, rng) -> dict:
    return {"mean": float(x.mean()), "ci": ci(np.asarray(x, float), rng)}


def shuffled(a: np.ndarray, b: np.ndarray, ids: np.ndarray, rng) -> float:
    """Mean cosine of a[i] with b[j], j a random trial with a different intended sentence."""
    out = []
    for _ in range(N_PERM):
        p = rng.permutation(len(a))
        ok = ids != ids[p]
        out.append(float((a[ok] * b[p][ok]).sum(1).mean()))
    return float(np.mean(out))


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def sentence_embeddings(strings: list[str], cache: Path, model: str = "sentence-transformers/all-mpnet-base-v2") -> np.ndarray:
    """An independent sentence-embedding model (mean pool, L2), cached next to the input; CPU."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if [str(s) for s in z["strings"]] == strings:
            return z["emb"]
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok, net = AutoTokenizer.from_pretrained(model), AutoModel.from_pretrained(model).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(strings), 128):
            enc = tok(strings[i:i + 128], padding=True, truncation=True, return_tensors="pt")
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((net(**enc).last_hidden_state * m).sum(1) / m.sum(1)).numpy())
    emb = unit(np.concatenate(out)).astype(np.float32)
    np.savez_compressed(cache, strings=np.asarray(strings, dtype=object), emb=emb)
    return emb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "arm_c" / "semantic")
    ap.add_argument("--no-bert", action="store_true")
    args = ap.parse_args()
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    z = np.load(args.npz, allow_pickle=True)
    strings = [str(s) for s in z["strings"]]
    zt = unit(z["zt"])
    test_rows, val_rows, train_rows = z["test_rows"], z["val_rows"], z["train_rows"]
    # raw layer-14 mean pools share one large common direction (every pair has cosine ~1.000), so centre them
    t14 = unit(z["t14"] - z["t14"][train_rows].mean(0))
    sem = sentence_embeddings(strings, args.npz.with_name(args.npz.stem + "_mpnet.npz"))
    rng = np.random.default_rng(0)
    refs = [strings[r] for r in test_rows]
    sources = {"stage1_neural": {"z": unit(z["zn_test"]), "rows": None}}
    for name, rows in zip(z["hyp_names"], z["hyp_rows"]):
        sources[str(name)] = {"z": zt[rows], "rows": rows}

    corpus = np.unique(np.concatenate([train_rows, val_rows, test_rows]))
    col = {r: j for j, r in enumerate(corpus)}
    true_col = np.array([col[r] for r in test_rows])

    km = KMeans(K, n_init=10, random_state=0).fit(sem[train_rows])
    y_test, y_val = km.predict(sem[test_rows]), km.predict(sem[val_rows])
    lab_train = km.labels_
    proto = unit(np.stack([zt[train_rows][lab_train == k].mean(0) for k in range(K)]))
    order = np.argsort(-(sem[train_rows] @ unit(km.cluster_centers_).T), axis=0)[:8]
    clusters = [{"k": k, "train_sentences": int((lab_train == k).sum()), "test_trials": int((y_test == k).sum()),
                 "nearest": [strings[train_rows[i]] for i in order[:, k]]} for k in range(K)]
    majority = float(np.bincount(y_test, minlength=K).max() / len(y_test))
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(unit(z["zn_val"]), y_val)

    cfg = ev.load_config()
    cfg["bertscore"]["device"] = "cpu"
    out, retrieved = {}, {"reference": refs}
    for name, src in sources.items():
        zs, r = src["z"], {}
        r["cosine_shared"] = stat((zs * zt[test_rows]).sum(1), rng) | {"shuffled": shuffled(zs, zt[test_rows], test_rows, rng)}
        if src["rows"] is not None:  # the decoded sentence itself, in the LLM's layer-14 space
            for sp, e in (("l14", t14), ("sem", sem)):
                a = e[src["rows"]]
                r[f"direct_cosine_{sp}"] = stat((a * e[test_rows]).sum(1), rng) | {
                    "shuffled": shuffled(a, e[test_rows], test_rows, rng)}
        sims = zs @ zt[corpus].T
        for tag, s in (("lookup", sims), ("lookup_true_left_out", None)):
            if s is None:
                s = sims.copy()
                s[np.arange(len(s)), true_col] = -np.inf
            best = s.argmax(1)
            got = corpus[best]
            hyp = [strings[g] for g in got]
            r[tag] = {"exact": float((best == true_col).mean()),
                      "cosine_l14": stat((t14[got] * t14[test_rows]).sum(1), rng),
                      "cosine_l14_permuted": shuffled(t14[got], t14[test_rows], test_rows, rng),
                      "cosine_sem": stat((sem[got] * sem[test_rows]).sum(1), rng),
                      "cosine_sem_permuted": shuffled(sem[got], sem[test_rows], test_rows, rng),
                      "wer": float(textmetrics.wer(refs, hyp)), "n_corpus": int(len(corpus) - (tag != "lookup"))}
            if not args.no_bert:
                r[tag]["bertscore_f1"] = float(np.mean(ev.bertscore(hyp, refs, cfg)[2]))
            retrieved[f"{name}__{tag}"] = hyp
        if src["rows"] is None:
            preds = {"prototype": (zs @ proto.T).argmax(1), "logreg_val": clf.predict(zs)}
        else:
            preds = {"text_cluster": km.predict(sem[src["rows"]])}
        r["categories"] = {k: stat((p == y_test).astype(float), rng) | {
            "balanced": float(balanced_accuracy_score(y_test, p))} for k, p in preds.items()}
        out[name] = r
        print(name, json.dumps(r["cosine_shared"]), flush=True)

    report = {"n_test": len(refs), "n_corpus": int(len(corpus)), "check": json.loads(str(z["check"])),
              "categories": {"k": K, "majority_share": majority, "clusters": clusters}, "sources": out}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    pd.DataFrame(retrieved).to_csv(args.out / "retrieved.csv", index_label="trial")

    f = lambda s: f"{s['mean']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
    L = [f"# Arm C Stage 1 as a sentence-embedding decoder (BIT-test, {len(refs)} trials)", "",
         "Descriptive. `stage1_neural` is the neural embedding; the other rows embed a run's decoded text.", "",
         "## Cosine to the intended sentence (shared 512-d space)", "", "| source | matched | shuffled |", "|---|---|---|"]
    L += [f"| {n} | {f(r['cosine_shared'])} | {r['cosine_shared']['shuffled']:.3f} |" for n, r in out.items()]
    L += ["", "## Decoded text vs intended sentence, no lookup (centred layer-14 space; sentence-embedding model)", "",
          "| source | layer-14 | shuffled | sentence model | shuffled |", "|---|---|---|---|---|"]
    L += [f"| {n} | {f(r['direct_cosine_l14'])} | {r['direct_cosine_l14']['shuffled']:.3f} | {f(r['direct_cosine_sem'])} | "
          f"{r['direct_cosine_sem']['shuffled']:.3f} |" for n, r in out.items() if "direct_cosine_l14" in r]
    for tag, title in (("lookup", f"Nearest sentence of {len(corpus)} (intended sentence in the corpus)"),
                       ("lookup_true_left_out", "Nearest sentence with the intended one left out")):
        L += ["", f"## {title}", "", "| source | exact | layer-14 cosine | permuted | sentence-model cosine | permuted | WER | BERTScore F1 |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {n} | {100 * r[tag]['exact']:.1f}% | {f(r[tag]['cosine_l14'])} | {r[tag]['cosine_l14_permuted']:.3f} | {f(r[tag]['cosine_sem'])} | "
              f"{r[tag]['cosine_sem_permuted']:.3f} | "
              f"{100 * r[tag]['wer']:.1f}% | {r[tag].get('bertscore_f1', float('nan')):.3f} |" for n, r in out.items()]
    L += ["", f"## Six categories (k-means on train sentences' sentence-model embeddings; majority {100 * majority:.1f}%, chance 16.7%)",
          "", "| source | method | accuracy | balanced |", "|---|---|---|---|"]
    L += [f"| {n} | {k} | {f(s)} | {s['balanced']:.3f} |" for n, r in out.items() for k, s in r["categories"].items()]
    L += ["", "### The clusters", ""]
    L += [f"- **{c['k']}** ({c['train_sentences']} train sentences, {c['test_trials']} test trials): "
          + "; ".join(c["nearest"]) for c in clusters]
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
