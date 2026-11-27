#!/usr/bin/env python
"""Part-of-speech check, step 3 (docs/POS_CHECK.md; rules fixed there before this ran).

    .venv/bin/python scripts/pos_check.py [--limit N] [--out results/pos_check]

Inputs: data/processed/pos_check/{frames.npz,tags.json} and the frame-label cache (data/processed/phoneme_frames).
Trains the models of §3 in 5 folds grouped by sentence, the regress-out of §4 with its leak check on fold 0, the time
course of §5, and writes report.json / report.md with the readings of §6. CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402

CLASSES = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"]
PRE, POST, EXTRA = 20, 5, 5          # frames before / after onset in the main window; EXTRA more before for §5
N_PH = pf.N_CLASSES + 2              # phoneme classes + unlabelled + outside the trial
UNLAB, OUTSIDE = pf.N_CLASSES, pf.N_CLASSES + 1
RULES = {"folds": 5, "fold_seed": 0, "epochs": 15, "lr": 1e-3, "wd": 1e-4, "batch": 256, "inner": 0.1, "n_boot": 2000,
         "boot_seed": 7, "ridge": 1.0, "lags": [-2, -1, 0, 1, 2], "leak_window": 5, "leak_train_frames": 100000, "leak_test_frames": 40000,
         "tc_starts": list(range(-25, 3, 3)), "tc_width": 5, "ambiguous_min": 10, "ctx_min_count": 3}


class Net(nn.Module):
    def __init__(self, seq_dims: list[int], n_vocab: int | None, n_out: int = len(CLASSES)):
        super().__init__()
        self.inp = nn.ModuleList(nn.Sequential(nn.Linear(d, 64), nn.Dropout(0.3)) for d in seq_dims)
        self.gru = nn.ModuleList(nn.GRU(64, 128, batch_first=True) for _ in seq_dims)
        width = 128 * len(seq_dims)
        self.emb = self.posemb = None
        if n_vocab is not None:
            self.emb = nn.ModuleList(nn.Embedding(n_vocab, 32) for _ in range(3))
            self.posemb = nn.Embedding(16, 8)
            width += 3 * 32 + 8
        self.head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, seqs, ctx):
        parts = [g(f(x))[1][0] for f, g, x in zip(self.inp, self.gru, seqs)]
        if self.emb is not None:
            parts += [e(ctx[:, k]) for k, e in enumerate(self.emb)] + [self.posemb(ctx[:, 3])]
        return self.head(torch.cat(parts, 1))


def fit_predict(seqs, ctx, n_vocab, y, tr, te, groups, seed, n_out=len(CLASSES)) -> np.ndarray:
    """Train on tr (epoch chosen on an inner split by group), return log-probabilities for te."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = np.unique(groups[tr])
    held = set(rng.choice(g, max(1, int(RULES["inner"] * len(g))), replace=False).tolist())
    inner = np.array([x in held for x in groups[tr]])
    fit, val = tr[~inner], tr[inner]
    net = Net([s.shape[2] for s in seqs], n_vocab, n_out)
    opt = torch.optim.Adam(net.parameters(), lr=RULES["lr"], weight_decay=RULES["wd"])
    yt = torch.as_tensor(y)
    cx = torch.as_tensor(ctx) if n_vocab is not None else None

    def run(idx):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 2048):
                b = idx[i:i + 2048]
                out.append(torch.log_softmax(net([torch.as_tensor(s[b]) for s in seqs], cx[b] if cx is not None else None), 1))
        return torch.cat(out)

    best, state = -1.0, None
    for _ in range(RULES["epochs"]):
        net.train()
        perm = rng.permutation(fit)
        for i in range(0, len(perm), RULES["batch"]):
            b = np.sort(perm[i:i + RULES["batch"]])
            loss = nn.functional.cross_entropy(net([torch.as_tensor(s[b]) for s in seqs], cx[b] if cx is not None else None), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = float((run(val).argmax(1) == yt[val]).float().mean())
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return run(te).numpy()


def windows(frames: np.ndarray, onset: int, lo: int, hi: int, fill) -> np.ndarray:
    """frames[onset+lo : onset+hi] with `fill` outside the trial."""
    out = np.full((hi - lo,) + frames.shape[1:], fill, frames.dtype)
    a, b = max(onset + lo, 0), min(onset + hi, len(frames))
    if b > a:
        out[a - onset - lo:b - onset - lo] = frames[a:b]
    return out


def onehot(lab: np.ndarray) -> np.ndarray:
    return np.eye(N_PH, dtype=np.float32)[lab]


def boot(correct_a, correct_b, groups, sel, rng) -> dict:
    """Accuracy of a, of b and a - b over tokens in sel; interval from resampling sentence groups."""
    g, inv = np.unique(groups[sel], return_inverse=True)
    n = np.bincount(inv, minlength=len(g)).astype(float)
    sa = np.bincount(inv, weights=correct_a[sel], minlength=len(g))
    sb = np.bincount(inv, weights=correct_b[sel], minlength=len(g))
    idx = rng.integers(0, len(g), (RULES["n_boot"], len(g)))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"a": float(sa.sum() / n.sum()), "b": float(sb.sum() / n.sum()), "diff": float((sa.sum() - sb.sum()) / n.sum()),
            "ci": [float(lo), float(hi)], "holds": bool(lo > 0 or hi < 0), "n": int(sel.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="first N trials of each split (plumbing only)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "pos_check")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    z = np.load(ROOT / "data/processed/pos_check/frames.npz", allow_pickle=True)
    tags = json.loads((ROOT / "data/processed/pos_check/tags.json").read_text())
    labels, meta = pf.load_labels(ROOT / "data/processed/phoneme_frames")

    # ---------------------------------------------------------------- trials and tokens
    trials, tok = [], {k: [] for k in ("trial", "onset", "y", "word", "prev", "pos")}
    for split in ("train", "val"):
        off = z[f"{split}/offsets"]
        X = z[f"{split}/frames"]
        n = len(off) - 1 if not args.limit else min(args.limit, len(off) - 1)
        for i in range(n):
            lab, tk, ph = (np.asarray(labels[split][k][i]) for k in ("labels", "tokens", "phonemes"))
            words = labels[split]["sentences"][i].split()
            wf = mi.word_frames(tk, ph)
            t = len(trials)
            trials.append({"x": X[off[i]:off[i + 1]].astype(np.float32), "lab": np.where(lab < 0, UNLAB, lab).astype(np.int64),
                           "sent": labels[split]["sentences"][i]})
            if len(wf) != len(words) or len(tags["tags"][split][i]) != len(words):
                continue
            for k, (w, tg) in enumerate(zip(words, tags["tags"][split][i])):
                if tg in CLASSES and len(wf[k]):
                    tok["trial"].append(t), tok["onset"].append(int(wf[k][0])), tok["y"].append(CLASSES.index(tg))
                    tok["word"].append(w), tok["pos"].append(min(k, 15))
                    tok["prev"].append([words[k - j] if k - j >= 0 else "<s>" for j in (1, 2, 3)])
    T = {k: np.array(v) for k, v in tok.items() if k not in ("word", "prev")}
    word, prev, N = np.array(tok["word"]), tok["prev"], len(tok["y"])
    sent_id = {s: j for j, s in enumerate(sorted({t["sent"] for t in trials}))}
    trial_group = np.array([sent_id[t["sent"]] for t in trials])
    groups = trial_group[T["trial"]]
    rng = np.random.default_rng(RULES["fold_seed"])
    fold_of_group = rng.permutation(len(sent_id)) % RULES["folds"]
    fold, trial_fold = fold_of_group[groups], fold_of_group[trial_group]
    y = T["y"].astype(np.int64)
    print(f"{len(trials)} trials, {N} tokens, classes {np.bincount(y, minlength=5).tolist()} ({time.time() - t0:.0f} s)", flush=True)

    lo, hi = -(PRE + EXTRA), POST
    neu = np.stack([windows(trials[t]["x"], o, lo, hi, 0.0) for t, o in zip(T["trial"], T["onset"])])
    phw = np.stack([windows(trials[t]["lab"], o, lo, hi, OUTSIDE) for t, o in zip(T["trial"], T["onset"])])
    main_sl, pre_sl = slice(EXTRA, EXTRA + PRE + POST), slice(EXTRA, EXTRA + PRE - 2)
    neural, phon, neural_pre = neu[:, main_sl], onehot(phw[:, main_sl]), neu[:, pre_sl]

    logp = {k: np.zeros((N, 5), np.float32) for k in ("neural", "phon", "ctx", "neural_pre", "ctx+neural_pre", "phon+neural", "resid", "ctx_lr")}
    tc = {k: np.zeros((len(RULES["tc_starts"]), N), bool) for k in ("neural", "phon")}
    oov, word_major, leak = np.zeros(N, bool), np.zeros(N, np.int64), {}
    from sklearn.linear_model import LogisticRegression

    for f in range(RULES["folds"]):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        seen = set(word[tr].tolist())
        oov[te] = [w not in seen for w in word[te]]
        counts: dict[str, np.ndarray] = {}
        for w, c in zip(word[tr], y[tr]):
            counts.setdefault(w, np.zeros(5))[c] += 1
        prior = np.bincount(y[tr], minlength=5)
        word_major[te] = [int(counts[w].argmax()) if w in counts else int(prior.argmax()) for w in word[te]]
        # context vocabulary from the training fold
        freq: dict[str, int] = {}
        for i in tr:
            for w in prev[i]:
                freq[w] = freq.get(w, 0) + 1
        vocab = {w: j + 1 for j, w in enumerate(sorted(w for w, c in freq.items() if c >= RULES["ctx_min_count"]))}
        ctx = np.array([[vocab.get(w, 0) for w in prev[i]] + [T["pos"][i]] for i in range(N)], np.int64)
        nv = len(vocab) + 1
        runs = {"neural": ([neural], None), "phon": ([phon], None), "ctx": ([], nv), "neural_pre": ([neural_pre], None),
                "ctx+neural_pre": ([neural_pre], nv), "phon+neural": ([phon, neural], None)}
        for j, (name, (seqs, v)) in enumerate(runs.items()):
            logp[name][te] = fit_predict(seqs, ctx, v, y, tr, te, groups, 1000 * f + j)
        # logistic regression on the same context features (one-hot)
        from scipy import sparse

        cols = np.concatenate([ctx[:, k] + k * nv for k in range(3)] + [ctx[:, 3] + 3 * nv])
        oh = sparse.csr_matrix((np.ones(len(cols), np.float32), (np.tile(np.arange(N), 4), cols)), shape=(N, 3 * nv + 16))
        lr = LogisticRegression(C=1.0, max_iter=300).fit(oh[tr], y[tr])
        full = np.full((len(te), 5), -30.0, np.float32)
        full[:, lr.classes_] = lr.predict_log_proba(oh[te])
        logp["ctx_lr"][te] = full
        # ---- regress-out (training trials only), then the same decoder on the residual
        D_of = lambda lab: np.concatenate([onehot(np.pad(lab, (2, 2), constant_values=OUTSIDE)[2 + l:2 + l + len(lab)])
                                           for l in RULES["lags"]], 1)
        dim = N_PH * len(RULES["lags"])
        A, B = np.zeros((dim, dim)), np.zeros((dim, 512))
        for t in np.flatnonzero(trial_fold != f):
            D = D_of(trials[t]["lab"])
            A += D.T @ D
            B += D.T @ trials[t]["x"]
        W = np.linalg.solve(A + RULES["ridge"] * np.eye(dim), B).astype(np.float32)
        res = [tr_["x"] - D_of(tr_["lab"]) @ W for tr_ in trials]
        resid = np.stack([windows(res[t], o, -PRE, POST, 0.0) for t, o in zip(T["trial"], T["onset"])])
        logp["resid"][te] = fit_predict([resid], ctx, None, y, tr, te, groups, 1000 * f + 50)
        # ---- time course
        for s, st in enumerate(RULES["tc_starts"]):
            sl = slice(st - lo, st - lo + RULES["tc_width"])
            for j, (name, arr) in enumerate((("neural", neu[:, sl]), ("phon", onehot(phw[:, sl])))):
                tc[name][s, te] = fit_predict([arr], ctx, None, y, tr, te, groups, 1000 * f + 100 + 2 * s + j).argmax(1) == y[te]
        # ---- leak check, fold 0 only
        if f == 0:
            k = RULES["leak_window"]
            def frame_set(which, source, cap, seed):
                xs, ys, pick = [], [], np.random.default_rng(seed)
                total = sum(int((trials[t]["lab"] < pf.N_CLASSES - 1).sum()) for t in np.flatnonzero(which))
                for t in np.flatnonzero(which):
                    lab = trials[t]["lab"]
                    ok = np.flatnonzero((lab < pf.N_CLASSES - 1))  # phonemes only: not silence, not unlabelled
                    ok = ok[(ok >= k) & (ok < len(lab) - k)]
                    ok = ok[pick.random(len(ok)) < cap / max(total, 1)]  # the same frames before and after (same seed)
                    xs.append(np.stack([source[t][i - k:i + k + 1] for i in ok]) if len(ok) else np.zeros((0, 2 * k + 1, 512), np.float32))
                    ys.append(lab[ok])
                return np.concatenate(xs), np.concatenate(ys)
            raw = [t["x"] for t in trials]
            for src_name, src in (("before", raw), ("after", res)):
                xtr, ytr = frame_set(trial_fold != 0, src, RULES["leak_train_frames"], 3)
                xte, yte = frame_set(trial_fold == 0, src, RULES["leak_test_frames"], 4)
                gtr = np.arange(len(xtr)) // 50  # arbitrary groups for the inner split
                prior_p = np.bincount(ytr, minlength=39) / len(ytr)
                h0 = float(-np.log2(prior_p[yte]).mean())
                for probe in ("linear", "network"):
                    if probe == "linear":
                        torch.manual_seed(9)
                        lin = nn.Linear(xtr.shape[1] * 512, 39)
                        opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
                        Xt, Yt = torch.as_tensor(xtr).flatten(1), torch.as_tensor(ytr)
                        for _ in range(8):
                            for i in torch.randperm(len(Xt)).split(512):
                                loss = nn.functional.cross_entropy(lin(Xt[i]), Yt[i])
                                opt.zero_grad(), loss.backward(), opt.step()
                        with torch.no_grad():
                            lp = torch.log_softmax(lin(torch.as_tensor(xte).flatten(1)), 1).numpy()
                    else:
                        allx, ally = np.concatenate([xtr, xte]), np.concatenate([ytr, yte])
                        lp = fit_predict([allx], None, None, ally, np.arange(len(xtr)), np.arange(len(xtr), len(allx)),
                                         np.concatenate([gtr, np.zeros(len(xte), np.int64)]), 77, n_out=39)
                    leak[f"{probe}_{src_name}"] = {"bits": h0 + float(lp[np.arange(len(yte)), yte].mean() / np.log(2)),
                                                   "acc": float((lp.argmax(1) == yte).mean()), "prior_entropy": h0,
                                                   "majority": float(prior_p.max()), "n_test": int(len(yte))}
            for probe in ("linear", "network"):
                leak[f"{probe}_kept"] = leak[f"{probe}_after"]["bits"] / leak[f"{probe}_before"]["bits"]
        print(f"fold {f} done ({time.time() - t0:.0f} s)", flush=True)

    # ---------------------------------------------------------------- readings
    rng = np.random.default_rng(RULES["boot_seed"])
    correct = {k: (v.argmax(1) == y).astype(float) for k, v in logp.items()}
    maj = np.zeros(N)
    for f in range(RULES["folds"]):
        maj[fold == f] = y[fold == f] == np.bincount(y[fold != f], minlength=5).argmax()
    correct["majority"], correct["word_majority"] = maj, (word_major == y).astype(float)
    ctx_name = "ctx" if correct["ctx"].mean() >= correct["ctx_lr"].mean() else "ctx_lr"
    subsets = {"all": np.ones(N, bool), "oov": oov, "in_vocab": ~oov}
    pairs = {"R1 neural - majority": ("neural", "majority"), "R2 phon+neural - phon": ("phon+neural", "phon"),
             "neural - phon": ("neural", "phon"), "R3 ctx+neural_pre - ctx": ("ctx+neural_pre", "ctx"),
             "neural_pre - context": ("neural_pre", ctx_name), "neural - context": ("neural", ctx_name),
             "resid - neural": ("resid", "neural"), "resid - majority": ("resid", "majority")}
    readings = {s: {k: boot(correct[a], correct[b], groups, sel, rng) for k, (a, b) in pairs.items()} for s, sel in subsets.items()}
    acc = {s: {k: float(v[sel].mean()) for k, v in correct.items()} for s, sel in subsets.items()}
    # ambiguous word forms
    amb = set()
    for w in set(word.tolist()):
        c = np.bincount(y[word == w], minlength=5)
        if (c >= RULES["ambiguous_min"]).sum() >= 2:
            amb.add(w)
    amb_sel = np.array([w in amb for w in word])
    ambiguous = {"n_words": len(amb), "n_tokens": int(amb_sel.sum()), "words": sorted(amb)[:60],
                 "acc": {k: float(v[amb_sel].mean()) for k, v in correct.items()} if amb_sel.any() else {},
                 "neural - word_majority": boot(correct["neural"], correct["word_majority"], groups, amb_sel, rng) if amb_sel.any() else None,
                 "ctx+neural_pre - ctx": boot(correct["ctx+neural_pre"], correct["ctx"], groups, amb_sel, rng) if amb_sel.any() else None}
    curve = {k: v.mean(1).tolist() for k, v in tc.items()}
    report = {"rules": RULES, "n_trials": len(trials), "n_tokens": N, "classes": CLASSES,
              "class_counts": np.bincount(y, minlength=5).tolist(), "oov_share": float(oov.mean()), "context_model": ctx_name,
              "accuracy": acc, "readings": readings, "leak": leak, "ambiguous": ambiguous,
              "time_course": {"start_ms": [100 * s for s in RULES["tc_starts"]], "width_ms": 100 * RULES["tc_width"], **curve,
                              "corr": float(np.corrcoef(curve["neural"], curve["phon"])[0, 1])},
              "labels_file": Path(meta["file"]).name, "tagger": tags["tagger"], "seconds": round(time.time() - t0)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(args.out / "token_predictions.npz", y=y, fold=fold, oov=oov, group=groups,
                        **{f"logp_{k}": v for k, v in logp.items()})

    p = lambda v: f"{100 * v:.1f}"
    L = [f"# Part-of-speech check ({N} tokens, {len(trials)} trials; rules in docs/POS_CHECK.md)", "",
         f"Classes {dict(zip(CLASSES, report['class_counts']))}; out-of-vocabulary {p(oov.mean())}% of tokens.", "",
         "## Accuracy (%)", "", "| model | all | in-vocabulary | out-of-vocabulary |", "|---|---|---|---|"]
    L += [f"| {k} | {p(acc['all'][k])} | {p(acc['in_vocab'][k])} | {p(acc['oov'][k])} |" for k in
          ("majority", "word_majority", "ctx", "ctx_lr", "phon", "neural", "neural_pre", "ctx+neural_pre", "phon+neural", "resid")]
    L += ["", "## Readings (difference in points, 95% interval)", "", "| comparison | all | out-of-vocabulary |", "|---|---|---|"]
    fmt = lambda r: f"{100 * r['diff']:+.1f} [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]" + (" holds" if r["holds"] else "")
    L += [f"| {k} | {fmt(readings['all'][k])} | {fmt(readings['oov'][k])} |" for k in pairs]
    L += ["", "## Regress-out leak (fold 0; bits about the frame's phoneme, 39 classes)", "", "| probe | before | after | kept |", "|---|---|---|---|"]
    L += [f"| {q} | {leak[q + '_before']['bits']:.2f} ({p(leak[q + '_before']['acc'])}%) | {leak[q + '_after']['bits']:.2f} "
          f"({p(leak[q + '_after']['acc'])}%) | {p(leak[q + '_kept'])}% |" for q in ("linear", "network")]
    L += ["", f"## Time course (500 ms windows; correlation of the two curves {report['time_course']['corr']:.2f})", "",
          "| window start (ms) | " + " | ".join(str(100 * s) for s in RULES["tc_starts"]) + " |", "|---|" + "---|" * len(RULES["tc_starts"]),
          "| neural | " + " | ".join(p(v) for v in curve["neural"]) + " |", "| phon | " + " | ".join(p(v) for v in curve["phon"]) + " |"]
    if amb_sel.any():
        L += ["", f"## Ambiguous word forms ({len(amb)} words, {int(amb_sel.sum())} tokens)", "",
              "accuracy: " + ", ".join(f"{k} {p(ambiguous['acc'][k])}" for k in ("word_majority", "ctx", "neural", "ctx+neural_pre")),
              "", f"neural - word majority: {fmt(ambiguous['neural - word_majority'])}; ctx+neural_pre - ctx: {fmt(ambiguous['ctx+neural_pre - ctx'])}"]
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
