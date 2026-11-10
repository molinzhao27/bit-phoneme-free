#!/usr/bin/env python
"""B2: the trained encoders on Kunz T15 behaviours (docs/MECH_INTERP.md §6f2; rules fixed there before any run).

    ~/envs/bit-mac/bin/python scripts/mechinterp_b2.py [--kunz data/processed/kunz_b2t]
        [--kunz-features results/mechinterp/kunz_features] [--features data/processed/mechinterp_features]
        [--out results/mechinterp/phase1/b2]

M1 (zero-shot): per encoder, a 40-class linear probe (39 phonemes + SIL) fit on all labelled BIT-val frames of its
final layer; on each Kunz trial, word w's score is the mean over w's phonemes of log(mean posterior over the trial's
scored frames) minus the same averaged over every trial of the behaviour; the top-scoring word is the prediction.
A_ctc also with its own CTC posterior. M2: 7-way LR on window-mean features, 10-fold stratified CV (L2 chosen in each
training fold); encoder vs input paired by trial; attempted -> other behaviours transfer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import mechinterp_part1 as p1  # noqa: E402

WORDS = {"ban": ["B", "AE", "N"], "choice": ["CH", "OY", "S"], "day": ["D", "EY"], "feel": ["F", "IY", "L"],
         "kite": ["K", "AY", "T"], "though": ["DH", "OW"], "were": ["W", "ER"]}
WORD_LIST = list(WORDS)
ACTIVE = ["attempted", "mouthed", "imagined1stMotor", "imagined1stAuditory", "imaginedListening"]
PASSIVE = ["listening", "reading"]
B_ENC = ["B_ssl_s42", "B_ssl_s43", "B_ssl_s44", "B_ssl_aero-1-audio-diffusion_s42",
         "B_ssl_aero-1-audio-diffusion_s43", "B_ssl_aero-1-audio-diffusion_s44"]
PATCH = 5
RULES = {"n_boot": 2000, "n_perm": 1000, "folds": 10, "seed": 0, "chance": 1 / 7, "norms": ["b2t", "ref"]}


def say(msg):
    print(f"[b2] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def behaviour_of(fname: str) -> str:
    return fname.split("_")[1]


def load_trials(kunz: Path, norm: str):
    """Per trial: behaviour, word, scored-frame mask bounds, and the input's window mean (512)."""
    rows = []
    for f in sorted(f for f in (kunz / norm).glob("*_b2t.npz") if not f.name.startswith("._")):
        z = np.load(f)
        beh = behaviour_of(f.name)
        off = z["offsets"]
        for t in range(len(off) - 1):
            if beh in ACTIVE:
                lo, hi = int(z["label_go_on"][t]), int(z["label_go_off"][t])
            else:
                lo, hi = int(z["label_delay_on"][t]), int(z["label_go_on"][t])
            x = z["features"][off[t]:off[t + 1]]
            rows.append({"file": f.name, "trial": t, "behaviour": beh, "word": str(z["label_word"][t]),
                         "lo": lo, "hi": hi, "input_mean": x[lo:hi].mean(0)})
    return rows


def frames_of(r: dict, n_frames: int) -> np.ndarray:
    """Patches fully inside the scored bins [lo, hi)."""
    p = np.arange(n_frames)
    sel = (PATCH * p >= r["lo"]) & (PATCH * p + PATCH <= r["hi"])
    return np.flatnonzero(sel)


def fit_probe(X: np.ndarray, y: np.ndarray, trial: np.ndarray, seed: int):
    """40-class probe on all labelled frames; L2 on an inner 20% trial split; returns (mu, sd, fit)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Xt = torch.from_numpy(((X - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    rng = np.random.default_rng(seed)
    tr = np.unique(trial)
    inner = np.isin(trial, rng.choice(tr, int(round(0.2 * len(tr))), replace=False))
    fit, lam, losses = p1.select_and_fit(Xt, yt, inner, 40, lambda lam: torch.full((X.shape[1],), lam), None)
    return mu, sd, fit, lam


def phoneme_index() -> dict:
    return {p: i for i, p in enumerate(p1.PHONEMES)}


def word_scores(post_means: np.ndarray, behaviour: np.ndarray) -> np.ndarray:
    """post_means [N, 39] mean phoneme posterior per trial -> [N, 7] scores (log, minus the behaviour's mean log)."""
    pi = phoneme_index()
    L = np.log(np.clip(post_means, 1e-12, None))
    base = np.zeros_like(L)
    for b in np.unique(behaviour):
        m = behaviour == b
        base[m] = np.log(np.clip(post_means[m].mean(0), 1e-12, None))
    rel = L - base
    return np.stack([rel[:, [pi[p] for p in WORDS[w]]].mean(1) for w in WORD_LIST], 1)


def acc_stats(correct: np.ndarray, seed: int, null_correct: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    n = len(correct)
    boots = correct[rng.integers(0, n, (RULES["n_boot"], n))].mean(1)
    out = {"acc": float(correct.mean()), "ci": p1.ci(boots), "n": int(n)}
    if null_correct is not None:
        out["perm_p"] = float((1 + (null_correct >= correct.mean()).sum()) / (1 + len(null_correct)))
    return out


def m1(scores: np.ndarray, truth: np.ndarray, seed: int) -> dict:
    pred = scores.argmax(1)
    correct = (pred == truth).astype(float)
    rng = np.random.default_rng(seed + 1)
    null = np.array([(pred == rng.permutation(truth)).mean() for _ in range(RULES["n_perm"])])
    return acc_stats(correct, seed, null)


def cv_word(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """10-fold stratified CV correctness per trial (7-way LR, L2 chosen on an inner split of each training fold)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(y), np.int64)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % RULES["folds"]
    correct = np.zeros(len(y))
    for f in range(RULES["folds"]):
        te, tr = fold == f, fold != f
        correct[te] = predict(X[tr], y[tr], X[te], seed + f) == y[te]
    return correct


def predict(Xtr, ytr, Xte, seed):
    Xa, Xb = p1.standardise(Xtr, Xte)
    rng = np.random.default_rng(seed)
    inner = np.zeros(len(ytr), bool)
    for c in np.unique(ytr):
        idx = np.flatnonzero(ytr == c)
        inner[rng.choice(idx, max(1, len(idx) // 5), replace=False)] = True
    fit, _, _ = p1.select_and_fit(Xa, torch.from_numpy(ytr.astype(np.int64)), inner, 7,
                                  lambda lam: torch.full((Xa.shape[1],), lam), None)
    return p1.log_probs(fit, Xb).numpy().argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kunz", type=Path, default=ROOT / "data" / "processed" / "kunz_b2t")
    ap.add_argument("--kunz-features", type=Path, default=ROOT / "results" / "mechinterp" / "kunz_features")
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "mechinterp_features")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "b2")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    runs = json.loads((args.kunz_features / "info.json").read_text())["runs"]
    lab = np.load(args.features / "labels_val.npz", allow_pickle=True)
    y, trial = lab["y"].astype(np.int64), lab["trial"].astype(np.int64)
    ok = y >= 0
    probes = {}
    for run in runs:
        t0 = time.time()
        X = np.load(args.features / run / "val.npz")["final"].astype(np.float32)
        probes[run] = fit_probe(X[ok], y[ok], trial[ok], RULES["seed"])
        say(f"probe {run}: lambda {probes[run][3]}, {time.time() - t0:.0f} s")
    res = {"rules": RULES, "m1": {}, "m2": {}, "transfer": {}, "probe_lambda": {r: p[3] for r, p in probes.items()}}
    for norm in RULES["norms"]:
        rows = load_trials(args.kunz, norm)
        keep = np.array([r["word"] in WORDS for r in rows])
        beh = np.array([r["behaviour"] for r in rows])
        truth = np.array([WORD_LIST.index(r["word"]) if r["word"] in WORDS else -1 for r in rows])
        reps = {"input": np.stack([r["input_mean"] for r in rows])}
        for run in runs:
            z = np.load(args.kunz_features / norm / f"{run}.npz")
            off, fin = z["offsets"], z["final"].astype(np.float32)
            if list(z["files"]) != sorted({r["file"] for r in rows}) or len(off) - 1 != len(rows):
                raise ValueError(f"{norm}/{run}: trials don't line up with the converted files")
            mu, sd, fit, _ = probes[run]
            post = torch.softmax(torch.from_numpy((fin - mu) / sd) @ fit.W + fit.b, 1).numpy()[:, :39]
            pm, fm = [], []
            for i, r in enumerate(rows):
                fr = off[i] + frames_of(r, off[i + 1] - off[i])
                pm.append(post[fr].mean(0)), fm.append(fin[fr].mean(0))
            reps[run] = np.stack(fm)
            heads = {"probe": np.stack(pm)}
            if "posterior" in z.files:
                cp = np.exp(z["posterior"].astype(np.float32))[:, 1:40]
                heads["ctc"] = np.stack([cp[off[i] + frames_of(r, off[i + 1] - off[i])].mean(0)
                                         for i, r in enumerate(rows)])
            for head, P in heads.items():
                sc = word_scores(P[keep], beh[keep])
                key = run if head == "probe" else f"{run}:ctc"
                res["m1"].setdefault(norm, {})[key] = {
                    b: m1(sc[beh[keep] == b], truth[keep][beh[keep] == b], 7 + i)
                    for i, b in enumerate(ACTIVE + PASSIVE)}
        say(f"{norm}: M1 done")
        for name, X in reps.items():
            res["m2"].setdefault(norm, {})[name] = {}
            for i, b in enumerate(ACTIVE + PASSIVE):
                m = keep & (beh == b)
                c = cv_word(X[m], truth[m], 100 + i)
                res["m2"][norm][name][b] = acc_stats(c, 200 + i) | {"_correct": c.tolist()}
            a = keep & (beh == "attempted")
            res["transfer"].setdefault(norm, {})[name] = {}
            for i, b in enumerate(ACTIVE[1:] + PASSIVE):
                m = keep & (beh == b)
                pred = predict(X[a], truth[a], X[m], 300 + i)
                res["transfer"][norm][name][b] = acc_stats((pred == truth[m]).astype(float), 400 + i)
        say(f"{norm}: M2 and transfer done")
    # ---- verdicts
    v = {"M1": {}, "M1_armB": {}, "M2_encoder_vs_input": {}}
    for key in res["m1"]["b2t"]:
        v["M1"][key] = {b: all(res["m1"][n][key][b]["ci"][0] > RULES["chance"] for n in RULES["norms"])
                        for b in ACTIVE + PASSIVE}
    for b in ACTIVE + PASSIVE:
        v["M1_armB"][b] = all(v["M1"][e][b] for e in B_ENC if e in v["M1"])
        diffs = {}
        for e in [e for e in B_ENC if e in res["m2"]["b2t"]]:
            for n in RULES["norms"]:
                d = np.asarray(res["m2"][n][e][b]["_correct"]) - np.asarray(res["m2"][n]["input"][b]["_correct"])
                diffs[(e, n)] = acc_stats(d, 500) | {}
        signs = {np.sign(x["acc"]) for x in diffs.values()}
        v["M2_encoder_vs_input"][b] = {
            "claim": bool(len(signs) == 1 and all(x["ci"][0] > 0 or x["ci"][1] < 0 for x in diffs.values())
                          and len(diffs) == 2 * len(B_ENC)),
            "diffs": {f"{e}|{n}": [round(x["acc"], 3)] + [round(c, 3) for c in x["ci"]] for (e, n), x in diffs.items()}}
    res["verdict"] = v
    for n in res["m2"]:
        for name in res["m2"][n]:
            for b in res["m2"][n][name]:
                res["m2"][n][name][b].pop("_correct", None)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "b2.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(args.out, res)
    say("done")


def write_md(out: Path, res: dict) -> None:
    B = ACTIVE + PASSIVE
    f = lambda x: f"{x['acc']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"  # noqa: E731
    L = ["# B2: trained encoders on Kunz T15 behaviours", "", "Rules: docs/MECH_INTERP.md §6f2. Chance 1/7 = 0.14.", "",
         "## Verdicts", "", "- M1, arm B (all six B encoders, both normalisations): " +
         ", ".join(f"{b} **{res['verdict']['M1_armB'][b]}**" for b in B),
         "- M2, encoder vs input (all six B encoders, both normalisations, same sign): " +
         ", ".join(f"{b} **{res['verdict']['M2_encoder_vs_input'][b]['claim']}**" for b in B), ""]
    for norm in res["m1"]:
        L += [f"## M1 zero-shot accuracy, norm {norm}", "", "| Encoder | " + " | ".join(B) + " |",
              "|---|" + "---|" * len(B)]
        for k, x in res["m1"][norm].items():
            L.append(f"| {k} | " + " | ".join(f"{f(x[b])} p={x[b]['perm_p']:.3f}" for b in B) + " |")
        L += ["", f"## M2 within-behaviour accuracy (10-fold), norm {norm}", "", "| Rep | " + " | ".join(B) + " |",
              "|---|" + "---|" * len(B)]
        for k, x in res["m2"][norm].items():
            L.append(f"| {k} | " + " | ".join(f(x[b]) for b in B) + " |")
        L += ["", f"## Transfer attempted → behaviour, norm {norm}", "", "| Rep | " + " | ".join(B[1:]) + " |",
              "|---|" + "---|" * (len(B) - 1)]
        for k, x in res["transfer"][norm].items():
            L.append(f"| {k} | " + " | ".join(f(x[b]) for b in B[1:]) + " |")
        L.append("")
    (out / "b2.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
