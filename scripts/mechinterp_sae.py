#!/usr/bin/env python
"""I5: TopK sparse autoencoders on the encoder outputs (docs/MECH_INTERP.md §6j; rules fixed there before any run).

    <bit env>/python scripts/mechinterp_sae.py --features <dir> [--runs ...] [--seeds 0 1] [--out results/mechinterp/phase1/sae]
    <bit env>/python scripts/mechinterp_sae.py --features <dir> --analyse-only [--out ...]

<dir> holds <run>/train.npz and <run>/val.npz (`final`, from mechinterp_features.py --final-only --splits train val)
and labels_val.npz. Per run and SAE seed: train on every train frame, then on val the fraction of variance explained,
dead features and each live feature's labels (phonetic / onset AUC, day / trial eta^2, time rho, variance weight).
Outputs: <out>/runs/<run>_s<seed>.json (+ .pt weights and val top-k codes in <out>/weights/), <out>/sae.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import mechinterp_part1 as mp1  # noqa: E402

RUNS = ["random", "ssl", "A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42", "B_ssl_s42", "B_ssl_s43", "B_ssl_s44",
        "B_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s43", "B_ssl_aero-1-audio-diffusion_s44",
        "C_stage1", "C_ssl_l14_b1024_s42", "C_ssl_aero-1-audio-diffusion_s42"]
A_RUNS = ["A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42"]
B_RUNS = RUNS[4:10]
CONTROLS = ["random", "ssl"]
CATEGORIES = ["phonetic", "onset", "session", "time", "trial", "unlabelled"]
RULES = {"m": 3072, "k": 32, "k_aux": 256, "aux_weight": 1 / 32, "lr": 3e-4, "batch": 4096, "epochs": 30,
         "gate_fve": 0.80, "gate_dead": 0.20, "live_rate": 1e-3, "auc_phonetic": 0.75, "auc_onset": 0.75,
         "eta_day": 0.30, "rho_time": 0.30, "eta_trial": 0.50, "claim_gap": 0.10, "sim_frames": 40000,
         "top_features": 10, "top_sentences": 5}


def say(msg):
    print(f"[sae] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- the SAE

class TopKSAE(torch.nn.Module):
    def __init__(self, d: int, m: int, k: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(d, m, generator=g)
        W = W / W.norm(dim=0, keepdim=True)
        self.W_dec = torch.nn.Parameter(W)
        self.W_enc = torch.nn.Parameter(W.T.clone())
        self.b_enc = torch.nn.Parameter(torch.zeros(m))
        self.b_pre = torch.nn.Parameter(torch.zeros(d))
        self.k = k

    def pre(self, x):
        return (x - self.b_pre) @ self.W_enc.T + self.b_enc

    def codes(self, x, k=None):
        v, i = self.pre(x).topk(k or self.k, dim=-1)
        return F.relu(v), i

    def decode(self, v, i):
        return (v.unsqueeze(-1) * self.W_dec.T[i]).sum(-2) + self.b_pre

    def forward(self, x):
        v, i = self.codes(x)
        return self.decode(v, i), v, i

    @torch.no_grad()
    def renorm(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


def standardiser(X: np.ndarray) -> tuple[np.ndarray, float]:
    """(mean, scale): (x - mean) / scale has mean squared norm d."""
    mu = X.mean(0, dtype=np.float64)
    ms = float(((X.astype(np.float64) - mu) ** 2).sum(1).mean())
    return mu.astype(np.float32), float(np.sqrt(ms / X.shape[1]))


def train_sae(X: np.ndarray, seed: int, device, rules=RULES, log=say) -> tuple[TopKSAE, dict]:
    """X: standardised train frames [N, d] (float32)."""
    torch.manual_seed(seed)
    sae = TopKSAE(X.shape[1], rules["m"], rules["k"], seed).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=rules["lr"])
    Xt = torch.as_tensor(X, device=device)
    n, bs = len(X), rules["batch"]
    steps_per_epoch = max(1, n // bs)
    last_fired = torch.zeros(rules["m"], dtype=torch.long, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    step, hist = 0, []
    for ep in range(rules["epochs"]):
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for s in range(steps_per_epoch):
            x = Xt[perm[s * bs:(s + 1) * bs]]
            xh, v, i = sae(x)
            e = x - xh
            loss = (e ** 2).sum(-1).mean() / x.shape[1]
            fired = torch.zeros(rules["m"], dtype=torch.bool, device=device)
            fired[i[v > 0]] = True
            last_fired[fired] = step
            dead = (step - last_fired) >= steps_per_epoch
            if dead.any() and step >= steps_per_epoch:
                pre = sae.pre(x).masked_fill(~dead, float("-inf"))
                ka = min(rules["k_aux"], int(dead.sum()))
                va, ia = pre.topk(ka, dim=-1)
                eh = (F.relu(va).unsqueeze(-1) * sae.W_dec.T[ia]).sum(-2)
                aux = ((e.detach() - eh) ** 2).sum(-1).mean() / x.shape[1]
                loss = loss + rules["aux_weight"] * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae.renorm()
            tot += float(loss)
            step += 1
        hist.append(tot / steps_per_epoch)
        if ep % 10 == 9 or ep == rules["epochs"] - 1:
            log(f"  epoch {ep + 1}: loss {hist[-1]:.4f}, dead {int(((step - last_fired) >= steps_per_epoch).sum())}")
    return sae, {"loss": hist, "steps": step}


@torch.no_grad()
def encode_all(sae: TopKSAE, X: np.ndarray, device, bs: int = 16384) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-k codes (values [N, k] float32, indices [N, k] int64) and the fraction of variance explained."""
    V, I, err = [], [], 0.0
    for s in range(0, len(X), bs):
        x = torch.as_tensor(X[s:s + bs], device=device)
        xh, v, i = sae(x)
        err += float(((x - xh) ** 2).sum())
        V.append(v.cpu().numpy()), I.append(i.cpu().numpy())
    tot = float(((X - X.mean(0)) ** 2).sum())
    return np.concatenate(V), np.concatenate(I), 1 - err / tot


# ---------------------------------------------------------------- labels (model-free, tested)

def dense_column(V: np.ndarray, I: np.ndarray, f: int) -> np.ndarray:
    a = np.zeros(len(V), np.float32)
    rows, cols = np.nonzero(I == f)
    a[rows] = V[rows, cols]
    return a


def auc_many(a: np.ndarray, member: np.ndarray) -> np.ndarray:
    """One-vs-rest AUC of activation a [N] for each binary label column member [N, C] (ties count half)."""
    from scipy.stats import rankdata
    r = rankdata(a)                              # average ranks
    pos = member.sum(0).astype(np.float64)
    neg = len(a) - pos
    rs = r @ member
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rs - pos * (pos + 1) / 2) / (pos * neg)


def eta2(a: np.ndarray, groups: np.ndarray, inv: np.ndarray | None = None) -> float:
    """Share of a's variance between groups (inv: precomputed np.unique inverse of groups)."""
    tot = float(((a - a.mean()) ** 2).sum())
    if tot == 0:
        return 0.0
    if inv is None:
        _, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, a), np.bincount(inv)
    m = s / c
    return float((c * (m - a.mean()) ** 2).sum() / tot)


def spearman(a: np.ndarray, b: np.ndarray, rb: np.ndarray | None = None) -> float:
    """Spearman correlation (rb: precomputed ranks of b)."""
    from scipy.stats import rankdata
    ra = rankdata(a)
    rb = rankdata(b) if rb is None else rb
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def articulatory_members(y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Binary membership [N, C] of labelled frames (y 0..39) in the 40 frame classes and the articulatory classes."""
    names = [f"ph:{p}" for p in mp1.PHONEMES] + ["ph:SIL"]
    cols = [y == c for c in range(40)]
    art = {}
    for c, p in enumerate(mp1.PHONEMES):
        feats = []
        if p in mp1.CONSONANTS:
            place, manner, voiced = mp1.CONSONANTS[p]
            feats += ["consonant", f"place:{place}", f"manner:{manner}", f"voiced:{bool(voiced)}"]
        elif p in mp1.VOWELS:
            h, b, rnd = mp1.VOWELS[p][:3]
            feats += ["vowel", f"height:{min(2, int(h) // 3)}", f"back:{min(2, int(b) * 3 // 5)}", f"round:{bool(rnd)}"]
        for ft in feats:
            art.setdefault(ft, []).append(c)
    for ft, cs in sorted(art.items()):
        names.append(ft)
        cols.append(np.isin(y, cs))
    return np.stack(cols, 1).astype(np.float64), names


def onsets(word: np.ndarray, trial: np.ndarray) -> np.ndarray:
    """True at the first frame of each word occurrence."""
    prev_w = np.r_[-2, word[:-1]]
    prev_t = np.r_[-1, trial[:-1]]
    return (word >= 0) & ((word != prev_w) | (trial != prev_t))


def categorise(s: dict, rules=RULES) -> str:
    if s["phonetic_auc"] >= rules["auc_phonetic"]:
        return "phonetic"
    if s["onset_auc"] >= rules["auc_onset"]:
        return "onset"
    if s["eta_day"] >= rules["eta_day"]:
        return "session"
    if abs(s["rho_time"]) >= rules["rho_time"]:
        return "time"
    if s["eta_trial"] >= rules["eta_trial"]:
        return "trial"
    return "unlabelled"


def label_features(V, I, W_dec_norm2, lab: dict, rules=RULES) -> list[dict]:
    """Per live feature: fire rate, variance weight, phonetic / onset AUC, eta^2 (day, trial - day), time rho,
    category."""
    y, word, trial, frame = lab["y"], lab["word"], lab["trial"], lab["frame"]
    day = lab["day"][trial]
    n_fr = np.bincount(trial)[trial]
    pos = frame / np.maximum(n_fr - 1, 1)
    lab_ok = y >= 0
    member, names = articulatory_members(y[lab_ok].astype(np.int64))
    inword = word >= 0
    on = onsets(word, trial)[inword][:, None].astype(np.float64)
    m = W_dec_norm2.shape[0]
    rate = np.bincount(I[V > 0].ravel(), minlength=m) / len(V)
    from scipy.stats import rankdata
    rpos = rankdata(pos)
    inv_day, inv_trial = np.unique(day, return_inverse=True)[1], np.unique(trial, return_inverse=True)[1]
    out = []
    for f in np.flatnonzero(rate >= rules["live_rate"]):
        a = dense_column(V, I, f)
        au = auc_many(a[lab_ok], member)
        best = int(np.nanargmax(au))
        e_day = eta2(a, day, inv_day)
        s = {"f": int(f), "rate": float(rate[f]), "weight": float((a.astype(np.float64) ** 2).mean() * W_dec_norm2[f]),
             "phonetic_auc": float(au[best]), "phonetic_best": names[best],
             "onset_auc": float(auc_many(a[inword], on)[0]), "eta_day": e_day,
             "eta_trial": eta2(a, trial, inv_trial) - e_day, "rho_time": spearman(a, pos, rpos)}
        s["category"] = categorise(s, rules)
        out.append(s)
    return out


def shares(feats: list[dict]) -> dict:
    w = np.asarray([s["weight"] for s in feats])
    cats = np.asarray([s["category"] for s in feats])
    tot = w.sum()
    return {c: float(w[cats == c].sum() / tot) for c in CATEGORIES}


def best_match(A: np.ndarray, B: np.ndarray) -> float:
    """Mean over A's columns of the max Pearson correlation with any of B's columns (dense activations [N, m])."""
    def z(X):
        X = X - X.mean(0)
        sd = X.std(0)
        return X / np.where(sd > 0, sd, np.inf)
    za, zb = z(A.astype(np.float32)), z(B.astype(np.float32))
    keep = za.std(0) > 0
    C = (za[:, keep].T @ zb) / len(A)
    return float(C.max(1).mean())


def dense(V, I, m, rows) -> np.ndarray:
    D = np.zeros((len(rows), m), np.float32)
    np.put_along_axis(D, I[rows], V[rows], axis=1)
    return D


# ---------------------------------------------------------------- driver

def run_one(name, seed, feats_dir: Path, lab, out: Path, device):
    t0 = time.time()
    Xtr = np.load(feats_dir / name / "train.npz")["final"].astype(np.float32)
    Xva = np.load(feats_dir / name / "val.npz")["final"].astype(np.float32)
    mu, sc = standardiser(Xtr)
    Xtr, Xva = (Xtr - mu) / sc, (Xva - mu) / sc
    say(f"{name} s{seed}: {len(Xtr)} train / {len(Xva)} val frames")
    sae, hist = train_sae(Xtr, seed, device)
    del Xtr
    V, I, fve = encode_all(sae, Xva, device)
    m = RULES["m"]
    fired = np.bincount(I[V > 0].ravel(), minlength=m)
    dead = float((fired == 0).mean())
    feats = label_features(V, I, (sae.W_dec.detach().cpu().numpy() ** 2).sum(0), lab)
    res = {"run": name, "seed": seed, "fve": fve, "dead": dead, "live": len(feats), "train": hist,
           "gate": bool(fve >= RULES["gate_fve"] and dead <= RULES["gate_dead"]), "shares": shares(feats),
           "features": feats, "minutes": round((time.time() - t0) / 60, 2)}
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "runs" / f"{name}_s{seed}.json").write_text(json.dumps(res))
    torch.save({"state": sae.state_dict(), "mean": mu, "scale": sc}, out / "weights" / f"{name}_s{seed}.pt")
    np.savez_compressed(out / "weights" / f"{name}_s{seed}_val_codes.npz", V=V.astype(np.float16),
                        I=I.astype(np.int16))
    say(f"{name} s{seed}: FVE {fve:.3f}, dead {dead:.3f}, live {len(feats)}, shares "
        f"{json.dumps({k: round(v, 3) for k, v in res['shares'].items()})} ({res['minutes']} min)")
    return res


def analyse(out: Path, lab: dict) -> dict:
    runs = {}
    for f in sorted((out / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        runs[(d["run"], d["seed"])] = d
    seeds = sorted({s for _, s in runs})
    names = [n for n in RUNS if all((n, s) in runs for s in seeds)]
    gate_fail = [f"{n} s{s}" for (n, s), d in runs.items() if not d["gate"]]
    stop = [x for x in gate_fail if x.split(" s")[0] not in CONTROLS]
    v = {"gate_failures": gate_fail, "stopped": bool(stop)}
    spread = {n: {c: abs(runs[(n, seeds[0])]["shares"][c] - runs[(n, seeds[-1])]["shares"][c]) for c in CATEGORIES}
              for n in names}
    if not stop and all(n in names for n in A_RUNS + B_RUNS):
        def share(n, s, cats):
            return sum(runs[(n, s)]["shares"][c] for c in cats)

        def claim(cats, lower: bool):
            ok, gaps = True, []
            for s in seeds:
                for b in B_RUNS:
                    for a in A_RUNS:
                        gap = (share(a, s, cats) - share(b, s, cats)) if lower else (share(b, s, cats) - share(a, s, cats))
                        gaps.append(gap)
                        ok &= gap >= RULES["claim_gap"]
            noise = max(sum(spread[n][c] for c in cats) for n in A_RUNS + B_RUNS)
            return {"holds": bool(ok and min(gaps) > noise), "min_gap": float(min(gaps)), "max_seed_spread": noise}

        v["I5a_less_phonetic"] = claim(["phonetic"], lower=True)
        v["I5b_more_unlabelled"] = claim(["unlabelled"], lower=False)
        v["I5c_more_trial_level"] = claim(["trial", "time", "session"], lower=False)
    # dictionary similarity on a seeded frame subsample
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(lab["y"]), size=min(RULES["sim_frames"], len(lab["y"])), replace=False))
    codes = {}

    def dn(n, s):
        if (n, s) not in codes:
            z = np.load(out / "weights" / f"{n}_s{s}_val_codes.npz")
            codes[(n, s)] = dense(z["V"].astype(np.float32), z["I"].astype(np.int64), RULES["m"], rows)
        return codes[(n, s)]

    sim = {}
    pairs = [(n, seeds[0], n, seeds[-1]) for n in names if len(seeds) > 1]
    pairs += [(a, seeds[0], b, seeds[0]) for i, a in enumerate(B_RUNS[:3]) for b in B_RUNS[i + 1:3]]
    pairs += [(a, seeds[0], b, seeds[0]) for a, b in zip(B_RUNS[:3], B_RUNS[3:])]
    pairs += [(a, seeds[0], b, seeds[0]) for a in A_RUNS for b in (B_RUNS[0], B_RUNS[3])]
    pairs += [(c, seeds[0], b, seeds[0]) for c in CONTROLS for b in (B_RUNS[0], B_RUNS[3])]
    for a, sa, b, sb in pairs:
        if (a, sa) in runs and (b, sb) in runs:
            sim[f"{a} s{sa} -> {b} s{sb}"] = best_match(dn(a, sa), dn(b, sb))
    v["similarity"] = sim
    # top sentences for unlabelled / trial features (B, first seed)
    tops = {}
    for n in B_RUNS:
        if (n, seeds[0]) not in runs:
            continue
        d = runs[(n, seeds[0])]
        z = np.load(out / "weights" / f"{n}_s{seeds[0]}_val_codes.npz")
        V, I = z["V"].astype(np.float32), z["I"].astype(np.int64)
        tops[n] = {}
        for cat in ("unlabelled", "trial"):
            fs = sorted([s for s in d["features"] if s["category"] == cat], key=lambda s: -s["weight"])
            tops[n][cat] = []
            for s in fs[:RULES["top_features"]]:
                a = dense_column(V, I, s["f"])
                tm = np.bincount(lab["trial"], a) / np.bincount(lab["trial"])
                best = np.argsort(-tm)[:RULES["top_sentences"]]
                tops[n][cat].append({"f": s["f"], "weight": s["weight"],
                                     "sentences": [str(lab["sentence"][t]) for t in best]})
    res = {"rules": RULES, "verdict": v, "spread": spread,
           "runs": {f"{n} s{s}": {k: d[k] for k in ("fve", "dead", "live", "gate", "shares", "minutes")}
                    for (n, s), d in runs.items()}, "top_sentences": tops}
    (out / "sae.json").write_text(json.dumps(res, indent=1))
    L = ["# I5: TopK SAEs on the encoder outputs", "", "Rules: docs/MECH_INTERP.md §6j.", "",
         "| Run | Seed | FVE | Dead | Live | " + " | ".join(CATEGORIES) + " |", "|---|---|---|---|---|" + "---|" * len(CATEGORIES)]
    for (n, s), d in sorted(runs.items(), key=lambda x: (RUNS.index(x[0][0]) if x[0][0] in RUNS else 99, x[0][1])):
        L.append(f"| {n} | {s} | {d['fve']:.3f} | {d['dead']:.3f} | {d['live']} | " +
                 " | ".join(f"{d['shares'][c]:.3f}" for c in CATEGORIES) + " |")
    L += ["", "## Verdicts", ""] + [f"- {k}: {x}" for k, x in v.items() if k != "similarity"]
    L += ["", "## Dictionary similarity (mean best-match activation correlation)", ""]
    L += [f"- {k}: {x:.3f}" for k, x in sim.items()]
    L += ["", "## Top sentences (first seed)", ""]
    for n, t in tops.items():
        for cat, fs in t.items():
            for s in fs[:3]:
                L.append(f"- {n} {cat} f{s['f']} (w {s['weight']:.4f}): " + " | ".join(s["sentences"][:3]))
    (out / "sae.md").write_text("\n".join(L) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, help="override (smoke tests only)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "sae")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if args.epochs:
        RULES["epochs"] = args.epochs
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    z = np.load(args.features / "labels_val.npz", allow_pickle=True)
    lab = {k: z[k] for k in ("y", "word", "trial", "frame", "day", "sentence")}
    lab = {k: (v.astype(np.int64) if k not in ("sentence",) else v) for k, v in lab.items()}
    if not args.analyse_only:
        for name in args.runs:
            for seed in args.seeds:
                res = run_one(name, seed, args.features, lab, args.out, device)
                if not res["gate"] and name not in CONTROLS:
                    say(f"{name} s{seed}: GATE FAILED (FVE {res['fve']:.3f}, dead {res['dead']:.3f}); stopping")
                    analyse(args.out, lab)
                    raise SystemExit(3)
    res = analyse(args.out, lab)
    say(json.dumps(res["verdict"], default=str)[:3000])


if __name__ == "__main__":
    main()
