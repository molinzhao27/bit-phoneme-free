"""Mouth map: do phoneme centroids lie along named articulatory axes? Rules: docs/MOUTH_MAP.md §2.

Run from the repo root: .venv/bin/python scripts/mouth_map.py
Writes results/mouth_map/{mouth_map.json, mouth_map.md, mouth_map.png}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import mechinterp_part1 as p1  # noqa: E402

FEAT = ROOT / "data/processed/mechinterp_features"
OUT = ROOT / "results/mouth_map"
PLACE = {"bilabial": 0, "labiodental": 1, "dental": 2, "alveolar": 3, "postalveolar": 4, "palatal": 5, "velar": 6,
         "glottal": 7}
ARRAYS = {"v6v": 0, "a4": 1, "55b": 2, "d6v": 3}  # 64 electrodes each; tx block then sbp block (configs/eval_ablations.yaml)
RULES = {"k": 4, "split_seed": 0, "n_perm": 2000, "perm_seed": 1, "lags_ms": [-300, -200, -100, 0, 100, 200, 300],
         "primary": ["input", "B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42"]}

VOW = [i for i, p in enumerate(p1.PHONEMES) if p in p1.VOWELS]
CON = [i for i, p in enumerate(p1.PHONEMES) if p in p1.CONSONANTS and p != "W"]
AXES = {
    "height": (VOW, np.array([p1.VOWELS[p1.PHONEMES[i]][0] for i in VOW], float)),
    "backness": (VOW, np.array([p1.VOWELS[p1.PHONEMES[i]][1] for i in VOW], float)),
    "place": (CON, np.array([PLACE[p1.CONSONANTS[p1.PHONEMES[i]][0]] for i in CON], float)),
}


def array_columns(name: str) -> np.ndarray:
    """Columns of one array in the 2560-d input (5 bins x 512 features per 100 ms frame)."""
    a = ARRAYS[name]
    one = np.r_[a * 64:(a + 1) * 64, 256 + a * 64:256 + (a + 1) * 64]
    return np.concatenate([b * 512 + one for b in range(5)])


def half_centroids(X, y, trial, half_of_trial):
    """[2, 39, D] phoneme centroids per trial half."""
    S, C = p1.class_sums(X, y, trial, len(half_of_trial))
    out = []
    for h in (0, 1):
        m = half_of_trial == h
        out.append(S[m].sum(0) / C[m].sum(0)[:, None])
    return np.stack(out)


def projections(cent, idx, k):
    """For each direction, the class set's centroids of one half on the other half's top-k principal axes."""
    Z = []
    for fit, test in ((0, 1), (1, 0)):
        a = cent[fit][idx] - cent[fit][idx].mean(0)
        b = cent[test][idx] - cent[test][idx].mean(0)
        _, _, vt = np.linalg.svd(a, full_matrices=False)
        Z.append(b @ vt[:k].T)
    return Z


def loo_hat(Z):
    """Leave-one-out hat matrix H [n, n]: held-out prediction = H @ target, for OLS with intercept."""
    n = len(Z)
    A = np.c_[np.ones(n), Z]
    H = np.zeros((n, n))
    for i in range(n):
        m = np.arange(n) != i
        H[i, m] = A[i] @ np.linalg.pinv(A[m])
    return H


def loo_r(Hs, t):
    """Mean over directions of Pearson r between held-out predictions and targets; t is [n] or [P, n]."""
    t = np.atleast_2d(t)
    rs = []
    for H in Hs:
        p = t @ H.T
        pc, tc = p - p.mean(1, keepdims=True), t - t.mean(1, keepdims=True)
        rs.append((pc * tc).sum(1) / (np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-12))
    return np.mean(rs, 0)


def analyse(cent, rng_perm):
    res = {}
    for ax, (idx, t) in AXES.items():
        Hs = [loo_hat(Z) for Z in projections(cent, idx, RULES["k"])]
        r = float(loo_r(Hs, t)[0])
        null = loo_r(Hs, np.stack([rng_perm.permutation(t) for _ in range(RULES["n_perm"])]))
        res[ax] = {"r": r, "p": float((1 + (null >= r).sum()) / (1 + len(null))),
                   "null_95": float(np.quantile(null, 0.95)),
                   "pred": np.mean([H @ t for H in Hs], 0).tolist()}
    return res


def shift_labels(y, trial, lag_frames):
    """Label of frame t + lag within the same trial (-1 where it leaves the trial)."""
    if lag_frames == 0:
        return y
    out = np.full_like(y, -1)
    if lag_frames > 0:
        ok = trial[lag_frames:] == trial[:-lag_frames]
        out[:-lag_frames][ok] = y[lag_frames:][ok]
    else:
        ok = trial[:lag_frames] == trial[-lag_frames:]
        out[-lag_frames:][ok] = y[:lag_frames][ok]
    return out


def zscore(X):
    X = np.asarray(X, np.float32)
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = np.load(FEAT / "labels_val.npz", allow_pickle=True)
    y, trial = lab["y"].astype(np.int64), lab["trial"].astype(np.int64)
    n_trials = int(trial.max()) + 1
    half = np.random.default_rng(RULES["split_seed"]).permutation(n_trials) % 2
    counts = np.bincount(y[(y >= 0) & (y < 39)], minlength=39)

    reps = {}
    Xin = zscore(np.load(FEAT / "input/val.npz")["input"])
    reps["input"] = Xin
    for a in ARRAYS:
        reps[f"input:{a}"] = Xin[:, array_columns(a)]
    for run in ("B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42", "A_ssl_s42", "ssl", "random"):
        reps[run] = zscore(np.load(FEAT / run / "val.npz")["final"])

    out = {"rules": RULES, "n_trials": n_trials, "reps": {}, "lag_sweep": {}}
    for name, X in reps.items():
        out["reps"][name] = analyse(half_centroids(X, y, trial, half), np.random.default_rng(RULES["perm_seed"]))
        print(name, {a: (round(v["r"], 3), round(v["p"], 4)) for a, v in out["reps"][name].items()}, flush=True)
    for lag in RULES["lags_ms"]:
        yl = shift_labels(y, trial, lag // 100)
        r = analyse(half_centroids(Xin, yl, trial, half), np.random.default_rng(RULES["perm_seed"]))
        out["lag_sweep"][str(lag)] = {a: v["r"] for a, v in r.items()}

    # log-frequency-only baseline: leave-one-out prediction of each axis from log count alone
    out["frequency_baseline"] = {}
    for ax, (idx, t) in AXES.items():
        H = loo_hat(np.log(counts[idx])[:, None])
        out["frequency_baseline"][ax] = float(loo_r([H], t)[0])

    # Holm over the 9 primary tests
    keys = [(r, a) for r in RULES["primary"] for a in AXES]
    adj = p1.holm([out["reps"][r][a]["p"] for r, a in keys])
    for (r, a), q in zip(keys, adj):
        out["reps"][r][a]["p_holm"] = float(q)
        out["reps"][r][a]["laid_out"] = bool(q < 0.05 and out["reps"][r][a]["r"] >= 0.5)
    b = [sum(out["reps"][r][a]["laid_out"] for a in AXES) for r in RULES["primary"][1:]]
    out["emerges_without_labels"] = bool(min(b) >= 2)
    out["phonemes"] = {"vowels": [p1.PHONEMES[i] for i in VOW], "consonants": [p1.PHONEMES[i] for i in CON]}
    out["targets"] = {a: t.tolist() for a, (_, t) in AXES.items()}
    (OUT / "mouth_map.json").write_text(json.dumps(out, indent=1))

    L = ["# Mouth map (rules: docs/MOUTH_MAP.md)", "",
         f"Leave-one-phoneme-out r between predicted and true articulatory coordinate; val, {n_trials} trials. "
         f"p = permutation (2,000); Holm over the 9 primary tests. "
         f"**Emerges without phoneme labels: {out['emerges_without_labels']}.**", "",
         "| Representation | Height r (p) | Backness r (p) | Place r (p) |", "|---|---|---|---|"]
    for name, res in out["reps"].items():
        cells = []
        for a in AXES:
            v = res[a]
            extra = f", Holm {v['p_holm']:.4f}{' ✓' if v['laid_out'] else ''}" if "p_holm" in v else ""
            cells.append(f"{v['r']:+.2f} ({v['p']:.4f}{extra})")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "Log-frequency-only baseline r: " + ", ".join(f"{a} {v:+.2f}" for a, v in out["frequency_baseline"].items()),
          "", "Lag sweep, `input` (labels shifted; r): ", "", "| Lag (ms) | Height | Backness | Place |", "|---|---|---|---|"]
    for lag, v in out["lag_sweep"].items():
        L.append(f"| {lag} | {v['height']:+.2f} | {v['backness']:+.2f} | {v['place']:+.2f} |")
    (OUT / "mouth_map.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    figure(out)


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [("input", "Raw arrays (no training)"), ("B_ssl_s42", "Encoder trained without phoneme labels (B AR)"),
            ("A_ssl_s42", "Encoder trained on phoneme labels (A)")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1.6]})
    vow, con = out["phonemes"]["vowels"], out["phonemes"]["consonants"]
    th, tb, tp = (np.array(out["targets"][a]) for a in ("height", "backness", "place"))
    for j, (rep, title) in enumerate(show):
        r = out["reps"][rep]
        ax = axs[0, j]
        ph = np.clip(np.array(r["height"]["pred"]), -1.2, 7.2)      # display only: off-chart predictions sit at the edge
        pb = np.clip(np.array(r["backness"]["pred"]), -1.0, 5.0)
        ax.scatter(tb, th, s=18, c="#b0b0b0", zorder=1)
        for x0, y0, x1, y1, n in zip(tb, th, pb, ph, vow):
            ax.plot([x0, x1], [y0, y1], c="#d0d0d0", lw=0.8, zorder=0)
            ax.text(x1, y1, n, ha="center", va="center", fontsize=10, color="#1f4e9c", weight="bold", zorder=2)
        ax.set_xlim(-1.2, 5.2); ax.set_ylim(7.5, -1.5)
        ax.set_xlabel("front  ←  tongue backness  →  back"); ax.set_ylabel("open  ←  tongue height  →  close")
        ax.set_title(f"{title}\nvowels: height r {r['height']['r']:+.2f}, backness r {r['backness']['r']:+.2f}",
                     fontsize=10)
        ax = axs[1, j]
        pp = np.clip(np.array(r["place"]["pred"]), -1.5, 8.5)
        jit = np.linspace(-0.35, 0.35, len(con))
        ax.plot([-0.5, 7.5], [-0.5, 7.5], c="#d0d0d0", lw=1)
        for x, yv, n in zip(tp + jit, pp, con):
            ax.text(x, yv, n, ha="center", va="center", fontsize=9, color="#9c3a1f", weight="bold")
        ax.set_xlim(-0.8, 7.8); ax.set_ylim(-2, 9)
        ax.set_xticks(range(8)); ax.set_xticklabels(["lips", "lip-teeth", "teeth", "ridge", "post-ridge", "palate",
                                                     "velum", "glottis"], fontsize=7)
        ax.set_ylabel("predicted place"); ax.set_title(f"consonants: place r {r['place']['r']:+.2f}", fontsize=10)
    fig.suptitle("Each phoneme placed by a map fitted without it (grey dots: true vowel-chart position; "
                 "predictions off the chart are drawn at its edge)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "mouth_map.png", dpi=150)


if __name__ == "__main__":
    main()
