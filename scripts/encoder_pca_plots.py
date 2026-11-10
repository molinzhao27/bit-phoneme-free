#!/usr/bin/env python
"""PCA of the frozen encoders' frame features on the T15 val split, raw and after each LEACE eraser (user, 2026-10-30:
"can we look at some PCAs?"). Takes the file ops/pca/dump_val_features.py writes on the GPU host and draws:

  frames_pc1_pc2.png  frames in each encoder's top two PCs, before and after LEACE (same axes)
  phoneme_map.png     the 39 phoneme means in the top two PCs of those means (weighted by frames), before and after
                      LEACE (same axes)
  variance.png        cumulative variance by PC, and how much of each top PC phonemes, session and trial explain
  pca3d.json          the top three PCs for the interactive 3D page
  summary.json        those numbers, how well each encoder's features linearly predict another's, and how much of what
                      LEACE removes the frame's own phoneme and the phonemes around it explain

Descriptive only, one seed per encoder. PCA is fit on all val frames of each encoder. Variance shares are the between-
group share of the total: phonemes on labelled frames, session (day x block) and trial on all frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e1", "#fcfcfb"
GROUP = {"Vowel": "#2a78d6", "Consonant": "#eb6834", "Silence": "#1baf7a", "Outside the alignment": "#b9b8b2"}
ENCODER = {"phoneme": "#e87ba4", "ar": "#008300", "diff": "#6250d6"}
TITLE = {"phoneme": "Arm A (trained on phonemes)", "ar": "Arm B, AR", "diff": "Arm B, diffusion"}
RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
TOP = 20


def pca(x: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, eigenvalues (descending) and eigenvectors (columns) of the (weighted) covariance of x's rows."""
    w = np.full(len(x), 1 / len(x)) if weights is None else weights / weights.sum()
    mean = w @ x
    c = (x - mean) * np.sqrt(w)[:, None]
    values, vectors = np.linalg.eigh(c.T @ c)
    return mean, values[::-1], vectors[:, ::-1]


def between_share(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Share of each column's variance explained by the group means."""
    g = np.unique(groups, return_inverse=True)[1]
    n = np.bincount(g).astype(float)
    x = x - x.mean(0)
    sums = np.zeros((n.size, x.shape[1]))
    np.add.at(sums, g, x)
    return (sums ** 2 / n[:, None]).sum(0) / (x ** 2).sum(0)


def trace_share(x: np.ndarray, groups: np.ndarray) -> float:
    w = ((x - x.mean(0)) ** 2).sum(0)
    return float((between_share(x, groups) * w).sum() / w.sum())


def linear_r2(a: np.ndarray, b: np.ndarray, train: np.ndarray, ridge: float = 1e-3) -> float:
    """Variance-weighted R2 of predicting b from a, fit on `train` frames, scored on the others."""
    ma, mb = a[train].mean(0), b[train].mean(0)
    p, q = a[train] - ma, b[train] - mb
    c = p.T @ p
    w = np.linalg.solve(c + ridge * np.trace(c) / len(c) * np.eye(len(c)), p.T @ q)
    test = ~train
    return float(1 - ((b[test] - mb - (a[test] - ma) @ w) ** 2).sum() / ((b[test] - b[test].mean(0)) ** 2).sum())


def phoneme_context(y: np.ndarray, trial: np.ndarray, lags: range) -> np.ndarray:
    """One-hot phoneme classes of the frames at each lag in the same trial, [frames, 40 * len(lags)]; zero where a frame
    has no label or no such neighbour."""
    out = np.zeros((len(y), 40 * len(lags)), np.float32)
    for k, lag in enumerate(lags):
        i = np.arange(len(y)) + lag
        ok = (i >= 0) & (i < len(y))
        ok[ok] = (trial[i[ok]] == trial[ok]) & (y[i[ok]] >= 0)
        out[np.where(ok)[0], 40 * k + y[i[ok]]] = 1
    return out


def leace_removal(x: np.ndarray, erased: np.ndarray, y: np.ndarray, trial: np.ndarray, train: np.ndarray) -> dict:
    """What LEACE takes out of the val frames: its size against the feature variance, and how much of it the frame's own
    phoneme, then the phonemes within 500 ms, explain linearly (fit on `train` frames, scored on the others)."""
    removed = x - erased
    out = {"removed_over_variance": float((removed ** 2).sum(1).mean() / ((x - x.mean(0)) ** 2).sum(1).mean())}
    for key, lags in (("own_phoneme", range(0, 1)), ("phonemes_within_500ms", range(-5, 6))):
        out[key] = linear_r2(phoneme_context(y, trial, lags).astype(np.float64), removed, train, ridge=1e-6)
    return out


def place_labels(points: np.ndarray, lim: np.ndarray, labels: list[str], size=(3.3, 2.7)) -> list[tuple[int, int]]:
    """A point-label offset (points) per phoneme that avoids the labels placed so far, most crowded phonemes first."""
    xy = (points + lim) / (2 * lim) * np.array(size)  # inches in the panel
    width = np.array([0.07 * len(s) + 0.03 for s in labels])
    offsets = [(3, 3), (3, -9), (-4, 3), (-4, -9), (3, -3), (-4, -3), (0, 6), (0, -12)]
    order = np.argsort((np.linalg.norm(xy[:, None] - xy[None], axis=2) < 0.3).sum(1))[::-1]
    boxes, chosen = [], {}
    for i in order:
        best, cost = offsets[0], np.inf
        for o in offsets:
            x0 = xy[i, 0] + o[0] / 72 - (width[i] if o[0] < 0 else 0)
            y0 = xy[i, 1] + o[1] / 72
            box = (x0, y0, x0 + width[i], y0 + 0.11)
            c = sum(max(0, min(box[2], b[2]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[1], b[1])) for b in boxes)
            c += sum(1e-2 for p in xy if box[0] < p[0] < box[2] and box[1] < p[1] < box[3])
            if c < cost:
                best, cost, kept = o, c, box
        boxes.append(kept)
        chosen[i] = best
    return [chosen[i] for i in range(len(labels))]


def style(ax, grid: bool = True):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if grid:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def legend_panel(ax, entries, note: str):
    ax.axis("off")
    ax.legend(handles=entries, loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    ax.text(0.03, 0.42, note, transform=ax.transAxes, fontsize=9, color=MUTED, va="top", wrap=True, linespacing=1.4)


def group_handles():
    return [Line2D([], [], marker="o", linestyle="", markersize=6, color=c, label=k) for k, c in GROUP.items()]


def frame_scatter(conds: dict, groups: np.ndarray, out: Path, seed: int = 0):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), facecolor=SURFACE)
    keep = np.random.default_rng(seed).permutation(len(groups))[:9000]
    colors = np.array([GROUP[g] for g in groups[keep]])
    for col, name in enumerate(("phoneme", "ar", "diff")):
        x = conds[name]["raw"]
        mean, values, vectors = pca(x)
        share = 100 * values[:2] / values.sum()
        p = (x[keep] - mean) @ vectors[:, :2]
        lim = np.percentile(np.abs(p), 99.8, axis=0) * 1.1
        rows = [("raw", 0)] + ([("leace", 1)] if "leace" in conds[name] else [])
        for key, row in rows:
            ax = axes[row, col]
            q = (conds[name][key][keep] - mean) @ vectors[:, :2]
            ax.scatter(q[:, 0], q[:, 1], s=3, c=colors, linewidths=0, alpha=0.55, rasterized=True)
            ax.set_xlim(-lim[0], lim[0])
            ax.set_ylim(-lim[1], lim[1])
            style(ax)
            ax.set_title(f"{TITLE[name]}" + ("" if key == "raw" else ", after LEACE"), fontsize=11, color=INK, loc="left")
            ax.set_xlabel(f"PC1 ({share[0]:.1f}% of variance)", fontsize=9, color=MUTED)
            ax.set_ylabel(f"PC2 ({share[1]:.1f}%)", fontsize=9, color=MUTED)
    legend_panel(axes[1, 0], group_handles(), "9,000 random val frames.\nEach bottom panel uses the axes of the panel\nabove it, so it shows what LEACE moved.\nArm A has no eraser.")
    fig.suptitle("Encoder frames in their top two PCs", fontsize=14, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def phoneme_map(conds: dict, y: np.ndarray, names: list[str], out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4), facecolor=SURFACE)

    frames = np.bincount(y[y >= 0], minlength=40)[:39].astype(float)

    def means(x):
        return np.stack([x[y == c].mean(0) for c in range(39)])

    for col, name in enumerate(("phoneme", "ar", "diff")):
        m = means(conds[name]["raw"])
        mean, values, vectors = pca(m, frames)
        share = 100 * values[:2] / values.sum()
        p = (m - mean) @ vectors[:, :2]
        lim = np.abs(p).max(0) * 1.2
        offsets = place_labels(p, lim, names)
        for key, row in (("raw", 0), ("leace", 1)):
            if key not in conds[name]:
                continue
            ax = axes[row, col]
            q = (means(conds[name][key]) - mean) @ vectors[:, :2]
            for (a, b), label, offset in zip(q, names, offsets):
                c = GROUP["Vowel" if label in VOWELS else "Consonant"]
                ax.scatter(a, b, s=16, color=c, linewidths=0)
                if key == "raw":
                    ax.annotate(label, (a, b), xytext=offset, textcoords="offset points", fontsize=7.5, color=INK,
                                ha="right" if offset[0] < 0 else "left")
            ax.set_xlim(-lim[0], lim[0])
            ax.set_ylim(-lim[1], lim[1])
            style(ax)
            ax.set_title(f"{TITLE[name]}" + ("" if key == "raw" else ", after LEACE"), fontsize=11, color=INK, loc="left")
            ax.set_xlabel(f"PC1 of the means ({share[0]:.1f}%)", fontsize=9, color=MUTED)
            ax.set_ylabel(f"PC2 ({share[1]:.1f}%)", fontsize=9, color=MUTED)
    handles = [h for h in group_handles()[:2]]
    legend_panel(axes[1, 0], handles, "Each point is one phoneme's mean feature vector\nover the val frames. PCs are of those means,\nweighted by frames; % = between-phoneme variance.\nBottom panels use the axes above them: LEACE,\nfit on train frames, collapses the means on val.\nArm A has no eraser.")
    fig.suptitle("Phoneme means in their own top two PCs", fontsize=14, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def variance_figure(rows: dict, out: Path):
    fig = plt.figure(figsize=(12.6, 7.6), facecolor=SURFACE)
    grid = fig.add_gridspec(len(rows), 2, width_ratios=[1, 1.35], hspace=0.55, wspace=0.17)
    ax = fig.add_subplot(grid[:, 0])
    for label, r in rows.items():
        cum = 100 * np.cumsum(r["values"]) / r["values"].sum()
        ax.plot(np.arange(1, len(cum) + 1), cum, color=ENCODER[r["encoder"]], linewidth=2,
                linestyle="--" if r["erased"] else "-", label=label)
    ax.set_xscale("log")
    ax.set_xlim(1, 384)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 10, 100, 384], ["1", "10", "100", "384"])
    ax.set_xlabel("Number of PCs", fontsize=9, color=MUTED)
    ax.set_ylabel("Cumulative % of variance", fontsize=9, color=MUTED)
    ax.set_title("Arm A is low-dimensional; the B encoders aren't", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", RAMP)
    for i, (label, r) in enumerate(rows.items()):
        h = fig.add_subplot(grid[i, 1])
        im = h.imshow(100 * np.stack([r["eta"][k][:TOP] for k in ("phoneme", "session", "trial")]), cmap=cmap, vmin=0,
                      vmax=50, aspect="auto", interpolation="nearest")
        h.set_yticks(range(3), ["Phoneme", "Session", "Trial"], fontsize=8, color=INK)
        h.set_xticks(range(0, TOP, 2), range(1, TOP + 1, 2), fontsize=7, color=MUTED)
        h.tick_params(length=0)
        for s in h.spines.values():
            s.set_visible(False)
        h.set_xticks(np.arange(-.5, TOP), minor=True)
        h.set_yticks(np.arange(-.5, 3), minor=True)
        h.grid(which="minor", color=SURFACE, linewidth=1.5)
        h.tick_params(which="minor", length=0)
        h.set_title(label, fontsize=10, color=INK, loc="left")
    h.set_xlabel("PC number", fontsize=9, color=MUTED)
    bar = fig.colorbar(im, ax=fig.axes[1:], shrink=0.5, pad=0.02)
    bar.set_label("% of that PC's variance", fontsize=9, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    bar.outline.set_visible(False)
    fig.suptitle("How much variance each PC holds, and what explains it", fontsize=14, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def web_data(conds: dict, y: np.ndarray, frame: np.ndarray, names: list[str], summary: dict, out: Path, n: int = 8000):
    """Top three PCs for the 3D page: `n` random frames and the phoneme means, each encoder on its own scale, with the
    after-LEACE points on the axes fit before erasure."""
    keep = np.random.default_rng(0).permutation(len(y))[:n]
    weights = np.bincount(y[y >= 0], minlength=40)[:39].astype(float)

    def means(x):
        return np.stack([x[y == c].mean(0) for c in range(39)])

    data = {"phonemes": names + ["SIL"], "y": y[keep].tolist(), "seconds": np.round(frame[keep] / 10, 1).tolist(),
            "frames_total": len(y), "encoders": {}}
    for name, c in conds.items():
        mean, values, vectors = pca(c["raw"])
        scale = float(np.percentile(np.abs((c["raw"] - mean) @ vectors[:, :3]), 99.8))
        fit = means(c["raw"])
        m_mean, m_values, m_vectors = pca(fit, weights)
        m_scale = float(np.abs((fit - m_mean) @ m_vectors[:, :3]).max())
        data["encoders"][name] = {
            "share": np.round(100 * values[:3] / values.sum(), 1).tolist(), "scale": round(scale, 1),
            "mean_share": np.round(100 * m_values[:3] / m_values.sum(), 1).tolist(), "mean_scale": round(m_scale, 1),
            "frames": {k: np.round((x[keep] - mean) @ vectors[:, :3] / scale, 3).ravel().tolist() for k, x in c.items()},
            "means": {k: np.round((means(x) - m_mean) @ m_vectors[:, :3] / m_scale, 3).ravel().tolist() for k, x in c.items()}}
    data["table"] = [{"label": k, "pcs50": v["pcs_for"]["50%"], "phoneme": round(100 * v["variance_share"]["phoneme"], 1),
                      "session": round(100 * v["variance_share"]["session"], 1),
                      "trial": round(100 * v["variance_share"]["trial"], 1)}
                     for k, v in summary.items() if "total_variance" in v]
    out.write_text(json.dumps(data, separators=(",", ":")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", type=Path, help="val_features.npz from ops/pca/dump_val_features.py")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "pca")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.features)
    y, trial = z["y"].astype(int), z["trial"].astype(int)
    session = (z["day"] * 100 + z["block"])[trial]
    names = json.loads((ROOT / "external" / "bit" / "vocab.json").read_text())[1:40]
    conds = {k: {"raw": z[f"x_{k}"].astype(np.float64)} for k in ("phoneme", "ar", "diff")}
    for k in ("ar", "diff"):
        conds[k]["leace"] = conds[k]["raw"] @ z[f"A_{k}"].T + z[f"b_{k}"]
    labelled = y >= 0
    groups = np.where(y < 0, "Outside the alignment", np.where(y == 39, "Silence", np.where(
        np.isin(y, [i for i, n in enumerate(names) if n in VOWELS]), "Vowel", "Consonant")))
    frame_scatter(conds, groups, args.out / "frames_pc1_pc2.png")
    phoneme_map(conds, y, names, args.out / "phoneme_map.png")

    rows, summary = {}, {}
    for label, encoder, key in (("Arm A", "phoneme", "raw"), ("Arm B, AR", "ar", "raw"), ("Arm B, diffusion", "diff", "raw"),
                                ("Arm B, AR, after LEACE", "ar", "leace"), ("Arm B, diffusion, after LEACE", "diff", "leace")):
        x = conds[encoder][key]
        mean, values, vectors = pca(x)
        values = np.clip(values, 0, None)
        pcs = (x - mean) @ vectors[:, :TOP]
        eta = {"phoneme": between_share(pcs[labelled], y[labelled]), "session": between_share(pcs, session),
               "trial": between_share(pcs, trial)}
        rows[label] = {"encoder": encoder, "erased": key == "leace", "values": values, "eta": eta}
        cum = np.cumsum(values) / values.sum()
        summary[label] = {
            "total_variance": float(values.sum()),
            "pcs_for": {f"{q}%": int(np.searchsorted(cum, q / 100) + 1) for q in (50, 80, 90, 95)},
            "participation_ratio": float(values.sum() ** 2 / (values ** 2).sum()),
            "rank": int((values > 1e-10 * values[0]).sum()),
            "variance_share": {"phoneme": trace_share(x[labelled], y[labelled]), "session": trace_share(x, session),
                               "trial": trace_share(x, trial)},
            "top_pcs": {"variance": (values[:TOP] / values.sum()).tolist()} | {k: v.tolist() for k, v in eta.items()}}
    variance_figure(rows, args.out / "variance.png")

    half = np.isin(trial, np.random.default_rng(0).permutation(trial.max() + 1)[: (trial.max() + 1) // 2])
    summary["linear_r2"] = {f"{b} from {a}": linear_r2(conds[a]["raw"], conds[b]["raw"], half)
                            for a in conds for b in conds if a != b}
    summary["leace_removal"] = {k: leace_removal(conds[k]["raw"], conds[k]["leace"], y, trial, half) for k in ("ar", "diff")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    web_data(conds, y, z["frame"].astype(int), names, summary, args.out / "pca3d.json")
    print(json.dumps({k: {m: v[m] for m in ("total_variance", "pcs_for", "participation_ratio", "rank", "variance_share")}
                      for k, v in summary.items() if "total_variance" in v}, indent=0)[:1800])
    print(summary["linear_r2"])
    print(summary["leace_removal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
