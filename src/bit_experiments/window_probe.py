"""Window-level phoneme probes on temporally smoothed input features (docs/TEMPORAL_SMOOTHING.md §2): how much phoneme
identity survives the smoothing. Smoothing removes timing and order inside a window, but not necessarily the "bag of
phonemes" the window holds; these probes measure what is left.

- **Windows:** exactly the training transform's (temporal_smoothing: same entry, seed and per-trial phase), so the
  probe sees the samples the encoder gets.
- **Labels:** phoneme_frames' segment labels (CTC forced alignment with arm A's model; 100 ms frames, 40 classes =
  39 phonemes + SIL), spread to their 5 bins. They are used for nothing else (DESIGN.md §5).
- **Targets per window** (windows with at least `min_labelled` of their bins labelled):
  - `dominant`: the class covering most of the window's bins (ties: the lower class id). 40-way.
  - `bag`: every class covering at least `bag_min_bins` bins of the window. 40 binary labels.
- **Features** (context k windows on each side, zeros beyond the trial):
  - `smoothed`: the window samples z[j-k .. j+k], (2k + 1) x C: what the encoder gets.
  - `unsmoothed`: the same, plus window j at 100 ms resolution (the means of its consecutive 5-bin groups, the
    resolution of the labels and of BIT's tokens), (2k + 1 + W/5) x C. It contains `smoothed`, so a probe on it does at
    least as well up to estimation noise; the difference is what the timing inside the window carried.
- **Probes:** `dominant` uses probes.fit_linear_probe (multinomial logistic, L2 by val log-loss) and
  probes.fit_mlp_probe (one hidden layer of 256), scored by probes.score_probe (accuracy, balanced accuracy,
  information in bits, the majority-class rate, trial-cluster bootstrap CIs). `bag` uses the same two shapes with
  independent sigmoids (`fit_multilabel`; the linear one by L-BFGS with L2 by val BCE), scored by the macro ROC AUC (chance 0.5) and the information in bits per
  window summed over classes against each class's train prevalence (chance 0), with a trial-cluster bootstrap CI.

Python 3.10-compatible; numpy and torch (probes), no BIT imports.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from bit_experiments import probes
from bit_experiments import temporal_smoothing as ts

N_CLASSES = 40   # phoneme_frames.N_CLASSES: vocab ids 1..40 -> classes 0..39
PATCH = 5        # bins per 100 ms frame (phoneme_frames.PATCH)
LOG2 = float(np.log(2))


# ---------------------------------------------------------------- targets and features

def bin_labels(frame_labels: np.ndarray, n_bins: int, patch: int = PATCH) -> np.ndarray:
    """Frame labels (vocab id, -1) -> one per bin."""
    frame_labels = np.asarray(frame_labels)
    if len(frame_labels) != -(-n_bins // patch):
        raise ValueError(f"{len(frame_labels)} frame labels for {n_bins} bins (expected {-(-n_bins // patch)})")
    return np.repeat(frame_labels, patch)[:n_bins]


def window_targets(bin_lab: np.ndarray, edges: np.ndarray, min_labelled: float = 0.5,
                   bag_min_bins: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dominant class [J] (-1 = none), bag [J, 40] bool, usable [J] bool) per window."""
    j = len(edges) - 1
    dominant, bag, ok = np.full(j, -1, np.int64), np.zeros((j, N_CLASSES), bool), np.zeros(j, bool)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        lab = bin_lab[a:b]
        lab = lab[lab >= 0]
        if len(lab) == 0 or len(lab) < min_labelled * (b - a):
            continue
        counts = np.bincount(lab - 1, minlength=N_CLASSES)
        dominant[i], bag[i], ok[i] = int(np.argmax(counts)), counts >= bag_min_bins, True
    return dominant, bag, ok


def context_features(z: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """[len(idx), (2k + 1) * C]: z[j - k .. j + k] for each window j in idx, zeros beyond the trial."""
    zp = np.pad(np.asarray(z, np.float32), ((k, k), (0, 0)))
    return np.stack([zp[j:j + 2 * k + 1].reshape(-1) for j in idx]) if len(idx) else \
        np.zeros((0, (2 * k + 1) * z.shape[1]), np.float32)


def fine_window(x: np.ndarray, a: int, b: int, n_groups: int, patch: int = PATCH) -> np.ndarray:
    """[n_groups, C]: the means of the window's consecutive `patch`-bin groups from its first bin (zeros where a
    partial window has fewer)."""
    out = np.zeros((n_groups, x.shape[1]), np.float32)
    seg = np.asarray(x[a:b], np.float64)
    for g in range(min(n_groups, -(-len(seg) // patch))):
        out[g] = seg[g * patch:(g + 1) * patch].mean(0)
    return out


def nested_features(x: np.ndarray, z: np.ndarray, edges: np.ndarray, idx: np.ndarray, k: int, w: int,
                    patch: int = PATCH) -> np.ndarray:
    """[len(idx), (2k + 1 + ceil(w / patch)) * C]: `smoothed`'s context, then window j at `patch`-bin resolution."""
    n_groups = -(-w // patch)
    ctx = context_features(z, idx, k)
    fine = [fine_window(x, int(edges[j]), int(edges[j + 1]), n_groups, patch).reshape(-1) for j in idx]
    fine = np.stack(fine) if fine else np.zeros((0, n_groups * x.shape[1]), np.float32)
    return np.concatenate([ctx, fine], axis=1)


def build_split(recs: list[dict], frame_labels: list[np.ndarray], e: dict, seed: int, context: int = 2,
                keep_prob: float = 1.0, rng: np.random.Generator | None = None, unsmoothed: bool = True,
                min_labelled: float = 0.5, bag_min_bins: int = 3) -> dict:
    """Usable windows of one split (a seeded subsample with keep_prob < 1): features, targets, trial ids, counts."""
    if len(frame_labels) != len(recs):
        raise ValueError(f"{len(frame_labels)} label rows for {len(recs)} trials")
    rng = rng or np.random.default_rng(0)
    w = ts.window_bins(e)
    xs, xu, dom, bags, trials = [], [], [], [], []
    n_win = n_ok = 0
    for t, (rec, fl) in enumerate(zip(recs, frame_labels)):
        x = rec["spikes"]
        o = ts.phase_of(e, seed, ts.trial_key(rec))
        z = ts.smooth(x, w, o, e["filter"], hold=1)
        edges = ts.window_edges(len(x), w, o)
        d, b, ok = window_targets(bin_labels(fl, len(x)), edges, min_labelled, bag_min_bins)
        n_win, n_ok = n_win + len(ok), n_ok + int(ok.sum())
        idx = np.flatnonzero(ok & (rng.random(len(ok)) < keep_prob))
        if not len(idx):
            continue
        xs.append(context_features(z, idx, context))
        if unsmoothed:
            xu.append(nested_features(x, z, edges, idx, context, w))
        dom.append(d[idx])
        bags.append(b[idx])
        trials.append(np.full(len(idx), t))
    c = recs[0]["spikes"].shape[1] if recs else 0
    cat = lambda v, width: np.concatenate(v) if v else np.zeros((0, width), np.float32)  # noqa: E731
    out = {"smoothed": cat(xs, (2 * context + 1) * c), "dominant": np.concatenate(dom) if dom else np.zeros(0, int),
           "bag": cat(bags, N_CLASSES).astype(bool), "trial": np.concatenate(trials) if trials else np.zeros(0, int),
           "n_windows": n_win, "n_usable": n_ok}
    if unsmoothed:
        out["unsmoothed"] = cat(xu, (2 * context + 1 + -(-w // PATCH)) * c)
    return out


# ---------------------------------------------------------------- multi-label (bag) probes

def _fit_lbfgs_multilabel(x: torch.Tensor, y: torch.Tensor, l2: float, max_iter: int) -> torch.Tensor:
    """Independent logistic regressions, as probes._fit_lbfgs: L2 on the weights, BCE summed over classes and averaged
    over windows (the scale of the dominant probe's CE). The bias starts at each class's train log-odds."""
    w = torch.zeros(x.shape[1] + 1, y.shape[1], dtype=x.dtype, device=x.device)
    prev = y.mean(0).clamp(1e-4, 1 - 1e-4)
    w[-1] = torch.log(prev / (1 - prev))
    w.requires_grad_(True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        bce = F.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], y, reduction="none").sum(1).mean()
        loss = bce + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def fit_multilabel(x_train, y_train, x_val, y_val, hidden: int = 0, epochs: int = 30, batch_size: int = 4096,
                   lr: float = 1e-3, patience: int = 3, seed: int = 0, device="cpu",
                   l2_grid=(1e-5, 1e-4, 1e-3, 1e-2), max_iter: int = 300) -> dict:
    """Independent sigmoids. Linear (hidden 0): logistic regressions by L-BFGS, the L2 weight chosen by val BCE, as the
    dominant probe's (Adam for 30 epochs from a zero bias had not reached the prior on the 2026-10-28 run: -13 to -17
    bits). One hidden ReLU layer: Adam, early stopping on val BCE; seeded."""
    xt, xv = (torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device) for a in (x_train, x_val))
    yt, yv = (torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device) for a in (y_train, y_val))
    mean, sd = xt.mean(0), xt.std(0).clamp_min(1e-6)
    xt, xv = (xt - mean) / sd, (xv - mean) / sd
    prev = np.asarray(y_train, float).mean(0)
    if not hidden:
        best, grid = None, []
        for l2 in l2_grid:
            w = _fit_lbfgs_multilabel(xt, yt, l2, max_iter)
            loss = float(F.binary_cross_entropy_with_logits(xv @ w[:-1] + w[-1], yv))
            grid.append({"l2": l2, "val_bce": loss})
            if best is None or loss < best[0]:
                best = (loss, l2, w)
        net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], yt.shape[1])).to(device)
        with torch.no_grad():
            net[0].weight.copy_(best[2][:-1].T)
            net[0].bias.copy_(best[2][-1])
        return {"kind": "linear", "mean": mean, "sd": sd, "net": net.eval(), "val_bce": best[0], "l2": best[1],
                "grid": grid, "epochs": None, "prevalence": prev}
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], hidden), torch.nn.ReLU(),
                                  torch.nn.Linear(hidden, yt.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, state, bad, n_epochs = float("inf"), None, 0, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), generator=g).split(batch_size):
            idx = idx.to(device)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx]).backward()
            opt.step()
        n_epochs += 1
        net.eval()
        with torch.no_grad():
            loss = float(F.binary_cross_entropy_with_logits(net(xv), yv))
        if loss < best - 1e-5:
            best, state, bad = loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return {"kind": "mlp", "mean": mean, "sd": sd, "net": net.eval(), "val_bce": best, "epochs": n_epochs,
            "prevalence": prev}


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC AUC (Mann-Whitney, ties averaged); nan without both labels."""
    label = np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if not n1 or not n0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def multilabel_logits(probe: dict, x) -> np.ndarray:
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=probe["mean"].device)
    return probe["net"]((x - probe["mean"]) / probe["sd"]).float().cpu().numpy()


def score_multilabel(probe: dict, x, y, trials=None, n_boot: int = 1000, seed: int = 0) -> dict:
    y = np.asarray(y, bool)
    logit = multilabel_logits(probe, x)
    p = 1 / (1 + np.exp(-logit))
    eps = 1e-7
    prev = np.clip(probe["prevalence"], eps, 1 - eps)
    nll = -(y * np.log(np.clip(p, eps, 1)) + ~y * np.log(np.clip(1 - p, eps, 1)))
    prior = -(y * np.log(prev) + ~y * np.log(1 - prev))
    gain = (prior - nll).sum(1) / LOG2  # bits per window, summed over classes
    aucs = np.array([auc(logit[:, c], y[:, c]) for c in range(y.shape[1])])
    res = {"n_windows": int(len(y)), "macro_auc": float(np.nanmean(aucs)),
           "n_classes_scored": int(np.isfinite(aucs).sum()), "info_bits": float(gain.mean()),
           "mean_bag_size": float(y.sum(1).mean()), "prior_bits": float(prior.sum(1).mean() / LOG2)}
    if trials is not None and n_boot:
        ids, inv = np.unique(np.asarray(trials), return_inverse=True)
        per = np.stack([np.bincount(inv, weights=gain, minlength=len(ids)), np.bincount(inv, minlength=len(ids))])
        rng = np.random.default_rng(seed)
        boot = [s[0] / s[1] for s in (per[:, rng.integers(0, len(ids), len(ids))].sum(1) for _ in range(n_boot))]
        res["info_bits_ci"] = np.percentile(boot, [2.5, 97.5]).tolist()
        res["n_trials"] = int(len(ids))
    return res


# ---------------------------------------------------------------- one entry, all probes

def run_probes(data: dict, seed: int = 0, device="cpu", n_boot: int = 1000, l2_grid=(1e-5, 1e-4, 1e-3, 1e-2),
               max_iter: int = 300, hidden: int = 256) -> dict:
    """data[split] from build_split (train, val, test). Returns {target: {features: {probe: scores}}, baselines}."""
    tr, va, te = data["train"], data["val"], data["test"]
    feats = [f for f in ("smoothed", "unsmoothed") if f in tr]
    out = {"dominant": {}, "bag": {}}
    prior = np.bincount(tr["dominant"], minlength=N_CLASSES) / max(1, len(tr["dominant"]))
    out["dominant"]["baselines"] = {
        "chance": 1 / N_CLASSES,
        "majority": float((te["dominant"] == int(np.argmax(prior))).mean()) if len(te["dominant"]) else float("nan"),
        "majority_class": int(np.argmax(prior)),
        "test_majority_rate": float(np.bincount(te["dominant"], minlength=N_CLASSES).max()
                                    / max(1, len(te["dominant"])))}
    out["bag"]["baselines"] = {"chance_auc": 0.5, "chance_bits": 0.0,
                               "mean_bag_size_test": float(te["bag"].sum(1).mean()) if len(te["bag"]) else float("nan")}
    for f in feats:
        lin = probes.fit_linear_probe(tr[f], tr["dominant"], va[f], va["dominant"], N_CLASSES, l2_grid, max_iter,
                                      device=device)
        mlp = probes.fit_mlp_probe(tr[f], tr["dominant"], va[f], va["dominant"], N_CLASSES, hidden=hidden, seed=seed,
                                   device=device)
        out["dominant"][f] = {
            "dim": int(tr[f].shape[1]),
            "linear": probes.score_probe(lin, te[f], te["dominant"], te["trial"], n_boot, seed) | probes.strip(lin),
            "mlp": probes.score_probe(mlp, te[f], te["dominant"], te["trial"], n_boot, seed) | probes.strip(mlp)}
        out["bag"][f] = {"dim": int(tr[f].shape[1])}
        for name, h in (("linear", 0), ("mlp", hidden)):
            p = fit_multilabel(tr[f], tr["bag"], va[f], va["bag"], hidden=h, seed=seed, device=device,
                               l2_grid=l2_grid, max_iter=max_iter)
            out["bag"][f][name] = score_multilabel(p, te[f], te["bag"], te["trial"], n_boot, seed) | {
                k: p[k] for k in ("val_bce", "epochs", "l2", "grid") if k in p}
    return out
