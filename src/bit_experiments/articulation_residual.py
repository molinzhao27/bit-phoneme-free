"""The articulation residual: the T15 input with what the phonemes around each moment predict about it taken out
(docs/ARTICULATION_RESIDUAL.md). Tier 2, the phoneme-erasure arm: practice for decoding a signal without an
articulation code.

Phonemes spell the sentence, so no signal keeps the sentence and loses every trace of its phonemes. This removes the
time-locked code instead: whatever the phonemes within ±1 s of a 20 ms bin predict about it.

- **Encoding model:** per bin and feature, a Gaussian mean and log-variance from the trial's patch labels
  (phoneme_frames' segment labels, one per 5-bin patch: 40 classes + unlabelled) within ±`radius` patches, optional
  extra per-patch predictors (a reader's posteriors, in later rounds) and the trial's session (FiLM). Dilated 1-D convs
  over the patches; hidden states are zeroed outside the trial, so a bin's prediction depends on exactly those patches
  and on nothing else in the batch.
- **Residual:** (x - mean) / sd. When the model is right, each feature's mean and variance in the residual don't depend
  on those phonemes, whatever reads them. Without the variance step, spike noise that grows with the firing rate would
  still carry the phonemes.
- **Cross-fitting:** train trials are split into folds by sentence. A train trial's residual comes from the model fitted
  without its fold; val and test use the mean of the fold models. Otherwise train residuals would be cleaner than test
  ones, and a reader trained on them would learn nothing and pass falsely.
- **Readers:** linear, or a conv stack, over the bins within ±`radius` of a patch's centre bin, predicting the patch's
  class; scored by probes.score_logp (accuracy, majority-class rate, bits per patch, trial-bootstrap CIs).
- **Rounds:** if fresh readers still beat chance on a residual, the next round's model also gets cross-fitted reader
  posteriors as predictors, so it removes what a reader finds there.

Python 3.10-compatible; torch and numpy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bit_experiments import linguistic as li
from bit_experiments import probes

PATCH = 5               # bins per label patch (phoneme_frames.PATCH)
N_CLASSES = 40          # phonemes + SIL (phoneme_frames.N_CLASSES)
N_IN = N_CLASSES + 1    # + unlabelled


def n_patches(n_bins):
    return -(-np.asarray(n_bins) // PATCH)


@dataclass
class Signal:
    """Every trial's bins in one tensor x [N_bins, F] (float16, on the device); trial i is x[off[i]:off[i + 1]]."""
    x: torch.Tensor
    off: np.ndarray

    @property
    def n(self) -> int:
        return len(self.off) - 1

    def trial(self, i: int) -> torch.Tensor:
        return self.x[self.off[i]:self.off[i + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.off)


def class_labels(cache_labels: list[np.ndarray]) -> list[np.ndarray]:
    """phoneme_frames' vocab ids (1..40, -1 unlabelled) -> classes 0..39, -1 unlabelled."""
    return [np.where(np.asarray(v) >= 1, np.asarray(v) - 1, -1).astype(np.int64) for v in cache_labels]


def check_labels(lengths: np.ndarray, sentences: list[str], labels: list[np.ndarray], cache_sentences: list[str]) -> None:
    if len(labels) != len(lengths) or cache_sentences != sentences:
        raise ValueError("the label cache's trials or sentences differ from the data's")
    bad = [i for i, (t, v) in enumerate(zip(lengths, labels)) if len(v) != n_patches(t)]
    if bad:
        raise ValueError(f"{len(bad)} trials whose patch count differs from the label cache (first {bad[0]})")


def sentence_folds(sentences: list[str], train_mask: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold 0..k-1 of each train trial (-1 for the others); a sentence's trials share a fold."""
    uniq = sorted({s for s, t in zip(sentences, train_mask) if t})
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {uniq[j]: r % k for r, j in enumerate(perm)}
    return np.array([fold_of[s] if t else -1 for s, t in zip(sentences, train_mask)], dtype=np.int64)


def batches(idx: np.ndarray, lengths: np.ndarray, size: int, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Length-sorted batches of trial indices, in random order when rng is given."""
    order = np.asarray(idx)[np.argsort(lengths[idx], kind="stable")]
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    return [chunks[j] for j in rng.permutation(len(chunks))] if rng is not None else chunks


def bins_batch(sig: Signal, idx, device) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, P * PATCH, F] float32, zero after each trial's end, and the valid-bin mask [B, P * PATCH]."""
    lens = sig.lengths()[idx]
    width = int(n_patches(lens.max())) * PATCH
    xb = torch.zeros(len(idx), width, sig.x.shape[1], device=device)
    valid = torch.zeros(len(idx), width, dtype=torch.bool, device=device)
    for k, i in enumerate(idx):
        xb[k, :lens[k]] = sig.trial(i).float()
        valid[k, :lens[k]] = True
    return xb, valid


def patch_inputs(labels: list[np.ndarray], extra: list[np.ndarray] | None, idx, width: int,
                 device) -> tuple[torch.Tensor, torch.Tensor]:
    """One-hot classes (unlabelled = channel 40) [+ extra predictors] per patch [B, width, N_IN + E], zero outside the
    trial, and the valid-patch mask [B, width]."""
    e = 0 if extra is None else extra[idx[0]].shape[1]
    z = torch.zeros(len(idx), width, N_IN + e, device=device)
    pm = torch.zeros(len(idx), width, dtype=torch.bool, device=device)
    for k, i in enumerate(idx):
        lab = torch.as_tensor(labels[i], device=device)
        n = len(lab)
        z[k, torch.arange(n, device=device), torch.where(lab >= 0, lab, torch.full_like(lab, N_CLASSES))] = 1.0
        if e:
            z[k, :n, N_IN:] = torch.as_tensor(extra[i], dtype=torch.float32, device=device)
        pm[k, :n] = True
    return z, pm


def label_batch(labels: list[np.ndarray], idx, width: int, device) -> torch.Tensor:
    y = torch.full((len(idx), width), -1, dtype=torch.long, device=device)
    for k, i in enumerate(idx):
        y[k, :len(labels[i])] = torch.as_tensor(labels[i], device=device)
    return y


# ---------------------------------------------------------------- the encoding model

class EncodingNet(nn.Module):
    """Patch predictors -> per-bin Gaussian mean and log-variance of every feature."""

    def __init__(self, n_in: int, n_features: int, n_sessions: int, hidden: int = 256, kernel: int = 3,
                 dilations=(1, 2, 4, 3), dropout: float = 0.1, logvar_range=(-6.0, 4.0)):
        super().__init__()
        self.radius = sum((kernel - 1) // 2 * d for d in dilations)
        self.inp = nn.Conv1d(n_in, hidden, 1)
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, kernel, dilation=d, padding=(kernel - 1) // 2 * d)
                                   for d in dilations)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Embedding(n_sessions + 1, 2 * hidden)   # the last row: a session train never saw (no change)
        nn.init.zeros_(self.film.weight)
        self.out = nn.Conv1d(hidden, 2 * PATCH * n_features, 1)
        self.n_features, self.logvar_range = n_features, tuple(logvar_range)

    def forward(self, z: torch.Tensor, pmask: torch.Tensor, session: torch.Tensor):
        """z [B, P, n_in], pmask [B, P], session [B] -> mean, logvar [B, P * PATCH, F]."""
        m = pmask[:, None, :].float()
        h = self.inp(z.transpose(1, 2)) * m
        for conv in self.convs:
            h = (h + self.drop(F.gelu(conv(h)))) * m
        g, b = self.film(session).chunk(2, -1)
        h = (h * (1 + g[..., None]) + b[..., None]) * m
        o = self.out(h)
        n_b, _, n_p = o.shape
        o = o.view(n_b, 2, PATCH, self.n_features, n_p).permute(0, 1, 4, 2, 3).reshape(n_b, 2, n_p * PATCH, self.n_features)
        return o[:, 0], o[:, 1].clamp(*self.logvar_range)


def gaussian_nll(x, mean, logvar, valid) -> torch.Tensor:
    per = 0.5 * (logvar + (x - mean) ** 2 * torch.exp(-logvar))
    return (per * valid[..., None]).sum() / (valid.sum() * x.shape[-1]).clamp_min(1)


def _encoding_loss(net, sig, labels, extra, session, idx, device):
    xb, valid = bins_batch(sig, idx, device)
    z, pm = patch_inputs(labels, extra, idx, xb.shape[1] // PATCH, device)
    mean, logvar = net(z, pm, torch.as_tensor(session[idx], device=device))
    return gaussian_nll(xb, mean, logvar, valid), int(valid.sum())


def _fit(net, loss_fn, train_idx, val_idx, lengths, cfg: dict, seed: int):
    """AdamW with early stopping on the val loss (patience in epochs); the best state is loaded back."""
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    best, state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        net.train()
        total, n = 0.0, 0
        for idx in batches(train_idx, lengths, cfg["batch_trials"], rng):
            loss, _ = loss_fn(net, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total, n = total + float(loss.detach()), n + 1
        net.eval()
        with torch.no_grad():
            parts = [loss_fn(net, idx) for idx in batches(val_idx, lengths, cfg["batch_trials"])]
        val = sum(float(v) * w for v, w in parts) / max(sum(w for _, w in parts), 1)
        history.append({"epoch": epoch, "train": total / max(n, 1), "val": val})
        if val < best - 1e-4:
            best, state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(state)
    return net.eval(), history


def fit_encoding(sig: Signal, labels, extra, session: np.ndarray, n_sessions: int, train_idx, val_idx, cfg: dict,
                 seed: int, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = EncodingNet(N_IN + (0 if extra is None else extra[0].shape[1]), sig.x.shape[1], n_sessions,
                          cfg["hidden"], cfg["kernel"], cfg["dilations"], cfg["dropout"], cfg["logvar_range"]).to(device)
    loss_fn = lambda m, idx: _encoding_loss(m, sig, labels, extra, session, idx, device)  # noqa: E731
    return _fit(net, loss_fn, np.asarray(train_idx), np.asarray(val_idx), sig.lengths(), cfg, seed)


@torch.no_grad()
def predict(nets: list, sig: Signal, labels, extra, session: np.ndarray, idx, device, batch: int = 32):
    """(trial, mean [T, F], logvar [T, F]): the nets' mean prediction, cut to the trial's bins."""
    lens = sig.lengths()
    for b in batches(np.asarray(idx), lens, batch):
        xb, _ = bins_batch(sig, b, device)
        z, pm = patch_inputs(labels, extra, b, xb.shape[1] // PATCH, device)
        s = torch.as_tensor(session[b], device=device)
        outs = [net(z, pm, s) for net in nets]
        mean = torch.stack([o[0] for o in outs]).mean(0)
        logvar = torch.stack([o[1] for o in outs]).mean(0)
        for k, i in enumerate(b):
            yield int(i), mean[k, :lens[i]], logvar[k, :lens[i]]


def _groups(n_features: int) -> dict:
    g = {"all": slice(None)}
    return g | ({"tx": slice(0, 256), "sbp": slice(256, 512)} if n_features == 512 else {})


def residual_round(sig: Signal, labels, extra, session, n_sessions: int, split: np.ndarray, folds: np.ndarray,
                   cfg: dict, seed: int, device, say: Callable = print):
    """One round: a model per fold, the new signal (float16), and per split the share of variance the mean removed
    (1 - sum (x - mean)^2 / sum (x - feature mean)^2, before the division by sd)."""
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    k_folds = int(folds.max()) + 1
    nets, histories = [], []
    for k in range(k_folds):
        net, hist = fit_encoding(sig, labels, extra, session, n_sessions, train[folds[train] != k], val, cfg, seed + k,
                                 device)
        nets.append(net)
        histories.append(hist)
        say(f"encoding fold {k}: {len(hist)} epochs, best val NLL {min(h['val'] for h in hist):.4f}")
    new = torch.empty_like(sig.x)
    nf = sig.x.shape[1]
    zero = lambda: torch.zeros(nf, dtype=torch.float64, device=device)  # noqa: E731
    acc = {s: {"s1": zero(), "s2": zero(), "rr": zero(), "n": 0} for s in np.unique(split)}
    plan = [([nets[k]], train[folds[train] == k]) for k in range(k_folds)] + [(nets, np.flatnonzero(split != "train"))]
    for use, idx in plan:
        for i, mean, logvar in predict(use, sig, labels, extra, session, idx, device):
            x = sig.trial(i).float()
            new[sig.off[i]:sig.off[i + 1]] = ((x - mean) * torch.exp(-0.5 * logvar)).to(new.dtype)
            a = acc[split[i]]
            xd = x.double()
            a["s1"] += xd.sum(0)
            a["s2"] += (xd ** 2).sum(0)
            a["rr"] += ((xd - mean.double()) ** 2).sum(0)
            a["n"] += len(x)
    removed = {}
    for s, a in acc.items():
        ss = a["s2"] - a["s1"] ** 2 / max(a["n"], 1)
        removed[str(s)] = {g: float(1 - a["rr"][sl].sum() / ss[sl].sum().clamp_min(1e-12)) for g, sl in _groups(nf).items()}
    return Signal(new, sig.off), nets, {"variance_removed": removed, "encoding_history": histories}


# ---------------------------------------------------------------- readers

class Reader(nn.Module):
    """Bins within ±radius of each patch's centre bin -> class logits [B, P, N_CLASSES]."""

    def __init__(self, kind: str, n_features: int, radius: int = 25, layers=((5, 1), (5, 2), (5, 4), (5, 4), (7, 1)),
                 hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.convs = nn.ModuleList([nn.Conv1d(n_features, N_CLASSES, 2 * radius + 1, padding=radius)])
            self.out = None
        elif kind == "conv":
            if sum((k - 1) // 2 * d for k, d in layers) != radius:
                raise ValueError(f"conv layers {layers} don't span ±{radius} bins")
            chans = [n_features] + [hidden] * len(layers)
            self.convs = nn.ModuleList(nn.Conv1d(chans[j], hidden, k, dilation=d, padding=(k - 1) // 2 * d)
                                       for j, (k, d) in enumerate(layers))
            self.out = nn.Conv1d(hidden, N_CLASSES, 1)
        else:
            raise ValueError(kind)
        self.drop = nn.Dropout(dropout)
        self.radius = radius

    def forward(self, xb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = xb.transpose(1, 2)
        if self.out is None:
            o = self.convs[0](h)
        else:
            v = valid[:, None, :].float()
            h = F.gelu(self.convs[0](h)) * v
            for conv in self.convs[1:]:
                h = (h + self.drop(F.gelu(conv(h)))) * v
            o = self.out(h)
        return o[:, :, PATCH // 2::PATCH].transpose(1, 2)


def _reader_loss(net, sig, labels, idx, device):
    xb, valid = bins_batch(sig, idx, device)
    logits = net(xb, valid)
    y = label_batch(labels, idx, logits.shape[1], device)
    keep = y >= 0
    n = int(keep.sum())
    loss = F.cross_entropy(logits[keep], y[keep]) if n else logits.sum() * 0.0
    return loss, n


def fit_reader(kind: str, sig: Signal, labels, train_idx, val_idx, cfg: dict, seed: int, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Reader(kind, sig.x.shape[1], cfg["radius_bins"], [tuple(x) for x in cfg["conv_layers"]], cfg["hidden"],
                     cfg["dropout"]).to(device)
    loss_fn = lambda m, idx: _reader_loss(m, sig, labels, idx, device)  # noqa: E731
    return _fit(net, loss_fn, np.asarray(train_idx), np.asarray(val_idx), sig.lengths(), cfg, seed)


@torch.no_grad()
def reader_logp(nets: list, sig: Signal, idx, device, batch: int = 32):
    """(trial, log of the nets' mean class probabilities [P, C])."""
    lens = sig.lengths()
    for b in batches(np.asarray(idx), lens, batch):
        xb, valid = bins_batch(sig, b, device)
        p = torch.stack([F.softmax(net(xb, valid).float(), -1) for net in nets]).mean(0)
        for k, i in enumerate(b):
            yield int(i), torch.log(p[k, :n_patches(lens[i])].clamp_min(1e-12))


def train_prior(labels, train_idx) -> np.ndarray:
    y = np.concatenate([labels[i] for i in train_idx])
    y = y[y >= 0]
    return np.bincount(y, minlength=N_CLASSES) / max(len(y), 1)


def score_reader(nets: list, sig: Signal, labels, idx, prior: np.ndarray, device, n_boot: int, seed: int) -> dict:
    lp, ys, ts = [], [], []
    for i, logp in reader_logp(nets, sig, idx, device):
        keep = labels[i] >= 0
        lp.append(logp.cpu().numpy()[keep])
        ys.append(labels[i][keep])
        ts.append(np.full(int(keep.sum()), i))
    return probes.score_logp(np.concatenate(lp), np.concatenate(ys), prior, np.concatenate(ts), n_boot, seed)


def crossfit_posteriors(sig: Signal, labels, split: np.ndarray, folds: np.ndarray, cfg: dict, seed: int, device,
                        say: Callable = print) -> list[np.ndarray]:
    """Per trial, conv-reader class probabilities [P, C] (float32): train trials from the reader fitted without their
    fold, val and test from the mean of the fold readers."""
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    k_folds = int(folds.max()) + 1
    nets = []
    for k in range(k_folds):
        net, hist = fit_reader("conv", sig, labels, train[folds[train] != k], val, cfg, seed + 100 + k, device)
        nets.append(net)
        say(f"cross-fitted reader fold {k}: {len(hist)} epochs, best val CE {min(h['val'] for h in hist):.4f}")
    out: list = [None] * sig.n
    plan = [([nets[k]], train[folds[train] == k]) for k in range(k_folds)] + [(nets, np.flatnonzero(split != "train"))]
    for use, idx in plan:
        for i, logp in reader_logp(use, sig, idx, device):
            out[i] = logp.exp().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------- the rule (docs/ARTICULATION_RESIDUAL.md §3)

def at_chance(score: dict, rule: dict) -> bool:
    return score["accuracy"] <= score["majority"] + rule["tol_acc"] and score["info_bits"] <= rule["tol_bits"]


def words_readable(fit: dict, ev: dict, n_boot: int, seed: int) -> dict:
    """Mean plain matched AUC over the tested random word groups (level "pseudo") of one
    linguistic.fit_representation output, with a block-bootstrap CI (the same resamples for every representation)."""
    rows = [e for e in fit.values() if e["level"] == "pseudo" and e["n_pos"] >= ev["min_positive"]
            and e["n_neg"] >= ev["min_positive"] and e["plain"]["n_pairs"] >= ev["min_pairs"]]
    if not rows:
        return {"n_groups": 0, "mean": float("nan"), "ci": [float("nan"), float("nan")]}
    w = li.block_weights(len(rows[0]["plain"]["wins"]), n_boot, seed)
    boot = np.stack([li.boot_auc(np.array(e["plain"]["wins"]), np.array(e["plain"]["pairs"]), w) for e in rows]).mean(0)
    return {"n_groups": len(rows), "mean": float(np.mean([e["plain"]["auc"] for e in rows])),
            "ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}


def decide(raw: dict, rounds: list[dict], rule: dict) -> dict:
    """raw: {"readers": {"linear": score, "conv": score}, "words": words_readable} on the input; rounds: the same per
    residual round.

    - readers_too_weak: a reader on the input beats the majority rate by less than sensitivity_pp (one that never
      learned would pass "at chance" for free);
    - not_erased: no round's readers both at chance (a finding, like the adversarial eraser's);
    - train: the first round at chance still has words readable (CI lower bound above words_ci_above);
    - nothing_left: words are readable on the input but not on that residual;
    - words_check_too_weak: words aren't readable on the input either, so this check can't decide."""
    out = {"sensitivity": {k: s["accuracy"] - s["majority"] for k, s in raw["readers"].items()}}
    if min(out["sensitivity"].values()) < rule["sensitivity_pp"]:
        return out | {"decision": "readers_too_weak", "round": None}
    k = next((j for j, r in enumerate(rounds) if all(at_chance(s, rule) for s in r["readers"].values())), None)
    if k is None:
        return out | {"decision": "not_erased", "round": None}
    above = lambda w: bool(np.isfinite(w["ci"][0]) and w["ci"][0] > rule["words_ci_above"])  # noqa: E731
    if above(rounds[k]["words"]):
        return out | {"decision": "train", "round": k + 1}
    return out | {"decision": "nothing_left" if above(raw["words"]) else "words_check_too_weak", "round": k + 1}
