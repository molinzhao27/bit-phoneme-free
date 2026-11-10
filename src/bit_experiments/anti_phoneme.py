"""Anti-phoneme training (docs/ANTI_PHONEME.md; rules fixed there before any run).

An adversary on the NDT encoder's read-in output (the embedder's output: a per-100 ms linear map of the raw arrays,
before any mixing over time) tries to tell which sound of the current word is happening now. It is told the word:
its target is the frame's phoneme among the word's own phonemes (a restricted softmax), and its baseline is the word
token's own phoneme frequencies. The encoder is penalised by -lambda * min(CE_adv, CE_base) per frame, so it pushes
the adversary down to the baseline and never below. Whole-word (lexical, semantic) information is allowed.

Used by scripts/train_stage2.py --anti-phoneme <configs/anti_phoneme.yaml entry> (default off) and by
scripts/anti_phoneme_probe.py (the fresh-probe gate).
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "anti_phoneme.yaml"
N_PHON = 39          # target classes 0..38 (SIL = class 39 is never a target)
KEYS = ("anti_target", "anti_mask", "anti_base")


def entry(name: str) -> dict:
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())
    if name not in cfg["entries"]:
        raise KeyError(f"{name!r} is not a {CONFIG.name} entry: {sorted(cfg['entries'])}")
    return dict(cfg["defaults"]) | dict(cfg["entries"][name])


# ---------------------------------------------------------------- labels (model-free)

def classes_of(labels) -> np.ndarray:
    """Label-cache vocab ids (1..40; -1 = unlabelled) -> frame classes 0..39 (39 = SIL) / -1."""
    lab = np.asarray(labels)
    return np.where(lab >= 0, lab - 1, -1).astype(np.int64)


def frame_targets(classes, tokens, phonemes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame: target class (0..38, -1 = not a target), the current word's phoneme set [P, 39] (bool) and the
    baseline CE (nats) of the word token's own phoneme frequencies. Targets are speech frames inside words; a word
    token with fewer than two distinct phonemes gives no targets."""
    from bit_experiments import mechinterp as mi

    cls = np.asarray(classes)
    P = len(cls)
    target = np.full(P, -1, np.int64)
    mask = np.zeros((P, N_PHON), bool)
    base = np.zeros(P, np.float32)
    for frames in mi.word_frames(tokens, phonemes):
        if not len(frames):
            continue
        c = cls[frames]
        ok = (c >= 0) & (c < N_PHON)
        f, c = frames[ok], c[ok]
        counts = np.bincount(c, minlength=N_PHON)
        if (counts > 0).sum() < 2:
            continue
        q = counts / counts.sum()
        target[f] = c
        mask[f] = counts > 0
        base[f] = -np.log(q[c])
    return target, mask, base


def attach_labels(records: list[dict], lab_split: dict, n_patches) -> dict:
    """Add anti_target / anti_mask / anti_base to each record (in place), from the label cache split aligned by
    order; every trial's sentence and frame count must match."""
    labs, sents = lab_split["labels"], lab_split["sentences"]
    if len(records) != len(labs):
        raise ValueError(f"{len(records)} records, {len(labs)} label rows")
    n_t, base_sum, words = 0, 0.0, 0
    for j, r in enumerate(records):
        if r["sentence"] != sents[j]:
            raise ValueError(f"trial {j}: sentence {r['sentence']!r} != label cache {sents[j]!r}")
        n = n_patches(len(r["spikes"]))
        if len(labs[j]) != n:
            raise ValueError(f"trial {j}: {n} patches, {len(labs[j])} labels")
        t, m, b = frame_targets(classes_of(labs[j]), lab_split["tokens"][j], lab_split["phonemes"][j])
        r["anti_target"], r["anti_mask"], r["anti_base"] = t, m, b
        sel = t >= 0
        n_t += int(sel.sum())
        base_sum += float(b[sel].sum())
    return {"trials": len(records), "target_frames": n_t, "base_ce_nats": base_sum / max(n_t, 1)}


# ---------------------------------------------------------------- adversary and probe network

class Adversary(nn.Module):
    """Conv over time: [B, P, d] -> [B, P, 39] logits. norm='layer' (per-frame LayerNorm, no affine) for the training
    adversary; the probe gets z-scored input instead (norm=None)."""

    def __init__(self, d: int, hidden: int, window: int, layers: int = 3, norm: str | None = "layer"):
        super().__init__()
        self.norm = norm
        mods = [nn.Conv1d(d, hidden, 2 * window + 1, padding=window), nn.GELU()]
        for _ in range(layers - 2):
            mods += [nn.Conv1d(hidden, hidden, 1), nn.GELU()]
        mods += [nn.Conv1d(hidden, N_PHON, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x, valid=None):
        if self.norm == "layer":
            x = F.layer_norm(x, x.shape[-1:])
        if valid is not None:
            x = x * valid[..., None]
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def restricted_ce(logits, mask, target):
    """Per-row CE of target under a softmax restricted to mask (rows [N, 39])."""
    logp = F.log_softmax(logits.float().masked_fill(~mask, float("-inf")), -1)
    return -logp.gather(1, target[:, None]).squeeze(1)


def pad_batch(items, P: int, device):
    """Lists (or stacked tensors) of per-trial target / mask / base -> padded [B, P] / [B, P, 39] / [B, P] + valid."""
    t_l, m_l, b_l = items
    B = len(t_l)
    T = torch.full((B, P), -1, dtype=torch.long, device=device)
    M = torch.zeros((B, P, N_PHON), dtype=torch.bool, device=device)
    Bs = torch.zeros((B, P), dtype=torch.float32, device=device)
    valid = torch.zeros((B, P), dtype=torch.float32, device=device)
    for b in range(B):
        t = torch.as_tensor(t_l[b], device=device)
        n = int(t.shape[0])
        if n > P:
            raise ValueError(f"{n} labelled frames > {P} encoder frames")
        T[b, :n] = t
        M[b, :n] = torch.as_tensor(m_l[b], device=device).bool()
        Bs[b, :n] = torch.as_tensor(b_l[b], device=device).float()
        valid[b, :n] = 1
    return T, M, Bs, valid


# ---------------------------------------------------------------- training-time controller

class AntiPhoneme:
    def __init__(self, cfg: dict, d: int, seed: int):
        self.cfg, self.d, self.seed = cfg, d, seed
        self.steps, self.resets = 0, 0
        self.adv, self.opt, self.store = None, None, None
        self._zero_stats()

    def _zero_stats(self):
        self.stats = {"steps": 0, "frames": 0, "ce_adv": 0.0, "ce_base": 0.0, "correct": 0, "penalty": 0.0}

    def _new_adversary(self, device):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(self.seed * 1000 + self.resets)
            self.adv = Adversary(self.d, self.cfg["hidden"], self.cfg["window"], self.cfg["layers"]).to(device)
        self.opt = torch.optim.Adam(self.adv.parameters(), lr=self.cfg["lr"])
        self.resets += 1

    def lam(self) -> float:
        return float(self.cfg["lam"]) * min(1.0, self.steps / max(1, self.cfg["warmup"]))

    def step(self, x, anti_target, anti_mask, anti_base):
        """One training batch: update the adversary on detached features, then the encoder's penalty (a scalar
        tensor in x's graph)."""
        dev = x.device
        if self.adv is None or (self.steps > 0 and self.steps % self.cfg["reset_every"] == 0):
            self._new_adversary(dev)
        T, M, Bs, valid = pad_batch((anti_target, anti_mask, anti_base), x.shape[1], dev)
        sel = T >= 0
        lam = self.lam()
        self.steps += 1
        if not bool(sel.any()):
            return x.float().sum() * 0.0
        with torch.autocast(dev.type, enabled=False):
            xf = x.float()
            for _ in range(self.cfg["inner_steps"]):
                ce = restricted_ce(self.adv(xf.detach(), valid)[sel], M[sel], T[sel])
                self.opt.zero_grad(set_to_none=True)
                ce.mean().backward()
                self.opt.step()
            for p in self.adv.parameters():
                p.requires_grad_(False)
            try:
                logits = self.adv(xf, valid)[sel]
            finally:
                for p in self.adv.parameters():
                    p.requires_grad_(True)
            ce = restricted_ce(logits, M[sel], T[sel])
            pen = -lam * torch.minimum(ce, Bs[sel]).mean()
        s = self.stats
        s["steps"] += 1
        s["frames"] += int(sel.sum())
        s["ce_adv"] += float(ce.detach().sum())
        s["ce_base"] += float(Bs[sel].sum())
        s["correct"] += int((logits.detach().masked_fill(~M[sel], float("-inf")).argmax(1) == T[sel]).sum())
        s["penalty"] += float(pen.detach())
        return pen

    def pop_stats(self) -> dict:
        s, n = self.stats, max(1, self.stats["frames"])
        out = {"steps": self.steps, "batches": s["steps"], "lam": self.lam(), "resets": self.resets,
               "adv_ce": s["ce_adv"] / n, "base_ce": s["ce_base"] / n,
               "info_bits": (s["ce_base"] - s["ce_adv"]) / n / math.log(2), "adv_acc": s["correct"] / n,
               "mean_penalty": s["penalty"] / max(1, s["steps"])}
        self._zero_stats()
        return out


def install(model, name: str, seed: int) -> dict:
    """Hook the adversary onto model.neural_encoder.encoder.embedder and wrap model.forward so that it accepts the
    three anti_* inputs and, in training mode, adds the penalty to the loss. The adversary is not a submodule (its own
    optimizer; not in the state dict or the main optimizer)."""
    cfg = entry(name)
    emb = model.neural_encoder.encoder.embedder
    d = int(emb.mask_token.shape[-1])
    ap = AntiPhoneme(cfg, d, seed)

    def hook(module, inputs, output):
        if module.training:
            ap.store = output[0]

    handle = emb.register_forward_hook(hook)
    orig = model.forward
    sig = inspect.signature(orig)

    def forward(*args, anti_target=None, anti_mask=None, anti_base=None, **kwargs):
        ap.store = None
        out = orig(*args, **kwargs)
        x, ap.store = ap.store, None
        if model.training and anti_target is not None and x is not None:
            pen = ap.step(x, anti_target, anti_mask, anti_base)
            out.loss = out.loss + pen.to(out.loss.dtype)
        return out

    params = list(sig.parameters.values()) + [inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, default=None)
                                              for k in KEYS]
    forward.__signature__ = sig.replace(parameters=params)
    model.forward = forward
    model.__dict__["_anti_phoneme"] = ap
    model.__dict__["_anti_phoneme_hook"] = handle
    return {"entry": name, **cfg, "hidden_size": d, "hooked": f"{type(emb).__name__} (read-in output)"}


# ---------------------------------------------------------------- the fresh probe (gate)

def zscore_fit(seqs) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate(seqs).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    return mu.astype(np.float32), np.where(sd > 1e-8, sd, 1.0).astype(np.float32)


def probe_run(train, val, cfg: dict, device, seed: int = 0, log=print) -> dict:
    """Fresh probe: train / val are lists of (features [P, d] float32, target, mask, base) per trial. Trains on
    train (early stopping on a seeded held-out share of its trials), scores val. Returns per-val-trial sums of
    (base CE - probe CE) in nats and target-frame counts, plus the probe's val accuracy and the baseline's."""
    rng = np.random.default_rng(seed)
    n = len(train)
    hold = set(rng.choice(n, size=max(1, int(round(cfg["holdout"] * n))), replace=False).tolist())
    fit_idx = [i for i in range(n) if i not in hold]
    d = train[0][0].shape[1]
    # input_norm "zscore" (the gate): per-feature z-scoring. "layer" (diagnostic): the input as the training adversary
    # sees it, per-frame LayerNorm only, so directions the encoder shrank stay small.
    as_adversary = cfg.get("input_norm", "zscore") == "layer"
    if as_adversary:
        mu, sd = np.zeros(d, np.float32), np.ones(d, np.float32)
    else:
        mu, sd = zscore_fit([train[i][0] for i in fit_idx])
    torch.manual_seed(seed)
    net = Adversary(d, cfg["hidden"], cfg["window"], cfg["layers"], norm="layer" if as_adversary else None).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))

    def run_set(data, idx, train_mode):
        tot_ce, tot_n, per = 0.0, 0, {}
        net.train(train_mode)
        order = list(idx)
        if train_mode:
            rng.shuffle(order)
        for s in range(0, len(order), cfg["batch"]):
            b = order[s:s + cfg["batch"]]
            P = max(len(data[i][0]) for i in b)
            X = torch.zeros((len(b), P, d), device=device)
            for k, i in enumerate(b):
                X[k, :len(data[i][0])] = torch.as_tensor((data[i][0] - mu) / sd, device=device)
            T, M, Bs, valid = pad_batch(([data[i][1] for i in b], [data[i][2] for i in b], [data[i][3] for i in b]),
                                        P, device)
            sel = T >= 0
            if not bool(sel.any()):
                continue
            with torch.set_grad_enabled(train_mode):
                logits = net(X, valid)
                ce = restricted_ce(logits[sel], M[sel], T[sel])
                if train_mode:
                    opt.zero_grad(set_to_none=True)
                    ce.mean().backward()
                    opt.step()
            tot_ce += float(ce.detach().sum())
            tot_n += int(sel.sum())
            if not train_mode:
                ce_full = torch.zeros_like(Bs)
                ce_full[sel] = ce.detach()
                lg = logits.detach().masked_fill(~M, float("-inf")).argmax(-1)
                for k, i in enumerate(b):
                    sk = sel[k]
                    per[i] = (float((Bs[k][sk] - ce_full[k][sk]).sum()), int(sk.sum()),
                              int((lg[k][sk] == T[k][sk]).sum()))
        return tot_ce / max(tot_n, 1), per

    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(cfg["epochs"]):
        tr, _ = run_set(train, fit_idx, True)
        ho, _ = run_set(train, sorted(hold), False)
        hist.append({"epoch": ep + 1, "train_ce": tr, "holdout_ce": ho})
        if ho < best - 1e-4:
            best, bad = ho, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    _, per = run_set(val, range(len(val)), False)
    return {"per_trial": per, "history": hist, "best_holdout_ce": best, "n_fit": len(fit_idx), "n_holdout": len(hold)}


def info_bits(per_trial: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Information beyond the word baseline, bits per target frame, with a trial-cluster bootstrap."""
    ids = sorted(per_trial)
    gain = np.asarray([per_trial[i][0] for i in ids], np.float64)
    cnt = np.asarray([per_trial[i][1] for i in ids], np.float64)
    cor = np.asarray([per_trial[i][2] for i in ids], np.float64)
    ok = cnt > 0
    gain, cnt, cor = gain[ok], cnt[ok], cor[ok]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(gain), (n_boot, len(gain)))
    boots = gain[pick].sum(1) / cnt[pick].sum(1) / math.log(2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"bits": float(gain.sum() / cnt.sum() / math.log(2)), "lo": float(lo), "hi": float(hi),
            "acc": float(cor.sum() / cnt.sum()), "trials": int(len(gain)), "frames": int(cnt.sum())}
