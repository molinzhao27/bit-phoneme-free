"""Adversarial non-linear phoneme eraser (docs/RETRAINING_ABLATIONS.md §10): the sibling of the LEACE eraser for the
information LEACE leaves (after LEACE on B_ssl_s42's encoder an MLP probe still reads phonemes at 57.5%, majority
41.3%). Torch and numpy only; runs in BIT's environment and the project venv, on CPU (tests) or GPU (the real fit).

**Eraser.** E(x) = x + sd * MLP((x - mu) / sd), applied per token (100 ms NDT patch) to the frozen encoder's output; mu,
sd = per-dimension train statistics, GELU between the layers, last layer zero-initialised (E starts as the identity).
Per token, like LEACE, so it can only remove what a token carries, not move information between tokens.

**Training** (seeded; every setting in configs/ablations.yaml):
- Adversaries: an ensemble of MLPs that read a window of 2 * context + 1 tokens around a labelled frame (its E outputs,
  standardized, zeros past the trial's ends, plus validity flags) and predict that frame's phoneme class (40 classes).
  They train on E's outputs (detached) with cross-entropy.
- Rounds: each round starts a FRESH ensemble, trains it on the current E's outputs for `adversary_epochs` (readers
  close to what a fresh probe finds), then trains E for `eraser_epochs` against it while the adversaries keep learning
  (`adversary_steps` of theirs per eraser step, and E's learning rate below theirs: the adversaries stay ahead). With
  one long-lived ensemble, or an eraser as fast as its adversaries, E learns to fool the readers of the moment and a
  fresh probe still reads the phonemes (planted-code tests, 2026-10-27).
- The eraser minimises rec_weight * distortion + the adversaries' erasure loss, where distortion = the mean squared
  change per dimension in sd units, and the erasure loss is either
  - `confusion` (default): the cross-entropy of the adversaries' predictions to the label prior, which pushes them to
    the uninformative answer; or
  - `grl`: the adversaries' cross-entropy through a gradient-reversal layer (Ganin & Lempitsky 2015), i.e. the eraser
    maximises it. This can be met by encoding a *wrong* label, which a fresh probe decodes; hence the default.
- Without the preservation term the trivial solution (noise or a constant) passes any probe; so every setting of the
  grid is kept only if its distortion stays below `max_distortion`.

**Data split** (by trial): the eraser trains on the train split minus `holdout_trials` of its trials; the gate's fresh
probes train on that held-out part (frames the eraser never saw), stop early on half A of the val split and are scored
on half B. Grid settings are chosen on half A; the reported gate is half B (held out from the eraser, the probes and the
choice).

**Gate** (`gate`): a FRESH windowed MLP probe (the adversary's architecture and window) on E's outputs must sit within
`tol_acc` of the majority-class rate and `tol_bits` of 0 bits (probes.score_probe), at distortion <= `max_distortion`.
The same probe on the unerased features must beat the majority rate by `min_before_gain`, or the gate is vacuous (a
probe too weak to read phonemes at all) and fails.
Adversarial erasure is known to leak to a fresh reader (Elazar & Goldberg 2018), so only the fresh probe counts. Also
reported: the windowed linear probe, per-frame linear and MLP probes (as in LEACE's check), the distortion
(variance removed, LEACE's definition), all before and after, and the whole grid (distortion vs leakage).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bit_experiments import probes
from bit_experiments.neural_ablations import residual_mlp

DEFAULTS = {
    "context": 2,                  # the adversaries and the gate probe see tokens t - 2 .. t + 2
    "hidden": 1024, "layers": 2,   # the eraser's MLP: layers hidden layers of width hidden
    "adversary_hidden": 1024, "adversary_layers": 2, "adversaries": 3,
    "grid": [{"objective": "confusion", "rec_weight": w} for w in (3.0, 1.0, 0.3, 0.1)] +
            [{"objective": "grl", "rec_weight": w} for w in (1.0, 0.3)],
    "rounds": 10, "adversary_epochs": 3, "eraser_epochs": 2, "batch": 4096, "lr": 3e-4, "adversary_lr": 1e-3,
    "adversary_steps": 3,
    "holdout_trials": 0.1,
    "probe_epochs": 40, "probe_patience": 4, "probe_batch": 1024, "max_probe_frames": 150_000,
    "max_val_frames": 100_000,
}
GATE = {"tol_acc": 0.02, "tol_bits": 0.05, "max_distortion": 0.8, "min_before_gain": 0.05}


def settings(train: dict | None = None, gate: dict | None = None, context: int | None = None) -> tuple[dict, dict]:
    cfg = DEFAULTS | (train or {})
    if context is not None:
        cfg["context"] = int(context)
    return cfg, GATE | (gate or {})


# ---------------------------------------------------------------- data: trials -> frames and windows

@dataclass
class Corpus:
    """All frames of a set of trials, concatenated: x [N, d] (float32 tensor), y [N] class 0..C-1 or -1, start / length
    of each frame's trial, trial index."""
    x: torch.Tensor
    y: np.ndarray
    start: np.ndarray
    length: np.ndarray
    trial: np.ndarray
    xpad: torch.Tensor  # x plus one zero row (index N), the window padding; x is a view of it

    @property
    def labelled(self) -> np.ndarray:
        return np.flatnonzero(self.y >= 0)


def corpus(seqs, device="cpu") -> Corpus:
    """seqs: [(features [T, d], classes [T] (-1 = none)), ...] per trial."""
    xs, ys, st, ln, tr, n = [], [], [], [], [], 0
    for j, (h, c) in enumerate(seqs):
        t = len(h)
        if len(c) != t:
            raise ValueError(f"trial {j}: {t} frames, {len(c)} labels")
        xs.append(np.asarray(h, np.float32))
        ys.append(np.asarray(c, np.int64))
        st.append(np.full(t, n))
        ln.append(np.full(t, t))
        tr.append(np.full(t, j))
        n += t
    x = np.concatenate(xs)
    xpad = torch.from_numpy(np.concatenate([x, np.zeros((1, x.shape[1]), np.float32)])).to(device)
    return Corpus(xpad[:-1], np.concatenate(ys), np.concatenate(st), np.concatenate(ln), np.concatenate(tr), xpad)


def window_index(c: Corpus, centers: np.ndarray, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of c.x for the window around each center ([n, 2 * context + 1]; N = a padding row past a trial's ends) and
    their validity."""
    offs = np.arange(-context, context + 1)
    j = centers[:, None] + offs[None]
    ok = (j >= c.start[centers][:, None]) & (j < (c.start + c.length)[centers][:, None])
    j = np.where(ok, j, len(c.y))
    return torch.from_numpy(j), torch.from_numpy(ok)


def gather(c: Corpus, idx: torch.Tensor) -> torch.Tensor:
    """x rows (the padding row is zeros) -> [n, w, d] on c.x's device."""
    return c.xpad[idx.to(c.xpad.device)]


def window_features(z: torch.Tensor, valid: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """[n, w, d] eraser outputs -> [n, w * (d + 1)]: standardized, zero outside the trial, plus validity flags."""
    v = valid.to(z.device, z.dtype)
    return torch.cat([((z - mu) / sd) * v[..., None], v[..., None]], -1).flatten(1)


# ---------------------------------------------------------------- modules

class GradReverse(torch.autograd.Function):
    """Identity forward; the gradient times -alpha backward (Ganin & Lempitsky 2015)."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, alpha)


def mlp(d_in: int, hidden: int, layers: int, d_out: int) -> nn.Sequential:
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, d_out))


class TrainableEraser(nn.Module):
    """E(x) = x + sd * MLP((x - mu) / sd), the last Linear zero-initialised (E = identity at the start)."""

    def __init__(self, mu: torch.Tensor, sd: torch.Tensor, hidden: int, layers: int):
        super().__init__()
        d = mu.numel()
        self.register_buffer("mu", mu.float().clone())
        self.register_buffer("sd", sd.float().clone())
        self.net = mlp(d, hidden, layers, d)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def linears(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]

    def forward(self, x):
        ls = self.linears()
        return residual_mlp(x, self.mu, self.sd, [m.weight for m in ls], [m.bias for m in ls])

    def export(self) -> dict:
        ls = self.linears()
        return {"kind": "residual_mlp", "act": "gelu", "mu": self.mu.detach().cpu().clone(),
                "sd": self.sd.detach().cpu().clone(), "weights": [m.weight.detach().cpu().clone() for m in ls],
                "biases": [m.bias.detach().cpu().clone() for m in ls]}


def apply_export(art: dict, x: torch.Tensor) -> torch.Tensor:
    """An exported eraser on x (float32), outside any module."""
    dev = x.device
    return residual_mlp(x.float(), art["mu"].to(dev), art["sd"].to(dev), [w.to(dev) for w in art["weights"]],
                        [b.to(dev) for b in art["biases"]])


# ---------------------------------------------------------------- training

def train_eraser(c: Corpus, cfg: dict, objective: str, rec_weight: float, prior: torch.Tensor, n_classes: int,
                 seed: int, log=print) -> tuple[TrainableEraser, list[dict]]:
    """One grid setting, in `rounds` rounds (module docstring). Each round starts a fresh ensemble of adversaries and
    trains them on the current eraser's outputs for `adversary_epochs` (so each round's readers are close to what a
    fresh probe would find); then the eraser trains for `eraser_epochs` against them, while they keep training
    (`adversary_steps` per eraser step). Epochs are passes over the labelled train frames."""
    if objective not in ("confusion", "grl"):
        raise ValueError(f"objective {objective!r}: confusion | grl")
    dev, w = c.x.device, int(cfg["context"])
    d, width = c.x.shape[1], 2 * int(cfg["context"]) + 1
    mu, sd = c.x.mean(0), c.x.std(0).clamp_min(1e-6)
    centers = c.labelled
    y_all = torch.from_numpy(c.y).to(dev)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        E = TrainableEraser(mu, sd, cfg["hidden"], cfg["layers"]).to(dev)
        opt_e = torch.optim.Adam(E.parameters(), lr=cfg["lr"])
        rng = np.random.default_rng(seed)
        prior = prior.to(dev)
        n_batches = max(1, math.ceil(len(centers) / cfg["batch"]))
        hist, t0 = [], time.time()

        def batches():
            for b in np.array_split(rng.permutation(centers), n_batches):
                idx, valid = window_index(c, b, w)
                yield gather(c, idx), valid, y_all[torch.from_numpy(b).to(dev)]

        def frozen_features(xw, valid):
            with torch.no_grad():
                return window_features(E(xw), valid, mu, sd)

        def adversary_step(advs, opts, fz, y):
            loss = 0.0
            for a, o in zip(advs, opts):
                o.zero_grad()
                ce = F.cross_entropy(a(fz), y)
                ce.backward()
                o.step()
                loss += float(ce.detach()) / len(advs)
            return loss

        for r in range(cfg["rounds"]):
            advs = []
            for k in range(cfg["adversaries"]):
                torch.manual_seed(seed * 1000 + r * cfg["adversaries"] + k)
                advs.append(mlp(width * (d + 1), cfg["adversary_hidden"], cfg["adversary_layers"], n_classes).to(dev))
            opts = [torch.optim.Adam(a.parameters(), lr=cfg["adversary_lr"]) for a in advs]
            ce = float("nan")
            for _ in range(cfg["adversary_epochs"]):
                for xw, valid, y in batches():
                    ce = adversary_step(advs, opts, frozen_features(xw, valid), y)
            agg, ce_ready = np.zeros(4), ce  # the fresh ensemble's last loss before the eraser responds
            for _ in range(cfg["eraser_epochs"]):
                for xw, valid, y in batches():
                    fz = frozen_features(xw, valid)  # E is fixed during its adversaries' steps
                    for _ in range(cfg["adversary_steps"]):
                        adv_ce = adversary_step(advs, opts, fz, y)
                    z = E(xw)
                    f = window_features(z, valid, mu, sd)
                    if objective == "confusion":
                        erase = torch.stack([-(F.log_softmax(a(f), -1) * prior).sum(-1).mean() for a in advs]).mean()
                    else:
                        erase = torch.stack([F.cross_entropy(a(grad_reverse(f)), y) for a in advs]).mean()
                    rec = (((z[:, w] - xw[:, w]) / sd) ** 2).mean()
                    opt_e.zero_grad()
                    (rec_weight * rec + erase).backward()
                    opt_e.step()
                    for a in advs:  # the eraser's pass leaves gradients on the adversaries; they train in their steps
                        a.zero_grad(set_to_none=True)
                    agg += [float(rec.detach()), float(erase.detach()), adv_ce, 1]
            h = {"round": r + 1, "adversary_ce_fresh": ce_ready, "rec": agg[0] / agg[3],
                 "erase_loss": agg[1] / agg[3], "adversary_ce": agg[2] / agg[3], "seconds": round(time.time() - t0, 1)}
            hist.append(h)
            log(f"  {objective} rec_weight {rec_weight}: {h}")
    return E.eval(), hist


# ---------------------------------------------------------------- probes on erased windows

@torch.no_grad()
def erased_windows(c: Corpus, centers: np.ndarray, context: int, erase, mu, sd, chunk: int = 16384) -> torch.Tensor:
    """Flattened window features of `centers` after `erase` ([n, (2c+1)(d+1)], float32, on c.x's device)."""
    out = []
    for b in np.array_split(centers, max(1, math.ceil(len(centers) / chunk))):
        idx, valid = window_index(c, b, context)
        out.append(window_features(erase(gather(c, idx)), valid, mu, sd))
    return torch.cat(out)


def fit_window_mlp(xtr, ytr, xva, yva, n_classes: int, hidden: int, layers: int, epochs: int = 40,
                   batch: int = 4096, lr: float = 1e-3, patience: int = 4, seed: int = 0) -> dict:
    """A fresh MLP probe (the adversaries' architecture) with early stopping on val loss; probes.score_probe-ready."""
    dev = xtr.device
    ytr_t, yva_t = torch.as_tensor(ytr, device=dev), torch.as_tensor(yva, device=dev)
    mean, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    xt, xv = (xtr - mean) / sd, (xva - mean) / sd
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        net = mlp(xt.shape[1], hidden, layers, n_classes).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    best, state, bad = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), generator=g).split(batch):
            idx = idx.to(dev)
            opt.zero_grad()
            F.cross_entropy(net(xt[idx]), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            loss = float(F.cross_entropy(net(xv), yva_t))
        if loss < best - 1e-4:
            best, state, bad = loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return {"kind": "mlp", "mean": mean, "sd": sd, "net": net.eval(), "val_loss": best,
            "prior": np.bincount(np.asarray(ytr), minlength=n_classes) / len(ytr), "n_classes": n_classes}


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _score(probe, x, y, trials, seed):
    """probes.score_probe (numpy in; the probe's own device for the logits)."""
    return probes.score_probe(probe, _np(x), y, trials, seed=seed) | probes.strip(probe)


def passes(score: dict, distortion: float, gate: dict) -> bool:
    return bool(score["accuracy"] <= score["majority"] + gate["tol_acc"] and score["info_bits"] <= gate["tol_bits"]
                and distortion <= gate["max_distortion"])


@torch.no_grad()
def distortion(c: Corpus, centers: np.ndarray, erase, chunk: int = 65536) -> float:
    """Variance removed (LEACE check's definition): mean ||E(x) - x||^2 / mean ||x - mean(x)||^2 over the frames."""
    x = c.x[torch.from_numpy(centers).to(c.x.device)]
    num = sum(float(((erase(b) - b) ** 2).sum()) for b in x.split(chunk))
    return num / float(((x - x.mean(0)) ** 2).sum())


# ---------------------------------------------------------------- the whole fit

def split_val(n_trials: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed + 7).permutation(n_trials)
    return np.sort(perm[: n_trials // 2]), np.sort(perm[n_trials // 2:])


def fit(train_seqs, holdout_seqs, val_seqs, cfg: dict, gate: dict, n_classes: int, seed: int = 0, device="cpu",
        log=print) -> tuple[dict | None, dict, bool]:
    """Train every grid setting on train_seqs, probe on holdout_seqs (fresh probes' training data) and the val split
    (half A: early stopping and the choice; half B: the gate). Returns (the chosen eraser's export or None, the report,
    pass)."""
    device = torch.device(device)
    w = int(cfg["context"])
    tr, ho, va = (corpus(s, device) for s in (train_seqs, holdout_seqs, val_seqs))
    mu, sd = tr.x.mean(0), tr.x.std(0).clamp_min(1e-6)
    counts = np.bincount(tr.y[tr.y >= 0], minlength=n_classes).astype(np.float64)
    prior = torch.from_numpy(counts / counts.sum()).float()
    rng = np.random.default_rng(seed)
    a_tr, b_tr = split_val(len(val_seqs), seed)
    in_a = np.isin(va.trial, a_tr)
    lab = va.labelled
    va_a, va_b = lab[in_a[lab]], lab[~in_a[lab]]
    cap = lambda ix, n: np.sort(rng.choice(ix, n, replace=False)) if len(ix) > n else ix  # noqa: E731
    ho_c, va_a, va_b = cap(ho.labelled, cfg["max_probe_frames"]), cap(va_a, cfg["max_val_frames"] // 2), \
        cap(va_b, cfg["max_val_frames"] // 2)
    yho, ya, yb, tb = ho.y[ho_c], va.y[va_a], va.y[va_b], va.trial[va_b]
    rep = {"context": w, "n_frames": {"train": int(len(tr.y)), "train_labelled": int(len(tr.labelled)),
                                      "probe_train": int(len(ho_c)), "val_a": int(len(va_a)), "val_b": int(len(va_b))},
           "n_trials": {"train": len(train_seqs), "holdout": len(holdout_seqs), "val_a": len(a_tr), "val_b": len(b_tr)},
           "settings": {k: v for k, v in cfg.items() if k != "grid"}, "gate": gate, "grid": []}
    probe_kw = {"hidden": cfg["adversary_hidden"], "layers": cfg["adversary_layers"], "epochs": cfg["probe_epochs"],
                "patience": cfg["probe_patience"], "batch": cfg["probe_batch"], "seed": seed}

    def window_probe(erase):
        xh, xa, xb = (erased_windows(cc, ix, w, erase, mu, sd) for cc, ix in ((ho, ho_c), (va, va_a), (va, va_b)))
        p = fit_window_mlp(xh, yho, xa, ya, n_classes, **probe_kw)
        return p, (xh, xa, xb)

    def full_check(erase) -> dict:
        p, (xh, xa, xb) = window_probe(erase)
        lin = probes.fit_linear_probe(_np(xh), yho, _np(xa), ya, n_classes, device=device)
        with torch.no_grad():
            fr = lambda cc, ix: _np(erase(cc.x[torch.from_numpy(ix).to(device)]))  # noqa: E731
            fh, fa, fb = fr(ho, ho_c), fr(va, va_a), fr(va, va_b)
        lin1 = probes.fit_linear_probe(fh, yho, fa, ya, n_classes, device=device)
        mlp1 = probes.fit_mlp_probe(fh, yho, fa, ya, n_classes, seed=seed, device=device)
        return {"window_mlp": _score(p, xb, yb, tb, seed), "window_linear": _score(lin, xb, yb, tb, seed),
                "frame_linear": _score(lin1, fb, yb, tb, seed), "frame_mlp": _score(mlp1, fb, yb, tb, seed),
                "distortion_val": distortion(va, va.labelled, erase)}

    t0 = time.time()
    log(f"adversarial eraser: {rep['n_frames']}, context {w}, {len(cfg['grid'])} settings")
    rep["before"] = full_check(lambda x: x)
    bw = rep["before"]["window_mlp"]
    log(f"before: window MLP {bw['accuracy']:.3f} (majority {bw['majority']:.3f}), frame MLP "
        f"{rep['before']['frame_mlp']['accuracy']:.3f}")
    if bw["accuracy"] < bw["majority"] + gate["min_before_gain"]:
        rep |= {"chosen": None, "pass": False, "why": f"vacuous: the fresh probe reads only {bw['accuracy']:.3f} "
                f"(majority {bw['majority']:.3f}) from the UNERASED features"}
        log(f"GATE: {rep['why']}")
        return None, rep, False
    erasers = []
    for k, s in enumerate(cfg["grid"]):
        E, hist = train_eraser(tr, cfg, s["objective"], s["rec_weight"], prior, n_classes, seed + k, log)
        p, (_, xa, xb) = window_probe(E)
        a, b = probes.score_probe(p, _np(xa), ya, n_boot=0), _score(p, xb, yb, tb, seed)
        dist = distortion(va, va.labelled, E)
        row = s | {"distortion_val": dist, "window_mlp_val_a": {k2: a[k2] for k2 in ("accuracy", "majority", "info_bits")},
                   "window_mlp_val_b": {k2: b[k2] for k2 in ("accuracy", "majority", "info_bits")},
                   "pass_val_a": passes(a, dist, gate), "train_history": hist[-1]}
        rep["grid"].append(row)
        erasers.append(E)
        log(f"setting {k} {s}: distortion {dist:.3f}, fresh window MLP (val A) {a['accuracy']:.3f} / majority "
            f"{a['majority']:.3f}, {a['info_bits']:.3f} bits; pass {row['pass_val_a']}")
    ok = [k for k, r in enumerate(rep["grid"]) if r["pass_val_a"]]
    rep["seconds"] = round(time.time() - t0, 1)
    if not ok:
        rep |= {"chosen": None, "pass": False, "why": "no grid setting passed the gate on val half A"}
        log("GATE: no setting passed on val half A")
        return None, rep, False
    k = min(ok, key=lambda i: rep["grid"][i]["distortion_val"])
    E = erasers[k]
    rep["chosen"] = k
    rep["after"] = full_check(E)
    rep["pass"] = passes(rep["after"]["window_mlp"], rep["after"]["distortion_val"], gate)
    rep["criteria"] = gate | {"probe": f"fresh window MLP (context {w}), trained on held-out train trials, "
                                        "early-stopped on val half A, scored on val half B"}
    rep["seconds"] = round(time.time() - t0, 1)
    am = rep["after"]["window_mlp"]
    log(f"GATE (val half B, setting {k} {cfg['grid'][k]}): window MLP {am['accuracy']:.3f} / majority "
        f"{am['majority']:.3f}, {am['info_bits']:.3f} bits; window linear {rep['after']['window_linear']['accuracy']:.3f};"
        f" distortion {rep['after']['distortion_val']:.3f}; pass={rep['pass']}")
    art = E.export() | {"context": w, "n_classes": n_classes, "n_frames": int(len(tr.y)), "chosen": cfg["grid"][k],
                        "gate_pass": rep["pass"]}
    return art, rep, rep["pass"]
