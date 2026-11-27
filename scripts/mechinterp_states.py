#!/usr/bin/env python
"""Phase 2, batch 2: T4 (where a neural word meets a text word) and T6 (a grounding direction).
Rules: docs/MECH_INTERP.md §6n, fixed there before any run.

    <bit env>/python scripts/mechinterp_states.py [--runs ...] [--limit N] [--out results/mechinterp/phase2/states]
    <bit env>/python scripts/mechinterp_states.py --analyse-only [--out ...]

Extraction, per run: residual states at POINTS for every word of every eligible BIT-val trial (the mean over its
neural frame span, the position predicting it, its own text tokens without neural input; the first and last also with
the LoRA off), its log p with its own and with two other trials' neural input, and the same prediction states for the
run's own greedy output (T1's full.csv). Written to <out>/<run>/states.npz (about 1.2 GB per run; stays on the host).

Analysis: <out>/<run>/{t4,t6}.npz (per-word scores), <out>/states.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments.textmetrics import normalize  # noqa: E402

B_AR = ["B_ssl_s42", "B_ssl_s43", "B_ssl_s44"]
B_DIFF = ["B_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s43", "B_ssl_aero-1-audio-diffusion_s44"]
RUNS = B_AR + B_DIFF + ["A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42", "C_ssl_l14_b1024_s42",
                        "C_ssl_aero-1-audio-diffusion_s42"]
POINTS = list(range(0, 27, 2)) + [28]
BASE_FEATURES = ["lp", "ent", "top", "k", "n_tok", "logfreq", "prior", "prior_off"]
RULES = {  # docs/MECH_INTERP.md §6n
    "points": POINTS, "n_swap": 2, "n_folds": 5, "pcs": 256, "lambdas": [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], "min_candidates": 5,
    "n_boot": 2000, "winsor": [1, 99], "text_indep_max_rel": 1e-6, "text_indep_other_len": 0.02, "min_derailed": 30, "half_max": 0.5,
}


def say(msg: str) -> None:
    print(f"[states] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ================================================================ extraction

class Forward:
    """One teacher-forced forward of a run's decoder with residual capture. AR: one row. Diffusion: one row per entry
    of `firsts`, row r with the target tokens from firsts[r] on masked (0 = all masked; the fair layout of the word
    starting there)."""

    def __init__(self, model, diffusion, tok, prompt, device, dtype, cap):
        self.m, self.diffusion, self.tok, self.prompt = model, diffusion, tok, prompt
        self.device, self.dtype, self.cap = device, dtype, cap

    @torch.no_grad()
    def __call__(self, sentence: str, spikes, E: torch.Tensor | None, firsts=(0,), capture=False) -> dict:
        import mechinterp_llm_phase1 as p1
        import mechinterp_llm_pilot as pil
        from bit_experiments import foils as fo

        R = len(firsts) if self.diffusion else 1
        P = 0 if E is None else E.shape[0]
        inputs, n_prompt, split = pil.build_inputs(sentence, spikes, R, self.tok, self.prompt, self.device)
        ctx = fo.no_neural_tokens(self.m) if E is None else p1.neural_embeds(self.m, E[None])
        dev = torch.device(self.device)
        self.cap.h = {}
        with ctx, torch.autocast(dev.type, dtype=self.dtype or torch.bfloat16, enabled=self.dtype is not None):
            if not self.diffusion:
                self.cap.on = capture
                try:
                    out = self.m(**{k: v for k, v in inputs.items() if k != "targets"})
                finally:
                    self.cap.on = False
                n_text = int(inputs["attention_mask"][0].sum())
                tgt = inputs["input_ids"][0, n_prompt:n_text]
                rows = torch.arange(n_prompt + P - 1, n_text + P - 1, device=tgt.device)
                logits = out.preds[:, rows].float()
                pos_pred, pos_tok, pos_neural = rows, rows + 1, split + torch.arange(P)
            else:
                captured = {}

                def grab(clean, labels):
                    captured.update(clean=clean, labels=labels)
                    raise fo._Captured

                self.m.denoising_ce = grab
                try:
                    try:
                        self.m(**inputs)
                    except fo._Captured:
                        pass
                finally:
                    del self.m.denoising_ce
                clean, labels = captured["clean"], captured["labels"]
                decoder, lm_head, embed = self.m._parts()
                length = labels.shape[1]
                tpos = torch.nonzero(labels[0] != -100)[:, 0]
                masked = torch.zeros_like(labels, dtype=torch.bool)
                for r, first in enumerate(firsts):
                    masked[r, tpos[first:]] = True
                n_fill = int(tpos[0]) - (n_prompt + P)
                if n_fill < 0:
                    raise RuntimeError(f"prefix {int(tpos[0])} shorter than prompt {n_prompt} + frames {P}")
                mask_embed = embed(torch.tensor([self.m.mask_id], device=labels.device)).to(clean.dtype)
                x = torch.cat([torch.where(masked[..., None], mask_embed, clean), clean], dim=1)
                self.cap.on = capture
                try:
                    with self.m._layout(True):
                        hidden = decoder(inputs_embeds=x, labels=torch.where(masked, labels, -100)
                                         ).last_hidden_state[:, :length]
                finally:
                    self.cap.on = False
                shifted = labels[:, 1:]
                ok = shifted[0] != -100
                logits = lm_head(hidden[:, :-1][:, ok]).float()
                tgt = shifted[0, ok]
                # token t is predicted from the masked copy's position before it; its own clean input is in copy 2
                pos_pred, pos_tok = tpos - 1, length + tpos
                pos_neural = length + n_fill + split + torch.arange(P)
        logp = F.log_softmax(logits, -1)
        return {"lp": logp.gather(-1, tgt.expand(logp.shape[0], -1)[..., None])[..., 0].cpu().numpy(),
                "ent": (-(logp.exp() * logp).sum(-1)).cpu().numpy(), "top": logp.max(-1).values.exp().cpu().numpy(),
                "hit": (logp.argmax(-1) == tgt).cpu().numpy(), "tgt": tgt.cpu().numpy(),
                "pos_pred": pos_pred.cpu(), "pos_tok": pos_tok.cpu(), "pos_neural": pos_neural.cpu(),
                "h": self.cap.h if capture else None}


def at(h: dict, row: int, pos) -> np.ndarray:
    """[n_points, d] float16: the mean residual over sequence positions `pos` of `row`, at every point."""
    pos = torch.as_tensor(pos).reshape(-1)
    return torch.stack([h[p][row, pos.to(h[p].device)].float().mean(0) for p in POINTS]).cpu().numpy().astype(np.float16)


def word_token_index(tok, sentence: str, n_tgt: int):
    """(word index of each target token, K): whitespace words of the sentence; EOS and fillers -1."""
    import mechinterp_llm_phase1 as p1

    tw = p1.text_words(tok, sentence, n_tgt)
    return tw, len(sentence.split())


def align_wrong(ref: str, hyp_words: list[str]) -> np.ndarray:
    """Per decoded word: 0 if the word-level edit alignment to the reference matches it, 1 if it is a substitution or
    an insertion, NaN if it normalises to nothing or to several words."""
    r = normalize(ref).split()
    h = [normalize(w) for w in hyp_words]
    keep = [i for i, w in enumerate(h) if w and " " not in w]
    hk = [h[i] for i in keep]
    n, m = len(r), len(hk)
    D = np.zeros((n + 1, m + 1), np.int64)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != hk[j - 1]))
    wrong = np.ones(m)
    i, j = n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (r[i - 1] != hk[j - 1]):
            wrong[j - 1] = r[i - 1] != hk[j - 1]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
    out = np.full(len(hyp_words), np.nan)
    out[keep] = wrong
    return out


def per_word(res: dict, tw: np.ndarray, K: int, diffusion: bool) -> dict:
    """Word-level log p, and entropy / top probability / hit of each word's first token. Diffusion: word k from row
    k + 1 (its fair layout)."""
    out = {k: np.full(K, np.nan) for k in ("lp", "ent", "top", "hit")}
    first = np.full(K, -1)
    for k in range(K):
        idx = np.flatnonzero(tw == k)
        if not idx.size:
            continue
        row = k + 1 if diffusion else 0
        first[k] = idx[0]
        out["lp"][k] = res["lp"][row, idx].sum()
        for name in ("ent", "top", "hit"):
            out[name][k] = res[name][row, idx[0]]
    return out | {"first": first, "n_tok": np.array([(tw == k).sum() for k in range(K)])}


def run_one(name, cfg, ds, labels, freq, args, device):
    import pandas as pd

    import mechinterp_llm_phase1 as p1
    import mechinterp_llm_pilot as pil
    import mechinterp_lora as ml
    import run_probes_foils as rpf
    from bit_experiments import mechinterp as mi
    from bit_experiments import phoneme_frames as pf
    from bit_experiments import stage1

    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "states.npz").exists():
        say(f"{name}: states.npz exists, skipping the extraction")
        return
    t0 = time.time()
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    config = stage1.bit_sentence_config()
    src = rpf.make_source(name, cfg, config, cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, _, _ = pil.llm_parts(model, diffusion)
    cap = pil.Capture(layers)
    fwd = Forward(model, diffusion, tok, prompt, device, dtype, cap)
    mods = ml.lora_modules(model)
    base = ml.trained_scales(mods)
    recs, lab = ds["val"], labels["val"]
    trials, info = pil.pick_trials(ds, labels, "val", 10 ** 9, 0)
    if args.limit:
        trials = trials[:args.limit]
    rng = np.random.default_rng(args.seed)
    donors = {j: rng.choice([t for t in trials if t != j], size=min(RULES["n_swap"], len(trials) - 1),
                            replace=False).tolist() for j in trials}
    hyp_csv = args.hyps / name / "full.csv"
    hyps = pd.read_csv(hyp_csv, keep_default_na=False) if hyp_csv.exists() else None
    if hyps is None:
        say(f"{name}: no own output at {hyp_csv}; the own-output pass is skipped")
    say(f"{name}: diffusion={diffusion}, {len(layers)} layers, {len(trials)} eligible trials of {len(recs)}")

    emb_cache = {}

    def emb(j):
        if j not in emb_cache:
            inputs, _, _ = pil.build_inputs(recs[j]["sentence"], recs[j]["spikes"], 1, tok, prompt, device)
            emb_cache[j] = p1.own_embeds(model, inputs, device, dtype).cpu()
        return emb_cache[j].to(device)

    def firsts_of(sentence, n_tgt_guess=None):
        if not diffusion:
            return (0,), None
        n_sent = len(tok(sentence)["input_ids"])
        tw = p1.text_words(tok, sentence, n_sent + 1)
        K = len(sentence.split())
        return (0,) + tuple(int(np.flatnonzero(tw == k)[0]) if (tw == k).any() else 0 for k in range(K)), tw

    def off(fn):
        ml.set_scale(mods, base, factor=0.0)
        try:
            return fn()
        finally:
            ml.set_scale(mods, base)

    R = {k: [] for k in ("trial", "k", "word", "n_tok", "span", "span_off", "text", "text_off", "pred", "lp", "ent",
                         "top", "hit", "lp_swap", "prior", "prior_off")}
    H = {k: [] for k in ("trial", "k", "word", "n_tok", "pred", "lp", "ent", "top", "prior", "prior_off", "wrong")}
    checks = {"reference": None, "text_independence": [], "point0": 0.0}
    for n_done, j in enumerate(trials):
        r = recs[j]
        sent, spikes = r["sentence"], r["spikes"]
        frames = mi.word_frames(lab["tokens"][j], lab["phonemes"][j])
        n_frames = pf.n_patches(len(spikes))
        E = emb(j)
        if E.shape[0] != n_frames:
            raise RuntimeError(f"trial {j}: {E.shape[0]} neural tokens for {n_frames} frames")
        firsts, _ = firsts_of(sent)
        a = fwd(sent, spikes, E, firsts, capture=True)
        tw, K = word_token_index(tok, sent, len(a["tgt"]))
        n_sent = len(tok(sent)["input_ids"])
        if a["tgt"][:n_sent].tolist() != list(tok(sent)["input_ids"]) or K != len(frames):
            raise RuntimeError(f"trial {j}: target tokens or word count differ from the sentence's")
        w = per_word(a, tw, K, diffusion)
        span = [at(a["h"], 0, a["pos_neural"][torch.as_tensor(frames[k])]) for k in range(K)]
        pred = [at(a["h"], k + 1 if diffusion else 0, a["pos_pred"][w["first"][k]]) for k in range(K)]
        if n_done == 0:
            ref = pil.reference_score(model, diffusion, sent, spikes, tok, prompt, device, dtype)
            mine = float(a["lp"][0].sum())
            tol = (0.1 + 0.02 * abs(ref)) if diffusion else (0.05 + 0.01 * abs(ref))
            checks["reference"] = {"trial": j, "mine": mine, "reference": ref, "tolerance": tol}
            say(f"{name}: reference check {checks['reference']}")
            if abs(mine - ref) > tol:
                raise RuntimeError(f"the neural pass doesn't reproduce the foil scorer: {checks['reference']}")
        if n_done < 3 and len(trials) > 1:  # the span states must not depend on the sentence
            def one_row(text):  # one-row forwards on both sides: rows of a larger batch differ by bf16 rounding
                b = fwd(text, spikes, E, (0,), capture=True)
                return np.stack([at(b["h"], 0, b["pos_neural"][torch.as_tensor(frames[k])])
                                 for k in range(K)]).astype(np.float32)

            s1 = one_row(sent)

            def span_rel(other):
                return float(np.abs(s1 - one_row(other)).max() / np.abs(s1).max())

            ws = sent.split()
            same_len = next((c for c in (" ".join(ws[::-1]), " ".join(ws[1:] + ws[:1]), " ".join(ws[:-2] + ws[-2:][::-1]))
                             if c != sent and len(tok(c)["input_ids"]) == n_sent), None)
            rec = {"trial": j, "batch_rows": float(np.abs(s1 - np.stack(span).astype(np.float32)).max() / np.abs(s1).max()),
                   "same_length": None if same_len is None else span_rel(same_len),
                   "other_length": span_rel(recs[donors[j][0]]["sentence"])}
            checks["text_independence"].append(rec)
            if (rec["same_length"] or 0.0) > RULES["text_indep_max_rel"] or rec["other_length"] > RULES["text_indep_other_len"]:
                raise RuntimeError(f"{name}: span states depend on the sentence: {checks['text_independence']}")
        swaps = []
        for d in donors[j]:
            s = fwd(sent, recs[d]["spikes"], emb(d), firsts)
            swaps.append(per_word(s, tw, K, diffusion)["lp"])
        t = fwd(sent, spikes, None, firsts, capture=True)
        wt = per_word(t, tw, K, diffusion)
        text = [at(t["h"], 0, t["pos_tok"][np.flatnonzero(tw == k)]) for k in range(K)]
        ao = off(lambda: fwd(sent, spikes, E, (0,), capture=True))
        span_off = [at(ao["h"], 0, ao["pos_neural"][torch.as_tensor(frames[k])]) for k in range(K)]
        to = off(lambda: fwd(sent, spikes, None, firsts, capture=True))
        wto = per_word(to, tw, K, diffusion)
        text_off = [at(to["h"], 0, to["pos_tok"][np.flatnonzero(tw == k)]) for k in range(K)]
        d0 = max(float(np.abs(np.stack(span)[:, 0].astype(np.float32) - np.stack(span_off)[:, 0]).max()),
                 float(np.abs(np.stack(text)[:, 0].astype(np.float32) - np.stack(text_off)[:, 0]).max()))
        checks["point0"] = max(checks["point0"], d0)
        if d0 != 0.0:
            raise RuntimeError(f"{name}: trial {j}: point 0 differs with the LoRA off ({d0})")
        words = sent.split()
        for k in range(K):
            R["trial"].append(j), R["k"].append(k), R["word"].append(normalize(words[k])), R["n_tok"].append(w["n_tok"][k])
            R["span"].append(span[k]), R["span_off"].append(span_off[k]), R["text"].append(text[k])
            R["text_off"].append(text_off[k]), R["pred"].append(pred[k])
            for key in ("lp", "ent", "top", "hit"):
                R[key].append(w[key][k])
            R["lp_swap"].append([s[k] for s in swaps]), R["prior"].append(wt["lp"][k]), R["prior_off"].append(wto["lp"][k])
        if (n_done + 1) % 100 == 0:
            say(f"{name}: {n_done + 1}/{len(trials)} reference trials ({(time.time() - t0) / 60:.1f} min)")

    S = {"trial": [], "err": [], "n_ref": []}
    if hyps is not None:
        from bit_experiments.textmetrics import word_errors

        n_h = len(hyps) if not args.limit else min(len(hyps), max(trials) + 1)
        for j in range(n_h):
            if hyps["reference"][j] != recs[j]["sentence"]:
                raise RuntimeError(f"{name}: own-output row {j} has another reference than val trial {j}")
            if args.limit and j not in trials:
                continue
            hyp = str(hyps["real"][j]).strip()
            e, n_ref = word_errors(recs[j]["sentence"], hyp)
            S["trial"].append(j), S["err"].append(e), S["n_ref"].append(n_ref)
            hw = hyp.split()
            if not hw:
                continue
            firsts, _ = firsts_of(hyp)
            E, spikes = emb(j), recs[j]["spikes"]
            a = fwd(hyp, spikes, E, firsts, capture=True)
            tw, K = word_token_index(tok, hyp, len(a["tgt"]))
            w = per_word(a, tw, K, diffusion)
            wt = per_word(fwd(hyp, spikes, None, firsts), tw, K, diffusion)
            wto = per_word(off(lambda: fwd(hyp, spikes, None, firsts)), tw, K, diffusion)
            wrong = align_wrong(recs[j]["sentence"], hw)
            for k in range(K):
                if w["first"][k] < 0:
                    continue
                H["trial"].append(j), H["k"].append(k), H["word"].append(normalize(hw[k])), H["n_tok"].append(w["n_tok"][k])
                H["pred"].append(at(a["h"], k + 1 if diffusion else 0, a["pos_pred"][w["first"][k]]))
                for key in ("lp", "ent", "top"):
                    H[key].append(w[key][k])
                H["prior"].append(wt["lp"][k]), H["prior_off"].append(wto["lp"][k]), H["wrong"].append(wrong[k])
            if (j + 1) % 200 == 0:
                say(f"{name}: {j + 1}/{n_h} own-output trials ({(time.time() - t0) / 60:.1f} min)")
    cap.remove()
    if ml.trained_scales(mods) != base:
        raise RuntimeError(f"{name}: LoRA scales not restored")

    def arr(v, kind=None):
        return np.stack(v) if kind == "state" else np.asarray(v)

    save = {}
    for prefix, D in (("", R), ("h_", H)):
        for key, v in D.items():
            if not v:
                continue
            save[prefix + key] = arr(v, "state" if key in ("span", "span_off", "text", "text_off", "pred") else None)
        if D["word"]:
            save[prefix + "logfreq"] = np.log1p([freq.get(x, 0) for x in D["word"]])
    save |= {"s_" + k: np.asarray(v) for k, v in S.items()}
    np.savez(out / "states.npz", **save)
    info_out = {"run": name, "diffusion": diffusion, "n_trials": len(trials), "eligibility": info,
                "n_words": len(R["trial"]), "n_own_words": len(H["trial"]), "checks": checks, "load": load,
                "points": POINTS, "minutes": round((time.time() - t0) / 60, 1)}
    if torch.cuda.is_available():
        info_out["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "info.json").write_text(json.dumps(info_out, indent=1, default=str))
    say(f"{name}: {info_out['n_words']} words, {info_out['n_own_words']} own-output words, "
        f"{info_out['minutes']} min; checks {checks}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ================================================================ analysis: shared pieces

def fold_of_trials(trial_ids, n_trials_total: int, n_folds: int, seed: int = 0) -> np.ndarray:
    """Fold of each row, from a seeded assignment of every val trial (so the reference and own-output passes agree)."""
    perm = np.random.default_rng(seed).permutation(n_trials_total)
    fold = np.empty(n_trials_total, np.int64)
    fold[perm] = np.arange(n_trials_total) % n_folds
    return fold[np.asarray(trial_ids)]


def inner_split(trials: np.ndarray, seed: int = 1) -> np.ndarray:
    """True for the rows of a held-out fifth of the fitting trials (hyperparameter selection)."""
    u = np.unique(trials)
    held = np.random.default_rng(seed).permutation(u)[: max(1, len(u) // 5)]
    return np.isin(trials, held)


def pca(X: torch.Tensor, q: int):
    """(mean, components [d, q], scale [q]) of the fitting rows; project() gives unit-variance scores."""
    mu = X.mean(0)
    q = min(q, X.shape[0] - 1, X.shape[1])
    _, s, vt = torch.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[:q].T, (s[:q] / max(1, X.shape[0] - 1) ** 0.5).clamp_min(1e-8)


def project(X, p):
    return (X - p[0]) @ p[1] / p[2]


def ridge(X: torch.Tensor, Y: torch.Tensor, lam, intercept=True):
    """Weights of Y ~ X with penalty lam (a number, or one value per column of X), scaled by the number of rows; the
    intercept (last weight) is not penalised."""
    n_col = X.shape[1]
    if intercept:
        X = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype, device=X.device)], 1)
    pen = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    pen[:n_col] = torch.as_tensor(lam, dtype=X.dtype, device=X.device)
    return torch.linalg.solve(X.T @ X + torch.diag(pen * len(X)), X.T @ Y)


def apply(X, W, intercept=True):
    return X @ W[:-1] + W[-1] if intercept else X @ W


def cluster_sums(values: np.ndarray, trials: np.ndarray, uniq: np.ndarray):
    """Per-trial sums and counts of finite values (values [..., N] over rows; result [..., T])."""
    idx = np.searchsorted(uniq, trials)
    ok = np.isfinite(values)
    v = np.where(ok, values, 0.0)
    S = np.zeros(values.shape[:-1] + (len(uniq),))
    C = np.zeros_like(S)
    np.add.at(S, (..., idx), v)
    np.add.at(C, (..., idx), ok.astype(float))
    return S, C


def boot_draws(n_units: int, n_boot: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_units, (n_boot, n_units))


def boot_means(S, C, draws) -> np.ndarray:
    """[n_boot, ...]: cluster-bootstrap means from per-trial sums / counts [..., T]."""
    s, c = S[..., draws].sum(-1), C[..., draws].sum(-1)
    return np.moveaxis(s / np.maximum(c, 1), -1, 0)


def ci(point, draws) -> list[float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


# ================================================================ T4

def rank_accuracy(pred: torch.Tensor, cand: torch.Tensor, allowed: torch.Tensor, min_cand: int) -> torch.Tensor:
    """Per row i: the share of allowed candidates j whose cosine with pred[i] is below that of cand[i] (ties 0.5);
    NaN with fewer than min_cand candidates."""
    sim = F.normalize(pred, dim=-1) @ F.normalize(cand, dim=-1).T
    own = sim.diagonal()[:, None]
    win = ((own > sim).float() + 0.5 * (own == sim).float()) * allowed
    n = allowed.sum(1)
    return torch.where(n >= min_cand, win.sum(1) / n.clamp_min(1), torch.full_like(own[:, 0], float("nan")))


def top1(pred: torch.Tensor, cand: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Per row i: 1 if cand[i] has a higher cosine with pred[i] than every allowed candidate."""
    sim = F.normalize(pred, dim=-1) @ F.normalize(cand, dim=-1).T
    return (sim.diagonal() > sim.masked_fill(~allowed, -2.0).max(1).values).float()


def candidates(k, word, length=None) -> torch.Tensor:
    """allowed[i, j]: same word index, another word type (and, with length, word lengths within one character)."""
    k, word = np.asarray(k), np.asarray(word)
    A = (k[:, None] == k[None]) & (word[:, None] != word[None])
    if length is not None:
        A &= np.abs(np.asarray(length)[:, None] - np.asarray(length)[None]) <= 1
    return torch.as_tensor(A)


def neighbour_index(trial: np.ndarray, k: np.ndarray, offset: int) -> np.ndarray:
    """Row of word k + offset of the same trial, or -1."""
    where = {(t, kk): i for i, (t, kk) in enumerate(zip(trial.tolist(), k.tolist()))}
    return np.array([where.get((t, kk + offset), -1) for t, kk in zip(trial.tolist(), k.tolist())])


T4_KINDS = ("map", "map_len", "shuf", "nomap", "map_prev", "map_next", "top1_map", "top1_nomap")


def t4_scores(X, Y, trial, k, word, fold, device, shuffle_seed=0) -> dict:
    """Per-word rank accuracies [n_points, N] for one variant (X = span states, Y = text states, [N, n_points, d]):
    map (offset 0), map_len (length-matched candidates), new (is the word's type absent from its fold's fitting
    targets), shuf (map fitted on pairs shuffled within word index), nomap, map_prev / map_next (targets k -/+ 1),
    top1_map / top1_nomap (is the word's own text state the nearest among all held-out words of other types)."""
    N, n_pts, _ = X.shape
    kinds = list(T4_KINDS)
    out = {name: np.full((n_pts, N), np.nan) for name in kinds}
    new = np.zeros(N, bool)
    length = np.array([len(w) for w in word])
    nb = {-1: neighbour_index(trial, k, -1), 1: neighbour_index(trial, k, 1)}
    rng = np.random.default_rng(shuffle_seed)
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        new[te] = ~np.isin(word[te], word[tr])
        inner = inner_split(trial[tr])
        A = candidates(k[te], word[te]).to(device)
        A_len = candidates(k[te], word[te], length[te]).to(device)
        A_all = torch.as_tensor(word[te][:, None] != word[te][None]).to(device)
        perm = tr.copy()  # shuffled targets: a random other fitting row with the same word index
        for kk in np.unique(k[tr]):
            rows = np.flatnonzero(k[tr] == kk)
            perm[rows] = tr[rows[rng.permutation(len(rows))]]
        for p in range(n_pts):
            Xp = torch.as_tensor(X[:, p].astype(np.float32), device=device)
            Yp = torch.as_tensor(Y[:, p].astype(np.float32), device=device)
            px, py = pca(Xp[tr], RULES["pcs"]), pca(Yp[tr], RULES["pcs"])
            Zx, Zy = project(Xp, px), project(Yp, py)

            def fit_eval(src_rows, tgt_rows, eval_src, eval_tgt, allowed):
                """Ridge from Zx[src] to Zy[tgt] (lambda by the inner split), rank accuracy on the evaluation rows."""
                s_in, t_in = torch.as_tensor(src_rows), torch.as_tensor(tgt_rows)
                hold = torch.as_tensor(inner[np.searchsorted(tr, src_rows)])
                best, best_lam = -1.0, RULES["lambdas"][0]
                if hold.any() and (~hold).any():
                    Ah = candidates(k[tgt_rows][hold.numpy()], word[tgt_rows][hold.numpy()]).to(device)
                    for lam in RULES["lambdas"]:
                        W = ridge(Zx[s_in[~hold]], Zy[t_in[~hold]], lam)
                        r = rank_accuracy(apply(Zx[s_in[hold]], W), Zy[t_in[hold]], Ah, RULES["min_candidates"])
                        r = float(torch.nanmean(r)) if torch.isfinite(r).any() else -1.0
                        if r > best:
                            best, best_lam = r, lam
                W = ridge(Zx[s_in], Zy[t_in], best_lam)
                return rank_accuracy(apply(Zx[torch.as_tensor(eval_src)], W), Zy[torch.as_tensor(eval_tgt)], allowed,
                                     RULES["min_candidates"]).cpu().numpy(), W

            te_t = torch.as_tensor(te)
            out["map"][p, te], W = fit_eval(tr, tr, te, te, A)
            out["map_len"][p, te] = rank_accuracy(apply(Zx[te_t], W), Zy[te_t], A_len,  # same map, stricter candidates
                                                  RULES["min_candidates"]).cpu().numpy()
            out["top1_map"][p, te] = top1(apply(Zx[te_t], W), Zy[te_t], A_all).cpu().numpy()
            out["top1_nomap"][p, te] = top1(Xp[te_t] - px[0], Yp[te_t] - py[0], A_all).cpu().numpy()
            out["shuf"][p, te] = fit_eval(tr, perm, te, te, A)[0]
            for name, o in (("map_prev", -1), ("map_next", 1)):
                ok_tr, ok_te = tr[nb[o][tr] >= 0], te[nb[o][te] >= 0]
                if len(ok_tr) < 50 or len(ok_te) < 10:
                    continue
                tgt_te = nb[o][ok_te]
                At = candidates(k[tgt_te], word[tgt_te]).to(device)
                out[name][p, ok_te] = fit_eval(ok_tr, nb[o][ok_tr], ok_te, tgt_te, At)[0]
            # no map: the centred states themselves (one residual stream)
            out["nomap"][p, te] = rank_accuracy(Xp[te_t] - px[0], Yp[te_t] - py[0], A,
                                                RULES["min_candidates"]).cpu().numpy()
    return out | {"new": new}


def meeting_point(curve: np.ndarray) -> np.ndarray:
    """curve [..., n_points] of rank accuracy: the layer of the first point reaching half of max(curve - 0.5); NaN if
    the maximum isn't above chance."""
    c = curve - 0.5
    m = c.max(-1, keepdims=True)
    first = np.argmax(c >= RULES["half_max"] * m, axis=-1)
    return np.where(m[..., 0] > 0, np.asarray(POINTS, float)[first], np.nan)


def t4_summary(sc: dict, trial: np.ndarray, draws: np.ndarray, uniq: np.ndarray) -> dict:
    """sc: {"tuned": t4_scores, "base": t4_scores}. Curves, and the statistics the claims read (with draws)."""
    res, keep = {"curves": {}}, {}
    B = {}
    for variant, s in sc.items():
        for name in T4_KINDS:
            S, C = cluster_sums(s[name], trial, uniq)
            B[variant, name] = (S.sum(-1) / np.maximum(C.sum(-1), 1), boot_means(S, C, draws))
            res["curves"][f"{variant}_{name}"] = [round(float(x), 4) for x in B[variant, name][0]]
        for name in ("map", "shuf"):  # new words only
            S, C = cluster_sums(np.where(s["new"][None], s[name], np.nan), trial, uniq)
            B[variant, name + "_new"] = (S.sum(-1) / np.maximum(C.sum(-1), 1), boot_means(S, C, draws))
            res["curves"][f"{variant}_{name}_new"] = [round(float(x), 4) for x in B[variant, name + "_new"][0]]
        res[f"n_words_{variant}"] = int(np.isfinite(s["map"][0]).sum())
        res[f"n_new_{variant}"] = int((np.isfinite(s["map"][0]) & s["new"]).sum())
    pt, dr = B["tuned", "map"]
    res["best_point"] = POINTS[int(pt.argmax())]
    res["best"] = ci(pt.max(), dr.max(1))
    for tag, a, b in (("T4a", "map", "shuf"), ("T4a_new", "map_new", "shuf_new")):
        d = B["tuned", a][1].max(1) - B["tuned", b][1].max(1)
        res[tag] = ci(B["tuned", a][0].max() - B["tuned", b][0].max(), d)
    res["meeting_point"] = ci(float(meeting_point(pt)), meeting_point(dr))
    keep["meeting_draws"] = meeting_point(dr)
    if "base" in sc:
        bp, bd = B["base", "map"]
        star = dr.argmax(1)
        rows = np.arange(len(dr))
        res["T4c"] = ci(pt.max() - bp[pt.argmax()], dr[rows, star] - bd[rows, star])
    # T4d: the no-map point picked on one seeded half of the trials, scored on the other
    half = np.random.default_rng(7).permutation(len(uniq)) < len(uniq) // 2
    for variant in sc:
        S, C = cluster_sums(sc[variant]["nomap"], trial, uniq)
        keep[variant] = (S, C)
    S, C = keep["tuned"]
    p_star = int((S[:, half].sum(-1) / np.maximum(C[:, half].sum(-1), 1)).argmax())
    ev = np.flatnonzero(~half)
    d2 = boot_draws(len(ev), len(draws), 11)
    m = boot_means(S[p_star, ev], C[p_star, ev], d2)
    point = S[p_star, ev].sum() / max(C[p_star, ev].sum(), 1)
    res["T4d"] = {"point": POINTS[p_star], "rank_accuracy": ci(point, m)}
    if "base" in sc:
        Sb, Cb = keep["base"]
        mb = boot_means(Sb[p_star, ev], Cb[p_star, ev], d2)
        res["T4d"]["tuned_minus_base"] = ci(point - Sb[p_star, ev].sum() / max(Cb[p_star, ev].sum(), 1), m - mb)
    return res, keep["meeting_draws"]


# ================================================================ T6

def base_matrix(z: dict, prefix: str = "") -> np.ndarray:
    return np.column_stack([np.asarray(z[prefix + f], np.float64) for f in BASE_FEATURES])


def expand(Bm: np.ndarray, mu=None, sd=None):
    """Standardised baseline features with their squares."""
    if mu is None:
        mu, sd = np.nanmean(Bm, 0), np.nanstd(Bm, 0)
        sd = np.where(sd > 0, sd, 1.0)
    Z = np.nan_to_num((Bm - mu) / sd)
    return np.column_stack([Z, Z ** 2]), mu, sd


def r2(y, yhat) -> float:
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def r2_boot(y, yhat, trial, uniq, draws) -> np.ndarray:
    S = {n: cluster_sums(v, trial, uniq)[0] for n, v in (("e", (y - yhat) ** 2), ("y", y), ("yy", y ** 2))}
    n = cluster_sums(y, trial, uniq)[1]
    e, sy, syy, nn = (v[draws].sum(1) for v in (S["e"], S["y"], S["yy"], n))
    return 1 - e / np.maximum(syy - sy ** 2 / np.maximum(nn, 1), 1e-12)


def t6_fit(pred, Bm, y, trial, fold, device, h_pred=None, h_trial=None, h_fold=None) -> dict:
    """Held-out predictions of y (brain dependence) from the baseline features, and from baseline + PCs of the
    prediction state at the point picked on the inner split. Also the state-only score of the combined model (its
    PC part) for the held-out rows and, by fold, for the own-output rows; and state-only R^2 per point."""
    N, n_pts, _ = pred.shape
    yb, ybp, g = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    state_only = np.full((n_pts, N), np.nan)
    g_h = None if h_pred is None else np.full(len(h_pred), np.nan)
    picked = []
    yt = torch.as_tensor(y, dtype=torch.float64, device=device)
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        inner = inner_split(trial[tr])
        fit, hold = tr[~inner], tr[inner]
        Xb, mu, sd = expand(Bm[tr])
        Xb_all = torch.as_tensor(expand(Bm, mu, sd)[0], device=device)
        nb = Xb_all.shape[1]
        yb[te] = apply(Xb_all[te], ridge(Xb_all[tr], yt[tr], 1e-3)).cpu().numpy()
        best = (-np.inf, 0, RULES["lambdas"][0])
        proj = {}
        for p in range(n_pts):
            Xp = torch.as_tensor(pred[:, p].astype(np.float32), device=device).double()
            pc = pca(Xp[tr], RULES["pcs"])
            Z = project(Xp, pc)
            proj[p] = (pc, Z)
            XX = torch.cat([Xb_all, Z], 1)
            so_best = (-np.inf, None)
            for lam in RULES["lambdas"]:
                pen = torch.cat([torch.full((nb,), 1e-3), torch.full((Z.shape[1],), lam)]).to(device)
                W = ridge(XX[fit], yt[fit], pen)
                score = r2(y[hold], apply(XX[hold], W).cpu().numpy())
                if score > best[0]:
                    best = (score, p, lam)
                Ws = ridge(Z[fit], yt[fit], lam)
                s2 = r2(y[hold], apply(Z[hold], Ws).cpu().numpy())
                if s2 > so_best[0]:
                    so_best = (s2, lam)
            state_only[p, te] = apply(Z[te], ridge(Z[tr], yt[tr], so_best[1])).cpu().numpy()
        _, p, lam = best
        pc, Z = proj[p]
        XX = torch.cat([Xb_all, Z], 1)
        pen = torch.cat([torch.full((nb,), 1e-3), torch.full((Z.shape[1],), lam)]).to(device)
        W = ridge(XX[tr], yt[tr], pen)
        ybp[te] = apply(XX[te], W).cpu().numpy()
        w_state = W[nb:-1]
        g[te] = (Z[te] @ w_state).cpu().numpy()
        picked.append({"fold": int(f), "point": POINTS[p], "lambda": lam})
        if h_pred is not None:
            rows = np.flatnonzero(h_fold == f)
            if len(rows):
                Hp = torch.as_tensor(h_pred[rows, p].astype(np.float32), device=device).double()
                g_h[rows] = (project(Hp, pc) @ w_state).cpu().numpy()
    return {"yb": yb, "ybp": ybp, "g": g, "g_h": g_h, "state_only": state_only, "picked": picked}


def logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, n_iter: int = 50) -> np.ndarray:
    """Weights (last = intercept) of an L2 logistic regression, by Newton steps."""
    X1 = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(X1.shape[1])
    pen = np.full(X1.shape[1], l2 * len(X))
    pen[-1] = 0
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        grad = X1.T @ (p - y) + pen * w
        Hm = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(pen + 1e-8)
        step = np.linalg.solve(Hm, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = label == 1, label == 0
    if not pos.any() or not neg.any():
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def detector(Xa: np.ndarray, Xb: np.ndarray, label: np.ndarray, trial: np.ndarray, fold: np.ndarray, n_boot: int) -> dict:
    """Held-out error-detector scores from features Xa (baseline) and Xb (baseline + the direction's score), AUROCs
    and the trial-cluster bootstrap of their difference."""
    ok = np.isfinite(label) & np.isfinite(Xb).all(1)
    Xa, Xb, label, trial, fold = Xa[ok], Xb[ok], label[ok], trial[ok], fold[ok]
    sa, sb = np.full(len(label), np.nan), np.full(len(label), np.nan)
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        if label[tr].min() == label[tr].max():
            continue
        for X, s in ((Xa, sa), (Xb, sb)):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            w = logistic((X[tr] - mu) / sd, label[tr])
            s[te] = np.column_stack([(X[te] - mu) / sd, np.ones(te.sum())]) @ w
    fin = np.isfinite(sa) & np.isfinite(sb)
    sa, sb, label, trial = sa[fin], sb[fin], label[fin], trial[fin]
    if not len(label) or label.min() == label.max():  # nothing to detect (e.g. no derailed sentence)
        nan = float("nan")
        return {"n": int(len(label)), "n_positive": int(label.sum()), "auroc_baseline": nan,
                "auroc_with_direction": nan, "gain": [nan, nan, nan]}
    a, b = auroc(sa, label), auroc(sb, label)
    uniq = np.unique(trial)
    rows = [np.flatnonzero(trial == t) for t in uniq]
    rng = np.random.default_rng(3)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(uniq), len(uniq))])
        d.append(auroc(sb[idx], label[idx]) - auroc(sa[idx], label[idx]))
    return {"n": int(len(label)), "n_positive": int(label.sum()), "auroc_baseline": a, "auroc_with_direction": b,
            "gain": ci(b - a, np.asarray(d))}


def analyse_run(d: Path, device, n_val: int = 713) -> dict:
    z = dict(np.load(d / "states.npz", allow_pickle=False))
    info = json.loads((d / "info.json").read_text())
    trial, k, word = z["trial"], z["k"], z["word"].astype(str)
    fold = fold_of_trials(trial, max(n_val, int(trial.max()) + 1), RULES["n_folds"])
    uniq = np.unique(trial)
    draws = boot_draws(len(uniq), RULES["n_boot"])
    res = {"run": d.name, "diffusion": info["diffusion"], "n_trials": int(len(uniq)), "n_words": int(len(trial)),
           "checks": info["checks"]}

    # ---- T4
    sc = {"tuned": t4_scores(z["span"], z["text"], trial, k, word, fold, device),
          "base": t4_scores(z["span_off"], z["text_off"], trial, k, word, fold, device)}
    res["T4"], meet = t4_summary(sc, trial, draws, uniq)
    np.savez(d / "t4.npz", trial=trial, meeting_draws=meet,
             **{f"{v}_{n}": a for v, s in sc.items() for n, a in s.items()})

    # ---- T6
    y = z["lp"] - z["lp_swap"].mean(1)
    lo, hi = np.percentile(y, RULES["winsor"])
    y = np.clip(y, lo, hi)
    Bm = base_matrix(z)
    has_h = "h_pred" in z
    h_fold = fold_of_trials(z["h_trial"], max(n_val, int(z["h_trial"].max()) + 1), RULES["n_folds"]) if has_h else None
    fit = t6_fit(z["pred"], Bm, y, trial, fold, device, z["h_pred"] if has_h else None,
                 z["h_trial"] if has_h else None, h_fold)
    t6 = {"delta": {"mean": float(y.mean()), "median": float(np.median(y)), "share_below_0.5": float((y < 0.5).mean())},
          "r2_baseline": r2(y, fit["yb"]), "r2_with_state": r2(y, fit["ybp"]), "picked": fit["picked"]}
    db = r2_boot(y, fit["ybp"], trial, uniq, draws) - r2_boot(y, fit["yb"], trial, uniq, draws)
    t6["T6a"] = ci(t6["r2_with_state"] - t6["r2_baseline"], db)
    t6["state_only_r2"] = [round(r2(y, fit["state_only"][p]), 4) for p in range(len(POINTS))]
    if has_h:
        hB = base_matrix(z, "h_")
        Xa = expand(hB)[0]
        Xb = np.column_stack([Xa, fit["g_h"]])
        wrong = z["h_wrong"].astype(float)
        t6["T6b"] = detector(Xa, Xb, wrong, z["h_trial"], h_fold, RULES["n_boot"])
        # sentences: derailed = sentence WER >= 100%
        s_trial = z["s_trial"]
        derailed = dict(zip(s_trial.tolist(), (z["s_err"] >= z["s_n_ref"]).astype(float).tolist()))
        ht = z["h_trial"]
        rows = {t: np.flatnonzero(ht == t) for t in np.unique(ht)}
        feats, feats_g, lab, tr_s = [], [], [], []
        for t, idx in rows.items():
            if not np.isfinite(fit["g_h"][idx]).all():
                continue
            base_f = [z["h_lp"][idx].mean(), z["h_lp"][idx].min(), z["h_ent"][idx].mean(), z["h_top"][idx].mean(),
                      len(idx)]
            feats.append(base_f)
            feats_g.append(base_f + [fit["g_h"][idx].mean(), fit["g_h"][idx].min()])
            lab.append(derailed[t]), tr_s.append(t)
        tr_s = np.asarray(tr_s)
        s_fold = fold_of_trials(tr_s, max(n_val, int(tr_s.max()) + 1), RULES["n_folds"])
        t6["T6c"] = detector(np.asarray(feats), np.asarray(feats_g), np.asarray(lab), tr_s, s_fold, RULES["n_boot"])
        t6["T6c"]["read_as_claim"] = bool(t6["T6c"]["n_positive"] >= RULES["min_derailed"])
        t6["own_output"] = {"n_words": int(np.isfinite(wrong).sum()), "wrong_rate": float(np.nanmean(wrong)),
                            "derailed": int(sum(derailed.values())), "n_sentences": len(derailed)}
    res["T6"] = t6
    np.savez(d / "t6.npz", trial=trial, y=y, yb=fit["yb"], ybp=fit["ybp"], g=fit["g"],
             **({"g_h": fit["g_h"], "h_trial": z["h_trial"]} if has_h else {}))
    (d / "analysis.json").write_text(json.dumps(res, indent=1))
    return res


def analyse(out: Path, device, only=None) -> dict:
    res = {"rules": RULES, "runs": {}, "claims": {}}
    for d in sorted(out.iterdir()):
        if not (d / "states.npz").exists() or (only and d.name not in only):
            continue
        if (d / "analysis.json").exists() and not only:
            res["runs"][d.name] = json.loads((d / "analysis.json").read_text())
            continue
        t0 = time.time()
        res["runs"][d.name] = analyse_run(d, device)
        say(f"{d.name}: analysed in {(time.time() - t0) / 60:.1f} min")
    R, c = res["runs"], res["claims"]
    for kind, seeds in (("ar", B_AR), ("diffusion", B_DIFF)):
        have = [s for s in seeds if s in R]
        if len(have) < 3:
            continue
        c[f"T4a_{kind}"] = {"value": {s: R[s]["T4"]["T4a"] for s in have},
                            "holds": all(R[s]["T4"]["T4a"][1] > 0 for s in have)}
        c[f"T4a_new_{kind}"] = {"value": {s: R[s]["T4"]["T4a_new"] for s in have},
                                "holds": all(R[s]["T4"]["T4a_new"][1] > 0 for s in have)}
        c[f"T4c_{kind}"] = {"value": {s: R[s]["T4"]["T4c"] for s in have},
                            "holds": all(R[s]["T4"]["T4c"][1] > 0 for s in have)}
        c[f"T4d_{kind}"] = {"value": {s: R[s]["T4"]["T4d"] for s in have},
                            "holds": all(R[s]["T4"]["T4d"]["rank_accuracy"][1] > 0.5 for s in have)}
        c[f"T6a_{kind}"] = {"value": {s: R[s]["T6"]["T6a"] for s in have},
                            "holds": all(R[s]["T6"]["T6a"][1] > 0 for s in have)}
        if all("T6b" in R[s]["T6"] for s in have):
            c[f"T6b_{kind}"] = {"value": {s: R[s]["T6"]["T6b"]["gain"] for s in have},
                                "holds": all(R[s]["T6"]["T6b"]["gain"][1] > 0 for s in have)}
            c[f"T6c_{kind}"] = {"value": {s: R[s]["T6"]["T6c"]["gain"] for s in have},
                                "read_as_claim": all(R[s]["T6"]["T6c"]["read_as_claim"] for s in have),
                                "holds": all(R[s]["T6"]["T6c"]["gain"][1] > 0 for s in have)}
    if all(s in R for s in B_AR + B_DIFF):  # T4b: the pair rule on the meeting point (same trials, same draws)
        pairs = {}
        for a, b in zip(B_AR, B_DIFF):
            da = np.load(out / a / "t4.npz")["meeting_draws"]
            db = np.load(out / b / "t4.npz")["meeting_draws"]
            pairs[f"{a} - {b}"] = ci(R[a]["T4"]["meeting_point"][0] - R[b]["T4"]["meeting_point"][0], da - db)
        v = list(pairs.values())
        c["T4b"] = {"value": pairs, "holds": bool((v[0][1] > 0 or v[0][2] < 0)
                                                  and all(np.sign(x[0]) == np.sign(v[0][0]) for x in v[1:]))}
    (out / "states.json").write_text(json.dumps(res, indent=1))
    write_md(out, res)
    return res


def write_md(out: Path, res: dict) -> None:
    def f(x, nd=3):
        return f"{x[0]:.{nd}f} [{x[1]:.{nd}f}, {x[2]:.{nd}f}]"

    L = ["# T4 and T6 (docs/MECH_INTERP.md §6n)", "", "## T4: rank accuracy of a word's text state from its neural span "
         "(chance 0.5)", "",
         "| run | words | best point | best | − shuffled map (T4a) | new words (T4a-new) | meeting point | tuned − base "
         "(T4c) | no map (T4d) | no map tuned − base |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["runs"].items():
        t = r["T4"]
        L.append(f"| {name} | {t['n_words_tuned']} | {t['best_point']} | {f(t['best'])} | {f(t['T4a'])} | "
                 f"{f(t['T4a_new'])} | {f(t['meeting_point'], 1)} | {f(t['T4c'])} | "
                 f"{f(t['T4d']['rank_accuracy'])} @ {t['T4d']['point']} | {f(t['T4d']['tuned_minus_base'])} |")
    L += ["", "### Curves over points " + str(POINTS), ""]
    for name, r in res["runs"].items():
        for key in ("tuned_map", "tuned_shuf", "tuned_map_new", "tuned_map_len", "tuned_nomap", "tuned_map_prev",
                    "tuned_map_next", "base_map", "base_nomap", "tuned_top1_map", "tuned_top1_nomap", "base_top1_map",
                    "base_top1_nomap"):
            L.append(f"- {name} {key}: " + " ".join(f"{x:.3f}" for x in r["T4"]["curves"][key]))
    L += ["", "## T6: brain dependence from the prediction state", "",
          "| run | mean Δ (nats) | R² baseline | R² + state | gain (T6a) | points picked | wrong-word AUROC baseline | "
          "+ direction | gain (T6b) | derailed n | derailed AUROC gain (T6c) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["runs"].items():
        t = r["T6"]
        b, cc = t.get("T6b"), t.get("T6c")
        L.append(f"| {name} | {t['delta']['mean']:.2f} | {t['r2_baseline']:.3f} | {t['r2_with_state']:.3f} | "
                 f"{f(t['T6a'])} | {[p['point'] for p in t['picked']]} | "
                 + (f"{b['auroc_baseline']:.3f} | {b['auroc_with_direction']:.3f} | {f(b['gain'])} | "
                    f"{cc['n_positive']} | {f(cc['gain'])} |" if b else " | | | | |"))
    L += ["", "State-only R² per point:", ""]
    for name, r in res["runs"].items():
        L.append(f"- {name}: " + " ".join(f"{x:.3f}" for x in r["T6"]["state_only_r2"]))
    L += ["", "## Claims", ""]
    for k, v in res["claims"].items():
        L.append(f"- **{k}:** {'holds' if v['holds'] else 'does not hold'}"
                 + ("" if v.get("read_as_claim", True) else " (descriptive: too few derailed sentences)"))
    (out / "states.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--limit", type=int, help="first N eligible trials (smoke tests)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "states")
    ap.add_argument("--hyps", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "lora")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--no-analysis", action="store_true")
    ap.add_argument("--device", help="default: cuda if available")
    args = ap.parse_args()
    args.out, args.hyps = args.out.resolve(), args.hyps.resolve()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not args.analyse_only:
        import yaml

        from bit_experiments import neural_ablations as na
        from bit_experiments import phoneme_frames as pf
        from bit_experiments import stage1

        cfg = yaml.safe_load(args.config.read_text())
        ds = pf.load_t15(stage1.bit_sentence_config())
        labels = pf.load_labels(na.resolve(cfg["labels"]))[0]
        freq = Counter(w for s in labels["train"]["sentences"] for w in normalize(s).split())
        for s in [s for s in list(ds) if s != "val"]:
            del ds[s]
        say(f"data loaded (device {device}); {len(freq)} training word types")
        for name in args.runs:
            run_one(name, cfg, ds, labels, freq, args, device)
    if args.no_analysis:
        return 0
    res = analyse(args.out, device, None)
    print(json.dumps({k: v["holds"] for k, v in res["claims"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
