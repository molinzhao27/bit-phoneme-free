#!/usr/bin/env python
"""Phase 1, batch 2, LLM side (docs/MECH_INTERP.md §6e; rules fixed there before any run).

    <bit env>/python scripts/mechinterp_llm_batch2.py [--runs ...] [--n-trials 128] [--out results/mechinterp/phase1/batch2]
    <bit env>/python scripts/mechinterp_llm_batch2.py --analyse-only [--out ...]

Same 128 BIT-val trials as batch 1 (mechinterp_llm_phase1.phase1_trials, seed 1). Donors are drawn once for every word
of those trials, before any model is loaded (seed + 200; exactly the same frame-span length: a different word d, a
third word w, the same word where one exists), so every run uses the same donors.

- Part N (neighbour test): per word k, one batch of 8 rows at the LLM's neural input: clean; own span mean-ablated;
  previous word's span mean-ablated / replaced by word k-1's same-word donor / by its different-word donor; the same
  three for the next word. Scores of word k: AR teacher forcing; diffusion fair layout (word k's tokens and all later
  ones masked) and one-word-masked layout (only word k's tokens masked).
- Part P (layer-wise patching), for words whose own-span ablation costs >= 0.1 nats (AR / diffusion fair layout) and
  that have d and w: batches of 16 rows, row 0 the clean recipient, rows 1..15 one patch point each (POINTS: the
  residual entering layer 0, 2, ..., 26, and the last layer's output). Conditions S (the span's residual swapped for
  the donor span's, stored from the donor's own forward), R_span / R_other / R_all (input transplant, then the clean
  residual restored from row 0 at the point on the span / the other neural positions / all neural positions), each
  for d and w, scoring word k in the original sentence and the substituted word in the sentence with d in place of k.

Outputs: <out>/<run>/{neighbour.json, patch.json, info.json}, <out>/batch2.{json,md}.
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

import mechinterp_llm_phase1 as p1  # noqa: E402
import mechinterp_llm_pilot as pil  # noqa: E402
import run_probes_foils as rpf  # noqa: E402
from bit_experiments import foils as fo  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402
from bit_experiments.mechinterp_patch import Patcher  # noqa: E402

B_AR = ["B_ssl_s42", "B_ssl_s43", "B_ssl_s44"]
B_DIFF = ["B_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s43", "B_ssl_aero-1-audio-diffusion_s44"]
RUNS = B_AR + B_DIFF + ["A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42", "C_ssl_l14_b1024_s42",
                        "C_ssl_aero-1-audio-diffusion_s42"]
POINTS = list(range(0, 27, 2)) + [28]
INTERIOR = [i for i, L in enumerate(POINTS) if 2 <= L <= 26]
CONDS = ["S", "R_span", "R_other", "R_all"]
N_ROWS = ["clean", "own", "prev", "prev_same", "prev_diff", "next", "next_same", "next_diff"]
RULES = {  # docs/MECH_INTERP.md §6e
    "affected_min_nats": 0.1, "self_swap_pairs": 3, "text_indep_max_rel": 1e-6, "self_swap_abort_nats": 1.0,
    "noop_max_nats": 0.05,
    "readout_frac": 0.5, "spread_min": 0.10, "n_boot": 2000, "points": POINTS, "interior_layers": [2, 26],
}


def say(msg: str) -> None:
    print(f"[batch2] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- forward passes

@torch.no_grad()
def scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype, on_pos=None, mask_from=0,
           mask_to=None):
    """(token log p [R, n_tgt], target ids). on_pos(to_seq) is called before the decoder runs, with to_seq mapping
    neural-token indices to sequence positions (diffusion: both copies). AR: teacher forcing. Diffusion: the training
    layout with target tokens mask_from..mask_to (None = to the end) masked, the rest clean."""
    if not diffusion:
        if on_pos is not None:
            on_pos(lambda i: split + i)
        lp, _, tgt = pil.forward_scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype)
        return lp, tgt
    dev = torch.device(device)
    with torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        captured = {}

        def capture(clean, labels):
            captured.update(clean=clean, labels=labels)
            raise fo._Captured

        model.denoising_ce = capture
        try:
            try:
                model(**inputs)
            except fo._Captured:
                pass
        finally:
            del model.denoising_ce
        clean, labels = captured["clean"], captured["labels"]
        decoder, lm_head, embed = model._parts()
        length = labels.shape[1]
        tpos = torch.nonzero(labels[0] != -100)[:, 0]
        masked = torch.zeros_like(labels, dtype=torch.bool)
        masked[:, tpos[mask_from:mask_to]] = True
        n_fill = int(tpos[0]) - (n_prompt + n_frames)
        if n_fill < 0:
            raise RuntimeError(f"prefix {int(tpos[0])} shorter than prompt {n_prompt} + frames {n_frames}")
        if on_pos is not None:
            base = n_fill + split
            on_pos(lambda i: torch.cat([base + i, length + base + i]))
        mask_embed = embed(torch.tensor([model.mask_id], device=labels.device)).to(clean.dtype)
        x = torch.cat([torch.where(masked[..., None], mask_embed, clean), clean], dim=1)
        with model._layout(True):
            hidden = decoder(inputs_embeds=x, labels=torch.where(masked, labels, -100)).last_hidden_state[:, :length]
        shifted = labels[:, 1:]
        ok = shifted[0] != -100
        logits = lm_head(hidden[:, :-1][:, ok]).float()
        lp = F.log_softmax(logits, -1).gather(-1, shifted[:, ok][..., None])[..., 0]
        return lp, shifted[0, ok]


class Scorer:
    def __init__(self, model, diffusion, tok, prompt, device, dtype, patcher):
        self.m, self.diffusion, self.tok, self.prompt = model, diffusion, tok, prompt
        self.device, self.dtype, self.p = device, dtype, patcher

    def word(self, sentence, E, spikes, k, layout="fair", plan=None) -> np.ndarray:
        """Summed log p of word k of `sentence` per row of E [R, P, d]. layout (diffusion): 'fair' = word k's tokens
        and all later ones masked, 'one' = only word k's. plan(to_seq) sets the patcher's ops for this forward."""
        R, P = E.shape[:2]
        inputs, n_prompt, split = pil.build_inputs(sentence, spikes, R, self.tok, self.prompt, self.device)
        n_sent = len(self.tok(sentence)["input_ids"])
        tw = p1.text_words(self.tok, sentence, n_sent + 1)
        idx = np.flatnonzero(tw == k)
        first, last = int(idx[0]), int(idx[-1]) + 1
        self.p.clear()
        try:
            with p1.neural_embeds(self.m, E):
                lp, tgt = scores(self.m, self.diffusion, inputs, n_prompt, split, P, self.device, self.dtype,
                                 on_pos=plan, mask_from=first, mask_to=None if layout == "fair" else last)
        finally:
            self.p.clear()
        tw = np.concatenate([tw, np.full(len(tgt) - len(tw), -1)])
        return lp.float().cpu().numpy()[:, tw == k].sum(1)


@torch.no_grad()
def stored_states(sc: Scorer, cap, sentence, E, spikes) -> torch.Tensor:
    """The residual stream at every patch point on the neural positions [n_points, P, d] (CPU), from a one-row
    forward (diffusion: the clean copy; the prefix is the same in both copies)."""
    holder = {}
    cap.h.clear()
    cap.on = True
    try:
        sc.word(sentence, E[None], spikes, 0, plan=lambda f: holder.update(pos=f(torch.arange(E.shape[0]))))
    finally:
        cap.on = False
    pos = holder["pos"][-E.shape[0]:]
    out = torch.stack([cap.h[L][0, pos.to(cap.h[L].device)] for L in POINTS]).cpu()
    cap.h.clear()
    return out


# ---------------------------------------------------------------- donors (model-independent)

def draw_donors(words, trials, seed) -> dict:
    """For every word of the chosen trials: exact-length same / diff / third donors (mechinterp.pick_donors)."""
    rng = np.random.default_rng(seed + 200)
    return {(j, k): mi.pick_donors(words, j, k, rng, len_tol=0.0, same_len_tol=0.0)
            for j in trials for k in range(len(words[j]))}


# ---------------------------------------------------------------- one run

def run_one(name, cfg, ds, labels, words, donors, trials, args, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    config = stage1.bit_sentence_config()
    src = rpf.make_source(name, cfg, config, cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, _, _ = pil.llm_parts(model, diffusion)
    if len(layers) + 1 != len(range(POINTS[-1] + 1)):
        raise RuntimeError(f"{len(layers)} layers; POINTS assume 28")
    cap, patcher = pil.Capture(layers), Patcher(layers)
    sc = Scorer(model, diffusion, tok, prompt, device, dtype, patcher)
    recs = ds[args.split]
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cache = {}

    def emb(t):
        if t not in cache:
            inputs, _, _ = pil.build_inputs(recs[t]["sentence"], recs[t]["spikes"], 1, tok, prompt, device)
            cache[t] = p1.own_embeds(model, inputs, device, dtype)
        return cache[t]

    mean = torch.stack([emb(j).float().mean(0) * emb(j).shape[0] for j in trials]).sum(0) / sum(
        emb(j).shape[0] for j in trials)
    layouts = ["fair", "one"] if diffusion else ["tf"]
    say(f"{name}: diffusion={diffusion}, {len(trials)} trials, layouts {layouts}")

    # ---- Part N (and the affected words for Part P)
    neighbour = []
    for j in trials:
        r, E = recs[j], emb(j)
        spans = [mi.frame_span(f) for _, f in words[j]]
        for k in range(len(words[j])):
            rows, have = [E], {"clean": True}

            def put(key, span, X):
                Y = E.clone()
                if X is not None:
                    a, b = span
                    Y[a:b] = X.to(Y.dtype)
                have[key] = X is not None
                rows.append(Y)

            a, b = spans[k]
            put("own", spans[k], mean.expand(b - a, -1))
            for side, kk in (("prev", k - 1), ("next", k + 1)):
                if 0 <= kk < len(words[j]):
                    sa, sb = spans[kk]
                    put(side, spans[kk], mean.expand(sb - sa, -1))
                    for role, key in (("same", f"{side}_same"), ("diff", f"{side}_diff")):
                        d = donors[(j, kk)][role]
                        X = None
                        if d is not None:
                            da, db = mi.frame_span(words[d[0]][d[1]][1])
                            X = emb(d[0])[da:db]
                        put(key, spans[kk], X)
                else:
                    for key in (side, f"{side}_same", f"{side}_diff"):
                        put(key, None, None)
            Es = torch.stack(rows)
            rec = {"trial": j, "k": k, "word": words[j][k][0], "n_words": len(words[j]), "have": have}
            for lay in layouts:
                s = sc.word(r["sentence"], Es, r["spikes"], k, layout="fair" if lay == "tf" else lay)
                rec[lay] = {key: (float(s[0] - s[i]) if have[key] else None) for i, key in enumerate(N_ROWS)}
                rec[lay]["clean_score"] = float(s[0])
            neighbour.append(rec)
    (out_dir / "neighbour.json").write_text(json.dumps(neighbour))
    say(f"{name}: part N, {len(neighbour)} words, {time.time() - t0:.0f} s")

    # ---- Part P
    main = layouts[0]
    pairs = []
    for rec in neighbour:
        if rec[main]["own"] < RULES["affected_min_nats"]:
            continue
        d = donors[(rec["trial"], rec["k"])]
        if d["diff"] is None or d["third"] is None:
            continue
        pairs.append({"trial": rec["trial"], "k": rec["k"], "word": rec["word"], "donors": d})
    need = set()
    for i, pr in enumerate(pairs):
        for role in ("diff", "third", "same"):
            if pr["donors"][role] is not None:
                t, jj = pr["donors"][role]
                need.add((t,) + mi.frame_span(words[t][jj][1]))
        if i < RULES["self_swap_pairs"]:
            need.add((pr["trial"],) + mi.frame_span(words[pr["trial"]][pr["k"]][1]))
    states = {}
    for t in sorted({x[0] for x in need}):
        full = stored_states(sc, cap, recs[t]["sentence"], emb(t), recs[t]["spikes"])
        for (tt, a, b) in [x for x in need if x[0] == t]:
            states[(tt, a, b)] = full[:, a:b].clone()
    say(f"{name}: part P, {len(pairs)} pairs, stored states of {len({x[0] for x in need})} trials, "
        f"{time.time() - t0:.0f} s")

    n_pts = len(POINTS)
    self_swap, text_indep = [], []
    for i, pr in enumerate(pairs):
        j, k = pr["trial"], pr["k"]
        r, E = recs[j], emb(j)
        a, b = mi.frame_span(words[j][k][1])
        span = torch.arange(a, b)
        others = torch.tensor([x for x in range(E.shape[0]) if not a <= x < b], dtype=torch.long)
        every = torch.arange(E.shape[0])
        sub_words = r["sentence"].split()
        sub_words[k] = words[pr["donors"]["diff"][0]][pr["donors"]["diff"][1]][0]
        sents = {"orig": r["sentence"], "sub": " ".join(sub_words)}
        pr["sub"] = sents["sub"]

        def s_plan(st):
            def plan(to_seq):
                pos = to_seq(span)
                for row, _ in enumerate(POINTS, start=1):
                    v = st[row - 1]
                    sc.p.set(POINTS[row - 1], row, pos, torch.cat([v] * (len(pos) // len(span))))
            return plan

        def r_plan(idx):
            def plan(to_seq):
                pos = to_seq(idx)
                for row, L in enumerate(POINTS, start=1):
                    sc.p.set(L, row, pos)
            return plan

        E_rows = E[None].expand(n_pts + 1, -1, -1)
        if i < RULES["self_swap_pairs"]:
            # text independence (the rule's check): one-row forwards with the original and the substituted sentence
            # give the same residuals at every neural position and patch point
            full = {sn: stored_states(sc, cap, sent, E, r["spikes"]).float() for sn, sent in sents.items()}
            rel = float((full["sub"] - full["orig"]).norm() / full["orig"].norm())
            text_indep.append({"pair": i, "rel": rel})
            if rel > RULES["text_indep_max_rel"]:
                raise RuntimeError(f"text-independence check failed: {text_indep}")
            # self-swap: the S condition's noise floor (one-row states into a 16-row forward); abort only at a gross
            # error (misplaced positions would cost several nats)
            own_st = states[(j, a, b)]
            for sn, sent in sents.items():
                s = sc.word(sent, E_rows, r["spikes"], k, plan=s_plan(own_st))
                dev = np.abs(s[1:] - s[0])
                self_swap.append({"pair": i, "sentence": sn, "max_abs": float(dev.max()), "rows": dev.tolist()})
            if max(x["max_abs"] for x in self_swap) > args.self_swap_max:
                raise RuntimeError(f"self-swap gross-error check failed: {self_swap}")
        res = {}
        for role in ("diff", "third", "same"):
            dd = pr["donors"][role]
            if dd is None:
                continue
            t, jj = dd
            da, db = mi.frame_span(words[t][jj][1])
            assert db - da == b - a
            st = states[(t, da, db)]
            E_tr = E.clone()
            E_tr[a:b] = emb(t)[da:db].to(E.dtype)
            E_tr_rows = torch.cat([E[None], E_tr[None].expand(n_pts, -1, -1)])
            for sn, sent in sents.items():
                if role == "same" and sn == "sub":
                    continue
                res[f"S|{role}|{sn}"] = sc.word(sent, E_rows, r["spikes"], k, plan=s_plan(st)).tolist()
                if role == "same":
                    continue
                for cond, idx in (("R_span", span), ("R_other", others), ("R_all", every)):
                    res[f"{cond}|{role}|{sn}"] = sc.word(sent, E_tr_rows, r["spikes"], k, plan=r_plan(idx)).tolist()
        pr["scores"] = res
        if i % 50 == 0:
            say(f"{name}: pair {i}/{len(pairs)}, {time.time() - t0:.0f} s")
    for pr in pairs:
        pr["donors"] = {k: (list(v) if v is not None else None) for k, v in pr["donors"].items()}
    (out_dir / "patch.json").write_text(json.dumps({"points": POINTS, "pairs": pairs, "self_swap": self_swap,
                                                    "text_independence": text_indep}))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    (out_dir / "info.json").write_text(json.dumps(
        {"run": name, "diffusion": diffusion, "layouts": layouts, "n_trials": len(trials), "trials": trials,
         "pairs": len(pairs), "words": len(neighbour), "self_swap": self_swap, "text_independence": text_indep,
         "peak_gib": peak,
         "load": rpf.jsonable(load), "source": rpf.jsonable(src.info), "minutes": round((time.time() - t0) / 60, 2)},
        indent=1, default=str))
    say(f"{name}: done, {time.time() - t0:.0f} s, peak {peak} GiB")
    cap.remove(), patcher.remove()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis

def transfers(pairs) -> dict:
    """cond -> [n_pairs, n_points] transfer (LO_d - LO_w) per patch point; rows 1.. of each batch."""
    out = {}
    for c in CONDS:
        T = []
        for p in pairs:
            s = p["scores"]
            lo = lambda role: np.asarray(s[f"{c}|{role}|sub"]) - np.asarray(s[f"{c}|{role}|orig"])  # noqa: E731
            T.append((lo("diff") - lo("third"))[1:])
        out[c] = np.asarray(T, np.float64).reshape(len(pairs), len(POINTS))
    return out


def per_trial(values: np.ndarray, groups) -> dict:
    """Mean of values over the units of each group (trial)."""
    g = np.asarray(groups)
    return {t: float(np.mean(values[g == t])) for t in np.unique(g)}


def analyse_patch(pairs: list) -> dict:
    nb = RULES["n_boot"]
    if not pairs:
        return {"pairs": 0}
    T = transfers(pairs)
    g = np.asarray([p["trial"] for p in pairs])
    T0 = float(T["S"][:, 0].mean())
    frac = {c: T[c] / T0 for c in CONDS}
    pooled = {c: frac[c].mean(0) for c in CONDS}
    tol = RULES["noop_max_nats"]
    checks = {
        "R_span_0": float(T["R_span"][:, 0].mean()), "R_all_0": float(T["R_all"][:, 0].mean()),
        "S_28": float(T["S"][:, -1].mean()),
        "R_other_0_vs_S_0": float(np.abs(T["R_other"][:, 0] - T["S"][:, 0]).mean()),
        **{f"{c}_28_vs_S_0": float(np.abs(T[c][:, -1] - T["S"][:, 0]).mean()) for c in CONDS[1:]},
    }
    checks_pass = all(abs(v) <= tol for v in checks.values())

    def first_at_least(curve, thr):
        return next((POINTS[i] for i, v in enumerate(curve) if v >= thr), None)

    def first_below(curve, thr):
        return next((POINTS[i] for i, v in enumerate(curve) if v < thr), None)

    rng = np.random.default_rng(11)
    ids = np.unique(g)
    boots = {"readout": [], "s_half": []}
    for _ in range(nb):
        pick = rng.choice(ids, ids.size)
        sel = np.concatenate([np.flatnonzero(g == t) for t in pick])
        t0b = T["S"][sel, 0].mean()
        boots["readout"].append(first_at_least(T["R_all"][sel].mean(0) / t0b, RULES["readout_frac"]))
        boots["s_half"].append(first_below(T["S"][sel].mean(0) / t0b, 0.5))
    ci = lambda v: [float(np.percentile([x for x in v if x is not None], q)) for q in (2.5, 97.5)]  # noqa: E731
    ii = INTERIOR
    spread = frac["R_span"][:, ii].mean(1) - frac["R_all"][:, ii].mean(1)
    in_span = frac["R_other"][:, ii].mean(1) - frac["R_all"][:, ii].mean(1)
    text = frac["R_all"][:, ii].mean(1)
    pt = {"text": per_trial(text, g), "spread": per_trial(spread, g), "in_span": per_trial(in_span, g)}
    res = {
        "pairs": len(pairs), "trials": int(ids.size), "T0": mi.bootstrap_cluster(T["S"][:, 0], g, nb, 21),
        "checks": checks, "checks_pass": checks_pass,
        "curves": {c: [float(x) for x in pooled[c]] for c in CONDS},
        "readout_layer": first_at_least(pooled["R_all"], RULES["readout_frac"]), "readout_ci": ci(boots["readout"]),
        "S_half_layer": first_below(pooled["S"], 0.5), "S_half_ci": ci(boots["s_half"]),
        "text_interior": mi.bootstrap_mean(list(pt["text"].values()), nb, 22),
        "spread_interior": mi.bootstrap_mean(list(pt["spread"].values()), nb, 23),
        "in_span_interior": mi.bootstrap_mean(list(pt["in_span"].values()), nb, 24),
        "additivity_interior": float((frac["R_span"][:, ii] + frac["R_other"][:, ii] - frac["R_all"][:, ii]).mean()),
        "per_trial": {k: {str(t): v for t, v in d.items()} for k, d in pt.items()},
    }
    same = [p for p in pairs if "S|same|orig" in p["scores"]]
    if same:
        drop = lambda p, role: p["scores"][f"S|{role}|orig"][0] - np.asarray(p["scores"][f"S|{role}|orig"][1:])  # noqa
        res["same_word"] = {"pairs": len(same),
                            "drop_same": [float(x) for x in np.mean([drop(p, "same") for p in same], 0)],
                            "drop_third": [float(x) for x in np.mean([drop(p, "third") for p in same], 0)]}
    return res


def analyse_neighbour(recs: list, layout: str) -> dict:
    nb = RULES["n_boot"]
    out = {}
    aff = [r for r in recs if r[layout]["own"] is not None and r[layout]["own"] >= RULES["affected_min_nats"]]
    out["affected"], out["words"] = len(aff), len(recs)
    per = {}
    for side in ("prev", "next"):
        sel = [r for r in aff if r["have"][f"{side}_same"] and r["have"][f"{side}_diff"]]
        g = [r["trial"] for r in sel]
        vals = {"own": [r[layout]["own"] for r in sel], side: [r[layout][side] for r in sel],
                f"{side}_same": [r[layout][f"{side}_same"] for r in sel],
                f"{side}_diff": [r[layout][f"{side}_diff"] for r in sel],
                f"{side}_diff_minus_same": [r[layout][f"{side}_diff"] - r[layout][f"{side}_same"] for r in sel]}
        out[side] = {"n": len(sel), **{k: mi.bootstrap_cluster(v, g, nb, 50 + i) for i, (k, v) in enumerate(vals.items())}}
        per[side] = {k: per_trial(np.asarray(v), g) for k, v in vals.items()} if sel else {}
    out["N1_pass"] = bool(out["prev"]["n"] and out["prev"]["prev_same"]["lo"] > 0)
    out["N2_pass"] = bool(out["prev"]["n"] and out["prev"]["prev_diff_minus_same"]["lo"] > 0)
    out["per_trial"] = {s: {k: {str(t): v for t, v in d.items()} for k, d in dd.items()} for s, dd in per.items()}
    return out


def pair_rule(a: dict, b: dict, seed: int) -> dict:
    """a - b over common trials (per-trial values), trial bootstrap."""
    common = sorted(set(a) & set(b))
    return mi.bootstrap_mean([a[t] - b[t] for t in common], RULES["n_boot"], seed)


def pair_verdict(diffs: list) -> bool:
    """CI of the s42 pair excludes 0 and the s43 / s44 pairs have the same sign."""
    if len(diffs) != 3 or any(not d["n"] for d in diffs):
        return False
    first = diffs[0]
    return bool((first["lo"] > 0 or first["hi"] < 0)
                and all(np.sign(d["mean"]) == np.sign(first["mean"]) for d in diffs[1:]))


def analyse(out: Path) -> dict:
    runs = {}
    for d in sorted(out.iterdir()):
        if not (d / "info.json").exists():
            continue
        info = json.loads((d / "info.json").read_text())
        nb = json.loads((d / "neighbour.json").read_text())
        pt = json.loads((d / "patch.json").read_text())
        runs[d.name] = {"diffusion": info["diffusion"], "minutes": info["minutes"], "peak_gib": info["peak_gib"],
                        "self_swap_max": max([x["max_abs"] for x in pt["self_swap"]] or [float("nan")]),
                        "self_swap_median": float(np.median(np.concatenate([x["rows"] for x in pt["self_swap"]])))
                        if pt["self_swap"] else float("nan"),
                        "text_indep_max_rel": max([x["rel"] for x in pt.get("text_independence", [])] or [float("nan")]),
                        "patch": analyse_patch(pt["pairs"]),
                        "neighbour": {lay: analyse_neighbour(nb, lay) for lay in info["layouts"]}}
    main = lambda n: "fair" if runs[n]["diffusion"] else "tf"  # noqa: E731
    have_b = all(n in runs for n in B_AR + B_DIFF)
    v = {"checks_pass_all": all(r["patch"].get("checks_pass", False) for r in runs.values() if r["patch"]["pairs"])}
    if have_b:
        pt = lambda n, key: runs[n]["patch"]["per_trial"][key]  # noqa: E731
        sp = lambda n: runs[n]["patch"]["spread_interior"]  # noqa: E731
        v["P1_ar_minus_diff"] = [pair_rule(pt(a, "text"), pt(b, "text"), 60 + i) for i, (a, b) in enumerate(zip(B_AR, B_DIFF))]
        v["P1_claim"] = pair_verdict(v["P1_ar_minus_diff"])
        for typ, names in (("AR", B_AR), ("diffusion", B_DIFF)):
            v[f"P2_spread_{typ}"] = all(sp(n)["lo"] > 0 and sp(n)["mean"] >= RULES["spread_min"] for n in names)
        v["P2_diff_minus_ar"] = [pair_rule(pt(b, "spread"), pt(a, "spread"), 70 + i) for i, (a, b) in enumerate(zip(B_AR, B_DIFF))]
        v["P2_pair_claim"] = pair_verdict(v["P2_diff_minus_ar"])
        nbr = lambda n: runs[n]["neighbour"][main(n)]  # noqa: E731
        for typ, names in (("AR", B_AR), ("diffusion", B_DIFF)):
            v[f"N1_{typ}"] = all(nbr(n)["N1_pass"] for n in names)
            v[f"N2_{typ}"] = all(nbr(n)["N2_pass"] for n in names)
        for key, stat in (("N1", "prev_same"), ("N2", "prev_diff_minus_same")):
            diffs = [pair_rule(nbr(a)["per_trial"].get("prev", {}).get(stat, {}),
                               nbr(b)["per_trial"].get("prev", {}).get(stat, {}), 80 + i)
                     for i, (a, b) in enumerate(zip(B_AR, B_DIFF))]
            v[f"{key}_ar_minus_diff"] = diffs
            v[f"{key}_pair_claim"] = pair_verdict(diffs)
    res = {"rules": RULES, "runs": runs, "verdict": v}
    (out / "batch2.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(out, res)
    return res


def write_md(out: Path, res: dict) -> None:
    f = lambda x: f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" if x and x.get("n") else "-"  # noqa: E731
    v = res["verdict"]
    L = ["# Phase 1 batch 2, LLM side", "", "Rules: docs/MECH_INTERP.md §6e.", "", "## Verdicts", ""]
    for k, x in v.items():
        L.append(f"- {k}: " + (", ".join(f(d) for d in x) if isinstance(x, list) else f"**{x}**"))
    L += ["", "## Part P, layer-wise patching", "",
          "| Run | Pairs | T0 (nats) | Checks | Readout layer [CI] | S half layer [CI] | Text side (2–26) | Spread (2–26) | "
          "In span (2–26) | Additivity |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res["runs"].items():
        p = r["patch"]
        if not p.get("pairs"):
            L.append(f"| {n} | 0 | | | | | | | | |")
            continue
        L.append(f"| {n} | {p['pairs']} | {f(p['T0'])} | {p['checks_pass']} | {p['readout_layer']} {p['readout_ci']} | "
                 f"{p['S_half_layer']} {p['S_half_ci']} | {f(p['text_interior'])} | {f(p['spread_interior'])} | "
                 f"{f(p['in_span_interior'])} | {p['additivity_interior']:.2f} |")
    L += ["", "Curves (fraction of T0) at points " + ", ".join(map(str, POINTS)) + ":", ""]
    for n, r in res["runs"].items():
        p = r["patch"]
        if p.get("pairs"):
            L.append(f"- {n}: " + "; ".join(f"{c} " + " ".join(f"{x:.2f}" for x in p["curves"][c]) for c in CONDS))
    L += ["", "## Part N, neighbour test (drop in log p of word k, nats; trial-cluster CIs)", "",
          "| Run | Layout | Affected | n (prev) | Own | Prev mean-ablated | Prev same | Prev diff | Diff − same | N1 | N2 | "
          "n (next) | Next mean-ablated | Next same | Next diff |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res["runs"].items():
        for lay, x in r["neighbour"].items():
            pv, nx = x["prev"], x["next"]
            L.append(f"| {n} | {lay} | {x['affected']}/{x['words']} | {pv['n']} | {f(pv.get('own'))} | {f(pv.get('prev'))} | "
                     f"{f(pv.get('prev_same'))} | {f(pv.get('prev_diff'))} | {f(pv.get('prev_diff_minus_same'))} | "
                     f"{x['N1_pass']} | {x['N2_pass']} | {nx['n']} | {f(nx.get('next'))} | {f(nx.get('next_same'))} | "
                     f"{f(nx.get('next_diff'))} |")
    L += ["", "Runtime and checks: " + ", ".join(
        f"{n} {r['minutes']:.0f} min ({r['peak_gib'] or 0:.1f} GiB; text independence max rel {r['text_indep_max_rel']:.1e}; "
        f"S noise floor (self-swap) median {r['self_swap_median']:.3f}, max {r['self_swap_max']:.3f} nats)"
        for n, r in res["runs"].items())]
    (out / "batch2.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--n-trials", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "batch2")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--self-swap-max", type=float, default=RULES["self_swap_abort_nats"],
                    help="gross-error abort level of the self-swap (smoke diagnostics only; the rule is RULES)")
    args = ap.parse_args()
    if not args.analyse_only:
        cfg = yaml.safe_load(args.config.read_text())
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                              ("cpu" if args.device == "auto" else args.device))
        ds = pf.load_t15(stage1.bit_sentence_config())
        for s in [s for s in list(ds) if s != args.split]:
            del ds[s]
        labels = pf.load_labels(na.resolve(cfg["labels"]))[0]
        trials, info = p1.phase1_trials(ds, labels, args.split, 128, args.seed)
        trials = trials[:args.n_trials]
        words = p1.all_words(ds, labels, args.split)
        donors = draw_donors(words, trials, args.seed)
        cover = {role: sum(d[role] is not None for d in donors.values()) for role in ("same", "diff", "third")}
        say(f"data loaded (device {device}); {len(trials)} trials, {len(donors)} words, exact-length donors {cover}")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "donors.json").write_text(json.dumps(
            {"trials": trials, "selection": info, "coverage": cover,
             "donors": [{"trial": j, "k": k, **{r: (list(v) if v else None) for r, v in d.items()}}
                        for (j, k), d in donors.items()]}))
        for name in args.runs:
            run_one(name, cfg, ds, labels, words, donors, trials, args, device)
    res = analyse(args.out)
    say(json.dumps(res["verdict"], default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
