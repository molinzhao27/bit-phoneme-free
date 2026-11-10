#!/usr/bin/env python
"""Phase 1, batch 1, LLM side (docs/MECH_INTERP.md §6c; rules fixed there before any run).

    <bit env>/python scripts/mechinterp_llm_phase1.py [--runs ...] [--n-trials 128] [--parts lens occlusion transplant]
        [--out results/mechinterp/phase1/llm]
    <bit env>/python scripts/mechinterp_llm_phase1.py --analyse-only [--out ...]

Per run (Stage 2 runs, loaded as scripts/run_probes_foils.py loads them), on 128 BIT-val trials (seed 1) not used by
Phase 0's pilot (its 64 = mechinterp_llm_pilot.pick_trials(seed 0)):

- `lens` (R2, R4): log p of each word's first token at each neural position and layer (as the pilot), and its rank
  among the whole vocabulary at layers 0, 4, ..., 28.
- `occlusion` (R1): as the pilot, except that block diffusion uses the fair layout: to score word k, every target
  token from word k on is masked and the earlier ones are clean (one set of forwards per word), so each word sees the
  same text context as under AR teacher forcing.
- `transplant` (R3): for words whose log p drops >= 0.1 nats when their own frame span is mean-ablated, the span is
  replaced at the LLM's neural input by another val trial's frame span of (same) the same word, (d) a different
  length-matched word, (w) a third length-matched word; scores of word k in the original sentence and of word d in the
  sentence with d in place of k. The sequence length follows the donor.

Outputs: <out>/<run>/{raw.npz, trials.json, transplant.json}, <out>/phase1_llm.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

import mechinterp_llm_pilot as pil  # noqa: E402
import run_probes_foils as rpf  # noqa: E402
from bit_experiments import foils as fo  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402

AR_RUNS = ["A_ssl_s42", "B_ssl_s42", "B_ssl_s43", "B_ssl_s44", "C_ssl_l14_b1024_s42"]
DIFF_RUNS = ["A_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s42",
             "B_ssl_aero-1-audio-diffusion_s43", "C_ssl_aero-1-audio-diffusion_s42"]
TRANSPLANT_RUNS = ["B_ssl_s42", "B_ssl_s43", "B_ssl_s44", "B_ssl_aero-1-audio-diffusion_s42",
                   "B_ssl_aero-1-audio-diffusion_s43"]
RANK_LAYERS = list(range(0, 29, 4))
RULES = {  # docs/MECH_INTERP.md §6c
    "occlusion": pil.RULES["occlusion"], "lens": pil.RULES["lens"], "offsets": pil.RULES["offsets"],
    "rank": {"top": 10, "layer": 0},
    "transplant": {"affected_min_nats": 0.1, "len_tol": 0.3},
    "n_boot": 2000, "n_perm": 200, "dilate": 1,
}


def say(msg: str) -> None:
    print(f"[phase1_llm] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- forward passes

@contextmanager
def neural_embeds(model, E: torch.Tensor):
    """BIT's prepare_embeds returning the given LLM-input neural tokens E [R, P, d] (all valid) instead of the
    encoder's, so a span can be spliced in from another trial (the sequence length follows E)."""
    def prepare_embeds(input_ids, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
        text = model.llm.get_input_embeddings()(input_ids)
        s = E.to(text.dtype)
        if s.shape[0] != text.shape[0]:
            s = s.expand(text.shape[0], -1, -1)
        return s, text, torch.ones(s.shape[:2], dtype=torch.long, device=s.device), None

    model.prepare_embeds = prepare_embeds
    try:
        yield
    finally:
        del model.prepare_embeds


@torch.no_grad()
def own_embeds(model, inputs, device, dtype) -> torch.Tensor:
    """The trial's LLM-input neural tokens [P, d], from the model's own prepare_embeds."""
    dev = torch.device(device)
    with torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        s, _, m, _ = model.prepare_embeds(inputs["input_ids"][:1], inputs["spikes"][:1], inputs["spikes_mask"][:1],
                                          inputs["spikes_timestamp"][:1], inputs["dataset_name"][:1])
    return s[0, m[0].bool()].detach()


@torch.no_grad()
def scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype, mask_from: int = 0):
    """(token log p [R, n_tgt] in target order, neural positions, target ids). AR: teacher forcing. Diffusion: the
    training layout with target tokens >= mask_from masked (0 = all, as the pilot; word k's first token = the fair
    layout), the earlier ones clean."""
    if not diffusion:
        return pil.forward_scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype)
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
        masked[:, tpos[mask_from:]] = True
        mask_embed = embed(torch.tensor([model.mask_id], device=labels.device)).to(clean.dtype)
        x = torch.cat([torch.where(masked[..., None], mask_embed, clean), clean], dim=1)
        with model._layout(True):
            hidden = decoder(inputs_embeds=x, labels=torch.where(masked, labels, -100)).last_hidden_state[:, :length]
        shifted = labels[:, 1:]
        ok = shifted[0] != -100
        logits = lm_head(hidden[:, :-1][:, ok]).float()
        lp = F.log_softmax(logits, -1).gather(-1, shifted[:, ok][..., None])[..., 0]
        prefix_len = int(tpos[0])
        n_fill = prefix_len - (n_prompt + n_frames)
        pos = length + n_fill + split + torch.arange(n_frames)
        return lp, pos, shifted[0, ok]


def text_words(tok, sentence: str, n_tgt: int) -> np.ndarray:
    """Word index of each target token (sentence tokens, then EOS / padding as -1)."""
    enc = tok(sentence, return_offsets_mapping=True)
    tw = mi.token_words(enc["offset_mapping"], sentence)
    return np.concatenate([tw, np.full(n_tgt - len(tw), -1)])


def word_score(model, diffusion, sentence, E, k, tok, prompt, spikes, device, dtype) -> float:
    """Summed log p of word k's tokens in `sentence` given neural tokens E [P, d] (AR teacher forcing; diffusion fair
    layout)."""
    inputs, n_prompt, split = pil.build_inputs(sentence, spikes, 1, tok, prompt, device)
    n_sent = len(tok(sentence)["input_ids"])
    tw = text_words(tok, sentence, n_sent + 1)
    first = int(np.flatnonzero(tw == k)[0])
    with neural_embeds(model, E[None]):
        lp, _, tgt = scores(model, diffusion, inputs, n_prompt, split, E.shape[0], device, dtype, mask_from=first)
    tw = np.concatenate([tw, np.full(len(tgt) - len(tw), -1)])
    return float(lp[0].float().cpu().numpy()[tw == k].sum())


# ---------------------------------------------------------------- data

def phase1_trials(ds, labels, split, n, seed):
    excluded = set(pil.pick_trials(ds, labels, split, 64, 0)[0])
    pool, info = pil.pick_trials(ds, labels, split, 10 ** 9, 0)
    pool = [j for j in pool if j not in excluded]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=min(n, len(pool)), replace=False).tolist()), info | {"excluded": len(excluded)}


def all_words(ds, labels, split):
    lab = labels[split]
    return [[(w, f) for w, f in zip(r["sentence"].split(), mi.word_frames(lab["tokens"][j], lab["phonemes"][j]))]
            if len(r["sentence"].split()) == mi.n_words_of(lab["phonemes"][j]) else []
            for j, r in enumerate(ds[split])]


# ---------------------------------------------------------------- one run

def run_one(name, cfg, ds, labels, args, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    config = stage1.bit_sentence_config()
    src = rpf.make_source(name, cfg, config, cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, norm, lm_head = pil.llm_parts(model, diffusion)
    cap, occ = pil.Capture(layers), pil.Occluder(model.projector)
    recs, lab = ds[args.split], labels[args.split]
    trials, info = phase1_trials(ds, labels, args.split, args.n_trials, args.seed)
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    say(f"{name}: diffusion={diffusion}, {len(trials)} trials ({info['eligible']} eligible, {info['excluded']} "
        f"excluded), parts {args.parts}")
    raw, meta, per = {}, [], {}
    t0 = time.time()
    dev = torch.device(device)
    check = None
    for j in trials:  # pass 1: clean, lens, ranks
        r = recs[j]
        sent, n_frames = r["sentence"], pf.n_patches(len(r["spikes"]))
        frames = mi.word_frames(lab["tokens"][j], lab["phonemes"][j])
        inputs, n_prompt, split = pil.build_inputs(sent, r["spikes"], 1, tok, prompt, device)
        cap.on = occ.collect = True
        lp, pos, tgt = scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype)
        cap.on = occ.collect = False
        if check is None:
            ref = pil.reference_score(model, diffusion, sent, r["spikes"], tok, prompt, device, dtype)
            tol = (0.1 + 0.02 * abs(ref)) if diffusion else (0.05 + 0.01 * abs(ref))
            check = {"trial": j, "mine": float(lp.float().sum()), "reference": ref, "tolerance": tol}
            if abs(check["mine"] - ref) > tol:
                raise RuntimeError(f"scores don't reproduce the foil scorer: {check}")
            say(f"{name}: reference check {check}")
        n_sent = len(tok(sent)["input_ids"])
        if tgt[:n_sent].tolist() != list(tok(sent)["input_ids"]):
            raise RuntimeError(f"trial {j}: target tokens differ from the sentence's own tokenisation")
        tw = text_words(tok, sent, len(tgt))
        k = len(frames)
        ids = torch.tensor([int(tgt[np.flatnonzero(tw == w)[0]]) for w in range(k)], device=lp.device)
        lens = np.zeros((len(cap.h), k, n_frames), np.float32)
        ranks = np.zeros((len(RANK_LAYERS), k, n_frames), np.int32)
        for li in range(len(cap.h)):
            h = cap.h[li][0, pos.to(cap.h[li].device)]
            with torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
                logits = lm_head(norm(h)).float()
            lens[li] = F.log_softmax(logits, -1)[:, ids].T.cpu().numpy()
            if li in RANK_LAYERS:
                tv = logits[:, ids]  # [P, K]
                ranks[RANK_LAYERS.index(li)] = torch.stack(
                    [(logits > tv[:, c:c + 1]).sum(1) for c in range(k)]).cpu().numpy()
        cap.h.clear()
        per[j] = {"frames": frames, "tw": tw, "n_frames": n_frames, "k": k}
        raw[f"t{j}_lens"] = lens.astype(np.float16)
        raw[f"t{j}_rank"] = ranks
        raw[f"t{j}_clean"] = pil.word_scores(lp, tw, k)[0]
        meta.append({"trial": j, "sentence": sent, "n_frames": n_frames, "frames": [f.tolist() for f in frames]})
    occ.mean = (occ.sum / occ.n).to(device)
    say(f"{name}: pass 1 {time.time() - t0:.0f} s")
    if "occlusion" in args.parts:  # pass 2
        w, half = args.window, args.window // 2
        rows = args.batch_diff if diffusion else args.batch_ar
        for j in trials:
            r, p = recs[j], per[j]
            n_frames, k = p["n_frames"], p["k"]
            starts = list(range(0, n_frames - w + 1))
            D = np.full((k, n_frames), np.nan, np.float32)
            noise = np.zeros(k, np.float32)
            # AR: one set of windows scores every word; diffusion (fair layout): one set per word
            targets = [None] if not diffusion else list(range(k))
            for kk in targets:
                mask_from = 0 if kk is None else int(np.flatnonzero(p["tw"] == kk)[0])
                for i in range(0, len(starts), rows - 2):
                    chunk = starts[i:i + rows - 2]
                    occ.windows = [(0, 0), (0, 0)] + [(a, a + w) for a in chunk]
                    inputs, n_prompt, split = pil.build_inputs(r["sentence"], r["spikes"], len(occ.windows), tok,
                                                               prompt, device)
                    lp, _, _ = scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype, mask_from)
                    s = pil.word_scores(lp, p["tw"], k)
                    sel = slice(None) if kk is None else slice(kk, kk + 1)
                    noise[sel] = np.maximum(noise[sel], np.abs(s[0] - s[1])[sel])
                    for c, a in enumerate(chunk, start=2):
                        D[sel, a + half] = (s[0] - s[c])[sel]
            occ.windows = None
            raw[f"t{j}_D"], raw[f"t{j}_noise"] = D, noise
        say(f"{name}: pass 2 (occlusion, {'fair layout' if diffusion else 'teacher forcing'}) {time.time() - t0:.0f} s")
    occ.windows = None
    cap.remove(), occ.remove()
    transplant = None
    if "transplant" in args.parts and name in TRANSPLANT_RUNS:  # pass 3
        transplant = run_transplant(model, diffusion, tok, prompt, ds, labels, args, trials, per, device, dtype)
        (out_dir / "transplant.json").write_text(json.dumps(transplant, indent=1))
        say(f"{name}: pass 3 (transplant, {len(transplant['pairs'])} pairs) {time.time() - t0:.0f} s")
    np.savez_compressed(out_dir / "raw.npz", **raw)
    (out_dir / "trials.json").write_text(json.dumps(
        {"run": name, "diffusion": diffusion, "split": args.split, "window": args.window, "n_layers": len(layers),
         "rank_layers": RANK_LAYERS, "parts": args.parts, "selection": info, "reference_check": check,
         "fair_layout": bool(diffusion), "load": rpf.jsonable(load), "source": rpf.jsonable(src.info),
         "minutes": round((time.time() - t0) / 60, 2), "trials": meta}, indent=1, default=str))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_transplant(model, diffusion, tok, prompt, ds, labels, args, trials, per, device, dtype) -> dict:
    recs = ds[args.split]
    words = all_words(ds, labels, args.split)
    cache = {}

    def emb(t):
        if t not in cache:
            inputs, _, _ = pil.build_inputs(recs[t]["sentence"], recs[t]["spikes"], 1, tok, prompt, device)
            cache[t] = own_embeds(model, inputs, device, dtype)
        return cache[t]

    mean = torch.stack([emb(j).float().mean(0) * emb(j).shape[0] for j in trials]).sum(0) / sum(
        emb(j).shape[0] for j in trials)
    rng = np.random.default_rng(args.seed + 100)
    pairs = []
    for j in trials:
        r = recs[j]
        sent, spikes, E = r["sentence"], r["spikes"], emb(j)
        for k, (wk, fk) in enumerate(words[j]):
            a, b = mi.frame_span(fk)

            def spliced(X):
                return torch.cat([E[:a], X.to(E.dtype), E[b:]])

            ws = lambda s, X, kk: word_score(model, diffusion, s, X, kk, tok, prompt, spikes, device, dtype)  # noqa
            clean = ws(sent, E, k)
            ablate = ws(sent, spliced(mean.expand(b - a, -1)), k)
            if clean - ablate < RULES["transplant"]["affected_min_nats"]:
                continue
            d = mi.pick_donors(words, j, k, rng, RULES["transplant"]["len_tol"])
            if d["diff"] is None or d["third"] is None:
                continue
            row = {"trial": j, "k": k, "word": wk, "n_frames": b - a, "clean": clean, "ablate": ablate}
            for role in ("same", "diff", "third"):
                if d[role] is None:
                    continue
                t, jj = d[role]
                dw, dfr = words[t][jj]
                da, db = mi.frame_span(dfr)
                X = spliced(emb(t)[da:db])
                row[role] = {"trial": t, "index": jj, "word": dw, "n_frames": db - da,
                             "same_day": bool(int(recs[t]["day_idx"]) == int(r["day_idx"])),
                             "orig": ws(sent, X, k)}
            words_sub = sent.split()
            words_sub[k] = row["diff"]["word"]
            sub = " ".join(words_sub)
            row["sub_clean"] = ws(sub, E, k)
            for role in ("diff", "third"):
                t, jj = d[role]
                da, db = mi.frame_span(words[t][jj][1])
                row[role]["sub"] = ws(sub, spliced(emb(t)[da:db]), k)
            pairs.append(row)
    return {"pairs": pairs, "n_donor_trials": len(cache)}


# ---------------------------------------------------------------- analysis

def analyse_transplant(tp: dict) -> dict:
    nb = RULES["n_boot"]
    P = tp["pairs"]
    g = [p["trial"] for p in P]
    lo = lambda p, c: p[c]["sub"] - p[c]["orig"]  # noqa: E731
    transfer = [lo(p, "diff") - lo(p, "third") for p in P]
    drop = lambda p, c: p["clean"] - p[c]["orig"]  # noqa: E731
    pres = [(drop(p, "third") - drop(p, "same"), p["trial"]) for p in P if "same" in p]
    res = {
        "pairs": len(P), "pairs_with_same": len(pres),
        "transfer": mi.bootstrap_cluster(transfer, g, nb, 31),
        "preservation": mi.bootstrap_cluster([x for x, _ in pres], [t for _, t in pres], nb, 32),
        "switch_rate_diff": float(np.mean([p["diff"]["sub"] > p["diff"]["orig"] for p in P])) if P else None,
        "switch_rate_third": float(np.mean([p["third"]["sub"] > p["third"]["orig"] for p in P])) if P else None,
        "switch_rate_clean": float(np.mean([p["sub_clean"] > p["clean"] for p in P])) if P else None,
        "drop_ablate_median": float(np.median([p["clean"] - p["ablate"] for p in P])) if P else None,
        "drop_same_median": float(np.median([drop(p, "same") for p in P if "same" in p])) if pres else None,
        "drop_third_median": float(np.median([drop(p, "third") for p in P])) if P else None,
        "same_day_share_diff": float(np.mean([p["diff"]["same_day"] for p in P])) if P else None,
    }
    res["R3a_pass"] = bool(res["transfer"]["n"] and res["transfer"]["lo"] > 0)
    res["R3b_pass"] = bool(res["preservation"]["n"] and res["preservation"]["lo"] > 0)
    return res


def analyse_run(run_dir: Path) -> dict:
    t = json.loads((run_dir / "trials.json").read_text())
    res = pil.analyse_run(run_dir) if "occlusion" in t["parts"] else {"run": t["run"], "diffusion": t["diffusion"]}
    z = np.load(run_dir / "raw.npz")
    rng = np.random.default_rng(5)
    top = RULES["rank"]["top"]
    rk = {li: [] for li in t["rank_layers"]}
    med = {li: [] for li in t["rank_layers"]}
    for tr in t["trials"]:
        frames = [np.asarray(f) for f in tr["frames"]]
        R = z[f"t{tr['trial']}_rank"]
        for i, li in enumerate(t["rank_layers"]):
            a, a0 = mi.with_null(mi.own_mean, (R[i] < top).astype(np.float64), frames, RULES["n_perm"], rng)
            rk[li].append((a, a0))
            med[li] += [float(np.median(R[i][k, f])) for k, f in enumerate(frames) if len(f)]
    res["rank"] = {str(li): {"top_rate": float(np.mean([a for a, _ in v])), "null": float(np.mean([b for _, b in v])),
                             "excess": mi.bootstrap_mean([a - b for a, b in v], RULES["n_boot"], 40 + li),
                             "median_rank_own": float(np.median(med[li]))} for li, v in rk.items()}
    res["R4_pass"] = bool(res["rank"]["0"]["excess"]["lo"] > 0)
    if (run_dir / "transplant.json").exists():
        res["transplant"] = analyse_transplant(json.loads((run_dir / "transplant.json").read_text()))
    if "lens" not in t["parts"]:
        res.pop("lens", None)
    return res


def analyse(out: Path) -> dict:
    runs = {d.name: analyse_run(d) for d in sorted(out.iterdir()) if (d / "trials.json").exists()}
    pair = {}
    for ar, df in (("B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42"), ("B_ssl_s43", "B_ssl_aero-1-audio-diffusion_s43")):
        if ar in runs and df in runs and "occlusion" in runs[ar] and "occlusion" in runs[df]:
            pair[f"{ar} - {df}"] = paired_spec(out / ar, out / df)
    b_ar = [runs[r] for r in ("B_ssl_s42", "B_ssl_s43", "B_ssl_s44") if r in runs]
    b_df = [runs[r] for r in ("B_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s43") if r in runs]
    verdict = {
        "R1_AR_all_seeds": len(b_ar) == 3 and all(r.get("occlusion_pass") for r in b_ar),
        "R1_diffusion_both_seeds": len(b_df) == 2 and all(r.get("occlusion_pass") for r in b_df),
        "R3a_AR_all_seeds": len(b_ar) == 3 and all(r.get("transplant", {}).get("R3a_pass") for r in b_ar),
        "R3a_diffusion_both_seeds": len(b_df) == 2 and all(r.get("transplant", {}).get("R3a_pass") for r in b_df),
        "R4_by_run": {n: r.get("R4_pass") for n, r in runs.items()},
        "R2_by_run": {n: r.get("lens_pass") for n, r in runs.items()},
        "R1_by_run": {n: r.get("occlusion_pass") for n, r in runs.items()},
    }
    if pair:
        ks = list(pair)
        verdict["AR_vs_diffusion_specificity"] = bool(
            len(ks) == 2 and (pair[ks[0]]["lo"] > 0 or pair[ks[0]]["hi"] < 0)
            and np.sign(pair[ks[0]]["mean"]) == np.sign(pair[ks[1]]["mean"]))
    res = {"rules": RULES, "runs": runs, "ar_minus_diffusion_specificity": pair, "verdict": verdict}
    (out / "phase1_llm.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(out, res)
    return res


def paired_spec(ar_dir: Path, df_dir: Path) -> dict:
    """Per trial, AR minus diffusion specificity excess (each on its own affected words), trial bootstrap."""
    vals = []
    for d in (ar_dir, df_dir):
        t = json.loads((d / "trials.json").read_text())
        z = np.load(d / "raw.npz")
        noise = np.concatenate([z[f"t{tr['trial']}_noise"] for tr in t["trials"]])
        oc = RULES["occlusion"]
        tau = max(oc["affected_min_nats"], oc["affected_noise_mult"] * float(np.percentile(noise, 99)))
        rng = np.random.default_rng(7)
        v = {}
        for tr in t["trials"]:
            frames = [np.asarray(f) for f in tr["frames"]]
            D = z[f"t{tr['trial']}_D"]
            rows = [k for k in range(len(frames)) if np.nanmax(D[k]) >= tau]
            if rows:
                s, s0 = mi.with_null(mi.specificity, D, frames, RULES["n_perm"], rng, rows=rows)
                v[tr["trial"]] = s - s0
        vals.append(v)
    common = sorted(set(vals[0]) & set(vals[1]))
    return mi.bootstrap_mean([vals[0][j] - vals[1][j] for j in common], RULES["n_boot"], 9)


def write_md(out: Path, res: dict) -> None:
    v = res["verdict"]
    L = ["# Phase 1 batch 1, LLM side", "", "Rules: docs/MECH_INTERP.md §6c.", "",
         f"- R1 AR (B, all three seeds): **{v['R1_AR_all_seeds']}**; R1 diffusion (B, both seeds, fair layout): "
         f"**{v['R1_diffusion_both_seeds']}**",
         f"- R3a transplant AR (all seeds): **{v['R3a_AR_all_seeds']}**; diffusion (both seeds): "
         f"**{v['R3a_diffusion_both_seeds']}**",
         f"- AR vs diffusion specificity difference claimed: **{v.get('AR_vs_diffusion_specificity')}**", "",
         "| Run | R1 | Affected | Spec. excess | Peak hit vs null | R2 | L0 top-10 vs null | R4 | Transfer (R3a) | "
         "Preservation (R3b) | Switch d / w / clean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res["runs"].items():
        o = r.get("occlusion", {})
        s = o.get("specificity_excess", {})
        rk = r["rank"]["0"]
        tp = r.get("transplant")
        f = lambda x: f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" if x and x.get("n") else "-"  # noqa: E731
        L.append(
            f"| {n} | {r.get('occlusion_pass')} | {o.get('affected_words', '-')}/{o.get('words', '-')} | {f(s)} | "
            f"{o.get('peak_hit', {}).get('mean', float('nan')):.2f} vs {o.get('peak_hit_null', float('nan')):.2f} | "
            f"{r.get('lens_pass')} | {rk['top_rate']:.3f} vs {rk['null']:.3f} | {r['R4_pass']} | "
            f"{f(tp['transfer']) if tp else '-'} ({tp['R3a_pass'] if tp else '-'}) | "
            f"{f(tp['preservation']) if tp else '-'} ({tp['R3b_pass'] if tp else '-'}) | "
            + (f"{tp['switch_rate_diff']:.2f} / {tp['switch_rate_third']:.2f} / {tp['switch_rate_clean']:.2f} |"
               if tp and tp["pairs"] else "- |"))
    L += ["", "AR minus diffusion specificity (paired trials): " + "; ".join(
        f"{k}: {x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" for k, x in res["ar_minus_diffusion_specificity"].items()),
        "", "Occlusion by word offset (excess over null, affected words):", ""]
    for n, r in res["runs"].items():
        if "occlusion" in r:
            L.append(f"- {n}: " + ", ".join(f"{k}: {x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
                                           for k, x in r["occlusion"]["offsets"].items()))
    L += ["", "Logit-lens offsets (z) at layers 0 / 12 / 20 / 28 (offset -1 = next word at these frames):", ""]
    for n, r in res["runs"].items():
        if "lens_offsets" in r:
            L.append(f"- {n}: " + " | ".join(
                f"L{d['layer']} " + ", ".join(f"{k}: {x:.2f}" for k, x in d.items() if k != "layer")
                for d in r["lens_offsets"] if d["layer"] in (0, 12, 20, 28)))
    L += ["", "Vocabulary rank of the spoken word's first token at its own frames (top-10 rate vs null; median rank):",
          ""]
    for n, r in res["runs"].items():
        L.append(f"- {n}: " + ", ".join(f"L{li} {x['top_rate']:.3f}/{x['null']:.3f} (med {x['median_rank_own']:.0f})"
                                        for li, x in r["rank"].items()))
    (out / "phase1_llm.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=AR_RUNS + DIFF_RUNS)
    ap.add_argument("--parts", nargs="+", default=["lens", "occlusion", "transplant"],
                    choices=["lens", "occlusion", "transplant"])
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--n-trials", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--batch-ar", type=int, default=16)
    ap.add_argument("--batch-diff", type=int, default=8)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "llm")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if not args.analyse_only:
        cfg = yaml.safe_load(args.config.read_text())
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                              ("cpu" if args.device == "auto" else args.device))
        ds = pf.load_t15(stage1.bit_sentence_config())
        for s in [s for s in list(ds) if s != args.split]:
            del ds[s]
        labels = pf.load_labels(na.resolve(cfg["labels"]))[0]
        say(f"data loaded (device {device})")
        for name in args.runs:
            run_one(name, cfg, ds, labels, args, device)
    res = analyse(args.out)
    say(json.dumps(res["verdict"], default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
