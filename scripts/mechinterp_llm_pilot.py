#!/usr/bin/env python
"""Phase 0 LLM pilot (docs/MECH_INTERP.md §6, check 0c; rules fixed in §6a before any run): does the decoder read
each word from the neural tokens of the time that word was spoken?

    <bit env>/python scripts/mechinterp_llm_pilot.py [--runs B_ssl_s42 B_ssl_aero-1-audio-diffusion_s42]
        [--split val] [--n-trials 64] [--window 3] [--out results/mechinterp/phase0/llm_pilot]
    <bit env>/python scripts/mechinterp_llm_pilot.py --analyse-only [--out ...]

Per run (a Stage 2 run, loaded as scripts/run_probes_foils.py loads it), on a seeded sample of BIT-val trials whose
words all have frames in the label cache (arm A's alignment; bit_experiments.mechinterp.word_frames):

- **Teacher-forced word scores.** AR: BIT's forward, log p of each sentence token given the neural tokens, the prompt
  and the true earlier tokens. Block diffusion: the training layout with every target position masked (each block
  sees the clean earlier blocks), log p of each token. A word's score is the sum over its tokens.
- **Occlusion (causal).** The projector output (the LLM's neural input) in a window of `window` frames is replaced by
  the mean projector output over the sampled trials' frames; D[k, c] = score_k(control) - score_k(occluded), with c
  the window's centre. Every batch carries an unoccluded control row, so batch effects cancel.
- **Logit lens.** At each neural position and LLM layer (0 = the LLM's input; 1..L = each layer's output), the final
  norm and LM head give log p of each word's first token; rows are z-scored over frames.

Statistics (bit_experiments.mechinterp): specificity (own-word frames minus other words' frames) and the peak-hit
rate (dilate 1 frame), each against its permutation null (word -> frame-set reassignment within the trial); trial
bootstrap CIs. Outputs: <out>/<run>/raw.npz + trials.json, <out>/pilot.json + pilot.md.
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

import run_probes_foils as rpf  # noqa: E402
from bit_experiments import foils as fo  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402

RUNS = ["B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42"]
RULES = {  # docs/MECH_INTERP.md §6a (amended after the 2-trial plumbing smoke, before the 64-trial run)
    "occlusion": {"spec_ci_above": 0.0, "peak_excess_min": 0.10, "alpha": 0.05,
                  "affected_min_nats": 0.1, "affected_noise_mult": 5.0},
    "lens": {"alpha_family": 0.05, "min_consecutive_layers": 3},
    "offsets": [-2, -1, 0, 1, 2],  # descriptive: evidence for word k on the frames of word k + offset
    "n_boot": 2000, "n_perm": 200, "dilate": 1,
}


def say(msg: str) -> None:
    print(f"[llm_pilot] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- model plumbing

def llm_parts(model, diffusion: bool):
    """(decoder layers, final norm, lm_head) of the run's LLM."""
    if diffusion:
        decoder, lm_head, _ = model._parts()
        return decoder.layers, decoder.norm, lm_head
    layers = [(n, m) for n, m in model.llm.named_modules()
              if isinstance(m, torch.nn.ModuleList) and n.endswith("layers") and len(m) >= 12
              and "audio_tower" not in n]  # Aero's unused audio encoder has its own layer list
    if len(layers) != 1:
        raise RuntimeError(f"expected one LLM layer list, found {[n for n, _ in layers]}")
    name, mods = layers[0]
    parent = model.llm.get_submodule(name.rsplit(".", 1)[0])
    heads = [m for n, m in model.llm.named_modules() if n.endswith("lm_head")]
    if len(heads) != 1:
        raise RuntimeError(f"expected one lm_head, found {len(heads)}")
    return mods, parent.norm, heads[0]


class Capture:
    """Forward hooks: the input of layer 0 and every layer's output (hidden [B, S, d])."""

    def __init__(self, layers):
        self.h = {}
        self.on = False
        self.hooks = [layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)]
        for i, layer in enumerate(layers):
            self.hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: self._post(i + 1, o)))

    def _pre(self, m, args, kwargs):
        if self.on:
            self.h[0] = (args[0] if args else kwargs["hidden_states"]).detach()

    def _post(self, i, out):
        if self.on:
            self.h[i] = (out[0] if isinstance(out, tuple) else out).detach()

    def remove(self):
        for h in self.hooks:
            h.remove()


class Occluder:
    """Forward hook on the projector: rows r get out[r, a:b] = mean (windows set per batch); records the mean of the
    clean outputs."""

    def __init__(self, projector):
        self.windows = None
        self.collect = False
        self.mean = None
        self.sum, self.n = None, 0
        self.hook = projector.register_forward_hook(self._hook)

    def _hook(self, m, inp, out):
        if self.windows is None:
            if self.collect:
                s = out.detach().float().sum((0, 1))
                self.sum = s if self.sum is None else self.sum + s
                self.n += out.shape[0] * out.shape[1]
            return None
        out = out.clone()
        for r, (a, b) in enumerate(self.windows):
            if b > a:
                out[r, a:b] = self.mean.to(out.dtype)
        return out

    def remove(self):
        self.hook.remove()


def build_inputs(sentence, spikes, n_rows, tok, prompt, device):
    enc = fo.encode_texts([sentence] * n_rows, tok, prompt)
    n_prompt, split = enc.pop("n_prompt"), int(enc["input_split"][0])
    return fo._to(enc | fo.neural_inputs(spikes, n_rows), device), n_prompt, split


@torch.no_grad()
def forward_scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype):
    """(token log p [R, n_tgt] in target order, neural positions in the hidden-state sequence, supervised target ids
    of row 0)."""
    dev = torch.device(device)
    with torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        if not diffusion:
            # merged sequence: text[:split], the n_frames neural tokens, text[split:]; text token i >= n_prompt (the
            # sentence + EOS) is predicted at merged position i + n_frames - 1. No targets: BIT's forward then skips
            # its full-vocabulary loss.
            out = model(**{k: v for k, v in inputs.items() if k != "targets"})
            n_text = int(inputs["attention_mask"][0].sum())
            tgt = inputs["input_ids"][0, n_prompt:n_text]
            rows = torch.arange(n_prompt + n_frames - 1, n_text + n_frames - 1, device=tgt.device)
            logp = F.log_softmax(out.preds[:, rows].float(), -1)
            lp = logp.gather(-1, tgt.expand(logp.shape[0], -1)[..., None])[..., 0]
            pos = torch.arange(split, split + n_frames)
            return lp, pos, tgt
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
        masked = labels != -100
        mask_embed = embed(torch.tensor([model.mask_id], device=labels.device)).to(clean.dtype)
        x = torch.cat([torch.where(masked[..., None], mask_embed, clean), clean], dim=1)
        with model._layout(True):
            hidden = decoder(inputs_embeds=x, labels=labels).last_hidden_state[:, :length]
        shifted = labels[:, 1:]
        ok = shifted[0] != -100
        logits = lm_head(hidden[:, :-1][:, ok]).float()
        lp = F.log_softmax(logits, -1).gather(-1, shifted[:, ok][..., None])[..., 0]
        prefix_len = int(torch.nonzero(masked[0])[0])
        n_fill = prefix_len - (n_prompt + n_frames)
        if n_fill < 0:
            raise RuntimeError(f"prefix {prefix_len} shorter than prompt {n_prompt} + frames {n_frames}")
        pos = length + n_fill + split + torch.arange(n_frames)  # the clean copy's neural positions
        return lp, pos, shifted[0, ok]


@torch.no_grad()
def reference_score(model, diffusion, sentence, spikes, tok, prompt, device, dtype) -> float:
    """The sentence's teacher-forced log p from the foil scorers' own code (bit_experiments.foils): AR ar_loglik;
    diffusion rowwise_block_ce with every target position masked. forward_scores must reproduce it."""
    if not diffusion:
        return float(fo.ar_loglik(model, spikes, [sentence], tok, prompt, device, dtype)[0])
    inputs, _, _ = build_inputs(sentence, spikes, 1, tok, prompt, device)
    captured = {}

    def capture(clean, labels):
        captured.update(clean=clean, labels=labels)
        raise fo._Captured

    dev = torch.device(device)
    model.denoising_ce = capture
    try:
        with torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            try:
                model(**inputs)
            except fo._Captured:
                pass
            decoder, lm_head, embed = model._parts()
            ce = fo.rowwise_block_ce(decoder, lm_head, embed, captured["clean"], captured["labels"], model.mask_id,
                                     captured["labels"] != -100)
    finally:
        del model.denoising_ce
    return -float(ce[0])


def word_scores(lp: torch.Tensor, tw: np.ndarray, k: int) -> np.ndarray:
    """[R, K] summed token log p per word (tw: word index of each target token, -1 = not a word token)."""
    lp = lp.float().cpu().numpy()
    return np.stack([lp[:, tw == j].sum(1) for j in range(k)], 1)


# ---------------------------------------------------------------- data

def pick_trials(ds, labels, split, n, seed):
    lab = labels[split]
    ok, skipped = [], {"unlabelled": 0, "word_count": 0, "word_without_frames": 0, "one_word": 0}
    for j, r in enumerate(ds[split]):
        if lab["sentences"][j] != r["sentence"]:
            raise ValueError(f"{split} trial {j}: label cache sentence differs from the dataset's")
        if not (np.asarray(lab["tokens"][j]) >= 0).any():
            skipped["unlabelled"] += 1
            continue
        words = r["sentence"].split()
        if len(words) != mi.n_words_of(lab["phonemes"][j]):
            skipped["word_count"] += 1
            continue
        if len(words) < 2:
            skipped["one_word"] += 1
            continue
        if any(f.size == 0 for f in mi.word_frames(lab["tokens"][j], lab["phonemes"][j])):
            skipped["word_without_frames"] += 1
            continue
        ok.append(j)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(ok, size=min(n, len(ok)), replace=False).tolist())
    return chosen, {"eligible": len(ok), "skipped": skipped}


# ---------------------------------------------------------------- one run

def run_one(name, cfg, ds, labels, args, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    config = stage1.bit_sentence_config()
    src = rpf.make_source(name, cfg, config, cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, norm, lm_head = llm_parts(model, diffusion)
    cap, occ = Capture(layers), Occluder(model.projector)
    recs, lab = ds[args.split], labels[args.split]
    trials, info = pick_trials(ds, labels, args.split, args.n_trials, args.seed)
    say(f"{name}: diffusion={diffusion}, {len(layers)} layers, {len(trials)} trials of {info['eligible']} eligible")
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, meta = {}, []
    t0 = time.time()
    # pass 1: clean scores and the logit lens (and the projector mean for pass 2)
    per = {}
    for j in trials:
        r = recs[j]
        sent, n_frames = r["sentence"], pf.n_patches(len(r["spikes"]))
        frames = mi.word_frames(lab["tokens"][j], lab["phonemes"][j])
        enc_ids = tok(sent, return_offsets_mapping=True)
        tw_sent = mi.token_words(enc_ids["offset_mapping"], sent)
        inputs, n_prompt, split = build_inputs(sent, r["spikes"], 1, tok, prompt, device)
        cap.on = occ.collect = True
        lp, pos, tgt = forward_scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype)
        cap.on = occ.collect = False
        if j == trials[0]:
            ref = reference_score(model, diffusion, sent, r["spikes"], tok, prompt, device, dtype)
            check = {"trial": j, "mine": float(lp.float().sum()), "reference": ref}
            # AR: same batch shape as the reference, so equal. Diffusion: the reference scores a 2-row batch (the
            # masked copy and its complement), bf16 kernels then differ slightly (2-trial smoke: 0.054 nats).
            tol = (0.1 + 0.02 * abs(ref)) if diffusion else (0.05 + 0.01 * abs(ref))
            check["tolerance"] = tol
            if abs(check["mine"] - ref) > tol:
                raise RuntimeError(f"forward_scores doesn't reproduce the foil scorer: {check}")
            say(f"{name}: reference check {check}")
        n_sent = len(enc_ids["input_ids"])
        if tgt[:n_sent].tolist() != list(enc_ids["input_ids"]):
            raise RuntimeError(f"trial {j}: target tokens differ from the sentence's own tokenisation")
        tw = np.concatenate([tw_sent, np.full(len(tgt) - n_sent, -1)])
        k = len(frames)
        first = [int(tgt[np.flatnonzero(tw == w)[0]]) for w in range(k)]
        lens = np.zeros((len(cap.h), k, n_frames), np.float32)
        ids = torch.tensor(first, device=lp.device)
        dev = torch.device(device)
        for li in range(len(cap.h)):  # every captured state is pre-norm (layer inputs / outputs): final norm + head
            h = cap.h[li][0, pos.to(cap.h[li].device)]
            with torch.no_grad(), torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
                logits = lm_head(norm(h)).float()
            lens[li] = F.log_softmax(logits, -1)[:, ids].T.cpu().numpy()
        cap.h.clear()
        per[j] = {"frames": frames, "tw": tw, "clean": word_scores(lp, tw, k)[0], "n_frames": n_frames,
                  "lens": lens}
        meta.append({"trial": j, "sentence": sent, "n_frames": n_frames,
                     "frames": [f.tolist() for f in frames]})
    occ.mean = (occ.sum / occ.n).to(device)
    say(f"{name}: pass 1 (clean + lens) {time.time() - t0:.0f} s")
    # pass 2: occlusion
    w, half = args.window, args.window // 2
    rows = args.batch_diff if diffusion else args.batch_ar
    for j in trials:
        r, p = recs[j], per[j]
        n_frames, k = p["n_frames"], len(p["frames"])
        starts = list(range(0, n_frames - w + 1))
        D = np.full((k, n_frames), np.nan, np.float32)
        noise = np.zeros(k, np.float32)
        for i in range(0, len(starts), rows - 2):  # rows 0 and 1: unoccluded controls (their gap = noise floor)
            chunk = starts[i:i + rows - 2]
            occ.windows = [(0, 0), (0, 0)] + [(a, a + w) for a in chunk]
            inputs, n_prompt, split = build_inputs(r["sentence"], r["spikes"], len(occ.windows), tok, prompt,
                                                   device)
            lp, _, _ = forward_scores(model, diffusion, inputs, n_prompt, split, n_frames, device, dtype)
            s = word_scores(lp, p["tw"], k)
            noise = np.maximum(noise, np.abs(s[0] - s[1]))
            for c, a in enumerate(chunk, start=2):
                D[:, a + half] = s[0] - s[c]
        occ.windows = None
        p["D"] = D
        raw[f"t{j}_D"] = D
        raw[f"t{j}_noise"] = noise
        raw[f"t{j}_lens"] = p["lens"].astype(np.float16)
        raw[f"t{j}_clean"] = p["clean"]
    say(f"{name}: pass 2 (occlusion) done, total {time.time() - t0:.0f} s")
    cap.remove(), occ.remove()
    np.savez_compressed(out_dir / "raw.npz", **raw)
    (out_dir / "trials.json").write_text(json.dumps({"run": name, "diffusion": diffusion, "split": args.split,
                                                     "window": w, "n_layers": len(layers), "selection": info, "reference_check": check,
                                                     "load": rpf.jsonable(load), "source": rpf.jsonable(src.info),
                                                     "minutes": round((time.time() - t0) / 60, 2),
                                                     "trials": meta}, indent=1, default=str))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis and rules

def analyse_run(run_dir: Path) -> dict:
    t = json.loads((run_dir / "trials.json").read_text())
    z = np.load(run_dir / "raw.npz")
    rng = np.random.default_rng(0)
    oc, n_perm, nb, dil, offs = RULES["occlusion"], RULES["n_perm"], RULES["n_boot"], RULES["dilate"], RULES["offsets"]
    noise = np.concatenate([z[f"t{tr['trial']}_noise"] for tr in t["trials"]])
    tau = max(oc["affected_min_nats"], oc["affected_noise_mult"] * float(np.percentile(noise, 99)))
    occ_spec, occ_peak, lags, maxd, n_aff, n_words = [], [], [], [], 0, 0
    occ_off = {o: [] for o in offs}
    lens_spec = lens_off = None
    for tr in t["trials"]:
        j, frames = tr["trial"], [np.asarray(f) for f in tr["frames"]]
        D, lens = z[f"t{j}_D"], z[f"t{j}_lens"].astype(np.float32)
        md = np.nanmax(D, axis=1)
        rows = [k for k in range(len(frames)) if md[k] >= tau]  # words the occlusion affects at all
        maxd += md.tolist()
        n_aff, n_words = n_aff + len(rows), n_words + len(frames)
        if rows:
            s, s0 = mi.with_null(mi.specificity, D, frames, n_perm, rng, rows=rows)
            h, h0 = mi.with_null(mi.peak_hit_rate, D, frames, n_perm, rng, dilate=dil, rows=rows)
            occ_spec.append(s - s0)
            occ_peak.append((h, h0))
            lags += mi.centroid_lag(D, frames, rows=rows)
            for o in offs:
                a, a0 = mi.with_null(mi.specificity, D, frames, n_perm, rng, rows=rows, offset=o)
                occ_off[o].append(a - a0)
        if lens_spec is None:
            lens_spec = [[] for _ in range(lens.shape[0])]
            lens_off = [{o: [] for o in offs} for _ in range(lens.shape[0])]
        for li in range(lens.shape[0]):
            zl = mi.zscore_rows(lens[li])
            for o in offs:
                a, a0 = mi.with_null(mi.specificity, zl, frames, n_perm, rng, offset=o)
                lens_off[li][o].append(a - a0)
            lens_spec[li] = lens_off[li][0]
    n_layers = len(lens_spec)
    alpha_layer = RULES["lens"]["alpha_family"] / n_layers
    peak = np.asarray(occ_peak) if occ_peak else np.full((0, 2), np.nan)
    res = {
        "run": t["run"], "diffusion": t["diffusion"], "n_trials": len(t["trials"]), "window_frames": t["window"],
        "reference_check": t.get("reference_check"),
        "occlusion": {
            "noise_p99_nats": float(np.percentile(noise, 99)), "noise_max_nats": float(noise.max()),
            "affected_threshold_nats": tau, "affected_words": n_aff, "words": n_words,
            "trials_with_affected": len(occ_spec),
            "specificity_excess": mi.bootstrap_mean(occ_spec, nb, 1),
            "peak_hit": mi.bootstrap_mean(peak[:, 0], nb, 2),
            "peak_hit_null": float(np.nanmean(peak[:, 1])) if len(peak) else float("nan"),
            "peak_excess": mi.bootstrap_mean(peak[:, 0] - peak[:, 1], nb, 3),
            "centroid_lag_ms_median": float(np.median(lags) * 100) if lags else None,
            "centroid_lag_ms_iqr": [float(np.percentile(lags, 25) * 100), float(np.percentile(lags, 75) * 100)]
            if lags else None,
            "max_drop_nats_median": float(np.nanmedian(maxd)),
            "offsets": {str(o): mi.bootstrap_mean(v, nb, 20 + i) for i, (o, v) in enumerate(occ_off.items())},
        },
        "lens": [mi.bootstrap_mean(v, nb, 100 + li, alpha=alpha_layer) | {"layer": li}
                 for li, v in enumerate(lens_spec)],
        "lens_offsets": [{str(o): mi.bootstrap_mean(v, nb, 1000 + 10 * li + i)["mean"]
                          for i, (o, v) in enumerate(d.items())} | {"layer": li} for li, d in enumerate(lens_off)],
        "lens_alpha_per_layer": alpha_layer,
    }
    o = res["occlusion"]
    res["occlusion_pass"] = bool(o["specificity_excess"]["n"] > 0
                                 and o["specificity_excess"]["lo"] > oc["spec_ci_above"]
                                 and o["peak_excess"]["mean"] >= oc["peak_excess_min"]
                                 and o["peak_excess"]["lo"] > 0)
    above = [r["lo"] > 0 for r in res["lens"]]
    run_len = best = 0
    for a in above:
        run_len = run_len + 1 if a else 0
        best = max(best, run_len)
    res["lens_longest_run"] = best
    res["lens_pass"] = best >= RULES["lens"]["min_consecutive_layers"]
    return res


def analyse(out: Path) -> dict:
    runs = [analyse_run(d) for d in sorted(out.iterdir()) if (d / "trials.json").exists()]
    verdict = {"part2_time_aligned": any(r["occlusion_pass"] for r in runs),
               "L1_logit_lens": any(r["lens_pass"] for r in runs)}
    res = {"rules": RULES, "runs": runs, "verdict": verdict}
    (out / "pilot.json").write_text(json.dumps(res, indent=1))
    lines = ["# Phase 0 LLM pilot", "",
             f"Verdict: Part II as time-aligned reading **{'GO' if verdict['part2_time_aligned'] else 'NO-GO'}**; "
             f"logit lens (L1) **{'GO' if verdict['L1_logit_lens'] else 'NO-GO'}** (rules: docs/MECH_INTERP.md §6a).", "",
             "| Run | Trials (with affected) | Affected words | Occl. specificity excess (nats) | Peak hit vs null | "
             "Lag (ms, median) | Noise p99 (nats) | Occl. pass | Lens longest run | Lens pass |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        o = r["occlusion"]
        s, p = o["specificity_excess"], o["peak_hit"]
        lag = o["centroid_lag_ms_median"]
        lines.append(f"| {r['run']} | {r['n_trials']} ({o['trials_with_affected']}) | "
                     f"{o['affected_words']} / {o['words']} (>= {o['affected_threshold_nats']:.2f}) | "
                     f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}] | {p['mean']:.2f} vs {o['peak_hit_null']:.2f} | "
                     f"{'-' if lag is None else f'{lag:.0f}'} | {o['noise_p99_nats']:.3f} | {r['occlusion_pass']} | "
                     f"{r['lens_longest_run']} | {r['lens_pass']} |")
    lines += ["", "Occlusion evidence by word offset (affected words; + = the next word's frames), excess over null:", ""]
    for r in runs:
        lines.append(f"- {r['run']}: " + ", ".join(
            f"{k}: {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in r["occlusion"]["offsets"].items()))
    lines += ["", "Logit-lens specificity excess (z units) by layer, Bonferroni CI:", ""]
    for r in runs:
        lines.append(f"- {r['run']}: " + ", ".join(
            f"L{x['layer']} {x['mean']:.2f}{'*' if x['lo'] > 0 else ''}" for x in r["lens"]))
    lines += ["", "Logit-lens excess by word offset (z units, means; descriptive), selected layers:", ""]
    for r in runs:
        for d in r["lens_offsets"]:
            if d["layer"] in (0, 1, 2, 4, 8, 12, 16, 20, 24, 26, 28):
                lines.append(f"- {r['run']} L{d['layer']}: " + ", ".join(
                    f"{k}: {v:.2f}" for k, v in d.items() if k != "layer"))
    (out / "pilot.md").write_text("\n".join(lines) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-trials", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--batch-ar", type=int, default=16)
    ap.add_argument("--batch-diff", type=int, default=8)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase0" / "llm_pilot")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if not args.analyse_only:
        cfg = yaml.safe_load(args.config.read_text())
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                              ("cpu" if args.device == "auto" else args.device))
        t0 = time.time()
        ds = pf.load_t15(stage1.bit_sentence_config())
        for s in [s for s in list(ds) if s != args.split]:
            del ds[s]
        labels = pf.load_labels(na.resolve(cfg["labels"]))[0]
        say(f"data loaded ({time.time() - t0:.0f} s, device {device})")
        for name in args.runs:
            run_one(name, cfg, ds, labels, args, device)
    res = analyse(args.out)
    say(json.dumps(res["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
