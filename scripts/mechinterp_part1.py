#!/usr/bin/env python
"""Mechanistic interpretability Phase 1, Part I: I0 layer-wise phoneme probe, I1 articulatory geometry, I3
coarticulation (docs/MECH_INTERP.md §4 Part I; statistics in src/bit_experiments/mechinterp_part1.py). CPU only.

    python scripts/mechinterp_part1.py [--stage all|run|report] --features <dir of scripts/mechinterp_features.py
        output> --work <cache dir> --out results/mechinterp/phase1/part1 [--workers 4 --threads 4]
        [--sources ...] [--limit-trials N --n-boot B --n-perm P]   # the last three for smoke runs

`run` computes every (source, representation) in the features dir (layer_0..7, final, input, posterior, ablated) and
caches each one in <work>/<source>__<rep>.{json,npz} (per-trial sums and bootstrap replicates; reruns skip cached
ones). An `ablated` representation that equals the run's shared encoder output bit for bit (frozen controls, which
have no eraser) isn't recomputed. `report` aggregates the cache into <out>/part1.json and part1.md.

Fixed choices: 5 outer folds by trial (seed 0); inner lambda split = 20% of the training fold's trials; one shared
matrix of trial-bootstrap counts (seed 1, --n-boot replicates) for every CI and every paired difference (percentile
intervals for I0 and I3; bias-corrected percentile intervals for I1's r, whose replicates are biased down because a
resample's centroids are noisier; plain percentile ones are stored too); Mantel
permutations of the phoneme labels (seed 2, --n-perm), within vowels / within consonants for the within-class
descriptives. Phoneme frequency = occurrences in the val label sequences.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import mechinterp_part1 as m  # noqa: E402

ORDER = ["input", "random", "ssl", "A_ctc", "C_stage1", "A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42",
         "B_ssl_s42", "B_ssl_s43", "B_ssl_s44", "B_ssl_aero-1-audio-diffusion_s42",
         "B_ssl_aero-1-audio-diffusion_s43", "C_ssl_l14_b1024_s42", "C_ssl_aero-1-audio-diffusion_s42",
         "B_ssl_frozen_s42", "B_ssl_phonerased_s42", "B_ssl_aero-1-audio-diffusion_ownenc-frozen_s42",
         "B_ssl_aero-1-audio-diffusion_ownenc-phonerased_s42"]
SHORT = {"input": "input", "random": "random", "ssl": "SSL", "A_ctc": "A CTC", "C_stage1": "C Stage 1",
         "A_ssl_s42": "A AR", "A_ssl_aero-1-audio-diffusion_s42": "A diff", "B_ssl_s42": "B AR s42",
         "B_ssl_s43": "B AR s43", "B_ssl_s44": "B AR s44", "B_ssl_aero-1-audio-diffusion_s42": "B diff s42",
         "B_ssl_aero-1-audio-diffusion_s43": "B diff s43", "C_ssl_l14_b1024_s42": "C AR",
         "C_ssl_aero-1-audio-diffusion_s42": "C diff", "B_ssl_phonerased_s42": "B AR LEACE",
         "B_ssl_aero-1-audio-diffusion_ownenc-phonerased_s42": "B diff LEACE"}
LAYERS = [f"layer_{i}" for i in range(8)] + ["final"]
REP_ORDER = {r: i for i, r in enumerate(LAYERS + ["input", "posterior", "ablated"])}
TARGETS = {"prev": -1, "next": 1, "next2": 2}

RULES = """\
1. **I0, layer-wise phoneme probe** (context for the rest): per source and layer (layer_0…7, final; `input`; A_ctc `posterior`; the `ablated` reps), a linear multinomial probe on labelled non-SIL speech frames (39 classes), 5-fold cross-validation grouped by trial, L2 chosen inside training folds. Report accuracy, majority baseline, and information in bits (log-loss improvement over the class prior), with a trial-bootstrap CI.
2. **I1, articulatory geometry.** Per source and layer: the 39 phoneme centroids (speech frames), their correlation-distance RDM, and its Spearman correlation with an articulatory-feature RDM (build a standard ARPAbet table: consonants by place, manner, voicing; vowels by height, backness, rounding, plus diphthong/rhotic flags; Hamming or a weighted feature distance — document the table in code). Mantel permutation p (permute phoneme labels, 10,000) and a trial-bootstrap CI (resample trials, recompute centroids). Also partial Spearman controlling for a phoneme-frequency RDM (|log freq difference|). **Rule:** an encoder/layer "is articulatorily organised" if r > 0 with Mantel p < 0.05 (Holm-corrected across sources × layers); the comparative claim "training keeps / sharpens / discards the input's articulatory layout" is made only from the bootstrap CI of r(source, layer) − r(input).
3. **I3, coarticulation.** From frames inside phoneme j (exclude SIL frames and the first and last frame of each phoneme segment, so labels don't leak from boundary frames), decode the identity of the previous phoneme and the next phoneme (ignoring SIL; also next+1). Baseline: the same target predicted from the current phoneme label alone (bigram, fit on training folds). **Rule:** coarticulatory information is present for a source/layer if the features add information beyond the current-label baseline: bits(features + current one-hot) − bits(current only) > 0 with trial-bootstrap 95% CI above 0. Report per source at `final` and the best layer, and the anticipation (next) vs carry-over (previous) asymmetry."""


def say(msg: str) -> None:
    print(f"[mechinterp_part1] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ shared context

def context(features: Path, limit_trials: int | None, n_boot: int, n_perm: int) -> dict:
    L = np.load(features / "labels_val.npz", allow_pickle=True)
    y, token, trial = (L[k].astype(np.int64) for k in ("y", "token", "trial"))
    phon, poff = L["phonemes"].astype(np.int64), L["phonemes_offsets"].astype(np.int64)
    n_trials = int(trial.max()) + 1
    keep = np.ones(len(y), bool)
    if limit_trials:
        n_trials = limit_trials
        keep = trial < n_trials
        poff = poff[:n_trials + 1]
    y, token, trial = y[keep], token[keep], trial[keep]
    nb = {t: m.frame_neighbours(trial, token, phon, poff, o) for t, o in TARGETS.items()}
    v = m.is_vowel()
    rng = np.random.default_rng(3)
    within = np.tile(np.arange(m.N_PHON), (n_perm, 1))
    for cls in (np.flatnonzero(v), np.flatnonzero(~v)):
        for p in range(n_perm):
            within[p, cls] = cls[rng.permutation(len(cls))]
    return {"keep": keep, "y": y, "token": token, "trial": trial, "n_trials": n_trials, "nb": nb,
            "speech": (y >= 0) & (y < m.N_PHON), "interior": m.interior_speech(y, token=token, trial=trial),
            "folds": m.trial_folds(n_trials, 5, 0), "counts": m.bootstrap_counts(n_trials, n_boot, 1),
            "perms": m.permutations(n_perm, m.N_PHON, 2), "perms_within": within,
            "art": m.articulatory_rdm(), "freq": m.frequency_rdm(m.phoneme_counts(phon[:poff[-1]])),
            "vowel_mask": v[:, None] & v[None, :], "cons_mask": ~v[:, None] & ~v[None, :],
            "phoneme_counts": m.phoneme_counts(phon[:poff[-1]])}


CTX: dict = {}


def init_worker(features: str, limit_trials, n_boot, n_perm, threads):
    import torch
    torch.set_num_threads(threads)
    CTX.update(context(Path(features), limit_trials, n_boot, n_perm))
    CTX["features"] = Path(features)


# ------------------------------------------------------------------------------------------------ one representation

def run_i3(X: np.ndarray, out: dict, arrays: dict, targets) -> None:
    """I3 for the given targets (updates out["i3"] and arrays), then the next - previous asymmetry on frames that
    have both, from the per-frame gains kept in arrays."""
    c = CTX
    y, trial, T, counts = c["y"], c["trial"], c["n_trials"], c["counts"]
    out.setdefault("i3", {})
    for tname in targets:
        tg = c["nb"][tname]
        mm = c["interior"] & (tg >= 0)
        r3 = m.cv_probe(X[mm], tg[mm], trial[mm], c["folds"], m.N_PHON, inner_seed=200, base=y[mm])
        tr = trial[mm]
        n = m.per_trial_sums(np.ones(mm.sum()), tr, T)
        g = (r3["ll"] - r3["ll_base"]) / m.LN2
        big = (r3["ll_base"] - r3["ll_prior"]) / m.LN2
        full = (r3["ll"] - r3["ll_prior"]) / m.LN2
        sums = {"n": n, "gain": m.per_trial_sums(g, tr, T), "bigram": m.per_trial_sums(big, tr, T),
                "full": m.per_trial_sums(full, tr, T)}
        for k, a in sums.items():
            arrays[f"i3_{tname}_{k}"] = a
        arrays[f"i3_{tname}_frame_gain"] = g.astype(np.float32)   # in the order of the target's frame mask
        gb = m.boot_ratio(counts, sums["gain"], n)
        out["i3"][tname] = {"n_frames": int(mm.sum()), "gain": float(g.mean()), "gain_ci": m.ci(gb),
                            "bigram_bits": float(big.mean()), "full_bits": float(full.mean()),
                            "lambdas": r3["lam"], "lambdas_base": r3["lam_base"]}
    gains = {}
    for tname in ("prev", "next"):
        mm = c["interior"] & (c["nb"][tname] >= 0)
        full_g = np.full(len(y), np.nan)
        full_g[mm] = arrays[f"i3_{tname}_frame_gain"]
        gains[tname] = full_g
    common = np.isfinite(gains["prev"]) & np.isfinite(gains["next"])
    d = gains["next"][common] - gains["prev"][common]
    nc = m.per_trial_sums(np.ones(common.sum()), trial[common], T)
    ds = m.per_trial_sums(d, trial[common], T)
    arrays["i3_asym_n"], arrays["i3_asym_diff"] = nc, ds
    out["i3"]["next_minus_prev"] = {"n_frames": int(common.sum()), "diff": float(d.mean()),
                                    "ci": m.ci(m.boot_ratio(counts, ds, nc)),
                                    "next": float(gains["next"][common].mean()),
                                    "prev": float(gains["prev"][common].mean())}


def analyse(task: tuple) -> str:
    """One (source, representation): I0, I1, I3, cached in <work>. With `redo` (I3 target names), a cached
    representation gets only those I3 targets (and the asymmetry) recomputed."""
    source, rep, work, redo = task
    work = Path(work)
    stem = work / f"{source}__{rep}"
    c = CTX
    if (stem.with_suffix(".json")).exists():
        if not redo:
            return f"{source}/{rep} cached"
        out = json.loads(stem.with_suffix(".json").read_text())
        if out.get("i3_redone") == list(redo):
            return f"{source}/{rep} already redone"
        arrays = dict(np.load(stem.with_suffix(".npz")))
        t0 = time.time()
        X = np.load(c["features"] / source / "val.npz")[rep][c["keep"]].astype(np.float32)
        run_i3(X, out, arrays, redo)
        out["i3_redone"] = list(redo)
        out["seconds"]["i3_redo"] = round(time.time() - t0, 1)
        np.savez(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(json.dumps(out, indent=1))
        return f"{source}/{rep} I3 {','.join(redo)} redone in {time.time() - t0:.0f} s"
    t0 = time.time()
    X = np.load(c["features"] / source / "val.npz")[rep][c["keep"]].astype(np.float32)
    y, trial, T, counts = c["y"], c["trial"], c["n_trials"], c["counts"]
    out, arrays = {"source": source, "rep": rep, "dim": int(X.shape[1])}, {}

    # I0
    sp = c["speech"]
    r0 = m.cv_probe(X[sp], y[sp], trial[sp], c["folds"], m.N_PHON, inner_seed=100)
    s0 = m.probe_summary(r0, y[sp], trial[sp], T, counts)
    for k, a in s0.pop("_trial").items():
        arrays[f"i0_{k}"] = a
    out["i0"] = s0
    t1 = time.time()

    # I1
    S, C = m.class_sums(X, y, trial, T)
    rdm = m.corr_rdm(S.sum(0) / C.sum(0)[:, None])
    i1 = m.rsa(rdm, c["art"], c["freq"], c["perms"])
    vecs = m.boot_rdm_vectors(S, C, counts)
    rb, prb = m.boot_stats(vecs, c["art"], c["freq"])
    i1 |= {"r_ci": m.ci_bc(rb, i1["r"]), "r_partial_ci": m.ci_bc(prb, i1["r_partial"]),
           "r_ci_pct": m.ci(rb), "r_boot_median": float(np.nanmedian(rb))}
    arrays["i1_rb"], arrays["i1_prb"], arrays["i1_rdm"] = rb, prb, m.upper(rdm)
    for name, mask in (("vowels", c["vowel_mask"]), ("consonants", c["cons_mask"])):
        w = m.rsa(rdm, c["art"], c["freq"], c["perms_within"], mask=mask)
        wb, _ = m.boot_stats(vecs, c["art"], c["freq"], mask)
        i1[name] = {"r": w["r"], "p_mantel": w["p_mantel"], "r_ci": m.ci_bc(wb, w["r"])}
        arrays[f"i1_rb_{name}"] = wb
    out["i1"] = i1
    del S, vecs
    t2 = time.time()

    # I3
    run_i3(X, out, arrays, list(TARGETS))
    out["seconds"] = {"i0": round(t1 - t0, 1), "i1": round(t2 - t1, 1), "i3": round(time.time() - t2, 1)}
    np.savez(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1))
    return f"{source}/{rep} done in {time.time() - t0:.0f} s"


def tasks_for(features: Path, sources: list[str] | None, work: Path) -> tuple[list, dict]:
    tasks, skipped = [], {}
    names = [s for s in ORDER if (features / s / "val.npz").exists()]
    names += sorted(p.name for p in features.iterdir() if (p / "val.npz").exists() and p.name not in ORDER)
    for s in names:
        if sources and s not in sources:
            continue
        meta = json.loads((features / s / "meta.json").read_text())
        z = np.load(features / s / "val.npz")
        for rep in sorted((k for k in z.files if k != "offsets"), key=lambda r: REP_ORDER.get(r, 99)):
            same = meta.get("encoder_same_as")
            if rep == "ablated" and same and np.array_equal(z[rep], np.load(features / same / "val.npz")["final"]):
                skipped[f"{s}/{rep}"] = f"bit-identical to {same}/final (no eraser)"
                continue
            tasks.append((s, rep, str(work), ()))
    tasks.sort(key=lambda t: -int(t[1] == "input"))   # the 2,560-d input first (slowest)
    return tasks, skipped


# ------------------------------------------------------------------------------------------------ report

def fmt_ci(ci_, nd=2):
    return f"[{ci_[0]:.{nd}f}, {ci_[1]:.{nd}f}]"


def report(features: Path, work: Path, out_dir: Path, limit_trials, n_boot, n_perm, skipped: dict) -> dict:
    c = context(features, limit_trials, n_boot, n_perm)
    counts, T = c["counts"], c["n_trials"]
    res = {}
    for j in sorted(work.glob("*.json")):
        r = json.loads(j.read_text())
        r["_a"] = dict(np.load(j.with_suffix(".npz")))
        res[(r["source"], r["rep"])] = r
    keys = sorted(res, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, REP_ORDER.get(k[1], 99)))

    # majority baseline (training-fold majority class), speech frames
    y, trial = c["y"][c["speech"]], c["trial"][c["speech"]]
    fold = c["folds"][trial]
    correct = np.zeros(len(y))
    for f in np.unique(fold):
        maj = np.bincount(y[fold != f], minlength=m.N_PHON).argmax()
        correct[fold == f] = y[fold == f] == maj
    n = m.per_trial_sums(np.ones(len(y)), trial, T)
    maj_acc = float(correct.mean())
    maj_ci = m.ci(m.boot_ratio(counts, m.per_trial_sums(correct, trial, T), n))

    # I1: Holm across every (source, rep) tested, differences vs input
    p = [res[k]["i1"]["p_mantel"] for k in keys]
    adj = m.holm(p)
    inp = res.get(("input", "input"))
    for k, a in zip(keys, adj):
        i1 = res[k]["i1"]
        i1["p_holm"] = float(a)
        i1["organised"] = bool(i1["r"] > 0 and a < 0.05)
        if inp is not None and k != ("input", "input"):
            d = res[k]["_a"]["i1_rb"] - inp["_a"]["i1_rb"]
            i1["r_minus_input"] = float(i1["r"] - inp["i1"]["r"])
            i1["r_minus_input_ci"] = m.ci_bc(d, i1["r_minus_input"])
            i1["r_minus_input_ci_pct"] = m.ci(d)
            verdict = lambda lo, hi: "sharpens" if lo > 0 else ("discards" if hi < 0 else "keeps (n.s.)")  # noqa
            i1["vs_input"] = verdict(*i1["r_minus_input_ci"])
            i1["vs_input_pct"] = verdict(*i1["r_minus_input_ci_pct"])
            for name in ("vowels", "consonants"):   # descriptive: the within-class r against the input's
                dw = res[k]["_a"][f"i1_rb_{name}"] - inp["_a"][f"i1_rb_{name}"]
                pw = i1[name]["r"] - inp["i1"][name]["r"]
                i1[name] |= {"r_minus_input": float(pw), "r_minus_input_ci": m.ci_bc(dw, pw)}
    # descriptive: how strongly each RDM separates vowels from consonants (Spearman with a binary C/V model)
    v = m.is_vowel()
    cv = m.rank(m.upper((v[:, None] != v[None, :]).astype(float)))
    for k in keys:
        res[k]["i1"]["r_cv_split"] = float(m.pearson(m.rank(res[k]["_a"]["i1_rdm"]), cv))

    # I3 flags
    for k in keys:
        for t in TARGETS:
            g = res[k]["i3"][t]
            g["present"] = bool(g["gain_ci"][0] > 0)

    def boot(k, metric):
        a = res[k]["_a"]
        if metric == "i0_bits":
            return m.boot_ratio(counts, a["i0_bits"], a["i0_n"])
        if metric == "i0_acc":
            return m.boot_ratio(counts, a["i0_correct"], a["i0_n"])
        if metric == "i1_r":
            return a["i1_rb"]
        t = metric.split("_")[1]
        return m.boot_ratio(counts, a[f"i3_{t}_gain"], a[f"i3_{t}_n"])

    def point(k, metric):
        r = res[k]
        return {"i0_bits": r["i0"]["bits"], "i0_acc": r["i0"]["acc"], "i1_r": r["i1"]["r"],
                "i3_next": r["i3"].get("next", {}).get("gain"), "i3_prev": r["i3"].get("prev", {}).get("gain")}[metric]

    def contrast(a, b, metric):
        if a not in res or b not in res:
            return None
        d = boot(a, metric) - boot(b, metric)
        diff = point(a, metric) - point(b, metric)
        return {"a": f"{a[0]}/{a[1]}", "b": f"{b[0]}/{b[1]}", "metric": metric,
                "a_value": point(a, metric), "b_value": point(b, metric), "diff": diff,
                "ci": m.ci_bc(d, diff) if metric == "i1_r" else m.ci(d)}

    F = "final"
    pairs = [
        ("SSL vs random", ("ssl", F), ("random", F)),
        ("SSL vs input", ("ssl", F), ("input", "input")),
        ("A AR vs B AR s42", ("A_ssl_s42", F), ("B_ssl_s42", F)),
        ("C AR vs B AR s42", ("C_ssl_l14_b1024_s42", F), ("B_ssl_s42", F)),
        ("C Stage 1 vs SSL", ("C_stage1", F), ("ssl", F)),
        ("B AR s43 vs s42", ("B_ssl_s43", F), ("B_ssl_s42", F)),
        ("B AR s44 vs s42", ("B_ssl_s44", F), ("B_ssl_s42", F)),
        ("B AR s44 vs s43", ("B_ssl_s44", F), ("B_ssl_s43", F)),
        ("B diff s43 vs s42", ("B_ssl_aero-1-audio-diffusion_s43", F), ("B_ssl_aero-1-audio-diffusion_s42", F)),
        ("A diff vs A AR", ("A_ssl_aero-1-audio-diffusion_s42", F), ("A_ssl_s42", F)),
        ("B diff vs B AR (s42)", ("B_ssl_aero-1-audio-diffusion_s42", F), ("B_ssl_s42", F)),
        ("B diff vs B AR (s43)", ("B_ssl_aero-1-audio-diffusion_s43", F), ("B_ssl_s43", F)),
        ("C diff vs C AR", ("C_ssl_aero-1-audio-diffusion_s42", F), ("C_ssl_l14_b1024_s42", F)),
        ("B AR LEACE vs frozen", ("B_ssl_phonerased_s42", "ablated"), ("B_ssl_s42", F)),
        ("B diff LEACE vs frozen", ("B_ssl_aero-1-audio-diffusion_ownenc-phonerased_s42", "ablated"),
         ("B_ssl_aero-1-audio-diffusion_s42", F)),
    ]
    contrasts = {}
    for name, a, b in pairs:
        contrasts[name] = {mt: contrast(a, b, mt) for mt in ("i0_bits", "i0_acc", "i1_r", "i3_next", "i3_prev")}

    # per source: best layer for I0 / I1 / I3
    by_source = {}
    for k in keys:
        by_source.setdefault(k[0], []).append(k)
    summary = {}
    for s, ks in by_source.items():
        e = {}
        e["i0_best"] = max(ks, key=lambda k: res[k]["i0"]["bits"])[1]
        e["i1_best"] = max(ks, key=lambda k: res[k]["i1"]["r"])[1]
        for t in TARGETS:
            e[f"i3_{t}_best"] = max(ks, key=lambda k: res[k]["i3"][t]["gain"])[1]
        summary[s] = e

    # descriptive: agreement between the output-layer RDMs (Spearman over the 741 phoneme pairs)
    outs = [k for k in keys if k[1] in ("final", "input", "posterior", "ablated")]
    ranks = {k: m.rank(res[k]["_a"]["i1_rdm"]) for k in outs}
    agreement = {f"{a[0]}/{a[1]}": {f"{b[0]}/{b[1]}": round(float(m.pearson(ranks[a], ranks[b])), 4) for b in outs}
                 for a in outs}
    clean = {f"{k[0]}/{k[1]}": {kk: vv for kk, vv in res[k].items() if kk != "_a"} for k in keys}
    for k in keys:
        clean[f"{k[0]}/{k[1]}"]["i1"]["rdm_upper"] = [round(float(v), 5) for v in res[k]["_a"]["i1_rdm"]]
    doc = {"rules": RULES, "n_trials": T, "n_boot": len(counts), "n_perm": len(c["perms"]),
           "frames": {"speech": int(c["speech"].sum()), "interior": int(c["interior"].sum()),
                      **{f"interior_{t}": int((c["interior"] & (c["nb"][t] >= 0)).sum()) for t in TARGETS}},
           "majority": {"acc": maj_acc, "acc_ci": maj_ci}, "phonemes": list(m.PHONEMES),
           "phoneme_counts": c["phoneme_counts"].tolist(),
           "articulatory_rdm_upper": [round(float(v), 5) for v in m.upper(c["art"])],
           "skipped": skipped, "holm_family": len(keys), "results": clean, "best_layers": summary,
           "contrasts": contrasts, "rdm_agreement": agreement,
           "labels_note": "frame labels come from arm A's CTC alignment, which favours arm A"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "part1.json").write_text(json.dumps(doc, indent=1))
    (out_dir / "part1.md").write_text(markdown(doc | {"_out_dir": str(out_dir)}, res, keys, by_source))
    say(f"report -> {out_dir}")
    return doc


def markdown(doc, res, keys, by_source) -> str:
    L = []
    w = L.append
    nm = lambda s: SHORT.get(s, s)  # noqa: E731
    final_keys = [k for k in keys if k[1] in ("final", "input", "posterior", "ablated")]
    arrow = {"sharpens": "↑", "discards": "↓"}

    def cell(k):
        i1 = res[k]["i1"]
        return f"{i1['r']:.2f}{'*' if i1['organised'] else ''}{arrow.get(i1.get('vs_input'), '')}"

    # ---- answer first
    w("# Phase 1 Part I: encoder representations (I0, I1, I3)\n")
    w(f"BIT-val, {doc['n_trials']} trials, 100 ms frames; labels from arm A's CTC alignment (they favour arm A). "
      f"{doc['n_boot']} trial-bootstrap replicates, {doc['n_perm']} label permutations. "
      f"Speech frames {doc['frames']['speech']:,}; interior frames for I3 {doc['frames']['interior']:,}.\n")
    w("## Answer\n")
    org = [k for k in keys if res[k]["i1"]["organised"]]
    w(f"- **I1 rule (articulatory organisation):** {len(org)} of {len(keys)} source × layer representations pass "
      f"(r > 0, Holm-corrected Mantel p < 0.05).")
    notorg = [f"{nm(k[0])}/{k[1]}" for k in keys if not res[k]["i1"]["organised"]]
    w(f"  Not passing: {', '.join(notorg) if notorg else 'none'}.")
    for verdict in ("sharpens", "discards", "keeps (n.s.)"):
        ks = [f"{nm(k[0])}/{k[1]}" for k in final_keys if res[k]["i1"].get("vs_input") == verdict]
        w(f"  - vs input at the output layer, **{verdict}**: {', '.join(ks) if ks else 'none'}.")
    differ = [f"{nm(k[0])}/{k[1]} ({res[k]['i1']['vs_input_pct']})" for k in keys
              if res[k]["i1"].get("vs_input") != res[k]["i1"].get("vs_input_pct")]
    w(f"  - Verdicts vs input use bias-corrected bootstrap intervals; with plain percentile intervals they differ for "
      f"{len(differ)} of {len(keys) - 1} representations" + (f": {', '.join(differ)}." if differ else "."))
    for t, lab in (("prev", "previous"), ("next", "next"), ("next2", "next+1")):
        pres = [f"{nm(k[0])}/{k[1]}" for k in final_keys if res[k]["i3"][t]["present"]]
        absent = [f"{nm(k[0])}/{k[1]}" for k in final_keys if not res[k]["i3"][t]["present"]]
        w(f"- **I3 rule, {lab} phoneme, output layer:** present in {len(pres)} of {len(final_keys)}"
          + (f"; absent: {', '.join(absent)}." if absent else "."))
    w("")

    # ---- rules
    reading = Path(doc.get("_out_dir", ".")) / "reading.md"
    if reading.exists():
        w(reading.read_text().strip() + "\n")
    w("## Rules (fixed before the run)\n")
    w(RULES + "\n")

    # ---- I0
    w("## I0: phoneme probe, bits (accuracy %)\n")
    w(f"Majority baseline {100 * doc['majority']['acc']:.1f}% {fmt_ci([100 * v for v in doc['majority']['acc_ci']], 1)}"
      " (0 bits by construction). Rows: layers; `out` = final / input / posterior / ablated.\n")
    w("| source | " + " | ".join(["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "out"]) + " |")
    w("|---" * 10 + "|")
    for s, ks in by_source.items():
        cells = {k[1]: k for k in ks}
        row = []
        for lay in LAYERS[:-1] + ["out"]:
            k = cells.get(lay) or (next((cells[r] for r in ("final", "input", "posterior", "ablated") if r in cells),
                                        None) if lay == "out" else None)
            row.append(f"{res[k]['i0']['bits']:.2f} ({100 * res[k]['i0']['acc']:.0f})" if k else "")
        w(f"| {nm(s)} | " + " | ".join(row) + " |")
        if "posterior" in cells:
            k = cells["posterior"]
            w(f"| A CTC posterior | " + " | " * 8 + f"{res[k]['i0']['bits']:.2f} ({100 * res[k]['i0']['acc']:.0f}) |")
    w("\nOutput layer with trial-bootstrap 95% CIs:\n")
    w("| source/rep | bits | CI | acc % | CI |")
    w("|---|---|---|---|---|")
    for k in final_keys:
        i0 = res[k]["i0"]
        w(f"| {nm(k[0])}/{k[1]} | {i0['bits']:.3f} | {fmt_ci(i0['bits_ci'], 3)} | {100 * i0['acc']:.1f} | "
          f"{fmt_ci([100 * v for v in i0['acc_ci']], 1)} |")

    # ---- I1
    w("\n## I1: articulatory RSA, Spearman r by layer\n")
    w("`*` = organised by the rule; ↑ / ↓ = r above / below the input's (bias-corrected bootstrap CI of the "
      "difference excludes 0), no arrow = not different.\n")
    w("| source | " + " | ".join(["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "out"]) + " |")
    w("|---" * 10 + "|")
    for s, ks in by_source.items():
        cells = {k[1]: k for k in ks}
        row = []
        for lay in LAYERS[:-1] + ["out"]:
            k = cells.get(lay) or (next((cells[r] for r in ("final", "input", "ablated") if r in cells), None)
                                   if lay == "out" else None)
            row.append(cell(k) if k else "")
        w(f"| {nm(s)} | " + " | ".join(row) + " |")
        if "posterior" in cells:
            w(f"| A CTC posterior | " + " | " * 8 + f"{cell(cells['posterior'])} |")
    w("\nOutput layer: r with CI, Holm p, partial r (frequency RDM controlled), r − r(input) with CI, and the "
      "within-class r (descriptive; permutations within class). I1 CIs are bias-corrected percentile intervals "
      "(resampled centroids are noisier, so replicate r's are biased down; `r_ci_pct` in part1.json has the plain "
      "ones).\n")
    w("| source/rep | r | CI | p Holm | partial r | CI | r − r(input) | CI | verdict |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k in final_keys:
        i1 = res[k]["i1"]
        dd = (f"{i1['r_minus_input']:+.3f} | {fmt_ci(i1['r_minus_input_ci'], 3)} | {i1['vs_input']}"
              if "r_minus_input" in i1 else "– | – | –")
        w(f"| {nm(k[0])}/{k[1]} | {i1['r']:.3f} | {fmt_ci(i1['r_ci'], 3)} | {i1['p_holm']:.4f} | "
          f"{i1['r_partial']:.3f} | {fmt_ci(i1['r_partial_ci'], 3)} | {dd} |")
    w("\nWhat drives r (descriptive): `C/V split` = Spearman of the RDM with a binary vowel-vs-consonant model "
      "(the articulatory RDM puts every C–V pair at its maximum, 360 of 741 pairs); within-class r over vowel pairs "
      "(105) and consonant pairs (276), permutations within class, with the difference from the input's "
      "(bias-corrected CI).\n")
    w("| source/rep | C/V split | r vowels (p) | Δ vs input | r consonants (p) | Δ vs input |")
    w("|---|---|---|---|---|---|")
    for k in final_keys:
        i1 = res[k]["i1"]
        cells = []
        for name in ("vowels", "consonants"):
            x = i1[name]
            cells.append(f"{x['r']:.2f} ({x['p_mantel']:.4f})")
            cells.append(f"{x['r_minus_input']:+.2f} {fmt_ci(x['r_minus_input_ci'])}" if "r_minus_input" in x else "–")
        w(f"| {nm(k[0])}/{k[1]} | {i1['r_cv_split']:.2f} | " + " | ".join(cells) + " |")

    # ---- I3
    w("\n## I3: coarticulation, gain in bits beyond the current-label (bigram) baseline\n")
    fr = doc["frames"]
    w(f"Interior frames with a target: previous {fr['interior_prev']:,}, next {fr['interior_next']:,}, next+1 "
      f"{fr['interior_next2']:,}. Bigram baseline over the class prior: previous "
      f"{res[keys[0]]['i3']['prev']['bigram_bits']:.2f}, next {res[keys[0]]['i3']['next']['bigram_bits']:.2f}, "
      f"next+1 {res[keys[0]]['i3']['next2']['bigram_bits']:.2f} bits. Best layer is chosen per source and target on "
      "the same data (descriptive). Asymmetry = next − previous gain on frames that have both.\n")
    w("| source | prev (out) | next (out) | next+1 (out) | prev best | next best | next+1 best | "
      "next − prev (out) |")
    w("|---|---|---|---|---|---|---|---|")
    for s, ks in by_source.items():
        cells = {k[1]: k for k in ks}
        outs = [cells[r] for r in ("final", "input", "posterior", "ablated") if r in cells]
        for ko in outs:
            row = []
            for t in TARGETS:
                g = res[ko]["i3"][t]
                row.append(f"{g['gain']:.3f} {fmt_ci(g['gain_ci'], 3)}{'' if g['present'] else ' ✗'}")
            for t in TARGETS:
                kb = max(ks, key=lambda k: res[k]["i3"][t]["gain"])
                g = res[kb]["i3"][t]
                row.append(f"{g['gain']:.3f} ({kb[1].replace('layer_', 'L')})")
            a = res[ko]["i3"]["next_minus_prev"]
            row.append(f"{a['diff']:+.3f} {fmt_ci(a['ci'], 3)}")
            label = nm(s) if ko[1] in ("final", "input", "ablated") else f"{nm(s)} {ko[1]}"
            w(f"| {label} | " + " | ".join(row) + " |")
    w("\nI3 next-phoneme gain by layer (bits):\n")
    w("| source | " + " | ".join(["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "out"]) + " |")
    w("|---" * 10 + "|")
    for s, ks in by_source.items():
        cells = {k[1]: k for k in ks}
        if "layer_0" not in cells:
            continue
        w(f"| {nm(s)} | " + " | ".join(f"{res[cells[lay]]['i3']['next']['gain']:.2f}" if lay in cells else ""
                                       for lay in LAYERS) + " |")

    # ---- contrasts
    w("\n## Paired contrasts (output layer; trial-bootstrap 95% CI of the difference)\n")
    w("| contrast | I0 bits | I1 r | I3 next | I3 prev |")
    w("|---|---|---|---|---|")
    for name, cs in doc["contrasts"].items():
        cells = []
        for mt in ("i0_bits", "i1_r", "i3_next", "i3_prev"):
            x = cs[mt]
            cells.append(f"{x['diff']:+.3f} {fmt_ci(x['ci'], 3)}" if x else "–")
        w(f"| {name} | " + " | ".join(cells) + " |")
    ag = doc["rdm_agreement"]
    cols = [c for c in ("input/input", "ssl/final", "A_ctc/final", "B_ssl_s42/final",
                        "B_ssl_aero-1-audio-diffusion_s42/final") if c in ag]
    if cols:
        w("\n## RDM agreement (descriptive): Spearman between output-layer RDMs\n")
        lab = lambda c: f"{nm(c.split('/')[0])}" + ("" if c.split("/")[1] in ("final", "input", "ablated")  # noqa
                                                   else f" {c.split('/')[1]}")
        w("| RDM | " + " | ".join(lab(c) for c in cols) + " |")
        w("|---" * (len(cols) + 1) + "|")
        for r_ in ag:
            w(f"| {lab(r_)} | " + " | ".join(f"{ag[r_][c]:.2f}" for c in cols) + " |")
    if doc["skipped"]:
        w("\nNot recomputed: " + "; ".join(f"{k} ({v})" for k, v in doc["skipped"].items()) + ".")
    w("\n## Caveats\n")
    w("- Labels come from arm A's CTC alignment, which favours arm A by an unknown amount.")
    w("- The encoders attend over the whole trial (no context limit), so at layers ≥ 1 a frame can carry its "
      "neighbours' phonemes by attention; only `input` and `layer_0` (read-in of the 100 ms patch, ±40 ms smoothing) "
      "are local. I3 at layers ≥ 1 measures neighbour information at the frame, not articulatory coarticulation.")
    w("- I1 uses labels only, so it can't separate articulation from phoneme identity.")
    w("- The last phoneme of a sentence carries long CTC-aligned stretches (~14 interior frames per trial); they "
      "enter `prev` but not `next`/`next+1`, so the asymmetry is computed on frames that have both.")
    w("- Anticipation vs label timing: the alignment's labels may lag the neural activity (the earlier LDA lag scan "
      "peaked at lags 0–1 frames), and only one boundary frame is excluded, so part of the `next` information in "
      "local representations (`input`, `layer_0`) can be timing, not anticipatory coarticulation.")
    big = {t: res[keys[0]]["i3"][t]["bigram_bits"] for t in TARGETS}
    w("- The bigram baselines differ by direction because frames weight phonemes by duration (over the class prior: "
      f"previous {big['prev']:.2f}, next {big['next']:.2f}, next+1 {big['next2']:.2f} bits), so gains for different "
      "targets start from different remaining entropy.")
    w("- A random projection of the input (the `random` encoder) already lowers I1 r by ~0.03; differences from the "
      "input of that size need not reflect training.")
    w("- Probe fitting: L2 on a strong-to-weak path (100 … 1e-5) chosen on 20% of the training fold's trials, "
      "stopped after two steps worse than the best by > 1e-4 nats; the bigram baseline searches the whole grid. "
      "The full model is warm-started from the baseline fit on the inner-train trials only. Best layers are "
      "chosen on the same data (descriptive).")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "run", "report"], default="all")
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "mechinterp_features")
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "processed" / "mechinterp_part1_work")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "part1")
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--reps", nargs="+", help="only these representations (smoke runs)")
    ap.add_argument("--redo-i3", nargs="+", choices=list(TARGETS),
                    help="recompute these I3 targets (and the asymmetry) on cached representations")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit-trials", type=int)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, skipped = tasks_for(args.features, args.sources, args.work)
    if args.reps:
        tasks = [t for t in tasks if t[1] in args.reps]
    if args.redo_i3:
        tasks = [t[:3] + (tuple(args.redo_i3),) for t in tasks]
    if args.stage in ("all", "run"):
        say(f"{len(tasks)} representations, {args.workers} workers x {args.threads} threads; skipped {skipped}")
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(args.threads)   # inherited by the spawned workers: no BLAS oversubscription
        init = (str(args.features), args.limit_trials, args.n_boot, args.n_perm, args.threads)
        with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=init) as pool:
            for i, msg in enumerate(pool.imap_unordered(analyse, tasks, chunksize=1)):
                say(f"[{i + 1}/{len(tasks)}] {msg} ({(time.time() - t0) / 60:.1f} min)")
    if args.stage in ("all", "report"):
        report(args.features, args.work, args.out, args.limit_trials, args.n_boot, args.n_perm, skipped)
    say(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
