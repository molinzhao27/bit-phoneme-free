#!/usr/bin/env python
"""L3 subspace transplant: which part of a word's encoder output carries the word identity the decoder uses
(docs/MECH_INTERP.md §6i; rules fixed there before any run).

    <bit env>/python scripts/mechinterp_l3_subspace.py [--runs ...] [--n-trials 128] [--out results/mechinterp/phase1/l3]
    <bit env>/python scripts/mechinterp_l3_subspace.py --analyse-only [--out ...]

Same 128 BIT-val trials, exact-length donors and recipient words as B1b (mechinterp_b1_transplant). Per run, LEACE,
the top principal components and the eight shared random subspaces are fitted on the encoder outputs of the other
BIT-val trials. For each recipient word, one forward per sentence (original, and with d in place of word k) of 11 rows:
clean; d's encoder output on the span through each condition (full, phon, rest, pc, rand); the same for w. The
projector then runs on every frame alone. Transfer per condition = LO_d - LO_w (R3a).

Outputs: <out>/runs/<run>.json, <out>/l3.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

import mechinterp_llm_batch2 as b2  # noqa: E402
import mechinterp_llm_phase1 as p1  # noqa: E402
import mechinterp_llm_pilot as pil  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402

CONDS = ["full", "phon", "rest", "pc", "rand"]
N_CLASSES = 40
RULES = {"affected_min_nats": 0.1, "n_boot": 2000, "n_rand": 8, "rand_seed": 4242, "repro_max_rel": 1e-3,
         "guard_max_rel": 1e-3, "probe_erased_max_over_majority": 0.02, "probe_plain_min_over_majority": 0.10,
         "probe_val_share": 0.2, "probe_seed": 0}


def say(msg):
    print(f"[l3] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- subspaces (model-free, tested)

def random_bank(d: int, r: int, n: int, seed: int) -> list[np.ndarray]:
    """n orthogonal projections [d, d] onto seeded random r-dimensional subspaces."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, _ = np.linalg.qr(rng.standard_normal((d, r)))
        out.append(q @ q.T)
    return out


def fit_maps(H: np.ndarray, Y: np.ndarray, n_classes: int = N_CLASSES) -> dict:
    """From labelled frames H [N, d] and classes Y [N]: the LEACE map A and offset b (x -> A x + b), the 'phon' map
    I - A, the 'rest' map A, and the orthogonal projection 'pc' onto the top-r principal components (r = LEACE rank)."""
    acc = na.CovAccumulator(H.shape[1], n_classes)
    acc.update(torch.from_numpy(H), na.one_hot_concept(torch.from_numpy(Y)[:, None], n_classes))
    mean, cov_xx, cov_xz = acc.moments()
    le = na.leace(mean, cov_xx, cov_xz)
    A = le["A"].numpy()
    r = le["rank"]
    evals, evecs = np.linalg.eigh(cov_xx.numpy())
    U = evecs[:, np.argsort(evals)[::-1][:r]]
    return {"A": A, "b": le["b"].numpy(), "rank": r, "cov_rank": le["cov_rank"], "phon": np.eye(len(A)) - A,
            "rest": A, "pc": U @ U.T, "pc_var_share": float(np.sort(evals)[::-1][:r].sum() / evals.sum())}


def guard_error(H: np.ndarray, Y: np.ndarray, A: np.ndarray, b: np.ndarray) -> float:
    """Max over classes and features of |class mean - overall mean| after x -> A x + b, over the mean feature sd."""
    X = H @ A.T + b
    mu = X.mean(0)
    dev = max(float(np.abs(X[Y == c].mean(0) - mu).max()) for c in np.unique(Y))
    return dev / float(H.std(0).mean())


def span_condition(h_rec: np.ndarray, h_don: np.ndarray, M: np.ndarray | None) -> np.ndarray:
    """The recipient's span with the donor's difference moved through M (None = all of it)."""
    delta = h_don - h_rec
    return h_don.copy() if M is None else h_rec + delta @ M.T


def moved_share(h_rec: np.ndarray, h_don: np.ndarray, M: np.ndarray | None) -> float:
    delta = h_don - h_rec
    tot = float((delta ** 2).sum())
    return 1.0 if M is None or tot == 0 else float(((delta @ M.T) ** 2).sum() / tot)


def paired_share_diff(a_num, a_den, b_num, b_den, n_boot: int, seed: int) -> dict:
    """Trial-paired bootstrap of (sum a_num / sum a_den) - (sum b_num / sum b_den); inputs are per-trial sums over the
    same trial list (0 where a run has no pair in that trial)."""
    a_num, a_den, b_num, b_den = (np.asarray(x, float) for x in (a_num, a_den, b_num, b_den))
    est = a_num.sum() / a_den.sum() - b_num.sum() / b_den.sum()
    rng = np.random.default_rng(seed)
    n = len(a_num)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if a_den[i].sum() <= 0 or b_den[i].sum() <= 0:
            continue
        boots.append(a_num[i].sum() / a_den[i].sum() - b_num[i].sum() / b_den[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(est), "lo": float(lo), "hi": float(hi), "n": int(n)}


# ---------------------------------------------------------------- model side

def encoder_out(model, inputs, device, dtype) -> torch.Tensor:
    """The trial's encoder output [P, 384] (the projector's input), as prepare_embeds computes it."""
    dev = torch.device(device)
    with torch.no_grad(), torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        h, m = model.prepare_neural_embeds(inputs["spikes"][:1], inputs["spikes_mask"][:1],
                                           inputs["spikes_timestamp"][:1], inputs["dataset_name"][:1])
    return h[0, m[0].bool()].detach()


def project(model, h: torch.Tensor, device, dtype) -> torch.Tensor:
    """prepare_embeds' projector step on frames h [n, 384] (it acts on each frame alone)."""
    dev = torch.device(device)
    with torch.no_grad(), torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        e = model.projector(h)
        if model.project_to_audio:
            e = model.llm.multi_modal_projector(e)
    return e


def labelled(labels_val, j: int, n: int):
    """(selection mask, classes 0..39) of trial j's frames; None if the trial has no labels."""
    lab = np.asarray(labels_val["labels"][j])
    if len(lab) == 0:
        return None
    if len(lab) != n:
        raise ValueError(f"trial {j}: {n} frames, {len(lab)} labels")
    sel = lab >= 0
    return sel, (lab[sel] - 1).astype(np.int64)


def fit_run(model, tok, prompt, recs, labels_val, patch_trials, device, dtype) -> tuple[dict, dict]:
    """Fit the maps on every labelled frame of the non-patch val trials; run the three checks."""
    Hf, Yf, Tf, Ht, Yt = [], [], [], [], []
    patch = set(patch_trials)
    repro = 0.0
    for j, r in enumerate(recs):
        inputs, _, _ = pil.build_inputs(r["sentence"], r["spikes"], 1, tok, prompt, device)
        h = encoder_out(model, inputs, device, dtype)
        if j in patch:
            E = p1.own_embeds(model, inputs, device, dtype)
            E2 = project(model, h, device, dtype).to(E.dtype)
            repro = max(repro, float((E2.float() - E.float()).abs().max() / E.float().abs().max()))
        lab = labelled(labels_val, j, h.shape[0])
        if lab is None or not lab[0].any():
            continue
        x = h.float().cpu().numpy()[lab[0]]
        if j in patch:
            Ht.append(x), Yt.append(lab[1])
        else:
            Hf.append(x), Yf.append(lab[1]), Tf.append(np.full(len(x), j))
    Hf, Yf, Tf = np.concatenate(Hf).astype(np.float64), np.concatenate(Yf), np.concatenate(Tf)
    Ht, Yt = np.concatenate(Ht).astype(np.float64), np.concatenate(Yt)
    maps = fit_maps(Hf, Yf)
    guard = guard_error(Hf, Yf, maps["A"], maps["b"])
    from bit_experiments import probes
    rng = np.random.default_rng(RULES["probe_seed"])
    tr = np.unique(Tf)
    va = set(rng.choice(tr, size=int(round(RULES["probe_val_share"] * len(tr))), replace=False).tolist())
    iv = np.isin(Tf, list(va))
    pdev = "cuda" if torch.cuda.is_available() else "cpu"
    maj_cls = int(np.bincount(Yf, minlength=N_CLASSES).argmax())
    majority = float((Yt == maj_cls).mean())
    acc = {}
    for kind, f in (("plain", lambda x: x), ("erased", lambda x: x @ maps["A"].T + maps["b"])):
        pr = probes.fit_linear_probe(f(Hf[~iv]), Yf[~iv], f(Hf[iv]), Yf[iv], N_CLASSES, device=pdev)
        logits = probes.probe_logits(pr, f(Ht).astype(np.float32))
        acc[kind] = float((logits.argmax(1).cpu().numpy() == Yt).mean())
    checks = {"repro_max_rel": repro, "guard_rel": guard, "probe_majority": majority, "probe_plain": acc["plain"],
              "probe_erased": acc["erased"], "rank": maps["rank"], "cov_rank": maps["cov_rank"],
              "pc_var_share": maps["pc_var_share"], "fit_frames": int(len(Hf)), "fit_trials": int(len(tr)),
              "test_frames": int(len(Ht))}
    checks["pass"] = bool(repro <= RULES["repro_max_rel"] and guard <= RULES["guard_max_rel"]
                          and acc["erased"] <= majority + RULES["probe_erased_max_over_majority"]
                          and acc["plain"] >= majority + RULES["probe_plain_min_over_majority"])
    return maps, checks


def run_one(name, cfg, ds, labels, words, donors, trials, patch_trials, args, device):
    import run_probes_foils as rpf
    from bit_experiments import stage1
    from bit_experiments.mechinterp_patch import Patcher
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    src = rpf.make_source(name, cfg, stage1.bit_sentence_config(), cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, _, _ = pil.llm_parts(model, diffusion)
    patcher = Patcher(layers)
    sc = b2.Scorer(model, diffusion, tok, prompt, device, dtype, patcher)
    recs = ds[args.split]
    t0 = time.time()
    maps, checks = fit_run(model, tok, prompt, recs, labels[args.split], patch_trials, device, dtype)
    say(f"{name}: maps fitted ({time.time() - t0:.0f} s): {json.dumps(checks)}")
    out = {"run": name, "diffusion": diffusion, "conds": CONDS, "checks": checks, "pairs": [], "words": 0}
    if not checks["pass"]:
        say(f"{name}: CHECK FAILED, stopping")
        (args.out / "runs").mkdir(parents=True, exist_ok=True)
        (args.out / "runs" / f"{name}.json").write_text(json.dumps(out, default=str))
        raise SystemExit(3)
    bank = random_bank(maps["A"].shape[0], maps["rank"], RULES["n_rand"], RULES["rand_seed"])
    cache = {}

    def emb(t):
        if t not in cache:
            inputs, _, _ = pil.build_inputs(recs[t]["sentence"], recs[t]["spikes"], 1, tok, prompt, device)
            cache[t] = (p1.own_embeds(model, inputs, device, dtype),
                        encoder_out(model, inputs, device, dtype).float().cpu().numpy())
        return cache[t]

    mean = torch.stack([emb(j)[0].float().mean(0) * emb(j)[0].shape[0] for j in trials]).sum(0) / sum(
        emb(j)[0].shape[0] for j in trials)
    for j in trials:
        r = recs[j]
        E, H = emb(j)
        for k, (wk, fk) in enumerate(words[j]):
            out["words"] += 1
            a, b = mi.frame_span(fk)
            Ea = E.clone()
            Ea[a:b] = mean.to(E.dtype)
            s = sc.word(r["sentence"], torch.stack([E, Ea]), r["spikes"], k)
            own = float(s[0] - s[1])
            d = donors[(j, k)]
            if own < RULES["affected_min_nats"] or d["diff"] is None or d["third"] is None:
                continue
            i_pair = len(out["pairs"])
            Ms = {"full": None, "phon": maps["phon"], "rest": maps["rest"], "pc": maps["pc"],
                  "rand": bank[i_pair % len(bank)]}
            rows, moved = [E], {}
            for role in ("diff", "third"):
                t, jj = d[role]
                da, db = mi.frame_span(words[t][jj][1])
                assert db - da == b - a
                Hd = emb(t)[1][da:db]
                for c in CONDS:
                    hn = span_condition(H[a:b].astype(np.float64), Hd.astype(np.float64), Ms[c])
                    En = E.clone()
                    En[a:b] = project(model, torch.as_tensor(hn, dtype=torch.float32, device=E.device), device,
                                      dtype).to(E.dtype)
                    rows.append(En)
                    moved[f"{role}/{c}"] = moved_share(H[a:b].astype(np.float64), Hd.astype(np.float64), Ms[c])
            rows = torch.stack(rows)
            sub = r["sentence"].split()
            sub[k] = words[d["diff"][0]][d["diff"][1]][0]
            sub = " ".join(sub)
            out["pairs"].append({"trial": j, "k": k, "word": wk, "own": own, "moved": moved,
                                 "orig": sc.word(r["sentence"], rows, r["spikes"], k).tolist(),
                                 "sub": sc.word(sub, rows, r["spikes"], k).tolist()})
        if len(out["pairs"]) and len(out["pairs"]) % 100 < 6:
            say(f"{name}: {len(out['pairs'])} pairs, {time.time() - t0:.0f} s")
    out["minutes"] = round((time.time() - t0) / 60, 2)
    out["load"] = rpf.jsonable(load)
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    (args.out / "runs" / f"{name}.json").write_text(json.dumps(out, default=str))
    say(f"{name}: done, {len(out['pairs'])} pairs of {out['words']} words, {out['minutes']} min")
    patcher.remove()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis

def transfers(pairs) -> dict:
    """cond -> [n_pairs] transfer; rows: 0 clean, 1..5 d per cond, 6..10 w per cond."""
    o, s = np.asarray([p["orig"] for p in pairs]), np.asarray([p["sub"] for p in pairs])
    lo = s - o
    n = len(CONDS)
    return {c: lo[:, 1 + i] - lo[:, 1 + n + i] for i, c in enumerate(CONDS)}


def per_trial_sums(pairs, trials) -> dict:
    T = transfers(pairs)
    g = np.asarray([p["trial"] for p in pairs])
    return {c: np.asarray([T[c][g == t].sum() for t in trials]) for c in CONDS}


def analyse(out: Path) -> dict:
    nb = RULES["n_boot"]
    runs, raw = {}, {}
    for f in sorted((out / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        P = d["pairs"]
        if not P:
            runs[f.stem] = {"checks": d["checks"], "pairs": 0}
            continue
        raw[f.stem] = P
        T, g = transfers(P), [p["trial"] for p in P]
        r = {"diffusion": d["diffusion"], "pairs": len(P), "words": d["words"], "minutes": d.get("minutes"),
             "checks": d["checks"],
             "transfer": {c: mi.bootstrap_cluster(T[c], g, nb, 90 + i) for i, c in enumerate(CONDS)}}
        r["share_of_full"] = {c: float(T[c].mean() / T["full"].mean()) for c in CONDS}
        r["additivity"] = float((T["phon"] + T["rest"]).mean() / T["full"].mean())
        r["moved"] = {c: float(np.mean([(p["moved"][f"diff/{c}"] + p["moved"][f"third/{c}"]) / 2 for p in P]))
                      for c in CONDS}
        r["switch_rate"] = {c: float(np.mean(np.asarray([p["sub"][1 + i] - p["orig"][1 + i] for p in P]) >
                                             np.asarray([p["sub"][0] - p["orig"][0] for p in P])))
                            for i, c in enumerate(CONDS)}
        r["differences"] = {k: mi.bootstrap_cluster(T[x] - T[y], g, nb, 120 + i)
                            for i, (k, x, y) in enumerate((("phon - pc", "phon", "pc"), ("phon - rand", "phon", "rand"),
                                                           ("rest - phon", "rest", "phon")))}
        runs[f.stem] = r
    v = {"checks_pass_all": all(r["checks"]["pass"] for r in runs.values())}
    for typ, names in (("AR", b2.B_AR), ("diffusion", b2.B_DIFF)):
        if not all(n in runs and runs[n].get("pairs") for n in names):
            continue
        v[f"L3a_rest_{typ}"] = all(runs[n]["transfer"]["rest"]["lo"] > 0 for n in names)
        v[f"L3b_phon_{typ}"] = all(runs[n]["transfer"]["phon"]["lo"] > 0 for n in names)
        for key, lab in (("phon - pc", "L3c_phon_vs_pc"), ("phon - rand", "L3d_phon_vs_rand")):
            ds_ = [runs[n]["differences"][key] for n in names]
            v[f"{lab}_{typ}"] = ("more" if all(x["lo"] > 0 for x in ds_) else
                                 "less" if all(x["hi"] < 0 for x in ds_) else None)
    if all(n in raw for n in b2.B_AR + b2.B_DIFF):
        diffs = []
        for i, (a, b) in enumerate(zip(b2.B_AR, b2.B_DIFF)):
            tr = sorted({p["trial"] for p in raw[a]} | {p["trial"] for p in raw[b]})
            A_, B_ = per_trial_sums(raw[a], tr), per_trial_sums(raw[b], tr)
            diffs.append(paired_share_diff(A_["rest"], A_["full"], B_["rest"], B_["full"], nb, 300 + i))
        v["L3e_rest_share_ar_minus_diff"] = diffs
        v["L3e_claim"] = bool((diffs[0]["lo"] > 0 or diffs[0]["hi"] < 0) and
                              len({np.sign(x["mean"]) for x in diffs}) == 1)
    res = {"rules": RULES, "runs": runs, "verdict": v}
    (out / "l3.json").write_text(json.dumps(res, indent=1, default=float))
    f_ = lambda x: f"{x['mean']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"  # noqa: E731
    L = ["# L3: subspace transplant at the encoder output", "", "Rules: docs/MECH_INTERP.md §6i.", "",
         "Transfer (LO_d − LO_w, nats; trial-cluster CI); share of full; share of the squared span difference moved.",
         "", "| Run | Pairs | " + " | ".join(CONDS) + " | Additivity |", "|---|---|" + "---|" * (len(CONDS) + 1)]
    for n, r in runs.items():
        if not r.get("pairs"):
            L.append(f"| {n} | 0 (checks failed) |" + " |" * (len(CONDS) + 1))
            continue
        L.append(f"| {n} | {r['pairs']} | " + " | ".join(
            f"{f_(r['transfer'][c])}; {r['share_of_full'][c]:.2f}; mv {r['moved'][c]:.2f}" for c in CONDS)
                 + f" | {r['additivity']:.2f} |")
    L += ["", "## Verdicts", ""] + [f"- {k}: {x}" for k, x in v.items()]
    L += ["", "## Differences (nats)", ""] + [
        f"- {n}: " + "; ".join(f"{k} {f_(x)}" for k, x in r["differences"].items()) for n, r in runs.items()
        if r.get("pairs")]
    L += ["", "## Checks", ""] + [f"- {n}: {json.dumps(r['checks'])}" for n, r in runs.items()]
    (out / "l3.md").write_text("\n".join(L) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=b2.RUNS)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--n-trials", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "l3")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if not args.analyse_only:
        from bit_experiments import phoneme_frames as pf
        from bit_experiments import stage1
        cfg = yaml.safe_load(args.config.read_text())
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                              ("cpu" if args.device == "auto" else args.device))
        ds = pf.load_t15(stage1.bit_sentence_config())
        for s in [s for s in list(ds) if s != args.split]:
            del ds[s]
        labels = pf.load_labels(na.resolve(cfg["labels"]))[0]
        patch_trials, _ = p1.phase1_trials(ds, labels, args.split, 128, args.seed)
        trials = patch_trials[:args.n_trials]
        words = p1.all_words(ds, labels, args.split)
        donors = b2.draw_donors(words, trials, args.seed)
        say(f"data loaded (device {device}); {len(trials)} trials, {len(patch_trials)} excluded from fitting")
        for name in args.runs:
            run_one(name, cfg, ds, labels, words, donors, trials, patch_trials, args, device)
    res = analyse(args.out)
    say(json.dumps(res["verdict"], default=str)[:3000])


if __name__ == "__main__":
    main()
