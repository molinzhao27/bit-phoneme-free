#!/usr/bin/env python
"""B1b: which array's activity carries the word identity the decoder uses (docs/MECH_INTERP.md §6f; rules fixed there
before any run).

    <bit env>/python scripts/mechinterp_b1_transplant.py [--runs ...] [--n-trials 128] [--out results/mechinterp/phase1/b1]
    <bit env>/python scripts/mechinterp_b1_transplant.py --analyse-only [--out ...]

Same 128 BIT-val trials and exact-length donors as batch 2 (mechinterp_llm_batch2.draw_donors). Recipient words: own
frame span mean-ablated at the LLM's input costs >= 0.1 nats (AR teacher forcing; diffusion fair layout). For each,
one forward per sentence (original, and with d in place of word k) of 11 rows: clean; d's raw input (20 ms bins of the
span) pasted into one array's 128 channels (v6v, a4, 55b, d6v) or all four; the same for w. The encoder then runs
as usual. Transfer per condition = LO_d - LO_w (R3a).

Outputs: <out>/transplant/<run>.json, <out>/transplant.{json,md}.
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
import run_probes_foils as rpf  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402
from bit_experiments.mechinterp_patch import Patcher  # noqa: E402

PATCH = 5
CONDS = ["v6v", "a4", "55b", "d6v", "all"]
RULES = {"affected_min_nats": 0.1, "n_boot": 2000}


def say(msg):
    print(f"[b1_transplant] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def array_channels() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "eval_ablations.yaml").read_text())
    ch = {a: np.r_[slice(*v["tx"]), slice(*v["sbp"])] for a, v in cfg["arrays"].items()}
    ch["all"] = np.concatenate([ch[a] for a in CONDS[:4]])
    return ch


def paste(S: np.ndarray, a: int, b: int, D: np.ndarray, da: int, chans) -> np.ndarray:
    """Copy of the recipient's raw input S [T, C] with the donor's bins pasted into frames [a, b) on `chans`."""
    out = np.array(S, copy=True)
    lo = PATCH * a
    n = min(PATCH * (b - a), len(S) - lo, len(D) - PATCH * da)
    out[lo:lo + n, chans] = D[PATCH * da:PATCH * da + n, chans]
    return out


@torch.no_grad()
def word_rows(sc: b2.Scorer, sentence: str, spikes_rows: np.ndarray, k: int) -> np.ndarray:
    """Summed log p of word k per row, each row with its own raw input (the model's own encoder runs)."""
    R = len(spikes_rows)
    inputs, n_prompt, split = pil.build_inputs(sentence, spikes_rows[0], R, sc.tok, sc.prompt, sc.device)
    inputs["spikes"] = torch.as_tensor(np.stack(spikes_rows), dtype=torch.float32, device=inputs["spikes"].device)
    n_frames = pf.n_patches(spikes_rows.shape[1])
    n_sent = len(sc.tok(sentence)["input_ids"])
    tw = p1.text_words(sc.tok, sentence, n_sent + 1)
    first = int(np.flatnonzero(tw == k)[0])
    lp, tgt = b2.scores(sc.m, sc.diffusion, inputs, n_prompt, split, n_frames, sc.device, sc.dtype, mask_from=first)
    tw = np.concatenate([tw, np.full(len(tgt) - len(tw), -1)])
    return lp.float().cpu().numpy()[:, tw == k].sum(1)


def run_one(name, cfg, ds, labels, words, donors, trials, args, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else None
    src = rpf.make_source(name, cfg, stage1.bit_sentence_config(), cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, stage1.bit_sentence_config(), device,
                                                           src.info.get("seed", 42))
    layers, _, _ = pil.llm_parts(model, diffusion)
    patcher = Patcher(layers)
    sc = b2.Scorer(model, diffusion, tok, prompt, device, dtype, patcher)
    recs, ch = ds[args.split], array_channels()
    t0 = time.time()
    cache = {}

    def emb(t):
        if t not in cache:
            inputs, _, _ = pil.build_inputs(recs[t]["sentence"], recs[t]["spikes"], 1, tok, prompt, device)
            cache[t] = p1.own_embeds(model, inputs, device, dtype)
        return cache[t]

    mean = torch.stack([emb(j).float().mean(0) * emb(j).shape[0] for j in trials]).sum(0) / sum(
        emb(j).shape[0] for j in trials)
    pairs, n_words = [], 0
    for j in trials:
        r, E = recs[j], emb(j)
        S = np.asarray(r["spikes"], np.float32)
        for k, (wk, fk) in enumerate(words[j]):
            n_words += 1
            a, b = mi.frame_span(fk)
            Ea = E.clone()
            Ea[a:b] = mean.to(E.dtype)
            s = sc.word(r["sentence"], torch.stack([E, Ea]), r["spikes"], k)
            own = float(s[0] - s[1])
            d = donors[(j, k)]
            if own < RULES["affected_min_nats"] or d["diff"] is None or d["third"] is None:
                continue
            rows = [S]
            for role in ("diff", "third"):
                t, jj = d[role]
                da, db = mi.frame_span(words[t][jj][1])
                assert db - da == b - a
                D = np.asarray(recs[t]["spikes"], np.float32)
                rows += [paste(S, a, b, D, da, ch[c]) for c in CONDS]
            rows = np.stack(rows)
            sub = r["sentence"].split()
            sub[k] = words[d["diff"][0]][d["diff"][1]][0]
            sub = " ".join(sub)
            pairs.append({"trial": j, "k": k, "word": wk, "own": own, "donors": {x: list(v) if v else None
                                                                                 for x, v in d.items()},
                          "orig": word_rows(sc, r["sentence"], rows, k).tolist(),
                          "sub": word_rows(sc, sub, rows, k).tolist()})
        if len(pairs) and len(pairs) % 100 < 6:
            say(f"{name}: {len(pairs)} pairs, {time.time() - t0:.0f} s")
    out = {"run": name, "diffusion": diffusion, "conds": CONDS, "words": n_words, "pairs": pairs,
           "minutes": round((time.time() - t0) / 60, 2), "load": rpf.jsonable(load)}
    (args.out / "transplant").mkdir(parents=True, exist_ok=True)
    (args.out / "transplant" / f"{name}.json").write_text(json.dumps(out, default=str))
    say(f"{name}: done, {len(pairs)} pairs of {n_words} words, {out['minutes']} min")
    patcher.remove()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transfers(pairs) -> dict:
    """cond -> [n_pairs] transfer; rows: 0 clean, 1..5 d per cond, 6..10 w per cond."""
    o, s = np.asarray([p["orig"] for p in pairs]), np.asarray([p["sub"] for p in pairs])
    lo = s - o
    n = len(CONDS)
    return {c: lo[:, 1 + i] - lo[:, 1 + n + i] for i, c in enumerate(CONDS)}


def analyse(out: Path) -> dict:
    nb = RULES["n_boot"]
    runs = {}
    for f in sorted((out / "transplant").glob("*.json")):
        d = json.loads(f.read_text())
        P = d["pairs"]
        if not P:
            continue
        T, g = transfers(P), [p["trial"] for p in P]
        r = {"diffusion": d["diffusion"], "pairs": len(P), "words": d["words"], "minutes": d["minutes"],
             "transfer": {c: mi.bootstrap_cluster(T[c], g, nb, 90 + i) for i, c in enumerate(CONDS)}}
        r["share_of_all"] = {c: float(T[c].mean() / T["all"].mean()) for c in CONDS}
        r["switch_rate"] = {c: float(np.mean(np.asarray([p["sub"][1 + i] - p["orig"][1 + i] for p in P]) >
                                             np.asarray([p["sub"][0] - p["orig"][0] for p in P])))
                            for i, c in enumerate(CONDS)}
        arr = CONDS[:4]
        r["differences"] = {f"{x} - {y}": mi.bootstrap_cluster(T[x] - T[y], g, nb, 100 + 10 * i + j)
                            for i, x in enumerate(arr) for j, y in enumerate(arr) if j > i}
        runs[f.stem] = r
    v = {}
    for typ, names in (("AR", b2.B_AR), ("diffusion", b2.B_DIFF)):
        if not all(n in runs for n in names):
            continue
        v[f"reads_{typ}"] = {c: all(runs[n]["transfer"][c]["lo"] > 0 for n in names) for c in CONDS[:4]}
        diff = {}
        for key in runs[names[0]]["differences"]:
            ds_ = [runs[n]["differences"][key] for n in names]
            same_sign = len({np.sign(x["mean"]) for x in ds_}) == 1
            diff[key] = bool(same_sign and all(x["lo"] > 0 or x["hi"] < 0 for x in ds_))
        v[f"differences_{typ}"] = diff
    res = {"rules": RULES, "runs": runs, "verdict": v}
    (out / "transplant.json").write_text(json.dumps(res, indent=1, default=float))
    f_ = lambda x: f"{x['mean']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"  # noqa: E731
    L = ["# B1b: per-array word transplant at the raw input", "", "Rules: docs/MECH_INTERP.md §6f.", "",
         "Transfer (LO_d − LO_w, nats; trial-cluster CI), switch rate, share of the all-arrays transfer.", "",
         "| Run | Pairs | " + " | ".join(CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for n, r in runs.items():
        L.append(f"| {n} | {r['pairs']} | " + " | ".join(
            f"{f_(r['transfer'][c])}; sw {r['switch_rate'][c]:.2f}; {r['share_of_all'][c]:.2f}" for c in CONDS) + " |")
    L += ["", "## Verdicts", ""] + [f"- {k}: {x}" for k, x in v.items()]
    L += ["", "## Array differences (nats)", ""] + [
        f"- {n}: " + "; ".join(f"{k} {f_(x)}" for k, x in r["differences"].items()) for n, r in runs.items()]
    (out / "transplant.md").write_text("\n".join(L) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=b2.RUNS)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--n-trials", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase1" / "b1")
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
        trials, _ = p1.phase1_trials(ds, labels, args.split, 128, args.seed)
        trials = trials[:args.n_trials]
        words = p1.all_words(ds, labels, args.split)
        donors = b2.draw_donors(words, trials, args.seed)
        say(f"data loaded (device {device}); {len(trials)} trials")
        for name in args.runs:
            run_one(name, cfg, ds, labels, words, donors, trials, args, device)
    res = analyse(args.out)
    say(json.dumps(res["verdict"], default=str)[:3000])


if __name__ == "__main__":
    main()
