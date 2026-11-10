#!/usr/bin/env python
"""The articulation-residual check (docs/ARTICULATION_RESIDUAL.md): can the time-locked phoneme code be taken out of the
T15 input, and is anything sentence-level left? Tier 2. One GPU job (32 GB is enough), no decoder training.

    <bit env>/python scripts/articulation_residual.py [--device auto] [--limit N] [--max-epochs N] \
        [--out results/articulation_residual] [--save-dir data/processed/articulation_residual]

1. The input: fresh linear and conv phoneme readers (fit on train, early stopping on val, scored on test sentences
   absent from train), and the pooled classifiers of docs/LINGUISTIC_CLASSIFIERS.md on 10-segment means of the bins.
2. Rounds 1..max_rounds: the cross-fitted residual (bit_experiments.articulation_residual), then the same readers and
   classifiers on it. The rounds stop at the first residual whose readers are both at chance.
3. articulation_residual.decide applies the rule fixed in the doc's §3.

Outputs in <out>: check.json, CHECK.md, round_<k>.json, classifiers.json (linguistic.summarise over the input and every
round), models/round<k>.pt (the fold models). On a full run decided `train`, the residual itself goes to
<save-dir>/<config sha12>/ (float16 per split, offsets, meta.json), for the training runs.
"""

from __future__ import annotations

import argparse
import hashlib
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

from bit_experiments import articulation_residual as ar  # noqa: E402
from bit_experiments import linguistic as li  # noqa: E402

T0 = time.time()


def say(msg: str) -> None:
    print(f"[residual] {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min {msg}", flush=True)


def label_medians(fit: dict, ev: dict) -> dict:
    """Median plain and new-word AUC of the sound labels, and the grammar labels' plain AUC."""
    ok = lambda e, r: (e["n_pos"] >= ev["min_positive"] and e["n_neg"] >= ev["min_positive"]  # noqa: E731
                       and e[r]["n_pairs"] >= ev["min_pairs"])
    sound = [e for e in fit.values() if e["level"] == "sound"]
    med = lambda r: float(np.median([e[r]["auc"] for e in sound if ok(e, r)])) if sound else float("nan")  # noqa: E731
    return {"sound_plain_median": med("plain"), "sound_lowo_median": med("lowo"),
            "grammar_plain": {n: e["plain"]["auc"] for n, e in fit.items() if e["level"] == "grammar"}}


def reader_cell(s: dict) -> str:
    return (f"{100 * s['accuracy']:.1f}% / {100 * s['majority']:.1f}%, {s['info_bits']:.3f} "
            f"[{s['info_bits_ci'][0]:.3f}, {s['info_bits_ci'][1]:.3f}]")


def markdown(check: dict) -> str:
    d = check["decision"]
    lines = [f"# Articulation residual check\n",
             f"Decision by the rule: **{d['decision']}**" + (f" (round {d['round']})" if d["round"] else "") +
             ". Sensitivity: on the input the readers beat the majority rate by " +
             ", ".join(f"{100 * v:.1f} pp ({k})" for k, v in d["sensitivity"].items()) +
             f" (each needs {100 * check['rule']['sensitivity_pp']:.0f}).\n",
             "Test sentences absent from train. Readers: accuracy / majority rate, bits per patch [95% CI]; at chance = "
             f"accuracy ≤ majority + {100 * check['rule']['tol_acc']:.0f} pp and ≤ {check['rule']['tol_bits']} bits for "
             "both. Words readable: the random word groups' mean plain AUC [95% CI].\n",
             "| signal | variance removed (test) | linear reader | conv reader | at chance | words readable | "
             "sound, plain (median) | sound, new words (median) | sound share kept (median) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in [check["input"]] + check["rounds"]:
        vr = row.get("variance_removed", {}).get("test")
        vr_s = "–" if vr is None else f"{vr['all']:.3f}" + (f" (TX {vr['tx']:.3f}, SBP {vr['sbp']:.3f})" if "tx" in vr else "")
        w = row["words"]
        share = row.get("sound_share_kept_median")
        lines.append(f"| {row['name']} | {vr_s} | {reader_cell(row['readers']['linear'])} | "
                     f"{reader_cell(row['readers']['conv'])} | {row.get('at_chance', '–')} | {w['mean']:.3f} "
                     f"[{w['ci'][0]:.3f}, {w['ci'][1]:.3f}] | {row['labels']['sound_plain_median']:.3f} | "
                     f"{row['labels']['sound_lowo_median']:.3f} | {'–' if share is None else f'{share:.2f}'} |")
    lines += ["", "Grammar labels, plain AUC: " + "; ".join(
        f"{row['name']}: " + ", ".join(f"{n} {v:.3f}" for n, v in row["labels"]["grammar_plain"].items())
        for row in [check["input"]] + check["rounds"]), ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "articulation_residual.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--max-epochs", type=int, help="override both max_epochs (smoke tests)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "articulation_residual")
    ap.add_argument("--save-dir", type=Path, default=ROOT / "data" / "processed" / "articulation_residual")
    args = ap.parse_args()
    cfg_text = args.config.read_text()
    cfg = yaml.safe_load(cfg_text)
    ling = yaml.safe_load((ROOT / cfg["linguistic_config"]).read_text())
    if args.max_epochs:
        cfg["encoding"]["max_epochs"] = cfg["readers"]["max_epochs"] = args.max_epochs
    ecfg, rcfg, rule, seed = cfg["encoding"], cfg["readers"], cfg["rule"], cfg["seed"]
    n_boot = rcfg["n_boot"]

    from bit_experiments import neural_ablations as na
    from bit_experiments import phoneme_frames as pf
    from bit_experiments import probes, stage1

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "models").mkdir(exist_ok=True)

    ds = pf.load_t15(stage1.bit_sentence_config(), args.limit)
    cache, cache_meta = pf.load_labels(na.resolve(cfg["labels"]))
    splits = ("train", "val", "test")
    records = [r for s in splits for r in ds[s]]
    split = np.array([s for s in splits for _ in ds[s]])
    sentences = [r["sentence"] for r in records]
    lengths = np.array([len(r["spikes"]) for r in records], np.int64)
    ar.check_labels(lengths, sentences, [v for s in splits for v in cache[s]["labels"][:len(ds[s])]],
                    [t for s in splits for t in cache[s]["sentences"][:len(ds[s])]])
    labels = ar.class_labels([v for s in splits for v in cache[s]["labels"][:len(ds[s])]])
    days = np.array([int(r["day_idx"]) for r in records])
    train_days = sorted(set(days[split == "train"].tolist()))
    session = np.array([{d: j for j, d in enumerate(train_days)}.get(d, len(train_days)) for d in days], np.int64)
    n_unseen_session = int((session == len(train_days)).sum())

    off = np.zeros(len(records) + 1, np.int64)
    off[1:] = np.cumsum(lengths)
    x = torch.empty(int(off[-1]), records[0]["spikes"].shape[1], dtype=torch.float16, device=device)
    for i, r in enumerate(records):
        x[off[i]:off[i + 1]] = torch.from_numpy(r.pop("spikes")).to(device, torch.float16)
    sig = ar.Signal(x, off)
    say(f"{len(records)} trials, {int(off[-1])} bins x {x.shape[1]} features on {device}; {len(train_days)} train "
        f"sessions, {n_unseen_session} val/test trials in a session train lacks")

    n_train = int((split == "train").sum())
    seen = set(sentences[:n_train])
    unseen = np.array([s not in seen for s in sentences])
    block = np.array([int(r["day_idx"]) * 1000 + int(r["block_idx"]) for r in records])
    n_words = np.array([len(s.split()) for s in sentences], float)
    meta = {"block": block, "split": split, "n_words": n_words, "covariates": np.column_stack([n_words, lengths]),
            "unseen": unseen, "blocks": np.unique(block[split == "test"])}
    phonemes = [p for s in splits for p in cache[s]["phonemes"][:len(ds[s])]]
    ling_labels = li.build_labels(sentences, ling, sentences[:n_train], li.word_phonemes(sentences[:n_train],
                                                                                          phonemes[:n_train]))
    folds = ar.sentence_folds(sentences, split == "train", cfg["folds"], seed)
    train_idx, val_idx = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    test_idx = np.flatnonzero((split == "test") & unseen)
    prior = ar.train_prior(labels, train_idx)

    def readers(s: ar.Signal) -> dict:
        res = {}
        for kind in ("linear", "conv"):
            net, hist = ar.fit_reader(kind, s, labels, train_idx, val_idx, rcfg, seed, device)
            res[kind] = ar.score_reader([net], s, labels, test_idx, prior, device, n_boot, seed) | {"history": hist}
            say(f"  {kind} reader: {len(hist)} epochs, test acc {res[kind]['accuracy']:.3f} (majority "
                f"{res[kind]['majority']:.3f}), {res[kind]['info_bits']:.3f} bits")
        return res

    def classifiers(s: ar.Signal) -> dict:
        pooled = np.stack([probes.segment_pool(s.trial(i).float().cpu().numpy(), ling["classifier"]["n_segments"])
                           for i in range(s.n)])
        return li.fit_representation(pooled, ling_labels, meta, ling)

    def describe(name: str, s: ar.Signal) -> tuple[dict, dict]:
        say(f"{name}: readers")
        row = {"name": name, "readers": readers(s)}
        say(f"{name}: classifiers")
        fit = classifiers(s)
        row |= {"words": ar.words_readable(fit, ling["evaluation"], n_boot, seed), "labels": label_medians(fit, ling["evaluation"])}
        say(f"{name}: words readable {row['words']['mean']:.3f} {row['words']['ci']}, sound plain median "
            f"{row['labels']['sound_plain_median']:.3f}")
        return row, fit

    inp, fits = describe("input", sig)
    fits = {"input": fits}
    rounds, extra = [], None
    for k in range(1, rule["max_rounds"] + 1):
        say(f"round {k}: encoding models" + (" (with reader posteriors)" if extra is not None else ""))
        new, nets, info = ar.residual_round(sig, labels, extra, session, len(train_days), split, folds, ecfg,
                                            seed + 10 * k, device, say)
        torch.save({"round": k, "nets": [n.state_dict() for n in nets], "extra_dim": 0 if extra is None else
                    extra[0].shape[1], "encoding": ecfg, "train_days": train_days}, args.out / "models" / f"round{k}.pt")
        sig = new
        if device.type == "cuda":
            torch.cuda.empty_cache()
        say(f"round {k}: variance removed {json.dumps(info['variance_removed'])}")
        row, fit = describe(f"round {k}", sig)
        row |= {"round": k, "variance_removed": info["variance_removed"], "encoding_history": info["encoding_history"],
                "with_reader_posteriors": extra is not None,
                "at_chance": ar.at_chance(row["readers"]["linear"], rule) and ar.at_chance(row["readers"]["conv"], rule)}
        fits[f"round{k}"] = fit
        rounds.append(row)
        (args.out / f"round_{k}.json").write_text(json.dumps(row, indent=1, default=float))
        if row["at_chance"]:
            break
        if k < rule["max_rounds"]:
            say(f"round {k}: readers beat chance; cross-fitted reader posteriors for round {k + 1}")
            extra = ar.crossfit_posteriors(sig, labels, split, folds, rcfg, seed + 10 * k, device, say)

    summary = li.summarise(fits, ling | {"pairs": {name: ["input", name] for name in fits if name != "input"},
                                         "sound_reference": "input"})
    (args.out / "classifiers.json").write_text(json.dumps(summary, indent=1, default=float))
    for row in rounds:
        shares = [v["share_kept"] for v in summary["pairs"][f"round{row['round']}"].values()
                  if v["level"] == "sound" and "share_kept" in v]
        row["sound_share_kept_median"] = float(np.median(shares)) if shares else None
    decision = ar.decide(inp, rounds, rule)
    check = {"decision": decision, "rule": rule, "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
             "labels_sha256": cache_meta["sha256"], "limit": args.limit, "max_epochs_override": args.max_epochs,
             "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
             "n_trials": {s: int((split == s).sum()) for s in splits}, "n_test_unseen": int(len(test_idx)),
             "n_unseen_session": n_unseen_session, "minutes": round((time.time() - T0) / 60, 1),
             "input": inp, "rounds": rounds}
    (args.out / "check.json").write_text(json.dumps(check, indent=1, default=float))
    (args.out / "CHECK.md").write_text(markdown(check))
    say(f"decision: {decision}")

    if decision["decision"] == "train" and not args.limit and not args.max_epochs:
        dest = args.save_dir / check["config_sha256"][:12]
        dest.mkdir(parents=True, exist_ok=True)
        for s in splits:  # each split's trials are contiguous in sig (records are train, val, test in order)
            idx = np.flatnonzero(split == s)
            np.save(dest / f"residual_{s}.npy", sig.x[off[idx[0]]:off[idx[-1] + 1]].cpu().numpy())
            np.save(dest / f"offsets_{s}.npy", off[idx[0]:idx[-1] + 2] - off[idx[0]])
        (dest / "meta.json").write_text(json.dumps({k: check[k] for k in ("decision", "config_sha256", "labels_sha256",
                                                                           "n_trials")} | {"order": "load_t15 order per split"},
                                                   indent=1, default=float))
        say(f"residual saved to {dest}")
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
