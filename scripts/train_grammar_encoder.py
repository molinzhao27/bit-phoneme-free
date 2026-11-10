#!/usr/bin/env python
"""Train an encoder from SSL on grammar labels alone (docs/LINGUISTIC_CLASSIFIERS.md §7). Tier 2. One GPU job per run.

    <bit env>/python scripts/train_grammar_encoder.py --fold all|0|1 [--limit N] [--max-epochs N] [--device auto] \
        [--out results/grammar_encoder]
    python scripts/train_grammar_encoder.py --report [--out results/grammar_encoder]        # any environment

Outputs in <out>/<run>/: summary.json, log.jsonl, scores.npz, encoder.bin, head.pt, and for `all` classifiers.json (§6's
classifiers on this encoder). --report writes <out>/report.json and report.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))

from bit_experiments import grammar_encoder as ge  # noqa: E402
from bit_experiments import linguistic as li  # noqa: E402


def say(msg: str) -> None:
    print(f"[grammar] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def report(args, cfg: dict) -> int:
    runs = {r: json.loads((args.out / r / "summary.json").read_text()) for r in ("all", "fold0", "fold1")}
    results = ROOT / "results" / "linguistic"
    frozen = {p.stem: json.loads(p.read_text()) for p in sorted(results.glob("B_*__*.json"))}
    r = ge.apply_rule(runs, json.loads((results / "text_only_control.json").read_text()), frozen, cfg, 2000, cfg["seed"])
    (args.out / "report.json").write_text(json.dumps(r, indent=1))
    lines = [f"# Grammar-trained encoder\n\nDecision by the rule: **{r['decision']}**. Training check passed: "
             f"{r['training_check']}.\n", "| label | plain, test | new words | 95% CI | pairs | bar | passed |",
             "|---|---|---|---|---|---|---|"]
    for name, v in r["labels"].items():
        lines.append(f"| {name} | {v['plain_test']:.3f} | {v['lowo']:.3f} | [{v['lowo_ci'][0]:.3f}, {v['lowo_ci'][1]:.3f}] | "
                     f"{v['n_pairs']} | {v['bar']:.3f} | {v['passed']} |")
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"wrote {args.out / 'report.md'}: {r['decision']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grammar_encoder.yaml")
    ap.add_argument("--fold", default="all", choices=["all", "0", "1"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "grammar_encoder")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.report:
        return report(args, cfg)

    from bit_experiments import phoneme_frames as pf
    from bit_experiments import probes, stage1, stage2

    fold = None if args.fold == "all" else int(args.fold)
    run = "all" if fold is None else f"fold{fold}"
    out = args.out / run
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    use_bf16 = cfg["training"]["bf16"] and device.type == "cuda"
    max_epochs = args.max_epochs or cfg["training"]["max_epochs"]
    t0 = time.time()

    config = stage1.bit_sentence_config()
    ds = pf.load_t15(config, args.limit)
    ling = yaml.safe_load((ROOT / cfg["labels_config"]).read_text())
    tol = ling["matching"]["word_tolerance"]
    splits = ("train", "val", "test")
    records = [r for s in splits for r in ds[s]]
    sentences = [r["sentence"] for r in records]
    split = np.array([s for s in splits for _ in ds[s]])
    block = np.array([int(r["day_idx"]) * 1000 + int(r["block_idx"]) for r in records])
    n_train = int((split == "train").sum())
    seen = set(sentences[:n_train])
    n_words = np.array([len(s.split()) for s in sentences], float)
    n_bins = np.array([len(r["spikes"]) for r in records], float)
    meta = {"block": block, "split": split, "n_words": n_words, "covariates": np.column_stack([n_words, n_bins]),
            "unseen": np.array([s not in seen for s in sentences]), "blocks": np.unique(block[split == "test"])}
    train_mask, val_mask = split == "train", (split == "val") & meta["unseen"]
    test_mask = (split == "test") & meta["unseen"]
    labels = ge.grammar_labels(sentences, ling, cfg["labels"])
    y, sup = ge.supervision(labels, train_mask, fold)
    ev = ge.evaluation_masks(labels, train_mask, fold)
    pos = torch.as_tensor([((y[:, j] == 0) & sup[:, j]).sum() / max(((y[:, j] == 1) & sup[:, j]).sum(), 1)
                           for j in range(len(labels))], dtype=torch.float32, device=device)
    trainable = np.flatnonzero(sup.any(1))
    items = stage1.masked_items(records, {s: 0 for s in sentences})
    say(f"{run}: {len(trainable)} of {n_train} train trials teach a label; supervised per label "
        f"{sup.sum(0).tolist()}; device {device} ({time.time() - t0:.0f} s)")

    enc = pf.build_ndt_encoder(config)
    init_report = stage2._shape_load(enc, torch.load(ROOT / cfg["init"] / "encoder.bin", map_location="cpu",
                                                     weights_only=True))
    head = ge.GrammarHead(enc.hidden_size, len(labels), cfg["head"]["dropout"])
    enc.to(device), head.to(device)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": o["lr_encoder"]}, {"params": head.parameters(), "lr": o["lr_head"]}],
                            weight_decay=o["weight_decay"])
    base_lrs = [g["lr"] for g in opt.param_groups]

    def forward(b):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h, m, *_ = enc(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
            return head(h.float(), m.bool()).float()

    @torch.no_grad()
    def scores(index: np.ndarray) -> np.ndarray:
        enc.eval(), head.eval()
        res = np.full((len(records), len(labels)), np.nan)
        order = index[np.argsort(n_bins[index], kind="stable")]
        for i in range(0, len(order), cfg["eval_batch_size"]):
            idx = order[i:i + cfg["eval_batch_size"]]
            res[idx] = forward(stage1.collate([items[j] for j in idx], device)).cpu().numpy()
        return res

    def auc_table(score: np.ndarray, mask: np.ndarray) -> dict:
        return {lab.name: ge.tally(score[:, j], lab, mask & ev[:, j], meta, tol) for j, lab in enumerate(labels)}

    val_index = np.flatnonzero(split == "val")
    log = open(out / "log.jsonl", "w")
    best, best_state, since, step = -1.0, None, 0, 0
    B = cfg["batch_size"]
    for epoch in range(1, max_epochs + 1):
        enc.train(), head.train()
        perm = np.random.permutation(trainable)
        total, n = 0.0, 0
        for i in range(0, len(perm), B):
            idx = perm[i:i + B]
            step += 1
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * min(1.0, step / max(1, o["warmup_steps"]))
            opt.zero_grad(set_to_none=True)
            logits = forward(stage1.collate([items[j] for j in idx], device))
            loss = ge.masked_bce(logits, torch.as_tensor(y[idx], device=device), torch.as_tensor(sup[idx], device=device), pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), o["grad_clip"])
            opt.step()
            total, n = total + float(loss), n + 1
        val = auc_table(scores(val_index), val_mask)
        mean = float(np.nanmean([v["auc"] for v in val.values()]))
        log.write(json.dumps({"epoch": epoch, "loss": total / max(n, 1), "val_mean": mean, "minutes": round((time.time() - t0) / 60, 2)}
                             | {k: v["auc"] for k, v in val.items()}) + "\n")
        log.flush()
        say(f"epoch {epoch:3d} loss {total / max(n, 1):.3f} | val " + " ".join(f"{k} {v['auc']:.3f}" for k, v in val.items()))
        if mean > best:
            best, since = mean, 0
            best_state = copy.deepcopy({"encoder": enc.state_dict(), "head": head.state_dict(), "epoch": epoch})
        else:
            since += 1
            if since >= cfg["training"]["patience_evals"]:
                break
    enc.load_state_dict(best_state["encoder"]), head.load_state_dict(best_state["head"])
    index = np.flatnonzero(split != "train")
    raw = scores(index)
    fit = np.zeros(len(records), bool)
    fit[np.flatnonzero((split == "val"))] = True
    adjusted = np.full(raw.shape, np.nan)
    keep = split != "train"
    centred = np.nan_to_num(raw)
    covariates = li.block_centre(meta["covariates"], block)
    for j in range(raw.shape[1]):
        adjusted[:, j] = li.residualise(li.block_centre(centred[:, [j]], block), covariates, fit)[:, 0]
    adjusted[~keep] = np.nan
    summary = {"run": run, "best_epoch": best_state["epoch"], "best_val_mean": best, "epochs_run": epoch, "minutes": round((time.time() - t0) / 60, 2),
               "init_loaded": init_report["loaded"], "n_supervised": sup.sum(0).tolist(), "labels": cfg["labels"],
               "val": auc_table(adjusted, val_mask), "test": auc_table(adjusted, test_mask)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez(out / "scores.npz", raw=raw, adjusted=adjusted, split=split, block=block)
    torch.save({k: v.cpu() for k, v in best_state["encoder"].items()}, out / "encoder.bin")
    torch.save({"state": {k: v.cpu() for k, v in best_state["head"].items()}, "labels": cfg["labels"]}, out / "head.pt")
    say(f"{run}: best epoch {best_state['epoch']}, test " + " ".join(f"{k} {v['auc']:.3f}" for k, v in summary["test"].items()))

    if fold is None and not args.limit:
        from bit_experiments import neural_ablations as na

        dtype = torch.bfloat16 if use_bf16 else None
        enc.eval()

        def encode(b):
            h, m, *_ = enc(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
            return h, m

        got = {}
        offset = 0
        for s in splits:
            for j, feats in pf.run_encoder(encode, ds[s], cfg["eval_batch_size"], device, dtype):
                got[offset + j] = probes.segment_pool(feats, ling["classifier"]["n_segments"]).astype(np.float32)
            offset += len(ds[s])
        x = np.stack([got[j] for j in range(len(records))])
        cache = pf.load_labels(na.resolve(ling["labels"]))[0]
        phonemes = cache["train"]["phonemes"]
        lexicon = li.word_phonemes(sentences[:n_train], phonemes)
        all_labels = li.build_labels(sentences, ling, sentences[:n_train], lexicon)
        (out / "classifiers.json").write_text(json.dumps(li.fit_representation(x, all_labels, meta, ling)))
        say("classifiers written")
    say(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
