#!/usr/bin/env python
"""Sentence retrieval from frozen encoders (docs/ARM_C.md §2): does Stage 2 keep arm C's alignment, and how much
sentence identity can a fresh linear head find in each encoder's mean-pooled output? One CPU or GPU job, in BIT's
environment; nothing here picks a checkpoint or touches a decoder.

    <bit env>/python scripts/sentence_retrieval.py [--sources ssl C_stage1 ...] [--device auto] [--limit N] \
        [--out results/arm_c/retrieval]

Per source (configs/probes.yaml's, or a Stage 2 run) and representation, the masked mean over a trial's patches (the
pooling Stage 1's head does) for every train, val and test trial: `encoder` (384-d), `projector` (the LLM width) where
the source has one, and for a Stage 2 arm C run `s1proj`, its encoder through Stage 1's own projector. Then:
- fixed: Stage 1's head (C_stage1's align_head.pt) on `projector` and `s1proj`. On C_stage1 it reproduces Stage 1's
  retrieval; on a Stage 2 run it measures how far training moved the encoder (and projector) from Stage 1's
  coordinates. For runs that never saw Stage 1 it is a floor.
- refit: a fresh head of Stage 1's form (a Linear per side, learnable temperature, symmetric InfoNCE with repeated
  sentences masked) on the train trials' standardized pooled vectors against the same fixed layer-14 targets, stopped
  on val top-1, scored on test: how much sentence identity is linearly readable from the pooled vector in any
  coordinates.
Retrieval ranks the split's distinct sentences (val 706, test 704; chance 0.14%); `unseen` = sentences absent from
train. Test top-1 has a trial-bootstrap CI, with the same resamples for every source and representation.
Outputs: <out>/retrieval.json, <out>/RETRIEVAL.md.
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

DEFAULT_SOURCES = ["ssl", "A_ssl_s42", "B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42", "C_stage1",
                   "C_ssl_l14_b1024_s42", "C_ssl_aero-1-audio-diffusion_s42"]
STAGE1 = "C_stage1"
REFIT = {"proj_dim": 512, "init_temp": 0.1, "max_scale": 100.0, "lr": 1e-3, "weight_decay": 1e-4, "batch": 1024,
         "max_epochs": 400, "patience": 20, "seed": 0}
N_BOOT = 2000


def say(msg: str) -> None:
    print(f"[retrieval] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def retrieval_ranks(zn: np.ndarray, rows: np.ndarray, zt_cand: np.ndarray, cand_rows: np.ndarray) -> np.ndarray:
    """0-based rank of each trial's own sentence among the candidates (only strictly better ones count, as in
    stage1.retrieval)."""
    sims = zn @ zt_cand.T
    col = {r: j for j, r in enumerate(cand_rows)}
    tc = np.array([col[r] for r in rows])
    return (sims > sims[np.arange(len(tc)), tc][:, None]).sum(1)


def scores(ranks: np.ndarray, unseen: np.ndarray, n_cand: int) -> dict:
    return {"top1": float((ranks == 0).mean()), "top5": float((ranks < 5).mean()),
            "unseen_top1": float((ranks[unseen] == 0).mean()), "n": int(len(ranks)), "n_unseen": int(unseen.sum()),
            "n_candidates": int(n_cand), "median_rank": float(np.median(ranks) + 1)}


def fit_head(x_tr, rows_tr, x_va, rows_va, targets, cfg=REFIT, device="cpu"):
    """A fresh Stage 1 head on fixed pooled vectors: (head, mean, sd, val curve). The vectors are standardized with
    the train mean and SD; selection is val top-1 among the distinct val sentences."""
    from bit_experiments import stage1

    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    g = torch.Generator().manual_seed(cfg["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        head = stage1.AlignHead(x_tr.shape[1], targets.shape[1], cfg["proj_dim"], "infonce", cfg["init_temp"],
                                cfg["max_scale"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor((x_tr - mu) / sd, dtype=torch.float32, device=device)
    xv = torch.as_tensor((x_va - mu) / sd, dtype=torch.float32, device=device)
    tt = torch.as_tensor(targets, dtype=torch.float32, device=device)
    sid = torch.as_tensor(rows_tr, device=device)
    cand = np.unique(rows_va)
    best, since, curve, state = -1.0, 0, [], None
    n, b = len(xt), min(cfg["batch"], len(xt))
    for epoch in range(1, cfg["max_epochs"] + 1):
        head.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - b + 1, b):
            j = perm[i:i + b].to(device)
            zn = F.normalize(head.neural(xt[j]), dim=-1)
            loss, _ = head.loss(zn, head.embed_text(tt[sid[j]]), sid[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            zv = F.normalize(head.neural(xv), dim=-1).cpu().numpy()
            zc = head.embed_text(tt[torch.as_tensor(cand, device=device)]).cpu().numpy()
        top1 = float((retrieval_ranks(zv, rows_va, zc, cand) == 0).mean())
        curve.append(top1)
        if top1 > best:
            best, since, state = top1, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            since += 1
            if since >= cfg["patience"]:
                break
    head.load_state_dict(state)
    return head.eval(), mu, sd, {"best_epoch": int(np.argmax(curve)) + 1, "val_top1": best, "epochs": len(curve)}


def embed(head, x, mu=None, sd=None, device="cpu") -> np.ndarray:
    x = x if mu is None else (x - mu) / sd
    with torch.no_grad():
        return F.normalize(head.neural(torch.as_tensor(x, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()


def text_side(head, targets, cand, device="cpu") -> np.ndarray:
    with torch.no_grad():
        return head.embed_text(torch.as_tensor(targets[cand], dtype=torch.float32, device=device)).cpu().numpy()


def pooled_means(encode, records, batch_size, device, dtype, reps) -> dict:
    """{rep: [N, d]}: each trial's mean over its patches (no padding: pf.run_encoder trims to the valid patches)."""
    from bit_experiments import phoneme_frames as pf

    out = {r: [None] * len(records) for r in reps}
    for j, feats in pf.run_encoder(encode, records, batch_size, device, dtype):
        for r in reps:
            out[r][j] = feats[r].mean(0)
    return {r: np.stack(v).astype(np.float32) for r, v in out.items()}


def markdown(res: dict) -> str:
    lines = ["# Sentence retrieval from frozen encoders", "",
             f"Test, {res['n_test']} trials, {res['n_candidates_test']} candidate sentences (chance top-1 "
             f"{100 / res['n_candidates_test']:.2f}%). Fixed = Stage 1's own head; refit = a fresh head of the same form "
             "fit on train, stopped on val. Top-1 with a trial-bootstrap 95% CI.", "",
             "| source | representation | head | top-1 | top-5 | unseen top-1 | median rank | val top-1 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        t = r["test"]
        lines.append(f"| {r['source']} | {r['rep']} | {r['head']} | {100 * t['top1']:.1f} [{100 * r['ci'][0]:.1f}, "
                     f"{100 * r['ci'][1]:.1f}] | {100 * t['top5']:.1f} | {100 * t['unseen_top1']:.1f} | "
                     f"{t['median_rank']:.0f} | {100 * r['val']['top1']:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--probes-config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "arm_c" / "retrieval")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "external" / "bit"))
    import run_probes_foils as rpf
    from bit_experiments import phoneme_frames as pf
    from bit_experiments import stage1, text_targets

    torch.set_num_threads(args.threads)
    t0 = time.time()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if device.type == "cuda" else None
    pcfg = yaml.safe_load(args.probes_config.read_text())
    config = stage1.bit_sentence_config()
    ds = pf.load_t15(config, args.limit)
    s1 = rpf.make_source(STAGE1, pcfg, config, pcfg["seed"]).to(device)
    for m in s1.modules:
        m.eval()
    rows_of, targets, tmeta = text_targets.load(ROOT / pcfg["text_targets"], s1.info["target"])
    rows = {s: np.array([rows_of[r["sentence"]] for r in ds[s]]) for s in ("train", "val", "test")}
    unseen = {s: ~np.isin(rows[s], rows["train"]) for s in ("val", "test")}
    cand = {s: np.unique(rows[s]) for s in ("val", "test")}
    zt_fixed = {s: text_side(s1.head, targets, cand[s], device) for s in ("val", "test")}
    boot = np.random.default_rng(0).integers(0, len(rows["test"]), (N_BOOT, len(rows["test"])))
    say(f"{sum(map(len, ds.values()))} trials, target {s1.info['target']} ({tmeta.get('sha256', '')[:12]}), "
        f"device {device}")

    res = {"n_test": len(rows["test"]), "n_candidates_test": int(len(cand["test"])), "refit": REFIT,
           "target": s1.info["target"], "target_sha256": tmeta.get("sha256"), "rows": [], "sources": {}}

    def add(source, rep, head_kind, ranks_val, ranks_test, extra=None):
        hit = (ranks_test == 0).astype(float)
        ci = np.percentile(hit[boot].mean(1), [2.5, 97.5])
        res["rows"].append({"source": source, "rep": rep, "head": head_kind,
                            "val": scores(ranks_val, unseen["val"], len(cand["val"])),
                            "test": scores(ranks_test, unseen["test"], len(cand["test"])),
                            "ci": [float(ci[0]), float(ci[1])], "hits_test": hit.astype(int).tolist()} | (extra or {}))
        say(f"{source}/{rep} {head_kind}: test top-1 {100 * hit.mean():.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]")

    for name in args.sources:
        t = time.time()
        src = s1 if name == STAGE1 else rpf.make_source(name, pcfg, config, pcfg["seed"]).to(device)
        reps = [r for r in ("encoder", "projector") if r in src.reps]
        encode = src.encode
        if src.kind == "stage2" and src.info.get("arm") == "C":  # its encoder through Stage 1's projector
            def encode(b, inner=src.encode):
                out, m = inner(b)
                return out | {"s1proj": s1.projector(out["encoder"])}, m
            reps.append("s1proj")
        for m in src.modules:
            m.eval()
        pooled = {s: pooled_means(encode, ds[s], pcfg["batch_size"], device, dtype, reps) for s in ("train", "val", "test")}
        res["sources"][name] = {"kind": src.kind, "info": {k: str(v) for k, v in src.info.items()}, "reps": reps,
                                "seconds_features": round(time.time() - t)}
        say(f"{name}: pooled {reps} ({time.time() - t:.0f} s)")
        for rep in reps:
            if rep in ("projector", "s1proj"):
                rk = {s: retrieval_ranks(embed(s1.head, pooled[s][rep], device=device), rows[s], zt_fixed[s], cand[s])
                      for s in ("val", "test")}
                add(name, rep, "fixed", rk["val"], rk["test"])
            if rep == "s1proj":
                continue  # its refit equals the encoder's up to Stage 1's projector; not needed
            head, mu, sd, info = fit_head(pooled["train"][rep], rows["train"], pooled["val"][rep], rows["val"], targets,
                                          device=device)
            zt = {s: text_side(head, targets, cand[s], device) for s in ("val", "test")}
            rk = {s: retrieval_ranks(embed(head, pooled[s][rep], mu, sd, device), rows[s], zt[s], cand[s])
                  for s in ("val", "test")}
            add(name, rep, "refit", rk["val"], rk["test"], {"fit": info})
        if name != STAGE1:
            del src
    args.out.mkdir(parents=True, exist_ok=True)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (args.out / "retrieval.json").write_text(json.dumps(res))
    (args.out / "RETRIEVAL.md").write_text(markdown(res))
    say(f"wrote {args.out} ({res['minutes']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
