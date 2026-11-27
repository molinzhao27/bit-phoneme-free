#!/usr/bin/env python
"""Arm C Stage 1 embeddings for the semantic-decoding comparison (docs/ARM_C.md §6): everything
`stage1_semantic_report.py` needs, in one .npz.

    <bit env>/python scripts/stage1_semantic_embed.py --ckpt DIR --model-dir DIR --data-dir DIR --extra extra.json \
        --out out.npz [--device cuda]

extra.json: {"train_sentences": [...], "test_refs": [...], "hyps": {run: [decoded sentence per test trial]}}.
Text side: layer-14 mean-pooled states of Aero's LM (text_targets.compute_targets, as the Stage 1 targets) for every
distinct train / val / test sentence and every decoded sentence, then Stage 1's text head. Neural side: Stage 1's
encoder + projector + head on BIT-val and BIT-test trials, with Stage 2's pad-masked smoothing (the clean scoring of
results/arm_c/stage1_repro.json). Only the val files are read, so it also runs where the train split is absent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "external" / "bit"))

import train_stage1 as ts1  # noqa: E402
from bit_experiments import stage1, stage2, text_targets  # noqa: E402

EMPTY = " "  # an empty decode still needs one token to pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--extra", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    extra = json.loads(args.extra.read_text())

    ds = ts1.load_splits(args.data_dir.resolve(), None)
    sent = {s: [r["sentence"] for r in ds[s]] for s in ("val", "test")}
    if sent["test"] != extra["test_refs"]:
        raise SystemExit("test split order differs from the decode files' references")
    hyps = {k: [h if isinstance(h, str) and h.strip() else EMPTY for h in v] for k, v in extra["hyps"].items()}
    assert all(len(v) == len(sent["test"]) for v in hyps.values())
    strings = sorted(set(extra["train_sentences"]) | set(sent["val"]) | set(sent["test"])
                     | {h for v in hyps.values() for h in v})
    row = {s: i for i, s in enumerate(strings)}
    print(f"{len(strings)} distinct strings; val {len(sent['val'])}, test {len(sent['test'])} trials", flush=True)

    from transformers import AutoTokenizer, Qwen2AudioForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(args.model_dir, add_bos_token=False, add_eos_token=False)
    tok.padding_side = "right"
    lm = Qwen2AudioForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.float32).language_model
    lm = lm.to(dev)
    torch.set_grad_enabled(False)
    t14 = text_targets.compute_targets(lm, tok, strings, layers=(14,), batch_size=64, device=args.device)["layer14"]
    del lm
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print("text targets done", flush=True)

    ck = torch.load(args.ckpt / "align_head.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    config = stage1.bit_sentence_config()
    ndt, _ = stage1.build_encoder(config, None)
    ndt.encoder.load_state_dict(torch.load(args.ckpt / "encoder.bin", map_location="cpu"))
    from types import SimpleNamespace

    pc = torch.load(args.ckpt / "projector_config.pth", map_location="cpu", weights_only=False)
    shape = SimpleNamespace(model=SimpleNamespace(projector=SimpleNamespace(**pc)))  # the checkpoint's own projector
    proj = stage1.build_projector(shape, ndt.encoder.hidden_size, t14.shape[1])
    proj.load_state_dict(torch.load(args.ckpt / "projector.bin", map_location="cpu"))
    head = stage1.AlignHead(t14.shape[1], t14.shape[1], cfg["head"]["proj_dim"], cfg["loss"], cfg["head"]["init_temp"],
                            cfg["head"]["max_scale"])
    head.load_state_dict(ck["state"])
    ndt.encoder.smooth_and_noise = stage2.PadMaskedSmoothing(ndt.encoder.smooth_and_noise)
    ndt, proj, head = ndt.to(dev), proj.to(dev), head.to(dev)
    zn = {}
    for s in ("val", "test"):
        items = stage1.masked_items(ds[s], row)
        zn[s] = ts1.embed_all(items, ndt, proj, head, dev, cfg["chunk_size"], False)
    zt = head.embed_text(torch.as_tensor(t14, device=dev)).cpu().numpy()

    test_rows = np.array([row[s] for s in sent["test"]])
    cand = np.unique(test_rows)
    check = stage1.retrieval(zn["test"], test_rows, cand, zt[cand])
    print("test retrieval among test sentences:", json.dumps(check), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, strings=np.asarray(strings, dtype=object), t14=t14.astype(np.float32), zt=zt.astype(np.float32),
        zn_val=zn["val"], zn_test=zn["test"], val_rows=np.array([row[s] for s in sent["val"]]), test_rows=test_rows,
        train_rows=np.array(sorted({row[s] for s in extra["train_sentences"]})),
        hyp_names=np.asarray(list(hyps), dtype=object),
        hyp_rows=np.array([[row[h] for h in hyps[k]] for k in hyps]),
        logit_scale=float(head.scale()), check=json.dumps(check))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
