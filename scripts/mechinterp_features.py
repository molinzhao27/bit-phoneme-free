#!/usr/bin/env python
"""Per-layer encoder features for the mechanistic-interpretability work (docs/MECH_INTERP.md, Phase 0 check 0b).
One host job, in BIT's environment; CPU is fine (the NDT is ~7M parameters).

    <bit env>/python scripts/mechinterp_features.py --runs input ssl A_ctc B_ssl_s42 ... [--splits val]
        [--config configs/probes.yaml] [--device auto] [--limit N] [--out results/mechinterp/features]

Runs are configs/probes.yaml `sources` keys or Stage 2 run names, loaded exactly as scripts/run_probes_foils.py
loads them (same checkpoints, input pipeline and eval mode). Per run and split, <out>/<run>/<split>.npz holds, for
every frame (100 ms patch token) of every trial in trial order, float16:

- `layer_0`: the embedder's output (read-in of the patched input), `layer_1` ... `layer_7`: each transformer
  layer's output, `final`: the encoder output (after out_norm / out_proj), which is what Stage 2's projector reads;
- the run's other representations from run_probes_foils (`posterior` for A_ctc, `ablated` for an eraser run);
  `input` for the input source (2,560-d). The projector output (LLM width) is skipped (--with-projector keeps it);
- `offsets` [n_trials + 1] into the frame axis.

With --final-only, only `final` is kept (e.g. for a train-split dump for the SAEs); --keep keeps a given list.

An encoder already dumped under another run name (same state digest, e.g. a frozen-encoder run) isn't dumped again:
its run gets only its other representations and `encoder_same_as` in meta.json. <out>/labels_<split>.npz holds the
frame labels once (phoneme class 0..39 / -1, label token, word index / -1, trial, frame) with each trial's
sentence, day and block, and the label cache's sha256.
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

import run_probes_foils as rpf  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402
from bit_experiments import phoneme_frames as pf  # noqa: E402
from bit_experiments import stage1  # noqa: E402


def say(msg: str) -> None:
    print(f"[mechinterp_features] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def find_encoder(src):
    """The NDT NeuralEncoder among the source's modules (None for the input source)."""
    for m in src.modules:
        if hasattr(m, "layers") and hasattr(m, "embedder") and hasattr(m, "out_norm"):
            return m
    return None


def layered(src, enc, keep_projector: bool):
    """encode(batch) -> ({rep: [B, P, d]}, mask) with layer_0..layer_n and final added from forward hooks."""
    store = {}
    hooks = []
    if enc is not None:
        hooks.append(enc.embedder.register_forward_hook(lambda m, i, o: store.__setitem__("layer_0", o[0])))
        for i, layer in enumerate(enc.layers):
            hooks.append(layer.register_forward_hook(
                lambda m, inp, out, i=i: store.__setitem__(f"layer_{i + 1}", out)))

    def encode(b):
        store.clear()
        reps, mask = src.encode(b)
        reps = dict(reps)
        if "encoder" in reps:
            reps["final"] = reps.pop("encoder")
        if not keep_projector:
            reps.pop("projector", None)
        return reps | dict(store), mask

    return encode, hooks


def save_labels(out: Path, split: str, recs: list, lab: dict, meta: dict) -> None:
    path = out / f"labels_{split}.npz"
    if path.exists():
        return
    y, tok, word, trial, frame = [], [], [], [], []
    for j, r in enumerate(recs):
        n = pf.n_patches(len(r["spikes"]))
        lj, tj = np.asarray(lab["labels"][j]), np.asarray(lab["tokens"][j])
        if len(lj) != n:
            raise ValueError(f"{split} trial {j}: {len(lj)} labelled frames, {n} patches")
        w = np.full(n, -1, np.int64)
        for k, f in enumerate(mi.word_frames(tj, lab["phonemes"][j])):
            w[f] = k
        y.append(np.where(lj >= 0, lj - 1, -1))
        tok.append(tj), word.append(w), trial.append(np.full(n, j)), frame.append(np.arange(n))
    phon, phon_off = pf.pack([np.asarray(p) for p in lab["phonemes"]])
    np.savez(path, y=np.concatenate(y).astype(np.int8), token=np.concatenate(tok).astype(np.int16),
             word=np.concatenate(word).astype(np.int16), trial=np.concatenate(trial).astype(np.int16),
             frame=np.concatenate(frame).astype(np.int16),
             sentence=np.asarray([r["sentence"] for r in recs], dtype=object),
             day=np.asarray([int(r["day_idx"]) for r in recs]), block=np.asarray([int(r["block_idx"]) for r in recs]),
             phonemes=phon, phonemes_offsets=phon_off, labels_sha256=np.asarray(meta["sha256"]))
    say(f"labels -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "test"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N trials per split (smoke tests)")
    ap.add_argument("--with-projector", action="store_true")
    ap.add_argument("--final-only", action="store_true", help="keep only `final` (no per-layer hooks or other reps)")
    ap.add_argument("--keep", nargs="+", help="keep only these representations (e.g. layer_0 final)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "features")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if device.type == "cuda" else None
    t0 = time.time()
    config = stage1.bit_sentence_config()
    ds = pf.load_t15(config, args.limit)
    for s in [s for s in list(ds) if s not in args.splits]:
        del ds[s]
    labels, lmeta = pf.load_labels(na.resolve(cfg["labels"]))
    if args.limit:
        labels = rpf.limit_labels(labels, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        save_labels(args.out, split, ds[split], labels[split], lmeta)
    index_path = args.out / "encoders.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    say(f"data loaded ({time.time() - t0:.0f} s, device {device}, splits {args.splits})")
    for name in args.runs:
        t = time.time()
        src = rpf.make_source(name, cfg, stage1.bit_sentence_config(), cfg["seed"]).to(device)
        enc = None if src.kind == "input" else find_encoder(src)  # input: the NDT only smooths and patches
        digest = na.state_digest(enc.state_dict()) if enc is not None else None
        same = next((n for n, d in index.items() if d == digest and n != name), None) if digest else None
        keep = {"final"} if args.final_only else (set(args.keep) if args.keep else None)
        hooked = keep is None or any(k.startswith("layer_") for k in keep)
        encode, hooks = layered(src, None if (same or not hooked) else enc, args.with_projector)
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        meta = {"run": name, "source": src.info, "encoder_digest": digest, "encoder_same_as": same,
                "device": str(device), "labels_sha256": lmeta["sha256"], "splits": {}}
        for split in args.splits:
            recs = ds[split]
            parts = {}
            for j, reps in pf.run_encoder(encode, recs, cfg["batch_size"], device, dtype):
                for r, h in reps.items():
                    if keep is not None and r not in keep:
                        continue
                    if same and (r == "final" or r.startswith("layer_")):
                        continue
                    parts.setdefault(r, [None] * len(recs))[j] = h.astype(np.float16)
            n = [pf.n_patches(len(r["spikes"])) for r in recs]
            arrays = {r: np.concatenate(v) for r, v in parts.items()}
            for r, a in arrays.items():
                if len(a) != sum(n):
                    raise RuntimeError(f"{name}/{split}/{r}: {len(a)} frames, expected {sum(n)}")
            np.savez(out / f"{split}.npz", offsets=np.concatenate([[0], np.cumsum(n)]), **arrays)
            meta["splits"][split] = {"n_trials": len(recs), "n_frames": int(sum(n)),
                                     "reps": {r: list(a.shape) for r, a in arrays.items()}}
        for h in hooks:
            h.remove()
        if digest and not same:
            index[name] = digest
            index_path.write_text(json.dumps(index, indent=1))
        meta["minutes"] = round((time.time() - t) / 60, 2)
        (out / "meta.json").write_text(json.dumps(rpf.jsonable(meta), indent=1, default=str))
        say(f"{name}: {meta['splits']} encoder {(digest or '-')[:8]} same_as {same} ({meta['minutes']} min)")
        del src, enc
    say(f"all done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
