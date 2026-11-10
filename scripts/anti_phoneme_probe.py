#!/usr/bin/env python
"""The fresh-probe gate for anti-phoneme training (docs/ANTI_PHONEME.md §2; rules fixed there before any run).

    <bit env>/python scripts/anti_phoneme_probe.py --features <dir> --runs B_ssl_s42 <anti run> ... \
        [--rep layer_0] [--control B_ssl_s42] [--out results/anti_phoneme/probe]

<dir> holds <run>/{train,val}.npz with `rep` (scripts/mechinterp_features.py --splits train val --keep layer_0 final)
and labels_{train,val}.npz. Per run: a new conv probe (configs/anti_phoneme.yaml `probe`: +-1 s window) learns which
sound of the current word is happening, told the word (a softmax restricted to its phonemes), on up to
max_train_trials train trials (early stopping on a held-out share); scored on BIT-val as information beyond the
word token's own phoneme frequencies, bits per speech frame, trial-cluster bootstrap. The control run must show the
code (>= control_min_bits, CI low > control_min_lo); a run passes the gate if its CI's upper bound is <=
pass_upper_bits. Outputs: <out>/<rep>/<run>.json and <out>/<rep>/gate.{json,md}.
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

from bit_experiments import anti_phoneme as ap  # noqa: E402


def say(msg):
    print(f"[anti_probe] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def trials(feats_dir: Path, run: str, split: str, rep: str, lab: dict, keep=None) -> list:
    z = np.load(feats_dir / run / f"{split}.npz")
    X, off = z[rep], z["offsets"]
    if off[-1] != len(lab["y"]):
        raise ValueError(f"{run}/{split}: {off[-1]} frames, labels have {len(lab['y'])}")
    out = []
    for t in range(len(off) - 1) if keep is None else keep:
        a, b = off[t], off[t + 1]
        ph = lab["phonemes"][lab["phonemes_offsets"][t]:lab["phonemes_offsets"][t + 1]]
        tgt, mask, base = ap.frame_targets(lab["y"][a:b].astype(np.int64), lab["token"][a:b].astype(np.int64), ph)
        out.append((X[a:b].astype(np.float32), tgt, mask, base))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--rep", default="layer_0")
    p.add_argument("--control", default="B_ssl_s42")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "anti_phoneme" / "probe")
    p.add_argument("--smoke", type=int, help="smoke test only: this many train trials and 2 epochs")
    p.add_argument("--window", type=int, help="diagnostic only: override the probe's window (frames each side)")
    p.add_argument("--input-norm", choices=["zscore", "layer"],
                   help="diagnostic only: 'layer' gives the probe the training adversary's view (no z-scoring)")
    args = p.parse_args()
    cfg = yaml.safe_load(ap.CONFIG.read_text())["probe"]
    if args.smoke:
        cfg = cfg | {"max_train_trials": args.smoke, "epochs": 2}
    if args.window is not None:
        cfg = cfg | {"window": args.window}
    if args.input_norm:
        cfg = cfg | {"input_norm": args.input_norm}
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    labs = {s: dict(np.load(args.features / f"labels_{s}.npz", allow_pickle=True)) for s in ("train", "val")}
    n_train = len(labs["train"]["phonemes_offsets"]) - 1
    rng = np.random.default_rng(args.seed)
    keep = sorted(rng.choice(n_train, size=min(cfg["max_train_trials"], n_train), replace=False).tolist())
    out = args.out / args.rep
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for run in args.runs:
        t0 = time.time()
        tr = trials(args.features, run, "train", args.rep, labs["train"], keep)
        va = trials(args.features, run, "val", args.rep, labs["val"])
        r = ap.probe_run(tr, va, cfg, device, seed=args.seed, log=say)
        info = ap.info_bits(r["per_trial"], 2000, args.seed)
        res[run] = {"info": info, "best_holdout_ce": r["best_holdout_ce"], "epochs": len(r["history"]),
                    "n_fit": r["n_fit"], "n_holdout": r["n_holdout"], "minutes": round((time.time() - t0) / 60, 2),
                    "passes": bool(info["hi"] <= cfg["pass_upper_bits"])}
        (out / f"{run}.json").write_text(json.dumps(res[run] | {"history": r["history"]}, indent=1))
        say(f"{run}: {info['bits']:.3f} bits [{info['lo']:.3f}, {info['hi']:.3f}], acc {info['acc']:.3f}, "
            f"{res[run]['epochs']} epochs, {res[run]['minutes']} min")
    gate = {"rules": cfg, "rep": args.rep, "train_trials": len(keep), "runs": res}
    if args.control in res:
        c = res[args.control]["info"]
        gate["control_ok"] = bool(c["bits"] >= cfg["control_min_bits"] and c["lo"] > cfg["control_min_lo"])
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    L = [f"# Anti-phoneme probe gate ({args.rep})", "", "Rules: docs/ANTI_PHONEME.md §2.", "",
         f"Control {args.control}: {gate.get('control_ok', 'not run')}", "",
         "| Run | Bits beyond the word | CI | Probe accuracy | Passes (upper CI <= "
         f"{cfg['pass_upper_bits']}) |", "|---|---|---|---|---|"]
    for run, r in res.items():
        i = r["info"]
        L.append(f"| {run} | {i['bits']:.3f} | [{i['lo']:.3f}, {i['hi']:.3f}] | {i['acc']:.3f} | {r['passes']} |")
    (out / "gate.md").write_text("\n".join(L) + "\n")
    say(json.dumps({k: (v["info"]["bits"], v["passes"]) for k, v in res.items()}) +
        f" control_ok={gate.get('control_ok')}")


if __name__ == "__main__":
    main()
