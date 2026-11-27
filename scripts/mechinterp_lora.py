#!/usr/bin/env python
"""Phase 2, batch 1: T1, what the LLM's tuning does (docs/MECH_INTERP.md §6m; rules fixed there before any run).

    <bit env>/python scripts/mechinterp_lora.py [--runs ...] [--limit N] [--out results/mechinterp/phase2/lora]
    <bit env>/python scripts/mechinterp_lora.py --analyse-only [--out ...]

Per run (its own encoder + projector): BIT-val greedy free generation with the LoRA as trained (full), off (scale 0 =
the base LLM), scaled 0.25 / 0.5 / 0.75, and off in one layer band (early 0-8, middle 9-18, late 19-27). For the six B
runs, the model of run j (its LoRA and decoder type) also decodes from run i's encoder + projector (every trained
tensor outside the LLM). Conditions marked in NULLED are also decoded with shuffled neural input.

Outputs: <out>/<run>/<condition>.csv (trial, reference, real[, shuffled]), <out>/<run>/info.json,
<out>/lora.{json,md}. A condition whose csv exists is not decoded again.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments.textmetrics import word_errors  # noqa: E402

B_AR = ["B_ssl_s42", "B_ssl_s43", "B_ssl_s44"]
B_DIFF = ["B_ssl_aero-1-audio-diffusion_s42", "B_ssl_aero-1-audio-diffusion_s43", "B_ssl_aero-1-audio-diffusion_s44"]
RUNS = B_AR + B_DIFF + ["A_ssl_s42", "A_ssl_aero-1-audio-diffusion_s42", "C_ssl_l14_b1024_s42",
                        "C_ssl_aero-1-audio-diffusion_s42"]
BANDS = {"early": (0, 8), "mid": (9, 18), "late": (19, 27)}
DOSES = [0.25, 0.5, 0.75]
NULLED = ("full", "off", "band", "swap")  # condition prefixes also decoded with shuffled input
RULES = {  # docs/MECH_INTERP.md §6m
    "n_lora": 196, "trained_scale": 4.0, "repro_wer_pp": 0.5, "repro_identical": 0.95, "recheck_trials": 50,
    "shared": 0.8, "private": 0.2, "n_boot": 2000, "bands": BANDS, "doses": DOSES,
}


def say(msg: str) -> None:
    print(f"[lora] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- the LoRA's scale

def lora_modules(model) -> dict[str, tuple[int, torch.nn.Module]]:
    """{name: (decoder layer index, module)} for every LoRA-wrapped projection of the LLM decoder. Aero's unused audio
    tower also carries LoRA tensors (they never run); it is left out."""
    out = {}
    for name, m in model.named_modules():
        if not (hasattr(m, "lora_A") and hasattr(m, "scaling")) or "audio_tower" in name:
            continue
        hit = re.search(r"\.layers\.(\d+)\.", name)
        if hit is None:
            raise RuntimeError(f"LoRA module outside a decoder layer: {name}")
        out[name] = (int(hit.group(1)), m)
    return out


def trained_scales(mods: dict) -> dict[str, dict[str, float]]:
    return {n: dict(m.scaling) for n, (_, m) in mods.items()}


def set_scale(mods: dict, base: dict, factor: float = 1.0, band: tuple[int, int] | None = None,
              band_factor: float = 0.0) -> int:
    """Every LoRA's scale = its trained scale x `factor`; inside `band` (inclusive layer range) x `band_factor`
    instead. Returns the number of modules whose scale differs from the trained one."""
    changed = 0
    for n, (layer, m) in mods.items():
        f = band_factor if band is not None and band[0] <= layer <= band[1] else factor
        for adapter, s in base[n].items():
            m.scaling[adapter] = s * f
        changed += f != 1.0
    return changed


def conditions() -> list[tuple[str, dict]]:
    """(name, set_scale kwargs) for a run's own encoder + projector, in decoding order."""
    out = [("full", {}), ("off", {"factor": 0.0})]
    out += [(f"band_{b}", {"band": r}) for b, r in BANDS.items()]
    out += [(f"dose_{d:g}", {"factor": d}) for d in DOSES]
    return out


# ---------------------------------------------------------------- the encoder + projector swap

def outside_llm(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("llm.")}


def load_outside_llm(model, donor_state: dict) -> int:
    """Replace every tensor of `model` outside the LLM (encoder, projector, contrastive heads) by the donor's. The
    donor must have exactly the model's keys and shapes there."""
    own = outside_llm(model.state_dict())
    new = outside_llm(donor_state)
    if set(own) != set(new):
        diff = sorted(set(own) ^ set(new))
        raise RuntimeError(f"non-LLM keys differ ({len(diff)}): {diff[:5]}")
    bad = [k for k in own if own[k].shape != new[k].shape]
    if bad:
        raise RuntimeError(f"non-LLM shapes differ: {bad[:5]}")
    r = model.load_state_dict(new, strict=False)
    if r.unexpected_keys or [k for k in r.missing_keys if not k.startswith("llm.")]:
        raise RuntimeError(f"swap load: unexpected {r.unexpected_keys[:5]}")
    return len(new)


# ---------------------------------------------------------------- scores

def trial_errors(refs, hyps) -> np.ndarray:
    """[n, 3]: word errors, reference words, errors capped at the reference length."""
    e = np.array([word_errors(r, "" if not isinstance(h, str) else h) for r, h in zip(refs, hyps, strict=True)])
    return np.column_stack([e, np.minimum(e[:, 0], e[:, 1])])


def rates(err: np.ndarray) -> dict:
    n = max(1, err[:, 1].sum())
    return {"wer": float(err[:, 0].sum() / n), "cwer": float(err[:, 2].sum() / n),
            "exact": float((err[:, 0] == 0).mean()), "derailed": float((err[:, 0] >= err[:, 1]).mean())}


def boot_idx(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def cwer_boot(err: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return err[:, 2][idx].sum(1) / np.maximum(1, err[:, 1][idx].sum(1))


def ci(point: float, draws: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


def gain(real: np.ndarray, null: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Grounded gain: clipped WER with shuffled input - with real input (point, bootstrap draws)."""
    n = max(1, real[:, 1].sum())
    return float((null[:, 2].sum() - real[:, 2].sum()) / n), cwer_boot(null, idx) - cwer_boot(real, idx)


def share(g: tuple, g_full: tuple) -> list[float]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return ci(g[0] / g_full[0] if g_full[0] else float("nan"), g[1] / g_full[1])


# ---------------------------------------------------------------- decoding

def decode_condition(path: Path, model, ds, collate, tok, refs, nulled: bool, device, limit, meta: dict) -> None:
    from bit_experiments import stage2

    if path.exists():
        return
    t0 = time.time()
    cols = {"trial": range(len(refs)), "reference": refs,
            "real": stage2.generate(model, ds, collate, tok, "greedy", "real", device=device, limit=limit)}
    if nulled:
        cols["shuffled"] = stage2.generate(model, ds, collate, tok, "greedy", "null_shuffled", seed=0, device=device,
                                           limit=limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(cols).to_csv(tmp, index=False)
    tmp.rename(path)
    r = rates(trial_errors(refs, cols["real"]))
    say(f"{path.parent.name}/{path.stem}: cWER {r['cwer']:.3f} WER {r['wer']:.3f}"
        + (f" | shuffled cWER {rates(trial_errors(refs, cols['shuffled']))['cwer']:.3f}" if nulled else "")
        + f" ({time.time() - t0:.0f} s)")
    path.with_suffix(".meta.json").write_text(json.dumps(meta | {"seconds": round(time.time() - t0, 1)}, indent=1))


def run_one(name: str, cfg: dict, data_cache: dict, args, device) -> None:
    import run_probes_foils as rpf
    import train_stage2 as ts
    from bit_experiments import stage1
    from safetensors.torch import load_file
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    config = stage1.bit_sentence_config()
    src = rpf.make_source(name, cfg, config, cfg["seed"])
    model, tok, prompt, diffusion, load = rpf.stage2_model(src, config, device, src.info.get("seed", 42))
    key = (str(config.data.tokenizer_path), prompt)
    if key not in data_cache:
        with stage1.in_bit_dir():
            dataset, _ = ts.load_dataset(config, 1.0, 42, None)
        data_cache.clear()
        data_cache[key] = {"val": dataset["val"]}
    dataset = data_cache[key]
    with stage1.in_bit_dir():
        ds = SpikingDatasetForDecoding(dataset, "val", **config.method.dataset_kwargs)
        collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **config.method.dataloader_kwargs)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    refs = [r["sentence"] for r in dataset["val"]][:n]

    mods = lora_modules(model)
    base = trained_scales(mods)
    census = {"n_lora": len(mods), "scales": sorted({s for d in base.values() for s in d.values()}),
              "layers": sorted({layer for layer, _ in mods.values()})}
    if census["n_lora"] != RULES["n_lora"] or census["scales"] != [RULES["trained_scale"]]:
        raise RuntimeError(f"{name}: LoRA census {census}")
    info = {"run": name, "diffusion": diffusion, "checkpoint": str(src.checkpoint), "load": load, "census": census,
            "n_trials": n, "prompt": prompt}
    say(f"{name}: diffusion={diffusion}, {census['n_lora']} LoRA modules, {n} trials")
    meta = {"run": name, "encoder_projector": name, "split": "val", "decoding": "greedy"}

    for cond, kw in conditions():
        changed = set_scale(mods, base, **kw)
        try:
            decode_condition(out / f"{cond}.csv", model, ds, collate, tok, refs, cond.startswith(NULLED), device,
                             args.limit, meta | {"condition": cond, "scale": kw, "lora_changed": changed})
        finally:
            set_scale(mods, base)
    if trained_scales(mods) != base:
        raise RuntimeError(f"{name}: LoRA scales not restored")

    # reproduction of the stored val greedy decode (rules: checks)
    ref_csv = args.refs / f"{name}.csv"
    mine = pd.read_csv(out / "full.csv", keep_default_na=False)
    if ref_csv.exists():
        stored = pd.read_csv(ref_csv, keep_default_na=False).iloc[:n]
        if stored["reference"].tolist() != refs:
            raise RuntimeError(f"{name}: stored decode has other references")
        same = float((stored["decoded"].str.strip() == mine["real"].str.strip()).mean())
        w_mine = rates(trial_errors(refs, mine["real"]))["wer"]
        w_stored = rates(trial_errors(refs, stored["decoded"]))["wer"]
        info["reproduction"] = {"identical": same, "wer": w_mine, "stored_wer": w_stored,
                                "ok": bool(same >= RULES["repro_identical"]
                                           and abs(w_mine - w_stored) * 100 <= RULES["repro_wer_pp"])}
        say(f"{name}: reproduction {info['reproduction']}")
        if not info["reproduction"]["ok"] and args.limit is None:
            (out / "info.json").write_text(json.dumps(info, indent=1))
            raise RuntimeError(f"{name}: the full decode doesn't reproduce the stored one")
    else:
        info["reproduction"] = None
        say(f"{name}: no stored decode at {ref_csv}")

    donors = [d for d in args.swap_runs if d != name] if name in args.swap_runs else []
    if donors:
        own = {k: v.detach().cpu().clone() for k, v in outside_llm(model.state_dict()).items()}
        swapped = {}
        for d in donors:
            run = json.loads((ROOT / "results" / "stage2" / d / "run.json").read_text())
            ck = rpf.stage2_checkpoint(d, run)
            f = ck / "slim.safetensors" if (ck / "slim.safetensors").exists() else ck / "model.safetensors"
            swapped[d] = load_outside_llm(model, load_file(str(f)))
            decode_condition(out / f"swap__{d}.csv", model, ds, collate, tok, refs, True, device, args.limit,
                             meta | {"condition": "swap", "encoder_projector": d, "tensors": swapped[d]})
        load_outside_llm(model, own)
        from bit_experiments import stage2

        k = min(RULES["recheck_trials"], n)
        again = stage2.generate(model, ds, collate, tok, "greedy", "real", device=device, limit=k)
        info["swap"] = {"donors": swapped, "recheck_trials": k,
                        "recheck_identical": bool(again == mine["real"].tolist()[:k])}
        say(f"{name}: after the swaps, own decode identical on {k} trials: {info['swap']['recheck_identical']}")
        if not info["swap"]["recheck_identical"]:
            (out / "info.json").write_text(json.dumps(info, indent=1))
            raise RuntimeError(f"{name}: own tensors not restored after the swaps")
    if torch.cuda.is_available():
        info["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis

def load_condition(path: Path):
    df = pd.read_csv(path, keep_default_na=False)
    real = trial_errors(df["reference"], df["real"])
    null = trial_errors(df["reference"], df["shuffled"]) if "shuffled" in df else None
    return real, null


def analyse(out: Path) -> dict:
    res = {"rules": RULES, "runs": {}, "swap": {}, "claims": {}}
    runs = [d.name for d in sorted(out.iterdir()) if (d / "full.csv").exists()]
    full = {}
    for name in runs:
        real, null = load_condition(out / name / "full.csv")
        idx = boot_idx(len(real), RULES["n_boot"])
        g_full = gain(real, null, idx)
        full[name] = (real, null, idx, g_full)
        r = {"n": len(real), "full": rates(real) | {"shuffled_cwer": rates(null)["cwer"], "gain": ci(*g_full)}}
        info = out / name / "info.json"
        if info.exists():
            r["info"] = {k: v for k, v in json.loads(info.read_text()).items()
                         if k in ("diffusion", "reproduction", "census", "swap")}
        costs = {}
        for cond, _ in conditions()[1:]:
            p = out / name / f"{cond}.csv"
            if not p.exists():
                continue
            c_real, c_null = load_condition(p)
            cost = cwer_boot(c_real, idx) - cwer_boot(real, idx)
            costs[cond] = cost
            r[cond] = rates(c_real) | {"cost": ci(rates(c_real)["cwer"] - rates(real)["cwer"], cost)}
            if c_null is not None:
                g = gain(c_real, c_null, idx)
                r[cond] |= {"shuffled_cwer": rates(c_null)["cwer"], "gain": ci(*g), "retained": share(g, g_full)}
        if all(f"band_{b}" in costs for b in BANDS):
            r["band_differences"] = {
                f"{a}-{b}": ci(r[f"band_{a}"]["cost"][0] - r[f"band_{b}"]["cost"][0],
                               costs[f"band_{a}"] - costs[f"band_{b}"])
                for a in BANDS for b in BANDS if a != b}
        res["runs"][name] = r

    # swaps: the model of run j (LoRA, decoder type) on run i's encoder + projector
    for j in runs:
        for p in sorted((out / j).glob("swap__*.csv")):
            i = p.stem.split("__", 1)[1]
            if i not in full:
                continue
            real, null = load_condition(p)
            _, _, idx, g_full = full[i]
            g = gain(real, null, idx)
            cell = rates(real) | {"shuffled_cwer": rates(null)["cwer"], "gain": ci(*g),
                                  "retained": share(g, g_full)}
            off = out / i / "off.csv"
            if off.exists():
                g_off = gain(*load_condition(off), idx)
                cell["gain_minus_off"] = ci(g[0] - g_off[0], g[1] - g_off[1])
            res["swap"][f"{i}|{j}"] = cell | {"encoder_projector": i, "lora": j, "_draws": g[1] / g_full[1]}

    def typ(name):
        return "diffusion" if "diffusion" in name else "ar"

    c = res["claims"]
    for kind, seeds in (("ar", B_AR), ("diffusion", B_DIFF)):
        have = [s for s in seeds if s in res["runs"] and "off" in res["runs"][s]]
        if len(have) == 3:
            R = [res["runs"][s]["off"]["retained"] for s in have]
            c[f"T1a_{kind}"] = {"retained_off": dict(zip(have, R)), "read": kind == "ar", "verdict": (
                "projector does the translating" if all(r[0] >= RULES["shared"] for r in R) else
                "tuning is necessary" if all(r[2] <= RULES["private"] for r in R) else "partial")}
            cells = [res["swap"][f"{i}|{j}"] for i in have for j in have if i != j and f"{i}|{j}" in res["swap"]]
            if len(cells) == 6:
                R = [x["retained"][0] for x in cells]
                c[f"T1b_{kind}"] = {"retained_swap": R, "verdict": (
                    "shared" if min(R) >= RULES["shared"] else "private" if max(R) <= RULES["private"] else "mixed")}
                if kind == "ar":
                    d = [x["gain_minus_off"] for x in cells]
                    c["T1c"] = {"gain_minus_off": d, "verdict": (
                        "foreign LoRA worse than none" if all(x[2] < 0 for x in d) else
                        "foreign LoRA better than none" if all(x[1] > 0 for x in d) else "neither")}
            if all("band_differences" in res["runs"][s] for s in have):
                top = None
                for b in BANDS:
                    others = [o for o in BANDS if o != b]
                    if all(res["runs"][s]["band_differences"][f"{b}-{o}"][1] > 0 for s in have for o in others):
                        top = b
                c[f"T1d_{kind}"] = {"band_cost": {s: {b: res["runs"][s][f"band_{b}"]["cost"] for b in BANDS}
                                                  for s in have}, "verdict": top or "no band stands out"}
    cross = {"ar_lora_on_diffusion_enc": [], "diffusion_lora_on_ar_enc": []}
    for cell in res["swap"].values():
        i, j = cell["encoder_projector"], cell["lora"]
        if typ(i) == "diffusion" and typ(j) == "ar":
            cross["ar_lora_on_diffusion_enc"].append(cell["_draws"])
        elif typ(i) == "ar" and typ(j) == "diffusion":
            cross["diffusion_lora_on_ar_enc"].append(cell["_draws"])
    if all(len(v) == 9 for v in cross.values()):
        a, b = np.mean(cross["ar_lora_on_diffusion_enc"], 0), np.mean(cross["diffusion_lora_on_ar_enc"], 0)
        pt = {k: float(np.mean([res["swap"][n]["retained"][0] for n, x in res["swap"].items()
                                if (typ(x["encoder_projector"]), typ(x["lora"])) == t]))
              for k, t in (("ar_lora_on_diffusion_enc", ("diffusion", "ar")),
                           ("diffusion_lora_on_ar_enc", ("ar", "diffusion")))}
        d = ci(pt["ar_lora_on_diffusion_enc"] - pt["diffusion_lora_on_ar_enc"], a - b)
        c["T1e"] = {"mean_retained": pt, "difference": d,
                    "verdict": "asymmetric" if d[1] > 0 or d[2] < 0 else "no asymmetry shown"}
    for cell in res["swap"].values():
        del cell["_draws"]
    (out / "lora.json").write_text(json.dumps(res, indent=1))
    write_md(out, res)
    return res


def write_md(out: Path, res: dict) -> None:
    def f(x):
        return f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"

    L = ["# T1: what the LLM's tuning does (docs/MECH_INTERP.md §6m)", "",
         "BIT-val, greedy. cWER = clipped WER; gain = shuffled − real cWER; retained = gain / the full model's gain.", "",
         "## Own encoder + projector", "",
         "| run | condition | WER | cWER | exact | derailed | shuffled cWER | cost (cWER) | retained |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["runs"].items():
        for cond in ["full"] + [c for c, _ in conditions()[1:]]:
            if cond not in r:
                continue
            x = r[cond]
            L.append(f"| {name} | {cond} | {x['wer']:.3f} | {x['cwer']:.3f} | {x['exact']:.3f} | {x['derailed']:.3f} | "
                     f"{x.get('shuffled_cwer', float('nan')):.3f} | {f(x['cost']) if 'cost' in x else ''} | "
                     f"{f(x['retained']) if 'retained' in x else ''} |")
    if res["swap"]:
        L += ["", "## Swaps: retained share (rows: encoder + projector; columns: LoRA and decoder type)", ""]
        cols = sorted({x["lora"] for x in res["swap"].values()})
        L += ["| encoder + projector | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for i in sorted({x["encoder_projector"] for x in res["swap"].values()}):
            L.append(f"| {i} | " + " | ".join(
                "own" if i == j else (f(res["swap"][f"{i}|{j}"]["retained"]) if f"{i}|{j}" in res["swap"] else "")
                for j in cols) + " |")
    L += ["", "## Claims", ""]
    for k, v in res["claims"].items():
        L.append(f"- **{k}:** {v['verdict']}")
    (out / "lora.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--swap-runs", nargs="*", default=B_AR + B_DIFF)
    ap.add_argument("--limit", type=int, help="first N val trials (smoke tests)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "lora")
    ap.add_argument("--refs", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "lora_refs")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "probes.yaml")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    args.out, args.refs = args.out.resolve(), args.refs.resolve()
    if not args.analyse_only:
        import yaml

        cfg = yaml.safe_load(args.config.read_text())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache: dict = {}
        for name in args.runs:
            run_one(name, cfg, cache, args, device)
    res = analyse(args.out)
    print(json.dumps(res["claims"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
