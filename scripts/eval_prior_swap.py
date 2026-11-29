#!/usr/bin/env python
"""P1: Zero-Retraining Diffusion Prior-Swap / Shared-Weight LM Fusion Evaluation (BIT-val / locked BIT-test / T12).

Evaluates:
    u_tilde[topK] = u_cond[topK] - alpha * prior[topK] + beta * u_base_causal[topK]
inside block-diffusion `_denoise` using the model's own frozen base weights (`disable_adapter()`).

Strict experimental hygiene (Fable + Astra audited):
  - Evaluates ONLY on `val` unless BOTH `--split test` and `--allow-test-once` are explicitly passed.
  - Derives BOTH `train_vocab` and empirical token priors strictly from the run's OWN `train` split
    (verified against `run.json["n"]["train"]`), generalizing cleanly across T15 (`brandman_2024_text`)
    and T12 (`willett_2023_text`) with zero cross-subject or split leakage.
  - Rule 1 (Reproduction Gate): at the run's own threshold, baseline `(0, 0)` must match saved
    `decodes/{split}_greedy_real.csv` >= 90% exact and within 0.5 pp WER; hard-fails if missing or failed.
  - Supports `placebo:0,0` (`force_topk=True` with `alpha=0, beta=0`) to isolate Top-K truncation /
    commit-schedule effects from prior-swap, plus `--apply-only-on-base-valid` and `--threshold`.
  - Cache-safe filenames include split, threshold, top-K, flags (including on placebo), and trial count,
    with run/checkpoint provenance check so different runs never collide.
  - Reports overall WER, novel-trial vs non-novel-trial WER, novel recall + novel precision,
    single-BPE vs multi-BPE novel recall (using the model's exact tokenizer), Snap->Known,
    exact-match vs baseline, S/D/I edits, peak CUDA VRAM, git SHA, and paired 10k bootstrap 95% CIs
    vs baseline and vs Top-K placebo (plus 4-way interaction CIs whenever matched 2x2 cells exist).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nbest_decode", ROOT / "scripts" / "nbest_decode.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)  # puts src/ and external/bit on sys.path

from bit_experiments import prior_swap, stage2  # noqa: E402
from bit_experiments.textmetrics import normalize, word_errors  # noqa: E402

N_BOOT = 10_000


def say(msg: str) -> None:
    print(f"[p1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Exact Vocab, Alignment & Rich Audit Metrics

def git_provenance() -> dict:
    """Capture git HEAD SHA (if in a git worktree) and SHA-256 hashes of the P1 code files."""
    code_sha = {
        "prior_swap.py": hashlib.sha256((ROOT / "src" / "bit_experiments" / "prior_swap.py").read_bytes()).hexdigest()[:16],
        "eval_prior_swap.py": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()[:16],
    }
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"git_sha": sha, "git_dirty": dirty, "code_sha256": code_sha}
    except Exception:
        return {"git_sha": None, "git_dirty": None, "code_sha256": code_sha}


def build_train_vocab_from_sentences(sentences) -> Counter[str]:
    """Build exact normalized training word counts from the run's own training split sentences."""
    counts: Counter[str] = Counter()
    for raw in sentences:
        if raw is None:
            continue
        clean = normalize(str(raw))
        for w in clean.split():
            counts[w] += 1
    if not counts:
        raise ValueError("build_train_vocab_from_sentences produced an empty vocabulary")
    return counts


def rebuilt_run_config(run_json: dict, data_root: Path, hf_root: Path, dataset_cache: Path | None = None):
    """Rebuild eval-only BIT config for ANY supported Stage-2 dataset (T15 brandman_2024_text or T12 willett_2023_text)."""
    from bit_experiments import stage1, text_llm

    rargs = run_json["args"]
    if rargs.get("ablation"):
        raise SystemExit("runs with --ablation are not supported here")
    saved = run_json["config"]
    dataset_name = rargs.get("dataset") or saved["method"]["dataset_kwargs"].get("dataset_name", "brandman_2024_text")
    config = stage1.bit_sentence_config(dataset_name) if dataset_name != "brandman_2024_text" else stage1.bit_sentence_config()
    config["seed"] = rargs["seed"]
    config["log_to_wandb"] = False
    config["dirs"]["data_dir"] = str(data_root)
    if dataset_cache is not None:
        config["data"]["dataset_cache"] = str(dataset_cache)
    elif saved.get("data", {}).get("dataset_cache"):
        config["data"]["dataset_cache"] = str(saved["data"]["dataset_cache"])
    if rargs.get("llm"):
        nb.ensure_trainer_module()
        text_llm.use_llm(config, rargs["llm"])
    if rargs.get("prompt") is not None:
        config["data"]["prompt"] = rargs["prompt"]
    for k, v in saved["model"]["projector"].items():
        config["model"]["projector"][k] = v
    kw, saved_kw = config["method"]["model_kwargs"], saved["method"]["model_kwargs"]
    if saved_kw.get("diffusion_sampler") is not None:
        kw["diffusion_sampler"] = dict(saved_kw["diffusion_sampler"])
    snapshot = hf_root / Path(saved_kw["llm_path"]).name
    if rargs.get("llm") and Path(kw["llm_path"]).name != snapshot.name:
        raise SystemExit(f"registry snapshot {Path(kw['llm_path']).name} != the run's {snapshot.name}")
    if not (snapshot / "config.json").exists():
        raise SystemExit(f"LLM snapshot missing: {snapshot}")
    kw["llm_path"] = config["data"]["tokenizer_path"] = str(snapshot)

    extra_path_keys = nb.PATH_KEYS | {"data.dataset_cache"}
    orig_path_keys = nb.PATH_KEYS
    try:
        nb.PATH_KEYS = extra_path_keys
        mine = json.loads(json.dumps({k: config[k] for k in ("model", "method", "data")}, default=str))
        bad = nb.config_diff(mine, {k: saved[k] for k in ("model", "method", "data")})
    finally:
        nb.PATH_KEYS = orig_path_keys
    if bad:
        raise SystemExit(f"the rebuilt config differs from run.json: {bad}")
    return config, dataset_name


def load_run_splits(config, dataset_name: str, splits: list[str], dataset_cache: Path | None = None):
    """Load requested splits for T15 (brandman_2024_text) or T12 (willett_2023_text, cache or raw)."""
    from transformers import AutoTokenizer

    from bit_experiments import text_llm
    from registry import dataset_registry

    data_config = config.data
    cache_path = dataset_cache if dataset_cache is not None else (
        Path(data_config["dataset_cache"]) if data_config.get("dataset_cache") else None
    )
    if cache_path is not None and cache_path.exists():
        from bit_experiments.t12_data import load_cache

        ds = load_cache(cache_path)
    else:
        data_config["dataset"]["data_dir"] = f"{config.dirs.data_dir}/{dataset_name}"
        module = __import__(dataset_registry[dataset_name], fromlist=["load_data"])
        ds = module.load_data(**data_config.dataset)
    ds.pop("holdout", None)
    tokenizer = AutoTokenizer.from_pretrained(data_config.tokenizer_path, add_bos_token=False, add_eos_token=False)
    ds = text_llm.create_llm_labels({s: ds[s] for s in splits}, tokenizer, data_config.prompt)
    return ds, tokenizer


def align_ref_words_full(ref: str, hyp: str) -> tuple[list[tuple[str, str, str | None]], int]:
    """Fewest-edit word Levenshtein alignment breaking ties toward max exact hits.

    Returns `(ref_alignment, n_insertions)` where `ref_alignment` is a list of
    `(ref_word, status, decoded_word_or_None)` with status in {'ok', 'sub', 'del'}.
    """
    r = normalize(ref).split()
    h = normalize(hyp).split()
    m, n = len(r), len(h)
    dp = [[(0, 0)] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = (i, 0)
        back[i][0] = 2
    for j in range(1, n + 1):
        dp[0][j] = (j, 0)
        back[0][j] = 3
    for i in range(1, m + 1):
        ri = r[i - 1]
        for j in range(1, n + 1):
            hj = h[j - 1]
            c_diag = (dp[i - 1][j - 1][0] + (0 if ri == hj else 1), dp[i - 1][j - 1][1] - (1 if ri == hj else 0))
            c_up = (dp[i - 1][j][0] + 1, dp[i - 1][j][1])
            c_left = (dp[i][j - 1][0] + 1, dp[i][j - 1][1])
            best, b_op = c_diag, 1
            if c_up < best:
                best, b_op = c_up, 2
            if c_left < best:
                best, b_op = c_left, 3
            dp[i][j] = best
            back[i][j] = b_op

    out: list[tuple[str, str, str | None]] = []
    n_ins = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 1:
            out.append((r[i - 1], "ok" if r[i - 1] == h[j - 1] else "sub", h[j - 1]))
            i -= 1
            j -= 1
        elif op == 2:
            out.append((r[i - 1], "del", None))
            i -= 1
        else:
            n_ins += 1
            j -= 1
    out.reverse()
    return out, n_ins


def align_ref_words(ref: str, hyp: str) -> list[tuple[str, str, str | None]]:
    return align_ref_words_full(ref, hyp)[0]


def _is_single_bpe_word(word: str, tokenizer) -> bool:
    if tokenizer is None:
        return True
    # Check with leading space (typical mid-sentence BPE form)
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    return len(ids) == 1


def per_trial_metrics(df: pd.DataFrame, train_vocab: Counter[str], tokenizer=None) -> dict[str, np.ndarray]:
    """Compute per-trial numerator/denominator arrays for WER, novel recall/precision, single/multi-BPE, and edits."""
    n = len(df)
    w_err = np.zeros((n, 2), dtype=np.float64)
    wer_nov_trial = np.zeros((n, 2), dtype=np.float64)
    wer_nonnov_trial = np.zeros((n, 2), dtype=np.float64)
    nov_rec = np.zeros((n, 2), dtype=np.float64)
    nov_prec = np.zeros((n, 2), dtype=np.float64)      # (novel_ok, all_novel_outputs_emitted)
    nov_1bpe = np.zeros((n, 2), dtype=np.float64)
    nov_mbpe = np.zeros((n, 2), dtype=np.float64)
    nov_snap = np.zeros((n, 2), dtype=np.float64)
    inv_unseen = np.zeros((n, 2), dtype=np.float64)
    rare_rec = np.zeros((n, 2), dtype=np.float64)
    freq_rec = np.zeros((n, 2), dtype=np.float64)
    edits_sdi = np.zeros((n, 3), dtype=np.float64)     # (sub, del, ins)

    bpe_cache: dict[str, bool] = {}

    for idx, row in enumerate(df.itertuples(index=False)):
        ref = str(row.reference)
        hyp = str(row.decoded)
        is_seen = bool(row.seen_in_train)
        e, rw = word_errors(ref, hyp)
        w_err[idx] = (e, rw)

        aligned, n_ins = align_ref_words_full(ref, hyp)
        n_sub = sum(1 for _, st, _ in aligned if st == "sub")
        n_del = sum(1 for _, st, _ in aligned if st == "del")
        edits_sdi[idx] = (n_sub, n_del, n_ins)

        # Count all emitted decoded tokens outside train_vocab for novel precision
        hyp_words = normalize(hyp).split()
        nov_prec[idx, 1] = sum(1 for hw in hyp_words if train_vocab.get(hw, 0) == 0)

        has_novel = False
        for rw_tok, status, hw_tok in aligned:
            cnt = train_vocab.get(rw_tok, 0)
            if cnt == 0:
                has_novel = True
                nov_rec[idx, 1] += 1.0
                if rw_tok not in bpe_cache:
                    bpe_cache[rw_tok] = _is_single_bpe_word(rw_tok, tokenizer)
                target_bpe = nov_1bpe if bpe_cache[rw_tok] else nov_mbpe
                target_bpe[idx, 1] += 1.0
                if status == "ok":
                    nov_rec[idx, 0] += 1.0
                    nov_prec[idx, 0] += 1.0
                    target_bpe[idx, 0] += 1.0
                elif status == "sub" and hw_tok is not None:
                    nov_snap[idx, 1] += 1.0
                    if train_vocab.get(hw_tok, 0) > 0:
                        nov_snap[idx, 0] += 1.0
            elif not is_seen:
                inv_unseen[idx, 1] += 1.0
                if status == "ok":
                    inv_unseen[idx, 0] += 1.0
                if cnt <= 2:
                    rare_rec[idx, 1] += 1.0
                    if status == "ok":
                        rare_rec[idx, 0] += 1.0
                elif cnt > 10:
                    freq_rec[idx, 1] += 1.0
                    if status == "ok":
                        freq_rec[idx, 0] += 1.0

        if has_novel:
            wer_nov_trial[idx] = (e, rw)
        else:
            wer_nonnov_trial[idx] = (e, rw)

    return {
        "wer": w_err,
        "wer_novel_trials": wer_nov_trial,
        "wer_nonnovel_trials": wer_nonnov_trial,
        "novel_recall": nov_rec,
        "novel_precision": nov_prec,
        "novel_1bpe_recall": nov_1bpe,
        "novel_mbpe_recall": nov_mbpe,
        "novel_snap_known": nov_snap,
        "invocab_unseen_recall": inv_unseen,
        "rare_1_2_recall": rare_rec,
        "freq_gt10_recall": freq_rec,
        "edits_sdi": edits_sdi,
    }


def summarize_metrics(m: dict[str, np.ndarray], passes: np.ndarray) -> dict:
    def _ratio(a: np.ndarray) -> float:
        return round(float(a[:, 0].sum() / max(1.0, a[:, 1].sum())), 4)
    return {
        "wer": _ratio(m["wer"]),
        "wer_novel_trials": _ratio(m["wer_novel_trials"]),
        "wer_nonnovel_trials": _ratio(m["wer_nonnovel_trials"]),
        "exact": round(float((m["wer"][:, 0] == 0).mean()), 4),
        "novel_recall": _ratio(m["novel_recall"]),
        "novel_n": int(m["novel_recall"][:, 1].sum()),
        "novel_hits": int(m["novel_recall"][:, 0].sum()),
        "novel_precision": _ratio(m["novel_precision"]),
        "novel_outputs": int(m["novel_precision"][:, 1].sum()),
        "novel_1bpe_recall": _ratio(m["novel_1bpe_recall"]),
        "novel_1bpe_hits": int(m["novel_1bpe_recall"][:, 0].sum()),
        "novel_1bpe_n": int(m["novel_1bpe_recall"][:, 1].sum()),
        "novel_mbpe_recall": _ratio(m["novel_mbpe_recall"]),
        "novel_mbpe_hits": int(m["novel_mbpe_recall"][:, 0].sum()),
        "novel_mbpe_n": int(m["novel_mbpe_recall"][:, 1].sum()),
        "novel_snap_known": _ratio(m["novel_snap_known"]),
        "invocab_unseen_recall": _ratio(m["invocab_unseen_recall"]),
        "rare_1_2_recall": _ratio(m["rare_1_2_recall"]),
        "freq_gt10_recall": _ratio(m["freq_gt10_recall"]),
        "subs": int(m["edits_sdi"][:, 0].sum()),
        "dels": int(m["edits_sdi"][:, 1].sum()),
        "ins": int(m["edits_sdi"][:, 2].sum()),
        "mean_passes": round(float(passes.mean()), 2),
        "n_trials": len(passes),
    }


def paired_ratio_boot(a: np.ndarray, b: np.ndarray, *, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Paired trial bootstrap for `100 * (ratio(b) - ratio(a))` in percentage points."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ra = a[:, 0][idx].sum(1) / np.maximum(1.0, a[:, 1][idx].sum(1))
    rb = b[:, 0][idx].sum(1) / np.maximum(1.0, b[:, 1][idx].sum(1))
    d = 100.0 * (rb - ra)
    pt = 100.0 * (b[:, 0].sum() / max(1.0, b[:, 1].sum()) - a[:, 0].sum() / max(1.0, a[:, 1].sum()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta_pp": round(float(pt), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "sig": bool(hi < 0 or lo > 0)}


def paired_interaction_boot(
    zero: np.ndarray, a_only: np.ndarray, b_only: np.ndarray, both: np.ndarray, *, n_boot: int = N_BOOT, seed: int = 0
) -> dict:
    """Paired trial bootstrap for 4-way interaction `100 * (both - a_only - b_only + zero)` in pp."""
    rng = np.random.default_rng(seed)
    n = len(zero)
    idx = rng.integers(0, n, size=(n_boot, n))
    def _r(arr):
        return arr[:, 0][idx].sum(1) / np.maximum(1.0, arr[:, 1][idx].sum(1))
    def _pt(arr):
        return arr[:, 0].sum() / max(1.0, arr[:, 1].sum())
    d = 100.0 * (_r(both) - _r(a_only) - _r(b_only) + _r(zero))
    pt = 100.0 * (_pt(both) - _pt(a_only) - _pt(b_only) + _pt(zero))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"interaction_pp": round(float(pt), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "sig": bool(hi < 0 or lo > 0)}


def parse_ab_specs(
    specs: list[str], default_prior_modes: list[str], default_base_modes: list[str]
) -> list[tuple[float, float, str, str, bool]]:
    """Parse specs of form `a,b`, `prior_mode:a,b`, `prior_mode:base_mode:a,b`, or `placebo:0,0`.

    Always starts with raw baseline `(0.0, 0.0, "none", "none", False)`.
    Returns list of `(alpha, beta, prior_mode, base_mode, force_topk)`.
    """
    configs: list[tuple[float, float, str, str, bool]] = [(0.0, 0.0, "none", "none", False)]
    seen_cfg = {(0.0, 0.0, "none", "none", False)}
    for s in specs:
        parts = s.split(":")
        if parts[0] == "placebo":
            key = (0.0, 0.0, "placebo", "none", True)
            if key not in seen_cfg:
                seen_cfg.add(key)
                configs.append(key)
            continue
        if len(parts) == 1:
            a_s, b_s = parts[0].split(",")
            a, b = float(a_s), float(b_s)
            pms, bms = default_prior_modes, default_base_modes
        elif len(parts) == 2:
            pm_s, ab_s = parts
            a_s, b_s = ab_s.split(",")
            a, b = float(a_s), float(b_s)
            pms, bms = [pm_s], default_base_modes
        elif len(parts) == 3:
            pm_s, bm_s, ab_s = parts
            a_s, b_s = ab_s.split(",")
            a, b = float(a_s), float(b_s)
            pms, bms = [pm_s], [bm_s]
        else:
            raise ValueError(f"Bad --pairs spec: {s!r}")
        for pm in pms:
            for bm in bms:
                if a == 0.0 and b == 0.0:
                    continue
                eff_pm = pm if a != 0.0 else "none"
                eff_bm = bm if b != 0.0 else "none"
                key = (a, b, eff_pm, eff_bm, False)
                if key in seen_cfg:
                    continue
                seen_cfg.add(key)
                configs.append((a, b, pm, bm, False))
    return configs


def setting_tag(
    alpha: float,
    beta: float,
    prior_mode: str,
    base_mode: str,
    force_topk: bool,
    eos_protect: bool,
    top_k_cond: int | None,
    conf_gate: float | None,
    only_base_valid: bool,
    renorm_temp: bool,
    threshold: float,
    n_trials: int,
    novel_only: bool,
) -> str:
    thr_s = f"t{threshold:g}"
    n_s = f"_n{n_trials}{'nov' if novel_only else ''}"
    ep = "ep1" if eos_protect else "ep0"
    cg = f"_cg{conf_gate:g}" if conf_gate is not None else ""
    bv = "_bv1" if only_base_valid else ""
    if alpha == 0.0 and beta == 0.0 and not force_topk:
        return f"baseline_{thr_s}{n_s}"
    if force_topk and alpha == 0.0 and beta == 0.0:
        tk = f"k{top_k_cond}" if top_k_cond else "k0"
        return f"placebo_{tk}_{ep}{cg}{bv}_{thr_s}{n_s}"
    tk = f"_k{top_k_cond}" if top_k_cond else ""
    rt = "_rt1" if renorm_temp else ""
    eff_pm = prior_mode if alpha != 0.0 else "none"
    eff_bm = base_mode if beta != 0.0 else "none"
    return f"a{alpha:g}_b{beta:g}_{eff_pm}_{eff_bm}_{ep}{tk}{cg}{bv}{rt}_{thr_s}{n_s}"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test-once", action="store_true", default=False,
                    help="Required explicit confirmation to unlock --split test for a single pre-registered evaluation.")
    ap.add_argument("--pairs", nargs="+", default=["placebo:0,0", "unigram_b2t:0.5,0", "unigram_b2t:0,0.35", "unigram_b2t:0.5,0.35"])
    ap.add_argument("--prior-modes", nargs="+", default=["unigram_b2t"],
                    choices=["unigram_b2t", "log1p_b2t", "seen_b2t", "prompt_only", "mean_neural", "zero_neural"])
    ap.add_argument("--base-modes", nargs="+", default=["base_causal"], choices=["base_causal", "base_diff"])
    ap.add_argument("--top-k-cond", type=int, default=32)
    ap.add_argument("--conf-gate", type=float, default=None)
    ap.add_argument("--apply-only-on-base-valid", action="store_true", default=False)
    ap.add_argument("--eos-protect", action="store_true", default=True)
    ap.add_argument("--no-eos-protect", dest="eos_protect", action="store_false")
    ap.add_argument("--renorm-temp", action="store_true", default=False)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--novel-only", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", type=Path, default=Path("/mnt/bigd/bit-e2e/data/raw"))
    ap.add_argument("--dataset-cache", type=Path, default=None,
                    help="Optional HDF5 dataset cache override (e.g. t12_b2t24_cache.h5 for T12 willett_2023_text).")
    ap.add_argument("--hf-root", type=Path, default=Path("/home/molin/bit-rescore/models/hf"))
    ap.add_argument("--ckpt-root", type=Path, default=Path("/home/molin/bit-rescore/models/stage2"))
    ap.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prespecified", default=None, help="Optional pre-registration note recorded in summary.json/report.md.")
    ap.add_argument("--no-require-rule1", action="store_true", default=False,
                    help="Allow skipping Rule 1 reproduction gate when own-threshold greedy CSV is absent.")
    ap.add_argument("--threads", type=int, default=2)
    return ap


def validate_args(args: argparse.Namespace) -> None:
    if args.split == "test" and not args.allow_test_once:
        raise SystemExit("Refusing to evaluate --split test without explicit --allow-test-once confirmation.")


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    validate_args(args)
    top_k_cond = args.top_k_cond if (args.top_k_cond and args.top_k_cond > 0) else None

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    dataset_cache = args.dataset_cache.resolve() if args.dataset_cache is not None else None
    hf_root = args.hf_root.resolve()
    ckpt_root = args.ckpt_root.resolve()
    results_root = args.results_root.resolve()
    eval_split = args.split
    prov = git_provenance()

    results_dir = results_root / args.run
    run_json = json.loads((results_dir / "run.json").read_text())
    ckpt = (ckpt_root / args.run / "BEST").resolve()
    cfg = yaml.safe_load(nb.CONFIG.read_text())["candidates"]

    os.chdir(nb.BIT)
    torch.set_num_threads(args.threads)
    device = nb.resolve_device(args.device)
    t0 = time.time()
    config, dataset_name = rebuilt_run_config(run_json, data_root, hf_root, dataset_cache=dataset_cache)
    dataset, tokenizer = load_run_splits(config, dataset_name, ["train", eval_split], dataset_cache=dataset_cache)
    if len(dataset["train"]) != run_json["n"]["train"]:
        raise SystemExit(f"train: {len(dataset['train'])} trials here, {run_json['n']['train']} in run.json")
    if len(dataset[eval_split]) != run_json["n"][eval_split]:
        raise SystemExit(f"{eval_split}: {len(dataset[eval_split])} trials here, {run_json['n'][eval_split]} in run.json")

    train_sentences = [r["sentence"] for r in dataset["train"]]
    train_vocab = build_train_vocab_from_sentences(train_sentences)
    say(f"Loaded {dataset_name} train vocab: {len(train_vocab)} unique words ({sum(train_vocab.values())} tokens, {len(train_sentences)} sentences)")

    model, info = nb.build(run_json, ckpt, config, device, keep_tower=False)
    if not hasattr(model, "denoising_ce"):
        raise SystemExit(f"{args.run} is not a diffusion run")
    own_thr = float(model.sampler["threshold"])
    eff_thr = own_thr if args.threshold is None else float(args.threshold)
    say(f"Built {args.run} on {device} in {time.time()-t0:.1f}s ({info['load']}); sampler={model.sampler}; eff_thr={eff_thr}")

    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    ds = SpikingDatasetForDecoding(dataset, eval_split, **config.method.dataset_kwargs)
    refs = [r["sentence"] for r in dataset[eval_split]]
    seen = nb.seen_flags(results_dir, eval_split, refs)
    if any(s is None for s in seen):
        train_norm_set = {normalize(str(s)) for s in train_sentences if s is not None}
        seen = [normalize(str(r)) in train_norm_set for r in refs]
    dec = nb.Decoder(model, tokenizer, device, cfg["dtype"], cfg)
    dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **config.method.dataloader_kwargs)

    all_idx = list(range(len(ds)))
    if args.novel_only:
        all_idx = [i for i in all_idx if any(train_vocab.get(w, 0) == 0 for w in normalize(refs[i]).split())]
    if args.limit is not None:
        all_idx = all_idx[: args.limit]
    say(f"Evaluating on {len(all_idx)} {dataset_name} {eval_split} trials (novel_only={args.novel_only}, thr={eff_thr}, bv={args.apply_only_on_base_valid})")

    configs = parse_ab_specs(args.pairs, args.prior_modes, args.base_modes)
    used_pms = {pm for _a, _b, pm, _bm, _ft in configs}

    mean_emb = None
    if "mean_neural" in used_pms:
        ds_train = SpikingDatasetForDecoding(dataset, "train", **config.method.dataset_kwargs)
        mean_emb = prior_swap.compute_mean_neural_embed(model, dec, ds_train, n_trials=64)

    b2t_priors = None
    if any(pm in ("unigram_b2t", "log1p_b2t", "seen_b2t") for pm in used_pms):
        V = int(model._parts()[1].out_features)
        ord_lim = min(int(model.filler_id), int(model.eos_id))
        b2t_priors = prior_swap.build_token_priors_from_sentences(train_sentences, tokenizer, V, ord_lim, device)

    summary = {
        "run": args.run,
        "dataset": dataset_name,
        "split": eval_split,
        "train_n": len(train_sentences),
        "n_trials": len(all_idx),
        "novel_only": bool(args.novel_only),
        "eos_protect": bool(args.eos_protect),
        "top_k_cond": top_k_cond,
        "conf_gate": args.conf_gate,
        "apply_only_on_base_valid": bool(args.apply_only_on_base_valid),
        "renorm_temp": bool(args.renorm_temp),
        "threshold": eff_thr,
        "own_threshold": own_thr,
        "train_vocab_size": len(train_vocab),
        "prespecified": args.prespecified,
        **prov,
        "reproduction": None,
        "configs": {},
        "interactions": {},
    }

    dtype_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and cfg["dtype"] == "bf16"))
    metrics_by_tag: dict[str, dict[str, np.ndarray]] = {}
    dfs_by_tag: dict[str, pd.DataFrame] = {}
    base_tag = None
    placebo_tag = None

    for a, b, pm, bm, force_topk in configs:
        tag = setting_tag(
            a, b, pm, bm, force_topk, args.eos_protect, top_k_cond, args.conf_gate,
            args.apply_only_on_base_valid, args.renorm_temp, eff_thr, len(all_idx), args.novel_only,
        )
        csv_path = out / f"{eval_split}_{tag}.csv"
        meta_path = out / f"{eval_split}_{tag}.meta.json"
        expected_meta = {
            "run": args.run,
            "ckpt": str(ckpt),
            "dataset": dataset_name,
            "split": eval_split,
            "tag": tag,
            "n_trials": len(all_idx),
            "threshold": eff_thr,
        }
        cache_ok = False
        if csv_path.exists() and meta_path.exists():
            try:
                stored_meta = json.loads(meta_path.read_text())
                if stored_meta == expected_meta and len(pd.read_csv(csv_path)) == len(all_idx):
                    cache_ok = True
            except Exception:
                cache_ok = False

        peak_gb = None
        if cache_ok:
            df = pd.read_csv(csv_path, keep_default_na=False)
            elapsed = None
            say(f"[{tag}] Reusing verified cache {csv_path.name}")
        else:
            rows = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t_run = time.time()
            for k_pos, trial_i in enumerate(all_idx):
                inp = dec.inputs(ds, trial_i)
                with dtype_ctx:
                    ids, n_passes = prior_swap.prior_swap_denoise_trial(
                        model, inp,
                        alpha=a, beta=b,
                        prior_mode="unigram_b2t" if pm in ("none", "placebo") else pm,
                        base_mode="base_causal" if bm == "none" else bm,
                        eos_protect=args.eos_protect, top_k_cond=top_k_cond, force_topk=force_topk,
                        apply_only_on_base_valid=args.apply_only_on_base_valid,
                        conf_gate=args.conf_gate, renorm_temp=args.renorm_temp,
                        b2t_priors=b2t_priors, mean_neural_embed=mean_emb,
                        max_new_tokens=int(stage2.GREEDY["max_new_tokens"]),
                        threshold=eff_thr,
                    )
                hyp = tokenizer.decode(ids, skip_special_tokens=True)
                rows.append({
                    "trial": trial_i,
                    "reference": refs[trial_i],
                    "decoded": hyp,
                    "seen_in_train": bool(seen[trial_i]),
                    "passes": n_passes,
                })
                if (k_pos + 1) in (25, 100) or (k_pos + 1) % 200 == 0:
                    el = time.time() - t_run
                    say(f"[{tag}] {k_pos+1}/{len(all_idx)} ({el/(k_pos+1):.2f}s/trial, ETA {el/(k_pos+1)*(len(all_idx)-k_pos-1)/60:.1f}m)")
            elapsed = round(time.time() - t_run, 1)
            if device.type == "cuda":
                peak_gb = round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 2)
            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            meta_path.write_text(json.dumps(expected_meta, indent=2))

        m = per_trial_metrics(df, train_vocab, tokenizer=tokenizer)
        metrics_by_tag[tag] = m
        dfs_by_tag[tag] = df
        rec = summarize_metrics(m, df["passes"].to_numpy(dtype=np.float64))
        rec["alpha"] = a
        rec["beta"] = b
        rec["prior_mode"] = pm if (a != 0.0 or force_topk) else "none"
        rec["base_mode"] = bm if b != 0.0 else "none"
        rec["force_topk"] = bool(force_topk)
        rec["seconds"] = elapsed
        rec["peak_vram_gb"] = peak_gb

        if a == 0.0 and b == 0.0 and not force_topk:
            base_tag = tag
            host_csv = results_dir / "decodes" / f"{eval_split}_greedy_real.csv"
            if abs(eff_thr - own_thr) < 1e-6:
                if not host_csv.exists():
                    if not args.no_require_rule1:
                        raise SystemExit(f"[Rule 1 Reproduction] Missing required reference decode {host_csv}")
                else:
                    host = pd.read_csv(host_csv, keep_default_na=False).set_index("trial").loc[all_idx]
                    exact_vs = float(np.mean(host["decoded"].astype(str).values == df["decoded"].astype(str).values))
                    host_wer = stage2.score(host["reference"].tolist(), host["decoded"].astype(str).tolist())["wer"]
                    ok = exact_vs >= 0.90 and abs(rec["wer"] - host_wer) <= 0.005
                    summary["reproduction"] = {
                        "exact_vs_run": round(exact_vs, 4), "run_wer": round(host_wer, 4),
                        "here_wer": rec["wer"], "delta_pp": round(100.0 * (rec["wer"] - host_wer), 2), "passed": ok,
                    }
                    say(f"[Rule 1 Reproduction] exact={exact_vs*100:.2f}%, run_wer={host_wer*100:.2f}%, here_wer={rec['wer']*100:.2f}% -> {'PASS' if ok else 'FAIL'}")
                    if not ok:
                        summary["configs"][tag] = rec
                        (out / "summary.json").write_text(json.dumps(summary, indent=2))
                        return 3
        elif force_topk and a == 0.0 and b == 0.0:
            placebo_tag = tag

        summary["configs"][tag] = rec
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        say(
            f"[{tag}] WER={rec['wer']*100:.2f}% (nonNov {rec['wer_nonnovel_trials']*100:.2f}%) | "
            f"NovRec={rec['novel_recall']*100:.2f}% (1bpe {rec['novel_1bpe_hits']}/{rec['novel_1bpe_n']}, mbpe {rec['novel_mbpe_hits']}/{rec['novel_mbpe_n']}) | "
            f"NovPrec={rec['novel_precision']*100:.1f}% ({rec['novel_hits']}/{rec['novel_outputs']}) | "
            f"S/D/I={rec['subs']}/{rec['dels']}/{rec['ins']} | VRAM={peak_gb}GB"
        )

    # Second pass: paired CIs vs baseline and vs placebo (order-independent) + exact_vs_base
    assert base_tag is not None
    bm_base = metrics_by_tag[base_tag]
    base_dec = dfs_by_tag[base_tag]["decoded"].astype(str).values
    for tag, rec in summary["configs"].items():
        if tag == base_tag:
            continue
        m = metrics_by_tag[tag]
        cur_dec = dfs_by_tag[tag]["decoded"].astype(str).values
        n_changed = int(np.sum(cur_dec != base_dec))
        rec["exact_vs_base"] = round(float(np.mean(cur_dec == base_dec)), 4)
        rec["n_changed_vs_base"] = n_changed
        rec["vs_base_wer"] = paired_ratio_boot(bm_base["wer"], m["wer"])
        rec["vs_base_wer_nonnov"] = paired_ratio_boot(bm_base["wer_nonnovel_trials"], m["wer_nonnovel_trials"])
        rec["vs_base_novel"] = paired_ratio_boot(bm_base["novel_recall"], m["novel_recall"])
        rec["vs_base_invocab"] = paired_ratio_boot(bm_base["invocab_unseen_recall"], m["invocab_unseen_recall"])
        if placebo_tag is not None and tag != placebo_tag:
            bm_pl = metrics_by_tag[placebo_tag]
            rec["vs_placebo_wer"] = paired_ratio_boot(bm_pl["wer"], m["wer"])
            rec["vs_placebo_novel"] = paired_ratio_boot(bm_pl["novel_recall"], m["novel_recall"])
        dw, dn = rec["vs_base_wer"], rec["vs_base_novel"]
        pl_s = f" | vsPlacebo={rec['vs_placebo_wer']['delta_pp']:+.2f}pp {rec['vs_placebo_wer']['ci95']}" if "vs_placebo_wer" in rec else ""
        say(f"[{tag}] vsBase: ΔWER={dw['delta_pp']:+.2f}pp {dw['ci95']}{pl_s} | ΔNov={dn['delta_pp']:+.2f}pp {dn['ci95']} | changed={n_changed}/{len(all_idx)}")

    # Automatic 4-way interaction CIs for any complete (zero, a-only, b-only, both) 2x2
    zero_key = placebo_tag if placebo_tag is not None else base_tag
    if zero_key is not None:
        by_ab = {(r["alpha"], r["beta"], r["prior_mode"], r["base_mode"]): t for t, r in summary["configs"].items()}
        for t_both, r_both in summary["configs"].items():
            a, b, pm, bm = r_both["alpha"], r_both["beta"], r_both["prior_mode"], r_both["base_mode"]
            if a > 0 and b > 0:
                t_a = by_ab.get((a, 0.0, pm, "none"))
                t_b = by_ab.get((0.0, b, "none", bm))
                if t_a and t_b:
                    key_i = f"{pm}_{bm}_a{a:g}_b{b:g}_vs_{zero_key}"
                    summary["interactions"][key_i] = {
                        "wer": paired_interaction_boot(metrics_by_tag[zero_key]["wer"], metrics_by_tag[t_a]["wer"], metrics_by_tag[t_b]["wer"], metrics_by_tag[t_both]["wer"]),
                        "novel_recall": paired_interaction_boot(metrics_by_tag[zero_key]["novel_recall"], metrics_by_tag[t_a]["novel_recall"], metrics_by_tag[t_b]["novel_recall"], metrics_by_tag[t_both]["novel_recall"]),
                    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write rich audit report.md
    split_lbl = f"BIT-{eval_split}" if dataset_name == "brandman_2024_text" else f"{dataset_name}:{eval_split}"
    lines = [
        f"# P1 Diffusion Prior-Swap Report (`{args.run}`, `{split_lbl}`, `t={eff_thr:g}`)",
        "",
        f"- **Dataset:** `{dataset_name}` (`train_n={len(train_sentences)}`, `vocab={len(train_vocab)}`) | **Split:** `{eval_split}` (`n={len(all_idx)}`)",
        f"- **Settings:** `threshold={eff_thr:g}` | `top_k={top_k_cond}` | `apply_only_on_base_valid={args.apply_only_on_base_valid}` | `eos_protect={args.eos_protect}`",
        f"- **Provenance:** `git_sha={prov['git_sha']}` (`dirty={prov['git_dirty']}`) | `code_sha256={prov['code_sha256']}` | **Prespecified:** `{args.prespecified}`",
        f"- **Rule 1 Reproduction:** `{summary['reproduction']}`",
        "",
        "| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for tag, r in summary["configs"].items():
        if "vs_base_wer" in r:
            dw = r["vs_base_wer"]
            dp = r.get("vs_placebo_wer")
            pl_txt = f" / pl `{dp['delta_pp']:+.2f}` {dp['ci95']}" if dp else ""
            wer_s = f"**{r['wer']*100:.2f}%** (`{dw['delta_pp']:+.2f}` {dw['ci95']}{pl_txt})"
            eq_s = f"{r['exact_vs_base']*100:.1f}% (Δ{r['n_changed_vs_base']})"
        else:
            wer_s = f"**{r['wer']*100:.2f}%** (base)"
            eq_s = "100.0%"
        nov_s = f"**{r['novel_recall']*100:.2f}%** ({r['novel_1bpe_hits']}/{r['novel_1bpe_n']} · {r['novel_mbpe_hits']}/{r['novel_mbpe_n']})"
        lines.append(
            f"| `{tag}` | `{r['prior_mode']}` / `{r['base_mode']}` | {wer_s} | {r['wer_nonnovel_trials']*100:.2f}% | "
            f"{nov_s} | {r['novel_precision']*100:.1f}% ({r['novel_hits']}/{r['novel_outputs']}) | "
            f"{r['rare_1_2_recall']*100:.1f}% | {r['novel_snap_known']*100:.1f}% | {eq_s} | "
            f"{r['subs']}/{r['dels']}/{r['ins']} | {r['mean_passes']:.1f} | {r['seconds']}s / {r['peak_vram_gb']}G |"
        )
    if summary["interactions"]:
        lines += ["", "## Matched 4-Way Interaction CIs (`both - a_only - b_only + zero`)", ""]
        for k, v in summary["interactions"].items():
            lines.append(f"- `{k}`: WER `{v['wer']['interaction_pp']:+.2f} pp` {v['wer']['ci95']} (sig=`{v['wer']['sig']}`) | Novel `{v['novel_recall']['interaction_pp']:+.2f} pp` {v['novel_recall']['ci95']} (sig=`{v['novel_recall']['sig']}`)")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
