"""CPU coverage of Paper 1 reports, locked split handling and existing score conventions."""

import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_prior_swap as prior
from bit_experiments import paper_metrics as pm
from bit_experiments import textmetrics as tm
from bit_experiments.joint_data import DATASETS


def test_overall_normalization_and_denominators():
    refs = ["One two.", "the CAT", "three", "can't-stop", ""]
    hyps = ["one", "the bad cat", "four", "CAN'T-STOP!", "?! "]
    score = pm.compute_overall_metrics(refs, hyps)
    assert score["wer"] == tm.wer(refs, hyps) == 3 / 6
    # Normalized spaces, apostrophes and hyphens are characters in generated text.
    assert tm.cer(["a-b c'd"], ["ab cd"]) == 2 / 7
    assert score["cer"] == tm.cer(refs, hyps)
    assert score["ref_words"] == 6
    assert score["exact_match_rate"] == 2 / 5
    assert score["empty_prediction_rate"] == 1 / 5
    assert [score[k] for k in ("substitutions", "insertions", "deletions")] == [1, 1, 1]
    assert [score[k] for k in ("substitution_rate", "insertion_rate", "deletion_rate")] == [1 / 6] * 3
    assert pm.compute_overall_metrics([""], ["a b"])["wer"] == 2
    with pytest.raises(ValueError):
        pm.compute_overall_metrics(refs, hyps[:-1])


@pytest.mark.parametrize("refs,hyps,expected", [
    (["b a", "a a a", "a", "known"], ["a b", "a x a", "", "y y"], (3, 6, 7)),
    (["known"], [""], (0, 0, 0)),
    (["known"], ["known novel"], (0, 0, 1)),
])
def test_prior_swap_exact_parity(refs, hyps, expected):
    train = ["KNOWN!"]
    frame = pd.DataFrame({"reference": refs, "decoded": hyps, "seen_in_train": False})
    metrics = prior.per_trial_metrics(frame, prior.build_train_vocab_from_sentences(train))
    original = prior.summarize_metrics(metrics, np.ones(len(refs)))
    actual = pm.compute_novel_word_metrics(refs, hyps, train)
    assert actual == {key: original[key] for key in actual}
    assert tuple(actual[k] for k in ("novel_hits", "novel_n", "novel_outputs")) == expected


def test_exact_prompt_partitions_and_empty_subsets():
    refs = ["train!", "Other train", "own val", "OTHER VAL.", "totally new"]
    hyps = ["TRAIN", "", "own", "", "totally old"]
    groups = pm.compute_seen_unseen_breakdown(refs, hyps, ["Train"], ["other train", "other val"], val_refs=["Own val"])
    for key, indices in (("seen_in_train", [0]), ("unseen_in_train", [1, 2, 3, 4]),
                         ("strictly_unseen_cross_participant", [4])):
        r, h = [refs[i] for i in indices], [hyps[i] for i in indices]
        assert groups[key] == {"n": len(r), "wer": tm.wer(r, h), "cer": tm.cer(r, h)}
    own = pm.compute_seen_unseen_breakdown(refs, hyps, refs)
    assert own["unseen_in_train"] == {"n": 0, "wer": None, "cer": None}
    assert "strictly_unseen_cross_participant" not in own


def test_bootstrap_matches_prior_rng_and_ratio_and_supports_callable():
    refs = ("a b", "a", "b", "c d e", "a")
    a = pm.Predictions((0, 2, 4, 6, 8), refs, ("b", "", "b", "a", "a"))
    b = replace(a, refs=tuple(s.upper() + "!" for s in refs), hyps=("a", "a", "b c", "", "x"))
    out = pm.paired_bootstrap_delta(refs, a, b, tm.wer)
    assert out == pm.paired_bootstrap_delta(refs, a, b, tm.wer, 10_000, 0)
    arrays = [np.array([tm.word_errors(r, h) for r, h in zip(refs, run.hyps)]) for run in (a, b)]
    legacy = prior.paired_ratio_boot(*arrays)
    assert round(100 * out["delta"], 2) == legacy["delta_pp"]
    assert [round(100 * x, 2) for x in out["ci95"]] == legacy["ci95"]
    assert out["delta"] == tm.wer(refs, b.hyps) - tm.wer(refs, a.hyps)
    # Independent trial draws with the public metric verify both the fast path and empirical p.
    rng = np.random.default_rng(0)
    draws = []
    for idx in rng.integers(len(refs), size=(131, len(refs))):
        r = [refs[i] for i in idx]
        draws.append(tm.wer(r, [b.hyps[i] for i in idx]) - tm.wer(r, [a.hyps[i] for i in idx]))
    draws = np.array(draws)
    slow = pm.paired_bootstrap_delta(refs, a, b, lambda r, h: tm.wer(r, h), n_boot=131)
    assert slow == pm.paired_bootstrap_delta(refs, a, b, tm.wer, n_boot=131)
    assert slow["ci95"] == np.percentile(draws, [2.5, 97.5]).tolist()
    assert slow["p"] == min(1, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    assert pm.paired_bootstrap_delta(refs, a, a, tm.cer) == {"delta": 0, "ci95": [0, 0], "p": 1}


def test_pairing_rejects_unverifiable_or_misaligned_runs():
    a = pm.Predictions((2, 3), ("repeat", "repeat"), ("one", "two"))
    for b in (replace(a, trial_ids=(3, 2)), replace(a, trial_ids=(2, 4)), replace(a, refs=("repeat", "other")), a.hyps):
        with pytest.raises(ValueError, match="trial|reference"):
            pm.paired_bootstrap_delta(a.refs, a, b, tm.wer)
    with pytest.raises(ValueError, match="duplicate"):
        replace(a, trial_ids=(2, 2))
    with pytest.raises(ValueError, match="reference"):
        pm.paired_bootstrap_delta(("wrong", "repeat"), a, a, tm.wer)


def test_chronological_session_drift():
    days = [35, 10, 40, 20, 30, 10, 25]
    refs = ["a b c d e"] * len(days)
    missing = {10: 0, 20: 1, 25: 2, 30: 3, 35: 4, 40: 5}
    hyps = [" ".join(r.split()[missing[d]:]) for r, d in zip(refs, days)]
    drift = pm.compute_session_drift_breakdown(refs, hyps, days)
    assert [s["day_idx"] for s in drift["sessions"]] == sorted(set(days))
    assert [s["wer"] for s in drift["sessions"]] == [i / 5 for i in range(6)]
    assert drift["tertiles"] == {
        "early": {"day_indices": [10, 20], "n": 3, "wer": 1 / 15},
        "mid": {"day_indices": [25, 30], "n": 2, "wer": 5 / 10},
        "late": {"day_indices": [35, 40], "n": 2, "wer": 9 / 10},
    }
    assert drift["spearman"]["rho"] == pytest.approx(1)
    assert drift["spearman"]["p"] < 0.01
    assert pm.compute_session_drift_breakdown(refs, refs, days)["spearman"] == {"rho": None, "p": None}
    short = pm.compute_session_drift_breakdown(["a", "a"], ["", "a"], [1, 2])
    assert short["spearman"] == {"rho": -1, "p": 1}
    assert short["tertiles"]["late"] == {"day_indices": [], "n": 0, "wer": None}


def write_csv(path, rows, header=("trial", "reference", "decoded", "seen_in_train")):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_cache(path, dataset, splits):
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = DATASETS[dataset]
        for split, (refs, days) in splits.items():
            grp = f.create_group(split)
            grp.create_dataset("sentence", data=refs, dtype=h5py.string_dtype())
            grp["day_idx"] = days
    return path


def cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/analyze_stage2_predictions.py"), *map(str, args)],
                          capture_output=True, text=True)


def test_cli_test_guard_before_opening_inputs(tmp_path):
    out = tmp_path / "no-report.json"
    base = ["--pred-csv", tmp_path / "test_predictions.csv", "--dataset", "t12", "--out-json", out]
    refused = cli(*base, "--split", "test")
    assert refused.returncode and "--allow-test" in refused.stderr
    assert cli(*base, "--split", "test", "--allow-t").returncode
    assert "disagrees with --split" in cli(*base).stderr
    assert not out.exists()


@pytest.mark.parametrize("split", ["val", "test"])
def test_cli_complete_report(split, tmp_path):
    refs = ["alpha", "other", "new"]
    pred = write_csv(tmp_path / f"{split}_predictions.csv", [(2, "NEW!", "NA"), (0, "alpha", "")],
                     ("trial_id", "ref", "prediction"))
    baseline = write_csv(tmp_path / "baseline.csv", [(2, "new", "new", False), (0, "ALPHA", "alpha", True)])
    splits = {"train": (["alpha"], [0]), "val": (["val"], [2]), split: (refs, [6, 7, 8])}
    cache = write_cache(tmp_path / "own.h5", "t15", splits)
    other = write_cache(tmp_path / "other.h5", "t12", {"train": (["other"], [0]), "val": (["four"], [1])})
    report = tmp_path / "output/report.json"
    args = ["--pred-csv", pred, "--baseline-csv", baseline, "--dataset", "t15", "--split", split, "--cache", cache,
            "--other-cache", other, "--out-json", report, "--n-boot", "64"]
    if split == "test":
        args.append("--allow-test")
    result = cli(*args)
    assert result.returncode == 0, result.stderr
    assert ("WARNING" in result.stderr) == (split == "test")
    payload = report.read_bytes()
    data = json.loads(payload)
    assert data["csv_sha256"] == {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for k, p in (("prediction", pred), ("baseline", baseline))}
    assert data["overall"]["wer"] == 1 and data["overall"]["empty_prediction_rate"] == 0.5
    assert data["novel_words"]["novel_outputs"] == 1  # literal 'NA' is a token
    assert data["seen_unseen"]["strictly_unseen_cross_participant"]["n"] == (split == "test")
    assert [s["day_idx"] for s in data["session_drift"]["sessions"]] == [6, 8]
    assert data["paired_bootstrap"]["wer"] == {"delta": 1, "ci95": [1, 1], "p": 0}
    assert cli(*args).returncode == 0 and payload == report.read_bytes()
    write_csv(baseline, [(0, "alpha", "alpha", True), (2, "new", "new", False)])
    assert "trial order" in cli(*args).stderr
    write_csv(pred, [(2, "wrong cached reference", "", False)])
    assert "reference mismatch" in cli(*args).stderr
    assert payload == report.read_bytes()


def test_real_stage2_val_csv():
    root = ROOT / "results/stage2"
    files = sorted(root.glob("*/decodes/val_greedy_real.csv"))
    if not files:
        pytest.skip("no real Stage-2 validation decodes in checkout")
    path = files[0]
    pred = pm.load_predictions_csv(path)
    summary = json.loads((path.parents[1] / "summary.json").read_text())["results"][path.stem]
    overall = pm.compute_overall_metrics(pred.refs, pred.hyps)
    assert overall["wer"] == summary["wer"]
    assert overall["n"] == summary["n"]
    assert overall["exact_match_rate"] == summary["exact"]
