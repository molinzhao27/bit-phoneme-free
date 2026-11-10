"""scripts/sentence_retrieval.py: ranks, the refit head on planted data, and the report (CPU, seconds)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sentence_retrieval", ROOT / "scripts" / "sentence_retrieval.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

torch = pytest.importorskip("torch")


def test_ranks_as_stage1_retrieval():
    zt = np.eye(3)
    zn = np.array([[1.0, 0, 0], [0.5, 0.5, 0], [0, 0, 1.0], [0, 1.0, 0]])
    ranks = sr.retrieval_ranks(zn, np.array([10, 11, 12, 10]), zt, np.array([10, 11, 12]))
    assert ranks.tolist() == [0, 0, 0, 1]  # trial 1: a tie with sentence 10 does not count against it; trial 3: wrong
    s = sr.scores(ranks, np.array([True, False, False, True]), 3)
    assert s["top1"] == 0.75 and s["unseen_top1"] == 0.5 and s["median_rank"] == 1.0


def _planted(signal: float, n_sent=60, reps=8, d=40, h=24, seed=0):
    g = np.random.default_rng(seed)
    targets = g.normal(size=(n_sent, h)).astype(np.float32)
    A = g.normal(size=(h, d)).astype(np.float32)

    def split(k):
        rows = np.repeat(np.arange(n_sent), k)
        x = signal * targets[rows] @ A + g.normal(size=(len(rows), d)).astype(np.float32) * 3.0
        return x.astype(np.float32), rows
    return targets, split(reps), split(2), split(2)


def test_refit_head_reads_a_planted_linear_code_and_not_noise():
    cfg = sr.REFIT | {"batch": 128, "max_epochs": 150, "patience": 30}
    targets, (xt, rt), (xv, rv), (xs, rs) = _planted(1.0)
    head, mu, sd, info = sr.fit_head(xt, rt, xv, rv, targets, cfg)
    cand = np.unique(rs)
    top1 = (sr.retrieval_ranks(sr.embed(head, xs, mu, sd), rs, sr.text_side(head, targets, cand), cand) == 0).mean()
    assert top1 > 0.6 and info["val_top1"] > 0.6  # chance 1/60
    targets, (xt, rt), (xv, rv), (xs, rs) = _planted(0.0)
    head, mu, sd, _ = sr.fit_head(xt, rt, xv, rv, targets, cfg)
    top1 = (sr.retrieval_ranks(sr.embed(head, xs, mu, sd), rs, sr.text_side(head, targets, cand), cand) == 0).mean()
    assert top1 < 0.1


def test_markdown_rows():
    row = {"source": "C_stage1", "rep": "projector", "head": "fixed", "ci": [0.3, 0.4],
           "val": {"top1": 0.36}, "test": {"top1": 0.358, "top5": 0.65, "unseen_top1": 0.36, "median_rank": 2.0}}
    md = sr.markdown({"n_test": 713, "n_candidates_test": 704, "rows": [row]})
    assert "| C_stage1 | projector | fixed | 35.8 [30.0, 40.0] | 65.0 | 36.0 | 2 | 36.0 |" in md
