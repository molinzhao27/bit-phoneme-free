"""T4 / T6 analysis (docs/MECH_INTERP.md §6n) on planted data, and the small helpers of the extraction."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
ms = pytest.importorskip("mechinterp_states")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setitem(ms.RULES, "pcs", 16)
    monkeypatch.setitem(ms.RULES, "n_boot", 200)
    monkeypatch.setattr(ms, "POINTS", [0, 2, 4, 6])


def planted(n_trials=150, d=24, n_types=60, n_pts=4, meet_from=2, seed=0):
    """Words with a type code. Text states carry the code at every point; span states carry it (through a fixed
    random linear map, so only a fitted map finds it) from point `meet_from` on."""
    rng = np.random.default_rng(seed)
    code = rng.standard_normal((n_types, d))
    M = rng.standard_normal((d, d)) / np.sqrt(d)
    trial, k, word, X, Y = [], [], [], [], []
    for t in range(n_trials):
        for kk in range(5):
            w = int(rng.integers(n_types))
            trial.append(t), k.append(kk), word.append(f"w{w}")
            pos = np.zeros(d)
            pos[kk] = 3.0  # a position signal shared by both sides
            Y.append(np.stack([code[w] + pos + 0.3 * rng.standard_normal(d) for _ in range(n_pts)]))
            X.append(np.stack([(code[w] @ M if p >= meet_from else 0) + pos + 0.3 * rng.standard_normal(d)
                               for p in range(n_pts)]))
    return (np.asarray(X, np.float16), np.asarray(Y, np.float16), np.asarray(trial), np.asarray(k),
            np.asarray(word))


def test_rank_accuracy_and_candidates():
    cand = torch.eye(4)
    pred = torch.tensor([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 0, 1.0, 0], [0.5, 0.5, 0, 0]])
    A = ms.candidates([0, 0, 0, 1], ["a", "b", "a", "c"])
    assert A.tolist() == [[False, True, False, False], [True, False, True, False], [False, True, False, False],
                          [False] * 4]
    r = ms.rank_accuracy(pred, cand, A, 1)
    assert r[0] == 1.0 and r[1] == 0.25 and r[2] == 1.0 and torch.isnan(r[3])  # row 1: beaten by one, ties one
    assert torch.isnan(ms.rank_accuracy(pred, cand, A, 3)).all()
    assert ms.top1(pred, cand, torch.ones(4, 4, dtype=torch.bool).fill_diagonal_(False)).tolist() == [1, 0, 1, 0]
    A_len = ms.candidates([0, 0, 0], ["a", "bbbb", "cc"], [1, 4, 2])
    assert A_len.tolist() == [[False, False, True], [False, False, False], [True, False, False]]
    assert ms.neighbour_index(np.array([0, 0, 1]), np.array([0, 1, 0]), 1).tolist() == [1, -1, -1]


def test_t4_finds_the_planted_meeting_point_and_not_position():
    X, Y, trial, k, word = planted()
    fold = ms.fold_of_trials(trial, 150, 5)
    sc = ms.t4_scores(X, Y, trial, k, word, fold, "cpu")
    m = np.nanmean(sc["map"], 1)
    assert m[:2].max() < 0.56 and m[2:].min() > 0.9  # position alone gives nothing: candidates share the word index
    assert np.nanmean(sc["shuf"], 1).max() < 0.58
    assert np.nanmean(sc["top1_map"], 1)[2:].min() > 0.5 > np.nanmean(sc["top1_map"], 1)[:2].max() + 0.4
    assert np.nanmean(sc["top1_nomap"], 1).max() < 0.1
    assert np.nanmean(sc["nomap"], 1).max() < 0.6  # the planted code sits in other coordinates on the two sides
    assert np.nanmean(sc["map_prev"], 1).max() < 0.58 and np.nanmean(sc["map_next"], 1).max() < 0.58
    uniq = np.unique(trial)
    draws = ms.boot_draws(len(uniq), 200)
    base = ms.t4_scores(np.where(np.arange(4)[None, :, None] >= 2, X[:, :1], X), Y, trial, k, word, fold, "cpu")
    res, meet = ms.t4_summary({"tuned": sc, "base": base}, trial, draws, uniq)
    assert res["best_point"] in (4, 6) and res["T4a"][1] > 0.3
    assert res["meeting_point"][0] == 4.0 and (meet == 4.0).all()
    assert res["T4c"][1] > 0.3  # the "base" copy has no code on the span side
    assert abs(res["T4d"]["rank_accuracy"][0] - 0.5) < 0.1
    assert res["n_new_tuned"] == 0  # 60 types over 750 words: none is new


def test_t4_new_words_and_same_coordinates():
    X, Y, trial, k, word = planted(n_types=2000)  # most held-out types are unseen by the map
    fold = ms.fold_of_trials(trial, 150, 5)
    sc = ms.t4_scores(X, Y, trial, k, word, fold, "cpu")
    assert sc["new"].mean() > 0.5
    assert np.nanmean(sc["map"][3][sc["new"]]) > 0.85  # a linear code generalises to new types
    same = ms.t4_scores(Y, Y + 0, trial, k, word, fold, "cpu")  # identical coordinates: no map needed
    assert np.nanmean(same["nomap"], 1).min() > 0.95


def test_meeting_point_rule():
    c = np.array([[0.5, 0.52, 0.6, 0.7, 0.7], [0.5, 0.5, 0.5, 0.5, 0.5], [0.8, 0.6, 0.6, 0.6, 0.6]])
    out = ms.meeting_point(c[:, :4])  # half of the maximum above chance: 0.6 at layer 4; flat = none; first point
    assert out[0] == 4.0 and np.isnan(out[1]) and out[2] == 0.0


def t6_data(state_effect, seed=0, n_trials=200, d=24):
    rng = np.random.default_rng(seed)
    trial = np.repeat(np.arange(n_trials), 5)
    N = len(trial)
    Bm = rng.standard_normal((N, len(ms.BASE_FEATURES)))
    direction = rng.standard_normal(d)
    direction /= np.linalg.norm(direction)
    s = rng.standard_normal(N)
    pred = rng.standard_normal((N, 4, d))
    pred[:, 2] += 3 * s[:, None] * direction  # the grounding signal lives at point index 2
    y = 1.5 * Bm[:, 0] + 0.5 * Bm[:, 1] ** 2 + state_effect * s + 0.5 * rng.standard_normal(N)
    return pred.astype(np.float16), Bm, y, trial, s


def test_t6_gain_only_when_the_state_carries_more_than_the_baseline():
    for effect, lo, hi in ((2.0, 0.3, 1.0), (0.0, -0.05, 0.03)):
        pred, Bm, y, trial, s = t6_data(effect)
        fold = ms.fold_of_trials(trial, 200, 5)
        fit = ms.t6_fit(pred, Bm, y, trial, fold, "cpu", pred, trial, fold)
        gain = ms.r2(y, fit["ybp"]) - ms.r2(y, fit["yb"])
        assert lo < gain < hi, (effect, gain)
        if effect:
            assert all(p["point"] == ms.POINTS[2] for p in fit["picked"])
            assert np.corrcoef(fit["g"], s)[0, 1] > 0.9 and np.corrcoef(fit["g_h"], s)[0, 1] > 0.9
            assert np.argmax([ms.r2(y, fit["state_only"][p]) for p in range(4)]) == 2
            uniq = np.unique(trial)
            d = ms.r2_boot(y, fit["ybp"], trial, uniq, ms.boot_draws(len(uniq), 200))
            assert abs(np.median(d) - ms.r2(y, fit["ybp"])) < 0.05


def test_detector_gain_and_auroc():
    assert ms.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    rng = np.random.default_rng(0)
    trial = np.repeat(np.arange(150), 4)
    g = rng.standard_normal(600)
    Xa = rng.standard_normal((600, 3))
    label = (Xa[:, 0] + 2 * g + rng.standard_normal(600) > 0).astype(float)
    fold = ms.fold_of_trials(trial, 150, 5)
    out = ms.detector(Xa, np.column_stack([Xa, g]), label, trial, fold, 100)
    assert out["auroc_baseline"] < 0.75 < out["auroc_with_direction"] and out["gain"][1] > 0.05
    none = ms.detector(Xa, np.column_stack([Xa, rng.standard_normal(600)]), label, trial, fold, 100)
    assert abs(none["gain"][0]) < 0.03
    flat = ms.detector(Xa, np.column_stack([Xa, g]), np.zeros(600), trial, fold, 10)  # nothing to detect
    assert flat["n_positive"] == 0 and np.isnan(flat["gain"][0])


def test_alignment_marks_wrong_words_and_helpers():
    assert ms.align_wrong("I like the red car.", ["I", "like", "a", "red", "car"]).tolist() == [0, 0, 1, 0, 0]
    assert ms.align_wrong("the red car", ["the", "big", "red", "car"]).tolist() == [0, 1, 0, 0]  # insertion
    assert ms.align_wrong("the red car", ["the", "car"]).tolist() == [0, 0]  # a deletion marks no decoded word
    out = ms.align_wrong("yes", ["...", "yes"])
    assert np.isnan(out[0]) and out[1] == 0
    f = ms.fold_of_trials([0, 0, 5, 9], 10, 5)
    assert f[0] == f[1] and set(ms.fold_of_trials(np.arange(10), 10, 5).tolist()) == set(range(5))
    S, C = ms.cluster_sums(np.array([[1.0, np.nan, 3.0], [1.0, 1.0, 1.0]]), np.array([4, 4, 7]), np.array([4, 7]))
    assert S.tolist() == [[1.0, 3.0], [2.0, 1.0]] and C.tolist() == [[1.0, 1.0], [2.0, 1.0]]
    X = torch.randn(50, 3, dtype=torch.float64)
    W = ms.ridge(X, X @ torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64) + 4, torch.tensor([0.0, 0.0, 0.0]))
    assert torch.allclose(W, torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64), atol=1e-6)
