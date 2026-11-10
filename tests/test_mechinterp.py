import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bit_experiments import mechinterp as mi  # noqa: E402

SIL = mi.SIL


def test_word_frames_skip_sil_and_unlabelled():
    phonemes = [5, 6, SIL, 7, SIL]                    # two words
    tokens = [-1, 0, 0, 1, 2, 2, 3, 4, -1]            # frame -> label position
    frames = mi.word_frames(tokens, phonemes)
    assert mi.n_words_of(phonemes) == 2
    assert [f.tolist() for f in frames] == [[1, 2, 3], [6]]
    assert mi.word_of_label(phonemes).tolist() == [0, 0, 0, 1, 1]


def test_token_words_uses_first_non_space_character():
    text = "the cat sat"
    offsets = [(0, 3), (3, 7), (7, 9), (9, 11), (11, 11)]   # 'the', ' cat', ' s', 'at', EOS
    assert mi.token_words(offsets, text).tolist() == [0, 1, 2, 2, -1]


def _blocks(k=3, size=10):
    return [np.arange(i * size, (i + 1) * size) for i in range(k)]


def test_specificity_time_locked_beats_its_null():
    frames = _blocks()
    ev = np.zeros((3, 30))
    for k, f in enumerate(frames):
        ev[k, f] = 1.0
    true, null = mi.with_null(mi.specificity, ev, frames, 0, np.random.default_rng(0))
    assert true == pytest.approx(1.0)
    assert null == pytest.approx(0.0)


@pytest.mark.parametrize("kind", ["constant_per_word", "all_from_first_word"])
def test_specificity_null_cases_give_zero_excess(kind):
    frames = _blocks()
    ev = np.zeros((3, 30))
    if kind == "constant_per_word":
        ev += np.array([[0.2], [1.5], [-0.7]])
    else:  # every word's evidence comes from word 0's frames (a prior-like, not time-locked, reading)
        ev[:, frames[0]] = 1.0
    true, null = mi.with_null(mi.specificity, ev, frames, 0, np.random.default_rng(0))
    assert true - null == pytest.approx(0.0, abs=1e-12)


def test_peak_hit_rate_and_null():
    frames = _blocks()
    ev = np.full((3, 30), np.nan)
    ev[:, 1:29] = 0.0
    for k, f in enumerate(frames):
        ev[k, f[5]] = 2.0
    true, null = mi.with_null(lambda e, fr: mi.peak_hit_rate(e, fr, dilate=0), ev, frames, 0,
                              np.random.default_rng(0))
    assert true == 1.0
    assert null == pytest.approx(1 / 3)


def test_large_k_uses_seeded_sample():
    perms = mi.permutations(8, 50, np.random.default_rng(1))
    assert len(perms) == 50 and all(sorted(p) == list(range(8)) for p in perms)
    assert perms == mi.permutations(8, 50, np.random.default_rng(1))


def test_zscore_rows_and_bootstrap():
    z = mi.zscore_rows(np.array([[1.0, 1.0, np.nan], [0.0, 2.0, 4.0]]))
    assert np.allclose(z[0, :2], 0) and np.isnan(z[0, 2])
    assert np.isclose(np.nanmean(z[1]), 0) and np.isclose(np.nanstd(z[1]), 1)
    b = mi.bootstrap_mean([0.5] * 10 + [np.nan], 200, 0)
    assert b == {"mean": 0.5, "lo": 0.5, "hi": 0.5, "n": 10}


def test_centroid_lag():
    frames = [np.arange(10, 20)]
    ev = np.zeros((1, 40))
    ev[0, 20:30] = 1.0          # evidence 10 frames after the word's own frames
    assert mi.centroid_lag(ev, frames) == [pytest.approx(10.0)]


def test_rows_and_offset():
    frames = _blocks()
    ev = np.zeros((3, 30))
    ev[0, frames[1]] = 1.0          # word 0's evidence sits on word 1's frames (reads one word ahead)
    ev[1, frames[2]] = 1.0
    true0, null0 = mi.with_null(mi.specificity, ev, frames, 0, np.random.default_rng(0), rows=[0, 1])
    true1, null1 = mi.with_null(mi.specificity, ev, frames, 0, np.random.default_rng(0), rows=[0, 1], offset=1)
    assert true0 == pytest.approx(-0.5) and true1 == pytest.approx(1.0)
    assert null1 == pytest.approx(0.0)
    assert mi.peak_hit_rate(ev, frames, 0, rows=[2]) == 0.0   # an all-zero row 'peaks' at frame 0: score affected words


def test_own_mean_and_cluster_bootstrap():
    frames = _blocks(2, 5)
    ev = np.zeros((2, 10))
    ev[0, :5] = 1.0
    assert mi.own_mean(ev, frames) == pytest.approx(0.5)
    b = mi.bootstrap_cluster([1.0, 1.0, 3.0], ["a", "a", "b"], 500, 0)
    assert b["mean"] == pytest.approx(5 / 3) and b["clusters"] == 2 and b["lo"] >= 1.0 and b["hi"] <= 3.0


def test_pick_donors_matches_strings_and_lengths():
    f = lambda a, b: np.arange(a, b)
    words = [[("water", f(0, 10)), ("the", f(12, 14))],
             [("water", f(3, 12)), ("table", f(20, 30))],
             [("chair", f(0, 11)), ("a", f(15, 16)), ("chair", f(20, 29))]]
    d = mi.pick_donors(words, 0, 0, np.random.default_rng(0))
    assert d["same"] == (1, 0)
    assert words[d["diff"][0]][d["diff"][1]][0] in {"table", "chair"}
    assert d["third"] is not None
    assert words[d["third"][0]][d["third"][1]][0] not in {"water", words[d["diff"][0]][d["diff"][1]][0]}
    assert mi.pick_donors(words, 0, 1, np.random.default_rng(0))["same"] is None


def test_pick_donors_exact_length():
    f = lambda a, b: np.arange(a, b)
    words = [[("water", f(0, 10))],
             [("water", f(3, 12)), ("table", f(20, 30)), ("chair", f(40, 49))],
             [("water", f(5, 15)), ("stone", f(0, 10)), ("lamp", f(0, 11))]]
    for s in range(20):
        d = mi.pick_donors(words, 0, 0, np.random.default_rng(s), len_tol=0.0, same_len_tol=0.0)
        assert d["same"] == (2, 0)                        # the 9-frame "water" is excluded
        assert {d["diff"], d["third"]} == {(1, 1), (2, 1)}  # exactly 10 frames; 9 and 11 are out


def test_window_means_matches_brute_force():
    rng = np.random.default_rng(0)
    bins = rng.standard_normal((40, 3))
    starts = np.array([0, 7, 35])
    out = mi.window_means(bins, starts, 5)
    assert np.allclose(out, np.stack([bins[s:s + 5].mean(0) for s in starts]))
    with pytest.raises(ValueError):
        mi.window_means(bins, np.array([36]), 5)


def test_halfmax_centroid():
    lags = np.arange(-10, 11)
    bump = np.exp(-0.5 * ((lags - 3) / 2.0) ** 2)
    assert mi.halfmax_centroid(bump, lags) == pytest.approx(3.0, abs=1e-9)
    assert mi.halfmax_centroid(bump + 0.2 * (lags == -10), lags) == pytest.approx(3.0, abs=1e-9)  # a low tail doesn't count
    assert np.isnan(mi.halfmax_centroid(-bump, lags))
