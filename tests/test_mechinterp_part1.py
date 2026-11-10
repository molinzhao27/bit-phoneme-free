"""Planted-data checks for the Part I statistics (src/bit_experiments/mechinterp_part1.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bit_experiments import mechinterp_part1 as m  # noqa: E402

torch.set_num_threads(2)
K = m.N_PHON


# ---------------------------------------------------------------- table and RDMs

def test_articulatory_table_covers_inventory_and_is_a_distance():
    A = m.articulatory_rdm()
    assert A.shape == (K, K) and np.allclose(A, A.T) and np.all(np.diag(A) == 0)
    off = A[~np.eye(K, dtype=bool)]
    assert off.min() > 0 and off.max() <= 1
    i = m.PHONEMES.index
    assert A[i("P"), i("B")] == A[i("P"), i("K")] < A[i("P"), i("M")] < A[i("P"), i("Z")]   # one, two, three features
    assert A[i("S"), i("SH")] < A[i("S"), i("F")]                              # same articulator (coronal)
    assert A[i("IY"), i("IH")] < A[i("IY"), i("AA")]
    assert A[i("P"), i("AA")] == 1.0
    assert m.is_vowel().sum() == 15


def test_holm_matches_hand_computation():
    assert np.allclose(m.holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])


def test_partial_spearman_removes_a_shared_nuisance():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x, y = z + 0.1 * rng.normal(size=500), z + 0.1 * rng.normal(size=500)
    rxy, rxz, ryz = m.pearson(x, y), m.pearson(x, z), m.pearson(y, z)
    assert rxy > 0.9 and abs(m.partial_r(rxy, rxz, ryz)) < 0.15


# ---------------------------------------------------------------- planted RSA

def _planted_frames(organised: bool, n_trials=120, per=40, d=24, seed=0):
    """Frames whose class means are an MDS embedding of the articulatory RDM (organised) or of a label-shuffled
    copy (not organised), plus noise; returns X, y, trial."""
    rng = np.random.default_rng(seed)
    A = m.articulatory_rdm()
    if not organised:
        p = rng.permutation(K)
        A = A[p][:, p]
    J = np.eye(K) - 1 / K
    B = -0.5 * J @ (A ** 2) @ J
    ev, V = np.linalg.eigh(B)
    emb = V[:, ::-1][:, :d] * np.sqrt(np.clip(ev[::-1][:d], 0, None))
    emb = emb @ rng.normal(size=(d, d))           # arbitrary linear mixing
    y = rng.integers(0, K, n_trials * per)
    trial = np.repeat(np.arange(n_trials), per)
    X = emb[y] + 0.5 * rng.normal(size=(len(y), d)) + 0.3 * rng.normal(size=(n_trials, d))[trial]
    return X, y, trial


@pytest.mark.parametrize("organised", [True, False])
def test_rsa_detects_planted_articulatory_layout(organised):
    X, y, trial = _planted_frames(organised)
    S, C = m.class_sums(X, y, trial, 120)
    rdm = m.corr_rdm(S.sum(0) / C.sum(0)[:, None])
    freq = m.frequency_rdm(np.bincount(y, minlength=K))
    perms = m.permutations(999, K, 1)
    res = m.rsa(rdm, m.articulatory_rdm(), freq, perms)
    counts = m.bootstrap_counts(120, 100, 2)
    rb, prb = m.boot_rsa(S, C, counts, m.articulatory_rdm(), freq)
    if organised:
        assert res["r"] > 0.5 and res["p_mantel"] < 0.01 and m.ci(rb)[0] > 0.3
        assert res["r_partial"] > 0.4 and res["p_partial"] < 0.01
    else:
        assert abs(res["r"]) < 0.15 and res["p_mantel"] > 0.01
        lo, hi = m.ci(rb)
        assert lo < 0.2 and hi > -0.2


def test_within_class_mask_uses_only_those_pairs():
    X, y, trial = _planted_frames(True)
    S, C = m.class_sums(X, y, trial, 120)
    rdm = m.corr_rdm(S.sum(0) / C.sum(0)[:, None])
    v = m.is_vowel()
    mask = (v[:, None] & v[None, :])
    res = m.rsa(rdm, m.articulatory_rdm(), m.frequency_rdm(np.bincount(y, minlength=K)), m.permutations(499, K, 1),
                mask=mask)
    assert res["r"] > 0.3


# ---------------------------------------------------------------- probes

def test_cv_probe_finds_planted_classes_and_not_noise():
    rng = np.random.default_rng(0)
    n_trials, per, k = 60, 30, 5
    trial = np.repeat(np.arange(n_trials), per)
    y = rng.integers(0, k, len(trial))
    means = rng.normal(size=(k, 8)) * 1.5
    folds = m.trial_folds(n_trials, 5, 0)
    counts = m.bootstrap_counts(n_trials, 200, 1)
    for signal in (True, False):
        X = (means[y] if signal else 0) + rng.normal(size=(len(y), 8))
        res = m.cv_probe(X, y, trial, folds, k, 10)
        s = m.probe_summary(res, y, trial, n_trials, counts)
        if signal:
            assert s["acc"] > 0.6 and s["bits_ci"][0] > 0.5
        else:
            assert s["bits"] < 0.02 and s["bits_ci"][0] < 0


def test_neighbours_skip_sil():
    S = m.SIL_ID
    seq = [5, S, 6, 7, S]
    assert m.neighbour_classes(seq, 1).tolist() == [5, 5, 6, -1, -1]
    assert m.neighbour_classes(seq, -1).tolist() == [-1, 4, 4, 5, 6]
    assert m.neighbour_classes(seq, 2).tolist() == [6, 6, -1, -1, -1]


def test_interior_excludes_boundaries_and_sil():
    y = np.array([3, 3, 3, 3, 39, 39, 39, 4, 4, 5, 5, 5])
    token = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    trial = np.zeros(12, int)
    assert np.flatnonzero(m.interior_speech(y, trial, token)).tolist() == [1, 2, 10]


def _coarticulation_data(planted: bool, n_trials=150, seed=0):
    """Random phoneme sequences; each phoneme lasts 4 frames. Features code the current phoneme, plus (planted)
    a noisy code of the next phoneme; the next phoneme also depends on the current one (a bigram), so the
    baseline is informative in both cases."""
    rng = np.random.default_rng(seed)
    k = 8
    trans = rng.dirichlet(np.full(k, 0.3), size=k)   # strong bigram structure
    emb_cur, emb_next = rng.normal(size=(k, 10)), rng.normal(size=(k, 10))
    Xs, ys, nxt, trials = [], [], [], []
    for t in range(n_trials):
        seq = [rng.integers(k)]
        for _ in range(9):
            seq.append(rng.choice(k, p=trans[seq[-1]]))
        for j in range(len(seq) - 1):
            for _ in range(4):
                x = emb_cur[seq[j]] + rng.normal(size=10)
                if planted:
                    x = x + 0.8 * emb_next[seq[j + 1]]
                Xs.append(x), ys.append(seq[j]), nxt.append(seq[j + 1]), trials.append(t)
    return np.array(Xs), np.array(ys), np.array(nxt), np.array(trials), k


@pytest.mark.parametrize("planted", [True, False])
def test_coarticulation_gain_beyond_bigram(planted):
    X, y, nxt, trial, k = _coarticulation_data(planted)
    folds = m.trial_folds(150, 5, 0)
    counts = m.bootstrap_counts(150, 200, 1)
    # one-hot of the current label must cover the class count used by the module (39); classes here are < k
    res = m.cv_probe(X, nxt, trial, folds, m.N_PHON, 20, base=y)
    gain = m.per_trial_sums((res["ll"] - res["ll_base"]) / m.LN2, trial, 150)
    n = m.per_trial_sums(np.ones(len(y)), trial, 150)
    bigram = (res["ll_base"] - res["ll_prior"]).mean() / m.LN2
    lo, hi = m.ci(m.boot_ratio(counts, gain, n))
    assert bigram > 0.5                       # the baseline uses the current label
    if planted:
        assert lo > 0.1
        assert max(res["lam"]) < 10          # the nested path isn't stuck at the strongest penalty
    else:
        assert lo <= 0 and gain.sum() / n.sum() < 0.03


def test_bias_corrected_interval_recentres_a_shifted_bootstrap():
    rng = np.random.default_rng(0)
    rep = rng.normal(0.4, 0.05, 4000)              # replicates biased 0.1 below the point estimate
    lo, hi = m.ci(rep)
    assert hi < 0.5                                # the percentile interval misses the point
    blo, bhi = m.ci_bc(rep, 0.5)
    assert blo > lo + 0.05 and bhi > hi             # moved up towards the point
    centred = rng.normal(0.5, 0.05, 4000)
    assert np.allclose(m.ci_bc(centred, 0.5), m.ci(centred), atol=0.01)


def test_full_grid_search_when_patience_covers_the_grid():
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.normal(size=(300, 4)).astype(np.float32))
    y = torch.from_numpy(rng.integers(0, 3, 300))
    inner = np.zeros(300, bool)
    inner[:60] = True
    _, _, losses = m.select_and_fit(X, y, inner, 3, lambda lam: torch.full((4,), lam), None,
                                    patience=len(m.LAMBDAS))
    assert len(losses) == len(m.LAMBDAS)
