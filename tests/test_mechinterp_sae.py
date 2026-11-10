import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
sae = pytest.importorskip("mechinterp_sae")


def test_auc_many_matches_pairwise():
    rng = np.random.default_rng(0)
    a = np.where(rng.random(400) < 0.7, 0.0, rng.random(400))       # sparse, with ties at 0
    m = np.stack([rng.random(400) < 0.3, a > 0.5], 1).astype(float)
    got = sae.auc_many(a, m)
    for c in range(2):
        pos, neg = a[m[:, c] > 0], a[m[:, c] == 0]
        want = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        assert np.isclose(got[c], want)
    assert got[1] == 1.0


def test_eta2_spearman_onsets_categorise():
    g = np.repeat(np.arange(10), 50)
    a = g.astype(float) + np.random.default_rng(1).normal(0, 0.01, 500)
    assert sae.eta2(a, g) > 0.99 and sae.eta2(np.random.default_rng(2).normal(size=500), g) < 0.1
    assert np.isclose(sae.spearman(np.arange(20.0), np.arange(20.0) ** 3), 1.0)
    word = np.array([-1, 0, 0, 1, 1, -1, 0, 0, 0])
    trial = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    assert sae.onsets(word, trial).tolist() == [False, True, False, True, False, False, True, False, False]
    base = {"phonetic_auc": 0.5, "onset_auc": 0.5, "eta_day": 0.0, "rho_time": 0.0, "eta_trial": 0.0}
    assert sae.categorise(base) == "unlabelled"
    assert sae.categorise(base | {"eta_trial": 0.6}) == "trial"
    assert sae.categorise(base | {"eta_trial": 0.6, "rho_time": -0.4}) == "time"
    assert sae.categorise(base | {"eta_trial": 0.6, "phonetic_auc": 0.9}) == "phonetic"


def test_articulatory_members_cover_every_phoneme():
    y = np.arange(40)
    M, names = sae.articulatory_members(y)
    assert M.shape == (40, len(names)) and np.allclose(M[:, :40], np.eye(40))
    # every phoneme is a consonant or a vowel; SIL (39) is neither
    ci, vi = names.index("consonant"), names.index("vowel")
    assert (M[:39, ci] + M[:39, vi] == 1).all() and M[39, 40:].sum() == 0


def test_topk_sae_recovers_sparse_dictionary():
    rng = np.random.default_rng(0)
    d, m_true, n = 16, 24, 20000
    D = rng.standard_normal((m_true, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Z = np.zeros((n, m_true))
    for i in range(n):
        Z[i, rng.choice(m_true, 2, replace=False)] = rng.uniform(1, 3, 2)
    X = (Z @ D).astype(np.float32)
    mu, sc = sae.standardiser(X)
    Xs = (X - mu) / sc
    assert np.isclose((Xs ** 2).sum(1).mean(), d, rtol=1e-3)
    rules = dict(sae.RULES, m=48, k=4, k_aux=8, batch=512, epochs=8, lr=3e-3)
    model, _ = sae.train_sae(Xs, 0, "cpu", rules, log=lambda s: None)
    V, I, fve = sae.encode_all(model, Xs, "cpu")
    assert fve > 0.9 and V.shape == (n, 4)
    a = sae.dense_column(V, I, int(I[0, 0]))
    assert a.shape == (n,) and a[0] == V[0, 0]


def test_best_match_and_shares():
    rng = np.random.default_rng(3)
    A = np.abs(rng.standard_normal((500, 6)))
    assert np.isclose(sae.best_match(A, A[:, ::-1]), 1.0)
    assert sae.best_match(A, np.abs(rng.standard_normal((500, 6)))) < 0.3
    feats = [{"weight": 3.0, "category": "phonetic"}, {"weight": 1.0, "category": "trial"}]
    sh = sae.shares(feats)
    assert np.isclose(sh["phonetic"], 0.75) and np.isclose(sh["trial"], 0.25) and sh["unlabelled"] == 0
