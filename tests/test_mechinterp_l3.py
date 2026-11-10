import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
l3 = pytest.importorskip("mechinterp_l3_subspace")


def planted(n=6000, d=24, k=5, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, k, n)
    means = rng.standard_normal((k, d)) * 2
    mix = rng.standard_normal((d, d)) * 0.3 + np.eye(d)
    H = means[Y] + rng.standard_normal((n, d)) @ mix
    return H, Y, k


def test_leace_guard_and_complement():
    H, Y, k = planted()
    m = l3.fit_maps(H, Y, n_classes=k)
    assert m["rank"] == k - 1
    assert l3.guard_error(H, Y, m["A"], m["b"]) < 1e-8
    # before erasure the class means differ a lot
    assert l3.guard_error(H, Y, np.eye(H.shape[1]), np.zeros(H.shape[1])) > 0.5
    # phon and rest split any difference exactly; phon is idempotent (an oblique projection)
    rng = np.random.default_rng(1)
    hr, hd = rng.standard_normal((7, H.shape[1])), rng.standard_normal((7, H.shape[1]))
    full = l3.span_condition(hr, hd, None)
    ph, re = l3.span_condition(hr, hd, m["phon"]), l3.span_condition(hr, hd, m["rest"])
    assert np.allclose((ph - hr) + (re - hr), full - hr)
    assert np.allclose(m["phon"] @ m["phon"], m["phon"], atol=1e-8)
    # the pc map is the orthogonal projection onto r directions
    assert np.allclose(m["pc"] @ m["pc"], m["pc"], atol=1e-10) and np.isclose(np.trace(m["pc"]), k - 1)


def test_random_bank_and_moved_share():
    bank = l3.random_bank(16, 3, 4, 0)
    assert len(bank) == 4
    for P in bank:
        assert np.allclose(P @ P, P, atol=1e-10) and np.isclose(np.trace(P), 3) and np.allclose(P, P.T)
    assert not np.allclose(bank[0], bank[1])
    assert np.allclose(l3.random_bank(16, 3, 4, 0)[2], bank[2])
    rng = np.random.default_rng(2)
    hr, hd = rng.standard_normal((5, 16)), rng.standard_normal((5, 16))
    assert l3.moved_share(hr, hd, None) == 1.0
    assert np.isclose(l3.moved_share(hr, hd, np.eye(16)), 1.0)
    assert 0 < l3.moved_share(hr, hd, bank[0]) < 1


def test_paired_share_diff():
    rng = np.random.default_rng(3)
    n = 60
    full_a, full_b = rng.uniform(5, 15, n), rng.uniform(5, 15, n)
    r = l3.paired_share_diff(0.6 * full_a, full_a, 0.3 * full_b, full_b, 500, 0)
    assert np.isclose(r["mean"], 0.3) and r["lo"] > 0.25 and r["hi"] < 0.35
    r0 = l3.paired_share_diff(0.5 * full_a + rng.normal(0, 1, n), full_a, 0.5 * full_b + rng.normal(0, 1, n), full_b,
                              500, 0)
    assert r0["lo"] < 0 < r0["hi"]


def test_transfers_layout():
    n = len(l3.CONDS)
    # clean row 0, then d rows per condition, then w rows; sub - orig per row is the log-odds of d over the original
    orig = [0.0] + [0.0] * (2 * n)
    sub = [0.0] + [float(i + 1) for i in range(n)] + [0.5] * n
    T = l3.transfers([{"orig": orig, "sub": sub}])
    for i, c in enumerate(l3.CONDS):
        assert np.isclose(T[c][0], i + 1 - 0.5)
