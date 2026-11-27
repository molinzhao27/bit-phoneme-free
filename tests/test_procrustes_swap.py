"""Unit tests for closed-form Plato's Key (Procrustes) maps in scripts/procrustes_swap.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("procrustes_swap", ROOT / "scripts" / "procrustes_swap.py")
ps = importlib.util.module_from_spec(_spec)
sys.modules["procrustes_swap"] = ps
_spec.loader.exec_module(ps)


def _random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q


def test_procrustes_recovers_exact_rotation_scale_and_shift():
    rng = np.random.default_rng(7)
    n, d = 400, 32
    X = rng.standard_normal((n, d)) + rng.uniform(-2, 2, size=(1, d))
    R_true = _random_orthogonal(d, rng)
    s_true = 2.75
    shift_true = rng.uniform(-3, 3, size=(1, d))
    Y = s_true * (X - X.mean(0, keepdims=True)) @ R_true + shift_true

    amap = ps.fit_map(X[:300], Y[:300], "procrustes")
    ev = ps.eval_frame_fit(amap, X[300:], Y[300:])

    assert abs(amap.meta["scale"] - s_true) < 1e-6
    assert ev["r2"] > 0.999999
    assert ev["cos_centered"] > 0.999999
    assert abs(ev["norm_ratio"] - 1.0) < 1e-6
    # Verify orthogonality of R = A / s
    R_hat = amap.A / amap.meta["scale"]
    assert np.allclose(R_hat.T @ R_hat, np.eye(d), atol=1e-6)


def test_mean_scale_fails_pure_rotation_while_procrustes_and_ridge_succeed():
    rng = np.random.default_rng(11)
    n, d = 500, 24
    X = rng.standard_normal((n, d))
    R_true = _random_orthogonal(d, rng)
    Y = 1.5 * (X @ R_true) + 0.1 * rng.standard_normal((n, d))

    m_raw = ps.eval_frame_fit(ps.fit_map(X[:350], Y[:350], "raw"), X[350:], Y[350:])
    m_ms = ps.eval_frame_fit(ps.fit_map(X[:350], Y[:350], "mean_scale"), X[350:], Y[350:])
    m_pr = ps.eval_frame_fit(ps.fit_map(X[:350], Y[:350], "procrustes"), X[350:], Y[350:])
    m_rg = ps.eval_frame_fit(ps.fit_map(X[:350], Y[:350], "ridge"), X[350:], Y[350:])

    assert m_raw["r2"] < 0.2
    assert m_ms["r2"] < 0.2
    assert m_pr["r2"] > 0.98
    assert m_rg["r2"] > 0.98
