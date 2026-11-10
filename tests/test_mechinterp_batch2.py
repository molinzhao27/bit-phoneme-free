import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
b2 = pytest.importorskip("mechinterp_llm_batch2")

P = b2.POINTS


def _pairs(curves, n_trials=6, per_trial=3, t0=10.0, noise=0.0, seed=0):
    """Pairs whose transfer per condition is t0 * curve (row 0 = clean, transfer 0)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for t in range(n_trials):
        for _ in range(per_trial):
            s = {}
            for c in b2.CONDS:
                tr = np.concatenate([[0.0], t0 * np.asarray(curves[c]) + noise * rng.standard_normal(len(P))])
                base = rng.standard_normal(len(P) + 1)
                s[f"{c}|diff|orig"] = (-base).tolist()
                s[f"{c}|diff|sub"] = (tr - base + 1.0).tolist()   # LO_d = tr + 1
                s[f"{c}|third|orig"] = np.zeros(len(P) + 1).tolist()
                s[f"{c}|third|sub"] = np.ones(len(P) + 1).tolist()  # LO_w = 1
            pairs.append({"trial": t, "scores": s})
    return pairs


def _curves(text, spread):
    """S falls as the information leaves the span; restore curves from the text-side and spread shares."""
    text, spread = np.asarray(text), np.asarray(spread)
    span = 1 - text - spread
    return {"S": span, "R_all": text, "R_span": text + spread, "R_other": text + span}


def test_patch_analysis_recovers_planted_curves():
    x = np.linspace(0, 1, len(P))
    text = np.clip((x - 0.3) * 2, 0, 1)          # reaches 0.5 between the points 14 and 16
    spread = 0.2 * np.sin(np.pi * x)             # zero at both ends
    res = b2.analyse_patch(_pairs(_curves(text, spread)))
    assert res["T0"]["mean"] == pytest.approx(10.0)
    assert res["checks_pass"]
    assert res["readout_layer"] == P[int(np.argmax(text >= 0.5))]
    assert res["readout_ci"][0] == res["readout_ci"][1] == res["readout_layer"]
    ii = b2.INTERIOR
    assert res["spread_interior"]["mean"] == pytest.approx(spread[ii].mean())
    assert res["text_interior"]["mean"] == pytest.approx(text[ii].mean())
    assert res["additivity_interior"] == pytest.approx(1.0)


def test_patch_checks_fail_when_restoring_at_the_input_does_not_undo():
    x = np.linspace(0, 1, len(P))
    c = _curves(np.clip((x - 0.3) * 2, 0, 1), 0 * x)
    c["R_all"] = c["R_all"] + 0.1                # restore-all at layer 0 leaves 1 nat of transfer
    assert not b2.analyse_patch(_pairs(c))["checks_pass"]


def test_neighbour_analysis_and_pair_rule():
    recs = []
    rng = np.random.default_rng(0)
    for t in range(20):
        for k in range(4):
            have = {key: True for key in b2.N_ROWS}
            if k == 0:
                have.update(prev=False, prev_same=False, prev_diff=False)
            vals = {"clean": 0.0, "own": 1.0 + 0.1 * rng.standard_normal(), "prev": 0.3, "prev_same": 0.0 + 0.05 * rng.standard_normal(),
                    "prev_diff": 0.5 + 0.05 * rng.standard_normal(), "next": -0.1, "next_same": 0.0, "next_diff": 0.1}
            recs.append({"trial": t, "k": k, "have": have,
                         "tf": {key: (v if have[key] else None) for key, v in vals.items()}})
    out = b2.analyse_neighbour(recs, "tf")
    assert out["prev"]["n"] == 60
    assert not out["N1_pass"] and out["N2_pass"]   # an anchor, not carried information
    d = b2.pair_rule({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 0.0, "b": 0.5, "c": 1.0}, 0)
    assert d["mean"] == pytest.approx(1.5) and d["lo"] > 0
    assert b2.pair_verdict([d, d, d])
    assert not b2.pair_verdict([d, d, {**d, "mean": -1.0}])
