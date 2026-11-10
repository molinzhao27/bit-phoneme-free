import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
b1 = pytest.importorskip("mechinterp_b1_transplant")


def test_paste_replaces_only_the_span_and_channels():
    S, D = np.zeros((40, 6)), np.arange(50 * 6, dtype=float).reshape(50, 6)
    out = b1.paste(S, 2, 4, D, 5, np.array([1, 3]))
    assert np.array_equal(out[10:20, [1, 3]], D[25:35, [1, 3]])
    out[10:20, [1, 3]] = 0
    assert not out.any() and not S.any()           # nothing else changed, recipient untouched
    short = b1.paste(np.zeros((12, 6)), 2, 4, D, 5, np.array([0]))  # span runs past the recipient's end
    assert np.array_equal(short[10:12, 0], D[25:27, 0])


def test_array_channels_cover_all_features_once():
    ch = b1.array_channels()
    assert sorted(np.concatenate([ch[a] for a in b1.CONDS[:4]]).tolist()) == list(range(512))
    assert all(len(ch[a]) == 128 for a in b1.CONDS[:4])


def test_transfers_layout():
    n = len(b1.CONDS)
    orig = np.zeros(1 + 2 * n)
    sub = np.concatenate([[0.0], np.arange(1, n + 1) * 2.0, np.arange(1, n + 1) * 0.5])
    T = b1.transfers([{"orig": orig.tolist(), "sub": sub.tolist()}])
    for i, c in enumerate(b1.CONDS):
        assert T[c][0] == pytest.approx((i + 1) * 1.5)
