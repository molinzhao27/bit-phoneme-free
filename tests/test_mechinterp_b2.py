import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
b2 = pytest.importorskip("mechinterp_b2")


def test_word_phonemes_are_disjoint_and_known():
    from bit_experiments import mechinterp_part1 as p1
    allp = [p for w in b2.WORDS.values() for p in w]
    assert len(allp) == len(set(allp)) and set(allp) <= set(p1.PHONEMES)


def test_word_scores_pick_the_planted_word():
    rng = np.random.default_rng(0)
    pi = b2.phoneme_index()
    n = 70
    truth = np.arange(n) % 7
    post = rng.dirichlet(np.ones(39) * 5, n)
    for i, t in enumerate(truth):
        for p in b2.WORDS[b2.WORD_LIST[t]]:
            post[i, pi[p]] *= 3.0                     # the cued word's phonemes get more mass
    post /= post.sum(1, keepdims=True)
    sc = b2.word_scores(post, np.zeros(n, int))
    res = b2.m1(sc, truth, 0)
    assert res["acc"] == 1.0 and res["perm_p"] < 0.01
    flat = b2.word_scores(rng.dirichlet(np.ones(39) * 5, n), np.zeros(n, int))
    assert b2.m1(flat, truth, 0)["acc"] < 0.4


def test_frames_of_keeps_patches_inside_the_window():
    r = {"lo": 50, "hi": 201}
    fr = b2.frames_of(r, 41)
    assert fr[0] == 10 and fr[-1] == 39                # patches [50, 55) .. [195, 200)
