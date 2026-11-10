"""Linguistic classifiers (docs/LINGUISTIC_CLASSIFIERS.md), CPU, numpy only.

- Labels on the real configs/linguistic_classifiers.yaml rules: questions vs clauses and imperatives, tense, sentiment.
- Folds never share a marker, and a two-sided label holds markers out on both sides.
- Matched pairs stay inside a block and a word-count tolerance; the block bootstrap is reproducible.
- The design's three claims, on a synthetic world:
  - a word code passes the plain readout, and on leave-words-out gets no more than random word groups, on average;
  - a category code shared across words beats every one of them;
  - a label that follows block, or sentence length, gets nothing.
- summarise applies the rule, including a level with too few trials.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from bit_experiments import linguistic as li

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "linguistic_classifiers.yaml").read_text())


def test_question_rules():
    q = CFG["question"]
    assert li.is_question("what do they like", q) is True
    assert li.is_question("are you very thirsty", q) is True
    assert li.is_question("what's going on", q) is True
    assert li.is_question("do you like it", q) is True
    assert li.is_question("do it", q) is None
    assert li.is_question("have a seat", q) is None
    assert li.is_question("when i was young", q) is None
    assert li.is_question("i like it", q) is False


def test_negation_tense_and_sentiment():
    s = ["i did not go", "he went home", "she is here", "he will be here", "he was here and she is there"]
    assert li.negation_label(s, CFG["negation"]).y.tolist() == [1, 0, 0, 0, 0]
    t = li.tense_label(s, CFG["tense"])
    assert t.y.tolist() == [1, 1, 0, -1, -1] and t.two_sided
    v = li.sentiment_label(["it was good", "it was awful", "it was not good", "good and awful"], CFG["sentiment"],
                           CFG["negation"])
    assert v.y.tolist() == [1, 0, -1, -1]


def test_word_phonemes_splits_at_sil():
    lex = li.word_phonemes(["ab c"], [[1, 2, 40, 3, 40]])
    assert lex == {"ab": {1, 2}, "c": {3}}
    assert li.word_phonemes(["ab c"], [[1, 2, 3, 40]]) == {}


def test_folds_share_no_marker_and_drop_spanning_trials():
    lab = li.word_set_label("x", "category", ["a b", "a", "b", "c", "d", "e"], ["a", "b", "c"])
    fold = li.marker_folds(lab, np.ones(6, bool))
    assert set(fold) == {"a", "b", "c"} and set(fold.values()) == {0, 1}
    tf = li.trial_folds(lab, fold)
    assert tf[0] == (-1 if fold["a"] != fold["b"] else fold["a"]) and tf[4] == -2
    for k in (0, 1):
        m = li.fold_mask(lab, tf, k)
        assert m[4] and m[5]                                   # negatives without markers are in both folds
        assert not any(m[j] and fold[lab.markers[j][0]] != k for j in range(4) if lab.markers[j] and tf[j] >= 0)


def test_two_sided_folds_hold_out_negatives_too():
    lab = li.Label("t", "grammar", np.array([1, 1, 0, 0]), [("was",), ("went",), ("is",), ("are",)], two_sided=True)
    fold = li.marker_folds(lab, np.ones(4, bool))
    tf = li.trial_folds(lab, fold)
    assert (tf >= 0).all()
    for k in (0, 1):
        m = li.fold_mask(lab, tf, k)
        assert all(fold[lab.markers[j][0]] == k for j in np.flatnonzero(m))


def test_matched_pairs_stay_in_block_and_length():
    y = np.array([1, 0, 0, 1, 0])
    block = np.array([0, 0, 0, 1, 2])
    n = np.array([5, 6, 9, 5, 5])
    p, q = li.matched_pairs(y, block, n, 1)
    assert list(zip(p, q)) == [(0, 1)]


def test_bootstrap_is_reproducible_and_perfect_is_one():
    w = li.block_weights(5, 100, 0)
    assert (w == li.block_weights(5, 100, 0)).all() and (w.sum(1) == 5).all()
    wins, pairs = np.array([3.0, 2, 1, 4, 5]), np.array([3.0, 2, 1, 4, 5])
    assert np.allclose(li.boot_auc(wins, pairs, w), 1)


def test_ridge_reads_a_planted_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    x = rng.normal(size=(400, 8))
    x[:, 3] += 2 * (y - 0.5)
    beta, c = li.fit_ridge(x, y, 1.0)
    assert np.abs(beta).argmax() == 3 and ((x @ beta + c > 0) == y).mean() > 0.75


def world(n_train=2500, n_test=600, n_blocks=30, n_vocab=24, seed=0, code="word"):
    """Each trial holds one word; words 0-5 are the category, 6-11 a random group. Blocks and lengths are random."""
    rng = np.random.default_rng(seed)
    n = n_train + 2 * n_test
    word = rng.integers(0, n_vocab, n)
    d = 40
    x = rng.normal(size=(n, d))
    vec = rng.normal(size=(n_vocab, d))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    shared = rng.normal(size=d)
    shared /= np.linalg.norm(shared)
    for j, w in enumerate(word):
        if code == "word":
            x[j] += 5 * vec[w]
        elif code == "category" and w < 6:
            x[j] += 2 * shared
    split = np.array(["train"] * n_train + ["val"] * n_test + ["test"] * n_test)
    block = np.r_[rng.integers(0, 100, n_train) + 1000, np.tile(np.arange(n_blocks), n)[:2 * n_test]]
    sentences = [f"w{w}" for w in word]
    n_words = rng.integers(3, 8, n)
    meta = {"split": split, "block": block, "n_words": n_words, "unseen": np.ones(n, bool),
            "covariates": n_words[:, None].astype(float), "blocks": np.unique(block[split == "test"])}
    lab = li.word_set_label("cat", "category", sentences, [f"w{i}" for i in range(6)])
    pseudo = li.word_set_label("pseudo", "pseudo", sentences, [f"w{i}" for i in range(6, 12)])
    return x, meta, lab, pseudo


CFG_SMALL = {"classifier": {"pca_dim": 30, "l2_grid": [1.0, 100.0]}, "matching": {"word_tolerance": 1}}


def lowo_by_seed(code, seeds=range(8)):
    rows = []
    for seed in seeds:
        x, meta, lab, pseudo = world(code=code, seed=seed)
        r = li.fit_representation(x, [lab, pseudo], meta, CFG_SMALL)
        rows.append((r["cat"]["plain"]["auc"], r["cat"]["lowo"]["auc"], r["pseudo"]["lowo"]["auc"]))
    return np.array(rows)


def test_word_code_gets_no_more_than_random_word_groups():
    a = lowo_by_seed("word")
    assert a[:, 0].min() > 0.9                              # readable as words
    assert a[:, 2].mean() > 0.55                            # the lift: a held-out word is new, the negatives' aren't
    assert abs(a[:, 1].mean() - a[:, 2].mean()) < 0.1       # the category and a random group are exchangeable


def test_category_code_beats_random_word_groups():
    a = lowo_by_seed("category")
    assert a[:, 0].min() > 0.85 and a[:, 1].min() > 0.85
    assert a[:, 1].min() > a[:, 2].max()


def test_no_code_gets_nothing():
    a = lowo_by_seed("none")
    assert abs(a[:, 0].mean() - 0.5) < 0.05 and abs(a[:, 1].mean() - 0.5) < 0.05


def test_block_confound_gets_nothing():
    x, meta, *_ = world(code="none")
    rng = np.random.default_rng(1)
    rate = {b: rng.random() for b in np.unique(meta["block"])}
    y = np.array([int(rng.random() < rate[b]) for b in meta["block"]])
    lab = li.Label("blocky", "grammar", y, [("m",) if v else () for v in y])
    offset = {b: rng.normal(size=x.shape[1]) * 3 * rate[b] for b in rate}
    x = x + np.stack([offset[b] for b in meta["block"]])
    r = li.fit_representation(x, [lab], meta, CFG_SMALL)["blocky"]
    assert abs(r["plain"]["auc"] - 0.5) < 0.08


def test_length_confound_gets_nothing():
    x, meta, *_ = world(code="none")
    y = (meta["n_words"] > 5).astype(int)
    x = x.copy()
    x[:, 0] += 3 * meta["n_words"]
    lab = li.Label("long", "grammar", y, [("m",) if v else () for v in y])
    p, q = li.matched_pairs(np.where(meta["split"] == "test", y, -1), meta["block"], meta["n_words"], 0)
    assert len(p) == 0
    r = li.fit_representation(x, [lab], meta, CFG_SMALL)["long"]    # only 5-vs-6 pairs remain, a one-word difference
    assert abs(r["plain"]["auc"] - 0.5) < 0.1


def fake_entry(level, auc, n_blocks=20, n_pos=40, n_pairs=200, lowo=None):
    pairs = np.full(n_blocks, n_pairs / n_blocks)
    e = {"level": level, "n_pos": n_pos, "n_neg": 200}
    for r, a in (("plain", auc), ("lowo", auc if lowo is None else lowo)):
        e[r] = {"auc": a, "n_pairs": n_pairs, "wins": (pairs * a).tolist(), "pairs": pairs.tolist()}
    return e


def test_pseudo_categories_are_seeded_and_avoid_taken_words():
    s = [f"w{i} w{i}" for i in range(40)] * 6
    a = li.pseudo_categories(s, ["w0"], 5, 10, 4, ["w1"], 0)
    assert a == li.pseudo_categories(s, ["w0"], 5, 10, 4, ["w1"], 0)
    assert len(a) == 5 and all(len(set(g)) == 4 for g in a) and not {"w0", "w1"} & {w for g in a for w in g}


def test_summarise_applies_the_rule():
    labels = {"cat_good": ("category", 0.8, 0.8), "gram": ("grammar", 0.8, 0.8), "cat_word": ("category", 0.8, 0.51),
              "tiny": ("category", 0.9, 0.9), "s": ("sound", 0.9, 0.8)}
    pseudo = {f"p{i}": ("pseudo", 0.7, 0.5 + 0.002 * i) for i in range(10)}
    def rep(scale=1.0):
        out = {}
        for k, (lvl, a, b) in {**labels, **pseudo}.items():
            out[k] = fake_entry(lvl, 0.5 + (a - 0.5) * scale, lowo=0.5 + (b - 0.5) * scale, n_pos=10 if k == "tiny" else 40)
        return out
    results = {"A/encoder": rep(), "E/encoder": rep(), "E/ablated": rep(0.9)}
    cfg = {"seed": 0, "evaluation": {"n_boot": 200, "min_positive": 25, "min_pairs": 50}, "sound_reference": "A/encoder",
           "pairs": {"one": ["E/encoder", "E/ablated"]}}
    s = li.summarise(results, cfg)
    assert s["verdict"]["cat_good"]["beyond_words_erased"] and s["verdict"]["gram"]["beyond_words_erased"]
    assert s["verdict"]["cat_word"]["present"] and not s["verdict"]["cat_word"]["beyond_words_erased"]
    assert not s["verdict"]["tiny"]["tested"]
    assert s["target"] == "meaning" and s["passed_grammar"] == ["gram"]
    assert s["checks"]["classifier_strong_enough"]
    assert "Target by the rule: meaning" in li.summary_markdown(s, cfg)
    assert s["pairs"]["one"]["gram"]["share_kept"] == pytest.approx(0.9)
