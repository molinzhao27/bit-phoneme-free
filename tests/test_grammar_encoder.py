"""The grammar-trained encoder's parts (docs/LINGUISTIC_CLASSIFIERS.md §7), CPU. The head ignores padding and can rest on
one token; the loss skips unsupervised entries; a held-out fold's markers teach nothing; the rule is applied as fixed."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from bit_experiments import grammar_encoder as ge
from bit_experiments import linguistic as li

ROOT = Path(__file__).resolve().parents[1]
LING = yaml.safe_load((ROOT / "configs" / "linguistic_classifiers.yaml").read_text())
CFG = yaml.safe_load((ROOT / "configs" / "grammar_encoder.yaml").read_text())


def test_head_ignores_padding():
    head = ge.GrammarHead(8, 3, 0.0).eval()
    h = torch.randn(2, 6, 8)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()
    a = head(h, mask)
    h2 = h.clone()
    h2[0, 4:] = 1000.0
    assert torch.allclose(a[0], head(h2, mask)[0]) and a.shape == (2, 3)


def test_head_finds_one_marked_token():
    torch.manual_seed(0)
    head = ge.GrammarHead(8, 1, 0.0)
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    h = torch.randn(200, 20, 8)
    y = torch.randint(0, 2, (200, 1)).float()
    h[y[:, 0] == 1, 7, 3] += 6.0                      # the label sits on one token
    mask = torch.ones(200, 20).bool()
    for _ in range(300):
        opt.zero_grad()
        ge.masked_bce(head(h, mask), y, torch.ones_like(y), torch.ones(1)).backward()
        opt.step()
    assert ((head(h, mask) > 0).float() == y).float().mean() > 0.9


def test_masked_bce_skips_unsupervised_entries():
    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mask = torch.tensor([[True, False], [True, False]])
    want = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y[:, 0])
    assert ge.masked_bce(logits, y, mask, torch.ones(2)).item() == pytest.approx(want.item())


def test_held_out_fold_teaches_nothing():
    s = ["i did not go", "i never go", "i go", "you go", "it was not good", "they never left"]
    lab = li.negation_label(s, LING["negation"])
    train = np.ones(6, bool)
    fold = li.marker_folds(lab, train)
    for k in (0, 1):
        y, sup = ge.supervision([lab], train, k)
        ev = ge.evaluation_masks([lab], train, k)
        for j, marks in enumerate(lab.markers):
            if marks:
                assert sup[j, 0] == all(fold[m] == k for m in marks)
                assert ev[j, 0] == all(fold[m] == 1 - k for m in marks)
            else:
                assert sup[j, 0] and ev[j, 0]
    assert ge.supervision([lab], train, None)[1].all()


def test_grammar_labels_follow_the_config_order():
    s = ["i did not go", "what do they like", "he was here"]
    got = ge.grammar_labels(s, LING, CFG["labels"])
    assert [g.name for g in got] == CFG["labels"]


def run(aucs, val_question=0.9, n_blocks=20, n_pairs=200):
    pairs = np.full(n_blocks, n_pairs / n_blocks)
    return {"val": {"question": {"auc": val_question}},
            "test": {k: {"auc": a, "n_pairs": n_pairs, "wins": (pairs * a).tolist(), "pairs": pairs.tolist()} for k, a in aucs.items()}}


TRANSCRIPT = {"question": {"words": {"lowo": 0.775}, "phonemes": {"lowo": 0.747}},
              "past_vs_present": {"words": {"lowo": 0.39}, "phonemes": {"lowo": 0.50}},
              "negation": {"words": {"lowo": 0.785}, "phonemes": {"lowo": 0.758}}}


def test_rule_uses_the_highest_bar():
    aucs = {"question": 0.77, "past_vs_present": 0.70, "negation": 0.95}
    runs = {"all": run(aucs), "fold0": run(aucs), "fold1": run(aucs)}
    r = ge.apply_rule(runs, TRANSCRIPT, {}, CFG, 200, 0)
    assert r["passed"] == ["past_vs_present", "negation"] and r["decision"] == "grammar_target"
    assert r["labels"]["question"]["bar"] == 0.775 and r["labels"]["past_vs_present"]["bar"] == 0.60


def test_rule_stops_when_nothing_passes_and_flags_a_failed_run():
    low = {"question": 0.70, "past_vs_present": 0.55, "negation": 0.70}
    runs = {"all": run(low), "fold0": run(low), "fold1": run(low)}
    assert ge.apply_rule(runs, TRANSCRIPT, {}, CFG, 200, 0)["decision"] == "stop_linguistic_target"
    high = {"question": 0.99, "past_vs_present": 0.99, "negation": 0.99}
    runs = {"all": run(high, val_question=0.6), "fold0": run(high), "fold1": run(high)}
    r = ge.apply_rule(runs, TRANSCRIPT, {}, CFG, 200, 0)
    assert r["decision"] == "failed_run" and r["passed"] == []
