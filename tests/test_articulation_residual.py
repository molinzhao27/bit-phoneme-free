"""The articulation residual's parts (docs/ARTICULATION_RESIDUAL.md), CPU. The encoding model and the readers see exactly
their stated windows and nothing else in a batch; folds keep a sentence together; on a planted signal the residual
loses the phoneme code (mean and variance) and keeps a sentence-level variable; the rule is applied as fixed."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from bit_experiments import articulation_residual as ar
from bit_experiments import probes

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "articulation_residual.yaml").read_text())


def signal(trials: list[np.ndarray]) -> ar.Signal:
    off = np.concatenate([[0], np.cumsum([len(t) for t in trials])])
    return ar.Signal(torch.from_numpy(np.concatenate(trials)).half(), off)


def test_config_windows():
    e, r = CFG["encoding"], CFG["readers"]
    radius = sum((e["kernel"] - 1) // 2 * d for d in e["dilations"])
    assert radius == 10                                                       # ±1 s of 100 ms patches
    assert sum((k - 1) // 2 * d for k, d in r["conv_layers"]) == r["radius_bins"] == 25
    assert r["radius_bins"] * 20 <= radius * 100                              # the readers stay inside the model's window


def test_encoding_window_and_batch_independence():
    torch.manual_seed(0)
    net = ar.EncodingNet(ar.N_IN, 6, 2, hidden=16, dilations=(1, 2, 4, 3), dropout=0.0).eval()
    rng = np.random.default_rng(0)
    la, lb = rng.integers(-1, 40, 40), rng.integers(-1, 40, 25)
    run = lambda labs, idx, width: net(*ar.patch_inputs(labs, None, idx, width, "cpu"),  # noqa: E731
                                       torch.tensor([0] * len(idx)))[0]
    both = run([la, lb], [0, 1], 40)
    assert torch.allclose(both[1, :125], run([la, lb], [1], 25)[0], atol=1e-5)  # no effect of a longer batch-mate
    p = 15
    far, near = la.copy(), la.copy()
    far[p + 11], near[p + 10] = (far[p + 11] + 1) % 40, (near[p + 10] + 1) % 40
    bins = slice(5 * p, 5 * p + 5)
    alone = run([la], [0], 40)[0, bins]
    assert torch.equal(run([far], [0], 40)[0, bins], alone)
    assert not torch.equal(run([near], [0], 40)[0, bins], alone)


@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_reader_window_and_batch_independence(kind):
    torch.manual_seed(0)
    net = ar.Reader(kind, 6, 25, hidden=8, dropout=0.0).eval()
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(200, 6)).astype(np.float32), rng.normal(size=(132, 6)).astype(np.float32)
    out = lambda trials, idx: net(*ar.bins_batch(signal(trials), np.array(idx), "cpu"))  # noqa: E731
    both = out([a, b], [0, 1])
    assert torch.allclose(both[1, :27], out([a, b], [1])[0], atol=1e-4)
    p = 20
    centre = 5 * p + 2
    alone = out([a], [0])[0, p]
    for shift, same in ((26, True), (25, False), (-26, True), (-25, False)):
        c = a.copy()
        c[centre + shift] += 100.0   # the window's edge reaches the output through one path only, so a big push
        assert torch.equal(out([c], [0])[0, p], alone) == same, shift


def test_sentence_folds():
    sents = ["a", "b", "a", "c", "d", "b", "e", "f", "x"]
    train = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], bool)
    f = ar.sentence_folds(sents, train, 3, 0)
    assert f[8] == -1 and set(f[:8]) == {0, 1, 2}
    assert f[0] == f[2] and f[1] == f[5]
    assert (f == ar.sentence_folds(sents, train, 3, 0)).all()


class _FoldNet(torch.nn.Module):
    """Predicts mean = its fold id everywhere and logvar = 0, so a residual shows which model made it."""

    def __init__(self, k: float):
        super().__init__()
        self.k = k

    def forward(self, z, pm, session):
        shape = (z.shape[0], z.shape[1] * ar.PATCH, 3)
        return torch.full(shape, self.k), torch.zeros(shape)


def test_cross_fitting(monkeypatch):
    fitted = []

    def fake_fit(sig, labels, extra, session, n_sessions, train_idx, val_idx, cfg, seed, device):
        fitted.append(set(np.asarray(train_idx).tolist()))
        return _FoldNet(float(len(fitted) - 1)), [{"val": 0.0}]

    monkeypatch.setattr(ar, "fit_encoding", fake_fit)
    rng = np.random.default_rng(0)
    sig = signal([rng.normal(size=(10, 3)).astype(np.float32) for _ in range(9)])
    labels = [np.zeros(2, np.int64)] * 9
    split = np.array(["train"] * 6 + ["val"] * 2 + ["test"])
    folds = np.array([0, 1, 2, 0, 1, 2, -1, -1, -1])
    new, nets, _ = ar.residual_round(sig, labels, None, np.zeros(9, np.int64), 1, split, folds, {}, 0, "cpu",
                                     say=lambda m: None)
    for k in range(3):
        assert fitted[k] == {i for i in range(6) if folds[i] != k}               # fold k's model never saw fold k
    for i in range(9):
        own = folds[i] if folds[i] >= 0 else 1.0                                 # val / test: the mean of 0, 1, 2
        assert torch.allclose(new.trial(i).float(), sig.trial(i).float() - own, atol=1e-2)


def test_score_logp_matches_score_probe():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 5)), rng.integers(0, 4, 300)
    probe = probes.fit_linear_probe(x, y, x, y, 4)
    logp = F.log_softmax(probes.probe_logits(probe, x), -1).numpy()
    trials = np.repeat(np.arange(30), 10)
    assert probes.score_probe(probe, x, y, trials) == probes.score_logp(logp, y, probe["prior"], trials)


# ---------------------------------------------------------------- a planted signal

@pytest.fixture(scope="module")
def planted():
    """F = 8 features. Each bin carries a template of the PREVIOUS patch's class (so the model needs context), noise
    whose sd depends on the current class (spike-like), and a per-trial offset on feature 0 that no label predicts."""
    rng = np.random.default_rng(0)
    n, n_p, n_f, n_c = 120, 40, 8, 6
    template = rng.normal(size=(n_c, n_f)) * 1.5
    sd = np.where(np.arange(n_c) == 0, 1.5, 0.5)
    trials, labels, offsets = [], [], rng.normal(size=n)
    for i in range(n):
        lab = np.repeat(rng.integers(0, n_c, n_p), rng.integers(2, 5, n_p))[:n_p]
        lab[:2] = -1
        prev = np.concatenate([[n_c - 1], lab[:-1]])
        prev = np.where(prev < 0, n_c - 1, prev)
        cur = np.where(lab < 0, n_c - 1, lab)
        x = np.repeat(template[prev], 5, 0) + rng.normal(size=(n_p * 5, n_f)) * np.repeat(sd[cur], 5)[:, None]
        x[:, 0] += offsets[i]
        trials.append(x.astype(np.float32))
        labels.append(lab.astype(np.int64))
    sig = signal(trials)
    split = np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20)
    folds = ar.sentence_folds([str(i) for i in range(n)], split == "train", 2, 0)
    cfg = CFG["encoding"] | {"hidden": 32, "dropout": 0.0, "lr": 3e-3, "batch_trials": 16, "max_epochs": 200,
                             "patience": 10}
    session = np.zeros(n, np.int64)
    new, nets, info = ar.residual_round(sig, labels, None, session, 1, split, folds, cfg, 0, "cpu", say=lambda m: None)
    test = np.flatnonzero(split == "test")
    mean_only = {i: sig.trial(i).float() - mean for i, mean, _ in ar.predict(nets, sig, labels, None, session, test, "cpu")}
    return {"sig": sig, "new": new, "labels": labels, "split": split, "offsets": offsets, "info": info,
            "mean_only": signal([mean_only[i].numpy() if i in mean_only else sig.trial(i).float().numpy()
                                 for i in range(n)])}


def _by_class(sig, labels, idx, prev: bool):
    """Per class (of each bin's patch, or of the patch before it), the bins of trials idx."""
    out = {}
    for i in idx:
        lab = labels[i]
        key = np.concatenate([[-1], lab[:-1]]) if prev else lab
        x = sig.trial(i).float().numpy()
        for c in np.unique(key[key >= 0]):
            out.setdefault(int(c), []).append(x[np.repeat(key == c, 5)])
    return {c: np.concatenate(v) for c, v in out.items()}


def test_planted_mean_code_removed(planted):
    test = np.flatnonzero(planted["split"] == "test")
    for name, limit in (("sig", None), ("new", 0.25)):
        means = _by_class(planted[name], planted["labels"], test, prev=True)
        spread = np.abs(np.stack([m.mean(0) for m in means.values()])[:, 1:]).max()
        if limit is None:
            assert spread > 1.0
        else:
            assert spread < limit, spread


def test_planted_variance_code_removed(planted):
    """Class 0's noise sd is 3x the others'. The mean alone leaves that (the variance ratio stays near 9), the
    division by the predicted sd takes it out."""
    test = np.flatnonzero(planted["split"] == "test")
    ratio = {}
    for name in ("mean_only", "new"):
        groups = _by_class(planted[name], planted["labels"], test, prev=False)
        v0 = groups[0][:, 1:].var()
        v_rest = np.concatenate([g for c, g in groups.items() if c != 0])[:, 1:].var()
        ratio[name] = v0 / v_rest
    assert ratio["mean_only"] > 4 and 0.67 < ratio["new"] < 1.5, ratio


def test_planted_sentence_variable_kept(planted):
    test = np.flatnonzero(planted["split"] == "test")
    trial_mean = [planted["new"].trial(i).float().numpy()[:, 0].mean() for i in test]
    assert np.corrcoef(trial_mean, planted["offsets"][test])[0, 1] > 0.8
    assert planted["info"]["variance_removed"]["test"]["all"] > 0.3


def test_planted_readers(planted):
    split, labels = planted["split"], planted["labels"]
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    prior = ar.train_prior(labels, tr)
    cfg = CFG["readers"] | {"hidden": 16, "dropout": 0.0, "lr": 3e-3, "batch_trials": 16, "max_epochs": 60,
                            "patience": 5}
    for name, check in (("sig", lambda s: s["accuracy"] > s["majority"] + 0.3),
                        ("new", lambda s: s["accuracy"] <= s["majority"] + 0.05 and s["info_bits"] < 0.1)):
        net, _ = ar.fit_reader("conv", planted[name], labels, tr, va, cfg, 0, "cpu")
        s = ar.score_reader([net], planted[name], labels, te, prior, "cpu", 200, 0)
        assert check(s), (name, s["accuracy"], s["majority"], s["info_bits"])


# ---------------------------------------------------------------- the rule

def _score(acc, majority, bits):
    return {"accuracy": acc, "majority": majority, "info_bits": bits}


def test_decide():
    rule = CFG["rule"]
    words_yes, words_no = {"ci": [0.53, 0.6]}, {"ci": [0.48, 0.55]}
    row = lambda lin, conv, words: {"readers": {"linear": lin, "conv": conv}, "words": words}  # noqa: E731
    raw = row(_score(0.55, 0.41, 0.8), _score(0.60, 0.41, 1.2), words_yes)
    chance = (_score(0.42, 0.41, 0.01), _score(0.425, 0.41, 0.04))
    leak = (_score(0.42, 0.41, 0.01), _score(0.45, 0.41, 0.2))
    for weak in (row(_score(0.55, 0.41, 0.8), _score(0.48, 0.41, 0.3), words_yes),
                 row(_score(0.38, 0.41, -0.9), _score(0.60, 0.41, 1.2), words_yes)):   # either reader too weak
        assert ar.decide(weak, [row(*chance, words_yes)], rule)["decision"] == "readers_too_weak"
    assert ar.decide(raw, [row(*leak, words_yes)] * 3, rule)["decision"] == "not_erased"
    d = ar.decide(raw, [row(*leak, words_yes), row(*chance, words_yes)], rule)
    assert d == d | {"decision": "train", "round": 2}
    assert ar.decide(raw, [row(*chance, words_no)], rule)["decision"] == "nothing_left"
    assert ar.decide(raw | {"words": words_no}, [row(*chance, words_no)], rule)["decision"] == "words_check_too_weak"
    assert ar.decide(raw, [row(_score(0.44, 0.41, 0.01), _score(0.42, 0.41, 0.01), words_yes)],
                     rule)["decision"] == "not_erased"   # 3 pp above majority


def test_script_report_rows():
    """The script's own rows (readers nested, as describe() builds them) through decide and the report."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ar_script", ROOT / "scripts" / "articulation_residual.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    score = lambda a, b: _score(a, 0.41, b) | {"info_bits_ci": [b - 0.01, b + 0.01], "history": []}  # noqa: E731
    labels = {"sound_plain_median": 0.6, "sound_lowo_median": 0.55, "grammar_plain": {"question": 0.8}}
    inp = {"name": "input", "readers": {"linear": score(0.55, 0.8), "conv": score(0.6, 1.2)},
           "words": {"mean": 0.6, "ci": [0.56, 0.64]}, "labels": labels}
    rnd = {"name": "round 1", "round": 1, "readers": {"linear": score(0.41, 0.0), "conv": score(0.42, 0.02)},
           "words": {"mean": 0.55, "ci": [0.52, 0.58]}, "labels": labels, "at_chance": True,
           "variance_removed": {"test": {"all": 0.1, "tx": 0.05, "sbp": 0.15}}, "sound_share_kept_median": 0.3}
    d = ar.decide(inp, [rnd], CFG["rule"])
    assert d["decision"] == "train" and d["round"] == 1
    md = script.markdown({"decision": d, "rule": CFG["rule"], "input": inp, "rounds": [rnd]})
    assert "**train** (round 1)" in md and "| round 1 | 0.100 (TX 0.050, SBP 0.150) |" in md


def test_words_readable():
    ev = {"min_positive": 2, "min_pairs": 3}
    wins = lambda w: {"auc": sum(w) / 4, "n_pairs": 4, "wins": w, "pairs": [1.0, 1.0, 1.0, 1.0]}  # noqa: E731
    fit = {"g1": {"level": "pseudo", "n_pos": 5, "n_neg": 5, "plain": wins([1.0, 1.0, 1.0, 0.0])},
           "g2": {"level": "pseudo", "n_pos": 5, "n_neg": 5, "plain": wins([1.0, 1.0, 0.0, 1.0])},
           "small": {"level": "pseudo", "n_pos": 1, "n_neg": 5, "plain": wins([0.0, 0.0, 0.0, 0.0])},
           "q": {"level": "grammar", "n_pos": 5, "n_neg": 5, "plain": wins([0.0, 0.0, 0.0, 0.0])}}
    w = ar.words_readable(fit, ev, 500, 0)
    assert w["n_groups"] == 2 and w["mean"] == 0.75 and w["ci"][0] <= 0.75 <= w["ci"][1]
