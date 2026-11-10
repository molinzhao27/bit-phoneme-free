import ast
import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
from bit_experiments import anti_phoneme as ap  # noqa: E402
from bit_experiments import mechinterp as mi  # noqa: E402

SIL = 40  # vocab id of SIL in the packed label sequences


def toy_trial(words, dur=3, gap=2, rng=None):
    """Label-cache style trial: SIL, then each word's phonemes (vocab ids 1..39) `dur` frames each, SIL between.
    Returns (vocab-id labels per frame, tokens per frame, phoneme sequence)."""
    seq, labels, tokens = [SIL], [], []
    for _ in range(gap):
        labels.append(SIL), tokens.append(0)
    for w in words:
        for p in w:
            seq.append(p)
            for _ in range(dur):
                labels.append(p), tokens.append(len(seq) - 1)
        seq.append(SIL)
        for _ in range(gap):
            labels.append(SIL), tokens.append(len(seq) - 1)
    return np.asarray(labels), np.asarray(tokens), np.asarray(seq)


def test_frame_targets_restrict_to_the_word_and_its_frequencies():
    labels, tokens, seq = toy_trial([[5, 6, 5], [7], [8, 9]])
    words = [w for w in mi.word_frames(tokens, seq) if len(w)]
    assert len(words) == 3
    t, m, b = ap.frame_targets(ap.classes_of(labels), tokens, seq)
    # word 0: classes 4, 5, 4 (two distinct) -> targets; word 1: one phoneme -> none; word 2: 7, 8
    w0 = words[0]
    assert set(t[w0]) == {4, 5} and m[w0][:, [4, 5]].all() and m[w0].sum(1).tolist() == [2] * len(w0)
    assert np.allclose(b[w0][t[w0] == 4], -math.log(6 / 9)) and np.allclose(b[w0][t[w0] == 5], -math.log(3 / 9))
    assert (t[words[1]] == -1).all() and set(t[words[2]]) == {7, 8}
    assert (t[ap.classes_of(labels) == 39] == -1).all()  # SIL frames are never targets


def test_attach_labels_checks_alignment():
    labels, tokens, seq = toy_trial([[5, 6]])
    n = len(labels)
    recs = [{"sentence": "a b", "spikes": np.zeros((5 * n, 3))}]
    lab = {"labels": [labels], "tokens": [tokens], "phonemes": [seq], "sentences": ["a b"]}
    rep = ap.attach_labels(recs, lab, lambda T: T // 5)
    assert rep["trials"] == 1 and rep["target_frames"] == 6 and "anti_target" in recs[0]
    with pytest.raises(ValueError):
        ap.attach_labels([{"sentence": "x", "spikes": np.zeros((5 * n, 3))}], lab, lambda T: T // 5)
    with pytest.raises(ValueError):
        ap.attach_labels([{"sentence": "a b", "spikes": np.zeros((5 * n + 5, 3))}], lab, lambda T: T // 5)


def test_restricted_ce_and_pad_batch():
    logits = torch.tensor([[0.0, 1.0, 5.0] + [9.0] * 36])
    mask = torch.zeros(1, 39, dtype=torch.bool)
    mask[0, :2] = True
    ce = ap.restricted_ce(logits, mask, torch.tensor([1]))
    assert torch.isclose(ce, torch.tensor([math.log(1 + math.exp(-1.0))]), atol=1e-6).all()
    T, M, B, valid = ap.pad_batch(([np.array([1, -1]), np.array([3])], [np.ones((2, 39), bool), np.ones((1, 39), bool)],
                                   [np.array([0.5, 0.0], np.float32), np.array([0.7], np.float32)]), 4, "cpu")
    assert T.tolist() == [[1, -1, -1, -1], [3, -1, -1, -1]] and valid.sum() == 3 and M[1, 1:].sum() == 0


def planted_batch(n_trials=8, P=60, d=16, seed=0, signal=True):
    """Words of 3 random phonemes x 4 frames; features carry the current phoneme's identity (a fixed random
    direction per phoneme, the same in every trial) or noise only."""
    rng = np.random.default_rng(seed)
    E = np.random.default_rng(123).normal(size=(39, d)).astype(np.float32)
    X = rng.normal(size=(n_trials, P, d)).astype(np.float32)
    tl, ml, bl = [], [], []
    for b in range(n_trials):
        t = np.full(P, -1)
        m = np.zeros((P, 39), bool)
        base = np.zeros(P, np.float32)
        f = 2
        while f + 12 <= P:
            ph = rng.choice(39, 3, replace=False)
            for k, p in enumerate(ph):
                t[f + 4 * k:f + 4 * k + 4] = p
                if signal:
                    X[b, f + 4 * k:f + 4 * k + 4] += 2.0 * E[p]
            m[f:f + 12, ph] = True
            base[f:f + 12] = math.log(3)
            f += 14
        tl.append(t), ml.append(m), bl.append(base)
    return X, tl, ml, bl


def test_controller_learns_penalises_and_ramps():
    cfg = {"lam": 1.0, "window": 2, "hidden": 32, "layers": 3, "lr": 3e-3, "inner_steps": 1, "reset_every": 10_000,
           "warmup": 50}
    X, tl, ml, bl = planted_batch()
    c = ap.AntiPhoneme(cfg, X.shape[2], seed=0)
    for _ in range(150):
        x = torch.tensor(X, requires_grad=True)
        pen = c.step(x, tl, ml, bl)
    st = c.pop_stats()
    assert st["info_bits"] > 0.3 and st["adv_acc"] > 0.6 and st["lam"] == 1.0
    pen.backward()
    assert x.grad.abs().sum() > 0  # the encoder side gets a gradient
    # lambda 0: penalty is exactly 0 and gives no gradient
    c0 = ap.AntiPhoneme(dict(cfg, lam=0.0), X.shape[2], seed=0)
    x = torch.tensor(X, requires_grad=True)
    pen0 = c0.step(x, tl, ml, bl)
    pen0.backward()
    assert float(pen0) == 0.0 and float(x.grad.abs().sum()) == 0.0
    # the ramp
    c1 = ap.AntiPhoneme(cfg, X.shape[2], seed=0)
    c1.steps = 25
    assert c1.lam() == pytest.approx(0.5)


def test_penalty_stops_at_the_baseline():
    # an adversary already worse than the baseline on every frame gives the encoder no gradient
    cfg = {"lam": 1.0, "window": 1, "hidden": 8, "layers": 3, "lr": 0.0, "inner_steps": 1, "reset_every": 10_000,
           "warmup": 1}
    X, tl, ml, _ = planted_batch(n_trials=2, signal=False)
    zero_base = [np.zeros_like(b) for b in planted_batch(n_trials=2)[3]]  # baseline CE 0: min(ce, 0) = 0
    c = ap.AntiPhoneme(cfg, X.shape[2], seed=0)
    c.steps = 5
    x = torch.tensor(X, requires_grad=True)
    c.step(x, tl, ml, zero_base).backward()
    assert float(x.grad.abs().sum()) == 0.0


class _Emb(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, d))
        self.read_in = torch.nn.Linear(4, d)

    def forward(self, spikes):
        return self.read_in(spikes), None, None, None, None


class _Toy(torch.nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.neural_encoder = SimpleNamespace()
        self.emb = _Emb(d)
        self.neural_encoder.encoder = SimpleNamespace(embedder=self.emb)
        self.head = torch.nn.Linear(d, 1)

    def forward(self, input_ids, spikes, targets=None):
        x = self.emb(spikes)[0]
        return SimpleNamespace(loss=self.head(x).pow(2).mean())


def test_install_wraps_forward_and_keeps_parameters(monkeypatch):
    monkeypatch.setattr(ap, "entry", lambda name: {"lam": 1.0, "window": 1, "hidden": 8, "layers": 3, "lr": 1e-3,
                                                   "inner_steps": 1, "reset_every": 100, "warmup": 1,
                                                   "labels": "x"})
    m = _Toy()
    names = sorted(n for n, _ in m.named_parameters())
    state = sorted(m.state_dict())
    rep = ap.install(m, "lam1", 0)
    assert rep["hidden_size"] == 16
    params = list(inspect.signature(m.forward).parameters)
    assert params[:3] == ["input_ids", "spikes", "targets"] and params[-3:] == list(ap.KEYS)
    spikes = torch.randn(2, 12, 4)
    t = [np.r_[np.full(6, 3), np.full(6, 4)]] * 2
    mk = [np.zeros((12, 39), bool)] * 2
    for mm in mk:
        mm[:, [3, 4]] = True
    bs = [np.full(12, math.log(2), np.float32)] * 2
    m.train()
    plain = float(m(input_ids=None, spikes=spikes).loss)  # no anti inputs: unchanged
    with_pen = m(input_ids=None, spikes=spikes, anti_target=t, anti_mask=mk, anti_base=bs).loss
    assert float(with_pen) <= plain + 1e-6  # the penalty is <= 0
    m.eval()
    assert float(m(input_ids=None, spikes=spikes, anti_target=t, anti_mask=mk, anti_base=bs).loss) == pytest.approx(
        float(m(input_ids=None, spikes=spikes).loss))  # eval: no penalty
    assert sorted(n for n, _ in m.named_parameters()) == names and sorted(m.state_dict()) == state


def _seqs(signal, n, seed):
    X, tl, ml, bl = planted_batch(n_trials=n, signal=signal, seed=seed)
    return [(X[i], tl[i], ml[i], bl[i]) for i in range(n)]


def test_fresh_probe_detects_planted_code_and_not_noise():
    cfg = {"window": 2, "hidden": 32, "layers": 3, "lr": 3e-3, "batch": 8, "epochs": 40, "patience": 5,
           "holdout": 0.2}
    res = ap.probe_run(_seqs(True, 40, 0), _seqs(True, 20, 1), cfg, "cpu", seed=0)
    hit = ap.info_bits(res["per_trial"], 500)
    assert hit["bits"] > 0.5 and hit["lo"] > 0.3
    res0 = ap.probe_run(_seqs(False, 40, 2), _seqs(False, 20, 3), cfg, "cpu", seed=0)
    null = ap.info_bits(res0["per_trial"], 500)
    assert null["hi"] < 0.15 and null["bits"] < 0.1


def test_probe_input_norm_layer_misses_a_code_hidden_by_scale():
    # the code lives only in features shrunk 1000x: z-scoring (the gate) recovers it, the adversary's per-frame
    # LayerNorm view does not
    def shrunk(n, seed):
        out = []
        for X, t, m, b in _seqs(True, n, seed):
            noise = np.random.default_rng(seed + 100).normal(size=X.shape).astype(np.float32)
            out.append((np.concatenate([noise, 1e-3 * X], 1), t, m, b))
        return out

    cfg = {"window": 2, "hidden": 32, "layers": 3, "lr": 3e-3, "batch": 8, "epochs": 40, "patience": 5,
           "holdout": 0.2}
    tr, va = shrunk(40, 0), shrunk(20, 1)
    z = ap.info_bits(ap.probe_run(tr, va, cfg, "cpu", seed=0)["per_trial"], 500)
    ln = ap.info_bits(ap.probe_run(tr, va, cfg | {"input_norm": "layer"}, "cpu", seed=0)["per_trial"], 500)
    assert z["bits"] > 0.5 and ln["bits"] < 0.1


def test_train_stage2_uses_the_module_only_under_the_flag():
    src = (ROOT / "scripts" / "train_stage2.py").read_text()
    tree = ast.parse(src)
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in ("anti_phoneme", "anti_labels",
                                                                               "anti_cache", "stats")]
    uses += [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(a.name == "anti_phoneme"
                                                                                for a in n.names)]
    assert len(uses) >= 6
    for node in uses:
        p = node
        while p in parents and not (isinstance(p, ast.If) and ast.unparse(p.test).startswith("anti")):
            p = parents[p]
        assert isinstance(p, ast.If), f"line {node.lineno}: anti-phoneme code outside an `if anti` block"
    assert "default=argparse.SUPPRESS" in src.split('"--anti-phoneme"')[1].split(")")[0]


# ---------------------------------------------------------------- default off: train_stage2.py, driven

bit_env = pytest.mark.skipif(__import__("importlib").util.find_spec("peft") is None,
                             reason="needs BIT's environment (peft)")


_TTS = {}


def _toy_dataset():
    import importlib.util

    if "m" not in _TTS:  # one module object: its pristine-registry snapshot must be shared by both drives
        spec = importlib.util.spec_from_file_location("tts_for_anti", ROOT / "tests" / "test_temporal_smoothing.py")
        _TTS["m"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_TTS["m"])
    tts = _TTS["m"]
    ds = {s: [tts.rec(120 + 10 * i, seed=10 * k + i, sentence=f"{s}{i}") for i in range(3)]
          for k, s in enumerate(("train", "val", "test"))}
    return tts, ds


@bit_env
def test_default_off_changes_nothing_and_the_flag_adds_targets(monkeypatch, tmp_path):
    from bit_experiments import phoneme_frames

    tts, ds = _toy_dataset()
    base = ["--name", "toy_s42", "--arm", "B", "--init", "none", "--seed", "42"]
    got, seen = tts._drive_train_stage2(monkeypatch, tmp_path, base, ds)
    assert "anti_phoneme" not in seen["args"]
    assert all(not any(k in r for k in ap.KEYS) for s in got for r in got[s])
    config_off = seen["config"]

    tts2, ds2 = _toy_dataset()
    cache = {"labels": [], "tokens": [], "phonemes": [], "sentences": []}
    for r in ds2["train"]:
        n = phoneme_frames.n_patches(len(r["spikes"]))
        labels, tokens, seq = toy_trial([[5, 6], [7, 8, 7]], dur=2, gap=1)
        labels = np.r_[labels, np.full(n - len(labels), -1)][:n]
        tokens = np.r_[tokens, np.full(n - len(tokens), -1)][:n]
        for k, v in (("labels", labels), ("tokens", tokens), ("phonemes", seq), ("sentences", r["sentence"])):
            cache[k].append(v)
    monkeypatch.setattr(phoneme_frames, "load_labels", lambda path: ({"train": cache}, {}))
    got2, seen2 = tts2._drive_train_stage2(monkeypatch, tmp_path, base + ["--anti-phoneme", "lam1"], ds2)
    assert seen2["args"]["anti_phoneme"] == "lam1"
    assert all(all(k in r for k in ap.KEYS) for r in got2["train"])
    assert not any(k in r for k in ap.KEYS for s in ("val", "test") for r in got2[s])
    assert dict(config_off) == dict(seen2["config"])  # the BIT config is untouched by the flag
