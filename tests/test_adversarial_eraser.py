"""The adversarial non-linear eraser (bit_experiments.adversarial_eraser; docs/RETRAINING_ABLATIONS.md §10), CPU, torch +
numpy only (~30 s).

    <bit env>/python -m pytest tests/test_adversarial_eraser.py      (or the project venv)

- windows stop at a trial's ends (padding row, validity flags); gradient reversal flips and scales the gradient;
- the eraser starts as the identity; its export, applied outside the module and as Stage 2's frozen
  neural_ablations.ResidualMLPEraser, gives the same output;
- on planted trials whose phoneme code is non-linear (sign-symmetric: no linear information, which LEACE cannot touch)
  and spread over neighbouring tokens: the fresh window probe reads it before (better than a per-frame probe), the
  fit's gate passes, the fresh probe and every other probe then sit at the majority rate, and a non-phonemic per-trial
  variable is kept;
- a setting whose preservation term dominates leaks and fails; a gate whose probe cannot read the unerased features
  fails as vacuous; the fit is seeded;
- the registry entry writes out the module's defaults.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import adversarial_eraser as ae  # noqa: E402
from bit_experiments import neural_ablations as na  # noqa: E402


def planted(n_trials, seed, k=4, d=12, t=30, shuffle_labels=False):
    """Phoneme-like segments (runs of 3-6 frames) of k classes. Dims 0-1: the frame's own class as +-v_c (random sign:
    every class mean is 0, so no linear information); dims 2-3: the class two frames ahead, the same way (a window
    reads it from the neighbour); dims 4-5: a per-trial variable u, not phonemic; the rest noise. 10% unlabelled."""
    g = np.random.default_rng(seed)
    ang = np.linspace(0, np.pi, k, endpoint=False)
    v = np.stack([np.cos(ang), np.sin(ang)], 1) * 2.0
    seqs, us = [], []
    for _ in range(n_trials):
        y = []
        while len(y) < t:
            y += [int(g.integers(k))] * int(g.integers(3, 7))
        y = np.array(y[:t])
        x = g.normal(0, 1, (t, d))
        x[:, 0:2] += g.choice([-1, 1], (t, 1)) * v[y]
        x[:, 2:4] += g.choice([-1, 1], (t, 1)) * v[np.r_[y[2:], y[-2:]]]
        u = g.normal(0, 1.5, 2)
        x[:, 4:6] += u
        lab = g.permutation(y) if shuffle_labels else y.copy()
        lab[g.random(t) < 0.1] = -1
        seqs.append((x.astype(np.float32), lab))
        us.append(u)
    return seqs, np.array(us)


SMALL = {"hidden": 64, "adversary_hidden": 64, "adversaries": 2, "batch": 256, "probe_epochs": 60, "probe_batch": 256,
         "max_probe_frames": 20000, "max_val_frames": 20000, "rounds": 8, "adversary_epochs": 3, "eraser_epochs": 10,
         "grid": [{"objective": "confusion", "rec_weight": 0.3}]}
GATE = {"tol_acc": 0.05, "max_distortion": 0.95}


@pytest.fixture(scope="module")
def data():
    return planted(200, 1)[0], planted(200, 2)[0], planted(80, 3)


@pytest.fixture(scope="module")
def fitted(data):
    tr, ho, (va, _) = data
    cfg, gate = ae.settings(SMALL, GATE, context=2)
    return ae.fit(tr, ho, va, cfg, gate, n_classes=4, seed=0, log=lambda m: None)


def test_windows_stop_at_trial_ends():
    c = ae.corpus([(np.ones((3, 2), np.float32), np.array([0, 1, -1])), (2 * np.ones((2, 2), np.float32), np.array([1, 0]))])
    assert c.labelled.tolist() == [0, 1, 3, 4]
    idx, ok = ae.window_index(c, c.labelled, 1)
    assert idx.tolist() == [[5, 0, 1], [0, 1, 2], [5, 3, 4], [3, 4, 5]]  # 5 = the padding row (N)
    assert ok.tolist() == [[False, True, True], [True, True, True], [False, True, True], [True, True, False]]
    xw = ae.gather(c, idx)
    assert xw[0, 0].abs().sum() == 0 and xw[2, 1].tolist() == [2.0, 2.0]
    f = ae.window_features(xw, ok, torch.zeros(2), torch.ones(2))
    assert f.shape == (4, 3 * 3) and f[0, :3].abs().sum() == 0 and f[0, 2] == 0 and f[1, 2] == 1  # flags per token


def test_gradient_reversal():
    x = torch.randn(4, 3, requires_grad=True)
    (ae.grad_reverse(x, 0.5) * torch.arange(3.0)).sum().backward()
    assert torch.equal(x.grad, -0.5 * torch.arange(3.0).expand(4, 3))


def test_eraser_identity_at_start_and_exact_export():
    torch.manual_seed(0)
    x = torch.randn(50, 12)
    E = ae.TrainableEraser(x.mean(0), x.std(0), hidden=16, layers=2)
    assert torch.equal(E(x), x)
    with torch.no_grad():
        for p in E.parameters():
            p.normal_(0, 0.3)
    art = E.export()
    stage2 = na.ResidualMLPEraser(art["mu"], art["sd"], art["weights"], art["biases"])
    with torch.no_grad():
        assert torch.allclose(ae.apply_export(art, x), E(x), atol=0, rtol=0)
        assert torch.allclose(stage2(x, None), E(x), atol=0, rtol=0)
        assert not torch.allclose(E(x), x)
    assert all(not p.requires_grad for p in stage2.buffers()) and list(stage2.parameters()) == []
    assert stage2.state_dict() == {}  # non-persistent: checkpoints keep their format


def test_erases_a_planted_nonlinear_contextual_code(data, fitted):
    art, rep, ok = fitted
    before = rep["before"]
    maj = before["window_mlp"]["majority"]
    assert before["window_mlp"]["accuracy"] > maj + 0.3  # the fresh window probe reads the code
    assert before["window_mlp"]["accuracy"] > before["frame_mlp"]["accuracy"] + 0.1  # partly from the neighbours
    assert before["frame_linear"]["accuracy"] < maj + 0.05  # no linear information: nothing for LEACE to remove
    assert ok and rep["pass"] and rep["chosen"] == 0 and art["gate_pass"] is True
    after = rep["after"]
    for probe in ("window_mlp", "window_linear", "frame_linear", "frame_mlp"):
        assert after[probe]["accuracy"] <= after[probe]["majority"] + 0.05, probe
    assert after["window_mlp"]["info_bits"] < 0.05 and 0.3 < after["distortion_val"] < 0.95
    assert rep["n_trials"] == {"train": 200, "holdout": 200, "val_a": 40, "val_b": 40}
    assert art["context"] == 2 and art["kind"] == "residual_mlp" and len(art["weights"]) == 3
    # what is not phonemic stays: the per-trial variable (dims 4-5) is still read from the erased trials
    va, u = data[2]
    m = np.stack([ae.apply_export(art, torch.from_numpy(x)).numpy().mean(0) for x, _ in va])
    assert min(abs(np.corrcoef(m[:, 4 + i], u[:, i])[0, 1]) for i in range(2)) > 0.9


def test_a_setting_kept_too_close_to_the_input_leaks_and_fails(data):
    tr, ho, (va, _) = data
    cfg, gate = ae.settings(SMALL | {"rounds": 2, "grid": [{"objective": "confusion", "rec_weight": 100.0}]}, GATE, 2)
    art, rep, ok = ae.fit(tr, ho, va, cfg, gate, n_classes=4, seed=0, log=lambda m: None)
    assert art is None and not ok and rep["chosen"] is None and "no grid setting passed" in rep["why"]
    row = rep["grid"][0]
    assert row["distortion_val"] < 0.1 and row["window_mlp_val_a"]["accuracy"] > row["window_mlp_val_a"]["majority"] + 0.2


def test_a_probe_that_cannot_read_the_unerased_features_makes_the_gate_vacuous():
    tr, ho, va = (planted(n, s, shuffle_labels=True)[0] for n, s in ((60, 1), (60, 2), (40, 3)))
    cfg, gate = ae.settings(SMALL | {"rounds": 1}, GATE, 2)
    art, rep, ok = ae.fit(tr, ho, va, cfg, gate, n_classes=4, seed=0, log=lambda m: None)
    assert art is None and not ok and rep["why"].startswith("vacuous") and rep["grid"] == []


def test_seeded():
    tr, ho, va = (planted(n, s)[0] for n, s in ((40, 1), (40, 2), (20, 3)))
    cfg, gate = ae.settings(SMALL | {"rounds": 1, "eraser_epochs": 2, "probe_epochs": 3}, {"tol_acc": 1.0, "tol_bits": 9,
                                                                                         "min_before_gain": -1}, 2)
    a1, r1, _ = ae.fit(tr, ho, va, cfg, gate, n_classes=4, seed=3, log=lambda m: None)
    a2, r2, _ = ae.fit(tr, ho, va, cfg, gate, n_classes=4, seed=3, log=lambda m: None)
    assert all(torch.equal(w1, w2) for w1, w2 in zip(a1["weights"], a2["weights"]))
    assert r1["grid"][0]["distortion_val"] == r2["grid"][0]["distortion_val"]
    with pytest.raises(ValueError, match="objective"):
        ae.train_eraser(ae.corpus(tr), ae.settings()[0], "maximize", 1.0, torch.full((4,), 0.25), 4, 0)


def test_registry_entry_writes_out_the_defaults():
    e = yaml.safe_load((ROOT / "configs" / "ablations.yaml").read_text())["phoneme-adversarial"]
    assert e["kind"] == "phoneme_adversarial" and e["kind"] in na.KINDS
    cfg, gate = ae.settings(e["train"], e["gate"], e["context"])
    assert cfg == ae.DEFAULTS and gate == ae.GATE
    assert e["encoder"] == yaml.safe_load((ROOT / "configs" / "ablations.yaml").read_text())["frozen-B"]["encoder"]
