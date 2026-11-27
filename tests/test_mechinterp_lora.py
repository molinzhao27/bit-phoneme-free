"""T1 (docs/MECH_INTERP.md §6m): the LoRA scale switch, the encoder + projector swap and the readout, on toy models."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
peft = pytest.importorskip("peft")
ml = pytest.importorskip("mechinterp_lora")


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d)

    def forward(self, x):
        return x + torch.tanh(self.q_proj(x))


class Toy(nn.Module):
    def __init__(self, d=8, n=6):
        super().__init__()
        self.layers = nn.ModuleList(Block(d) for _ in range(n))
        self.audio_tower = nn.ModuleDict({"layers": nn.ModuleList(Block(d) for _ in range(2))})

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Wrapper(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(0)
        base = Toy()
        self.llm = peft.get_peft_model(base, peft.LoraConfig(r=2, lora_alpha=8, target_modules=["q_proj"]))
        torch.manual_seed(seed)
        self.encoder = nn.Linear(8, 8)
        for n, p in self.llm.named_parameters():
            if "lora_B" in n:
                nn.init.normal_(p, std=0.5)

    def forward(self, x):
        return self.llm(self.encoder(x))


def base_out(model, x):
    with model.llm.disable_adapter():
        return model(x)


def test_scale_off_is_the_base_model_and_bands_touch_only_their_layers():
    model, x = Wrapper(1).eval(), torch.randn(3, 8)
    mods = ml.lora_modules(model)
    assert len(mods) == 6 and not any("audio_tower" in n for n in mods)  # the audio tower's LoRA is left out
    base = ml.trained_scales(mods)
    assert {s for d in base.values() for s in d.values()} == {4.0}
    full = model(x)
    assert not torch.allclose(full, base_out(model, x), atol=1e-4)
    assert ml.set_scale(mods, base, factor=0.0) == 6
    assert torch.equal(model(x), base_out(model, x))
    ml.set_scale(mods, base)
    assert torch.equal(model(x), full) and ml.trained_scales(mods) == base
    # a band: only layers 2..3 are switched off
    assert ml.set_scale(mods, base, band=(2, 3)) == 2
    off = sorted(layer for layer, m in mods.values() if m.scaling["default"] == 0.0)
    assert off == [2, 3]
    banded = model(x)
    assert not torch.allclose(banded, full, atol=1e-5) and not torch.allclose(banded, base_out(model, x), atol=1e-5)
    # a dose scales every module
    ml.set_scale(mods, base, factor=0.5)
    assert {m.scaling["default"] for _, m in mods.values()} == {2.0}
    ml.set_scale(mods, base)


def test_swap_moves_only_tensors_outside_the_llm():
    a, b, x = Wrapper(1).eval(), Wrapper(2).eval(), torch.randn(3, 8)
    llm_before = {k: v.clone() for k, v in a.state_dict().items() if k.startswith("llm.")}
    own = {k: v.clone() for k, v in ml.outside_llm(a.state_dict()).items()}
    out_a = a(x)
    assert ml.load_outside_llm(a, b.state_dict()) == 2
    assert torch.equal(a.encoder.weight, b.encoder.weight)
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in llm_before.items())
    assert not torch.allclose(a(x), out_a)
    ml.load_outside_llm(a, own)
    assert torch.equal(a(x), out_a)
    bad = dict(b.state_dict())
    bad["encoder.extra"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="keys differ"):
        ml.load_outside_llm(a, bad)
    bad = dict(b.state_dict())
    bad["encoder.weight"] = torch.zeros(4, 8)
    with pytest.raises(RuntimeError, match="shapes differ"):
        ml.load_outside_llm(a, bad)


def test_clipped_errors_and_conditions():
    err = ml.trial_errors(["a b c", "d e"], ["a b c", "x y z w v u"])
    assert err.tolist() == [[0, 3, 0], [6, 2, 2]]
    r = ml.rates(err)
    assert r["wer"] == pytest.approx(6 / 5) and r["cwer"] == pytest.approx(2 / 5)
    assert r["exact"] == 0.5 and r["derailed"] == 0.5
    assert ml.trial_errors(["a b"], [float("nan")]).tolist() == [[2, 2, 2]]  # an empty decode read back as NaN
    names = [c for c, _ in ml.conditions()]
    assert names == ["full", "off", "band_early", "band_mid", "band_late", "dose_0.25", "dose_0.5", "dose_0.75"]
    assert [c.startswith(ml.NULLED) for c in names] == [True] * 5 + [False] * 3
    assert sorted(ml.BANDS.values()) == [(0, 8), (9, 18), (19, 27)]  # the 28 layers, no gap or overlap


def write(path, refs, real, null=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"trial": range(len(refs)), "reference": refs, "real": real}
    if null is not None:
        d["shuffled"] = null
    pd.DataFrame(d).to_csv(path, index=False)


def test_analysis_reads_the_planted_pattern(tmp_path, monkeypatch):
    """Planted: LoRA off keeps nothing (tuning necessary), same-type swaps keep everything (shared), the late band
    costs most, and an AR LoRA reads diffusion encoders while the reverse fails."""
    monkeypatch.setitem(ml.RULES, "n_boot", 200)
    rng = np.random.default_rng(0)
    n = 120
    refs = [" ".join(f"w{rng.integers(50)}" for _ in range(6)) for _ in range(n)]
    wrong = ["zz yy xx vv uu tt"] * n

    def partly(p):  # each sentence wrong with probability p
        return [w if rng.random() < p else r for r, w in zip(refs, wrong)]

    runs = ml.B_AR + ml.B_DIFF
    for j in runs:
        d = tmp_path / j
        write(d / "full.csv", refs, partly(0.1), wrong)
        write(d / "off.csv", refs, wrong, wrong)
        for band, p in (("early", 0.15), ("mid", 0.2), ("late", 0.8)):
            write(d / f"band_{band}.csv", refs, partly(p), wrong)
        write(d / "dose_0.5.csv", refs, partly(0.4))
        for i in runs:
            if i == j:
                continue
            same = ("diffusion" in i) == ("diffusion" in j)
            good = same or "diffusion" in i  # AR LoRA on a diffusion encoder works; the reverse doesn't
            write(d / f"swap__{i}.csv", refs, partly(0.1) if good else wrong, wrong)
    res = ml.analyse(tmp_path)
    c = res["claims"]
    assert c["T1a_ar"]["verdict"] == "tuning is necessary" and c["T1a_ar"]["read"]
    assert not c["T1a_diffusion"]["read"]
    assert c["T1b_ar"]["verdict"] == "shared" and c["T1b_diffusion"]["verdict"] == "shared"
    assert c["T1c"]["verdict"] == "foreign LoRA better than none"
    assert c["T1d_ar"]["verdict"] == "late"
    assert c["T1e"]["verdict"] == "asymmetric" and c["T1e"]["difference"][0] > 0.5
    full = res["runs"]["B_ssl_s42"]
    assert full["full"]["gain"][0] == pytest.approx(0.9, abs=0.08)
    assert full["off"]["retained"][0] == pytest.approx(0.0, abs=1e-9)
    assert "retained" not in full["dose_0.5"] and full["dose_0.5"]["cost"][0] > 0.15
    assert (tmp_path / "lora.md").read_text().count("| B_ssl_s42 |") >= 6
