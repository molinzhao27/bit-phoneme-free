"""CPU regression tests of E5a on BIT's seven-layer NDT and the Stage-1/2 checkpoint paths."""

import inspect
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external" / "bit"), str(ROOT / "scripts")]
import train_stage1_ctc
from bit_experiments import day_adapter, encoder_augment, stage1, stage2, subword_ctc
from bit_experiments import temporal_frontend as frontend
from models.bci import BCI_AudioLLM
from utils.eval_phoneme import get_model_inputs

PRESETS = ("conformer_conv", "multiscale_conformer")


def make_ndt():
    cfg = stage1.bit_sentence_config()
    # Use BIT's real T12/T15 ReadIns, RoPE, bf16 attention, and all seven blocks.
    enc = cfg.model.encoder.encoder
    enc.transformer.hidden_size = 32
    enc.transformer.n_heads = 4
    enc.transformer.inter_size = 48
    enc.embedder.max_F = 128
    ndt, _ = stage1.build_encoder(cfg)
    ndt.encoder.smooth_and_noise = stage2.PadMaskedSmoothing(ndt.encoder.smooth_and_noise)
    return ndt


def batch(lengths, dataset=0):
    width = (512, 256)[dataset]
    mask = (torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]).long()
    spikes = torch.randn(*mask.shape, width).masked_fill(~mask.bool().unsqueeze(-1), -100)
    return spikes, mask, mask * torch.arange(mask.size(1)), torch.full((mask.size(0),), dataset)


def singleton(data, i, n):
    return tuple(x[i:i+1, :n] if x.ndim > 1 else x[i:i+1] for x in data)


def new_params(ndt):
    return {k: p for k, p in ndt.encoder.named_parameters() if frontend.is_frontend_key(k)}


@pytest.mark.parametrize("preset", PRESETS)
def test_identity_masks_stride_and_gradient_flow(preset):
    torch.manual_seed(19)
    ndt = make_ndt()
    data = batch([27, 45], dataset=1)
    encoder_augment.install_augment(ndt, "b2t_default")
    day_adapter.install_day_adapter(ndt, "affine_pre", num_days=2, dataset_idx=1)
    ad = day_adapter.find_day_adapter(ndt)
    with torch.no_grad():
        ad.bias.normal_(std=0.15)

    def run(args, days):
        with ad.using(days):
            return ndt.encoder(*args, force_mask=False)

    ndt.eval()
    alone = singleton(data, 0, 27)
    baseline = run(alone, [0])
    ndt.train()
    torch.manual_seed(37)
    training_baseline = run(data, [0, 1])
    rng_state = torch.get_rng_state()
    report = frontend.install_temporal_frontend(ndt, preset, dataset_idx=1)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert report["blocks"] == 7
    assert report["stem_kernels"] == ([3, 5, 9] if preset == "multiscale_conformer" else [])
    torch.manual_seed(37)
    upgraded = run(data, [0, 1])
    for i in (0, 1, 2):
        assert torch.equal(upgraded[i], training_baseline[i])
    assert upgraded[1].sum(1).tolist() == [6, 9]

    ndt.eval()
    assert torch.equal(run(alone, [0])[0], baseline[0])
    params = new_params(ndt)
    assert sum(p.numel() for p in params.values()) == report["params"]
    opt = torch.optim.SGD(params.values(), lr=0.05)
    # Zero outputs gate the upstream gradients until the first optimizer step.
    ndt.train()
    target = torch.randn_like(upgraded[0])
    for step in (0, 1):
        opt.zero_grad()
        h, mask, *_ = run(data, [0, 1])
        (h[mask.bool()] * target[mask.bool()]).mean().backward()
        for name, param in params.items():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            expect_nonzero = step == 1 or ".out." in name
            assert bool(torch.count_nonzero(param.grad)) == expect_nonzero, name
        opt.step()
    with pytest.raises(RuntimeError, match="already installed"):
        frontend.install_temporal_frontend(ndt, preset)


@pytest.mark.parametrize("preset,dataset,adapter", [
    ("conformer_conv", 1, "affine_post"),
    ("multiscale_conformer", 0, "affine_pre"),
])
def test_learned_frontend_padding_invariance_and_no_pad_gradient(preset, dataset, adapter):
    torch.manual_seed(40)
    ndt = make_ndt()
    day_adapter.install_day_adapter(ndt, adapter, num_days=3, dataset_idx=dataset)
    ad = day_adapter.find_day_adapter(ndt)
    frontend.install_temporal_frontend(ndt, preset, dataset)
    with torch.no_grad():
        ad.bias.normal_(std=0.1)
        for k, p in new_params(ndt).items():
            if ".out." in k:
                p.normal_(std=0.1)
    # Single-bin, exact patch, fractional patch, and longest trial. Distinct day and signal per row.
    lengths = [1, 15, 53, 91]
    data = batch(lengths, dataset)
    days = torch.tensor([2, 0, 1, -1])
    ndt.eval()
    with ad.using(days):
        both, mask, ts, _, _ = ndt.encoder(*data, force_mask=False)
    for i, n in enumerate(lengths):
        with ad.using(days[i:i+1]):
            h, m, timestamp, *_ = ndt.encoder(*singleton(data, i, n), force_mask=False)
        t = (n + 4) // 5
        assert h.shape[1] == mask[i].sum() == t
        assert torch.equal(mask[i, :t], m[0]) and torch.equal(ts[i, :t], timestamp[0])
        assert (h[0] - both[i, :t]).abs().max().item() < 1e-5

    # Exercise batched training kernels as well: neither masked bins nor padded patch
    # activations may affect valid outputs after the residual projections have learned.
    ndt.train()
    spikes, raw_mask, stamps, names = data
    spikes = spikes.requires_grad_()
    with ad.using(days):
        h = ndt.encoder(spikes, raw_mask, stamps, names, force_mask=False)[0]
    (h[mask.bool()] * torch.randn_like(h[mask.bool()])).sum().backward()
    assert torch.count_nonzero(spikes.grad[~raw_mask.bool()]) == 0
    assert torch.count_nonzero(spikes.grad[raw_mask.bool()]) > 0
    block = ndt.encoder.layers[0].temporal_conv
    x = torch.randn(4, mask.size(1), ndt.encoder.hidden_size, requires_grad=True)
    block(x, mask.bool().unsqueeze(-1))[mask.bool()].sum().backward()
    assert torch.count_nonzero(x.grad[~mask.bool()]) == 0


def test_convolutions_match_at_padded_edges_without_eval_trial_slicing():
    torch.manual_seed(25)
    dim, n = 16, 9
    raw = torch.randn(1, n, dim)
    padded = torch.cat([raw, raw.new_full((1, 6, dim), -100)], dim=1)
    stem = frontend.MultiScaleStem(dim, [3, 5, 9])
    block = frontend.ConformerConv(dim, 7)
    with torch.no_grad():
        stem.out.weight.normal_(std=0.2)
        block.out.weight.normal_(std=0.2)
        block.pointwise.bias.fill_(1.5)
    # Zero baseline isolates the raw-bin path around the Gaussian.
    residual = stem(raw, torch.zeros_like(raw))
    assert residual.abs().sum() > 0
    assert torch.allclose(stem(padded, torch.zeros_like(padded))[:, :n], residual, atol=1e-6, rtol=0)
    assert torch.equal(stem(padded, padded)[:, n:], padded[:, n:])
    valid = torch.arange(padded.size(1))[None, :, None] < n
    alone = block(raw, valid[:, :n])
    assert torch.allclose(block(padded, valid)[:, :n], alone, atol=1e-6, rtol=0)
    assert torch.equal(block(padded, valid)[:, n:], padded[:, n:])


class EncoderOnlyBCI(BCI_AudioLLM):
    """Use BIT's actual sentence model methods and collator signature without downloading an LLM."""

    def __init__(self):
        nn.Module.__init__(self)
        self.neural_encoder = make_ndt()
        self.llm = nn.Linear(4, 4).requires_grad_(False)


@pytest.mark.parametrize("preset", PRESETS)
def test_stage1_to_stage2_and_slim_roundtrip(tmp_path, preset):
    torch.manual_seed(11)
    first = make_ndt()
    stock_keys = set(first.encoder.state_dict())
    data = batch([28, 46], dataset=1)
    days = torch.tensor([1, 0])
    encoder_augment.install_augment(first, "b2t_default")
    day_adapter.install_day_adapter(first, "affine_pre", num_days=2, dataset_idx=1)
    report = frontend.install_from_init(first, preset, 1, None)
    assert not report["loaded_from_init"]
    with torch.no_grad():
        day_adapter.find_day_adapter(first).bias.normal_(std=0.1)
        for p in new_params(first).values():
            p.add_(torch.randn_like(p) * 0.05)
    first.eval()
    with day_adapter.find_day_adapter(first).using(days):
        expected = first.encoder(*data, force_mask=False)[0]
    best = tmp_path / "BEST"
    head = nn.Linear(32, 28)
    train_stage1_ctc.save_stage1_ctc_checkpoint(
        best, first, head, subword_ctc.build_tokenizer("char"), first.config,
        {"run": {"temporal_frontend": report}},
    )
    assert set(torch.load(best / "encoder.bin", weights_only=True)) == stock_keys

    second = EncoderOnlyBCI()
    signature = inspect.signature(second.forward)
    stage2.fix_padding(second)
    assert stage2.load_init(second, best)["read_in_loaded"]
    # Stage 2 can omit training augmentation and still load the same sidecar.
    day_adapter.install_day_adapter(second, "affine_pre", num_days=2, dataset_idx=1)
    day_adapter.find_day_adapter(second).load_state_dict(torch.load(best / "day_adapter.bin", weights_only=True))
    assert frontend.install_from_init(second, preset, 1, best)["loaded_from_init"]
    assert inspect.signature(second.forward) == signature
    assert list(get_model_inputs(second)) == list(signature.parameters)
    second.eval()
    assert torch.equal(second.prepare_neural_embeds(*data, day_idx=days)[0], expected)
    restored = new_params(second.neural_encoder)
    for k, v in new_params(first).items():
        assert torch.equal(v, restored[k])

    slim = tmp_path / "sentence"
    slim.mkdir()
    stage2.slim_checkpoint(second, slim)
    third = EncoderOnlyBCI()
    stage2.fix_padding(third)
    encoder_augment.install_augment(third, "b2t_default")
    day_adapter.install_day_adapter(third, "affine_pre", num_days=2, dataset_idx=1)
    frontend.install_temporal_frontend(third, preset, 1)
    load = stage2.load_model_state(third, slim)
    assert load["file"] == "slim.safetensors" and load["unexpected"] == 0
    third.eval()
    assert torch.equal(third.prepare_neural_embeds(*data, day_idx=days)[0], expected)
    assert all(torch.equal(v, stage2.slim_state(third)[k]) for k, v in stage2.slim_state(second).items())


def test_checkpoint_rejects_wrong_preset_keys_shapes_and_missing_sidecar(tmp_path):
    import json

    ndt = make_ndt()
    preset = "conformer_conv"
    frontend.install_temporal_frontend(ndt, preset)
    frontend.save_frontend(ndt, tmp_path)
    path = tmp_path / frontend.CHECKPOINT
    saved = torch.load(path, weights_only=True)
    key = next(iter(saved["state"]))
    for change in ("preset", "missing", "unexpected", "shape"):
        state = saved["state"].copy()
        if change == "missing":
            del state[key]
        elif change == "unexpected":
            state["surprise"] = state[key]
        elif change == "shape":
            state[key] = state[key][:0]
        torch.save({"preset": "multiscale_conformer" if change == "preset" else preset, "state": state}, path)
        with pytest.raises(ValueError, match="preset|keys or shapes"):
            frontend.load_frontend(ndt, path)

    path.unlink()
    (tmp_path / "meta.json").write_text(json.dumps({"run": {"temporal_frontend": {"preset": preset}}}))
    with pytest.raises(FileNotFoundError, match="trained temporal frontend"):
        frontend.install_from_init(make_ndt(), preset, 0, tmp_path)
