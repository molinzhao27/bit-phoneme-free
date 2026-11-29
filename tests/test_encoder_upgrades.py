"""CPU unit tests for Phase 1 & Phase 2 encoder upgrades (E1 augment, E2 day adapter, E3 subword CTC)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments import day_adapter, encoder_augment, subword_ctc  # noqa: E402
from bit_experiments.stage2 import PadMaskedSmoothing  # noqa: E402


class _IdentitySmooth(torch.nn.Module):
    def forward(self, x):
        return x


def test_neural_augment_preserves_padding_and_eval_is_exact():
    inner = PadMaskedSmoothing(_IdentitySmooth())
    aug = encoder_augment.NeuralAugment(
        inner,
        white_noise_sd=0.6,
        constant_offset_sd=0.15,
        time_mask_spans=2,
        time_mask_max_bins=8,
        channel_dropout=0.2,
    )
    torch.manual_seed(0)
    x = torch.randn(3, 40, 16)
    x[0, 30:, :] = -100.0
    x[2, 20:, :] = -100.0

    # Eval mode must be bit-identical to inner
    aug.eval()
    assert torch.equal(aug(x), inner(x))

    # Train mode must alter valid bins while keeping -100 padding bit-exact
    aug.train()
    y = aug(x)
    assert torch.all(y[0, 30:, :] == -100.0)
    assert torch.all(y[2, 20:, :] == -100.0)
    assert not torch.allclose(y[1], x[1])
    assert torch.isfinite(y).all()


def test_orthogonal_day_adapter_identity_orthogonality_and_fallback():
    ad = day_adapter.OrthogonalDayAdapter(num_days=5, dim=16, scale_mode="scalar", l2_identity=1e-3)
    x = torch.randn(4, 10, 16)
    days = torch.tensor([0, 2, 4, 99])  # 99 is out of range -> identity fallback

    # Exact identity at initialization
    y0 = ad(x, day_idx=days)
    assert torch.allclose(y0, x, atol=1e-6)
    assert float(ad.reg_loss().item()) == 0.0

    # Perturb skew_raw only -> exact SO(D) rotation preserves norms on every valid day
    with torch.no_grad():
        ad.skew_raw.copy_(torch.randn_like(ad.skew_raw) * 0.3)
    rots = ad.rotation_matrices(torch.arange(5))
    eye = torch.eye(16).unsqueeze(0).expand(5, -1, -1)
    assert torch.allclose(rots @ rots.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.det(rots), torch.ones(5), atol=1e-5)

    y1 = ad(x, day_idx=days)
    # Valid days rotated with preserved norms; unseen day 99 unchanged
    assert torch.allclose(y1[:3].norm(dim=-1), x[:3].norm(dim=-1), atol=1e-5)
    assert not torch.allclose(y1[0], x[0])
    assert torch.equal(y1[3], x[3])
    assert float(ad.reg_loss().item()) > 0.0

    # Gradient flows through matrix_exp, shift, and log_scale
    loss = (y1 ** 2).sum() + ad.reg_loss()
    loss.backward()
    assert ad.skew_raw.grad is not None and ad.skew_raw.grad[0].abs().sum() > 0


def test_affine_day_adapter_identity_and_grad():
    ad = day_adapter.AffineDayAdapter(num_days=4, dim=12, use_softsign=False, l2_identity=1e-3)
    x = torch.randn(3, 8, 12)
    days = torch.tensor([0, 1, -1])
    assert torch.allclose(ad(x, day_idx=days), x, atol=1e-6)
    with torch.no_grad():
        ad.delta_w.normal_(0, 0.1)
    y = ad(x, day_idx=days)
    assert not torch.allclose(y[0], x[0])
    assert torch.equal(y[2], x[2])
    (y.sum() + ad.reg_loss()).backward()
    assert ad.delta_w.grad is not None and ad.delta_w.grad[0].abs().sum() > 0


def test_procrustes_day_map_exact_recovery():
    torch.manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    mu_s = torch.randn(16)
    mu_r = torch.randn(16)
    scale = 1.75
    x_src = torch.randn(200, 16) + mu_s
    x_ref = scale * ((x_src - mu_s) @ q) + mu_r

    m = day_adapter.fit_procrustes_day_map(x_src, x_ref)
    pred = day_adapter.apply_procrustes_day_map(x_src, m)
    assert torch.allclose(pred, x_ref, atol=1e-4)
    assert torch.allclose(m["scale"], torch.tensor(scale), atol=1e-4)


def test_char_and_bpe_tokenizers_roundtrip_and_ctc_decode(tmp_path: Path):
    sents = [
        "hello world this is a test",
        "the quick brown fox jumps over the lazy dog",
        "hello there the testing world is great",
        "she sells seashells by the seashore",
    ]
    char_tok = subword_ctc.build_tokenizer("char")
    assert char_tok.vocab_size == 28
    for s in sents:
        ids = char_tok.encode(s)
        assert all(1 <= i < 28 for i in ids)
        assert char_tok.decode(ids) == subword_ctc.clean_for_ctc(s)

    bpe_tok = subword_ctc.build_tokenizer("bpe", vocab_size=48, train_sentences=sents)
    assert 28 < bpe_tok.vocab_size <= 48
    for s in sents + ["unseen brand new vocabulary xyz"]:
        ids = bpe_tok.encode(s)
        assert bpe_tok.decode(ids) == subword_ctc.clean_for_ctc(s)

    # Save / reload round-trip
    p = tmp_path / "vocab.json"
    subword_ctc.save_tokenizer(bpe_tok, p)
    reloaded = subword_ctc.load_tokenizer(p)
    assert reloaded.encode(sents[0]) == bpe_tok.encode(sents[0])

    # Greedy CTC collapse (blanks + repeats)
    # Encode "hi" -> [h, i]
    hi_ids = char_tok.encode("hi")
    seq = [0, hi_ids[0], hi_ids[0], 0, hi_ids[1], hi_ids[1], 0]
    logits = torch.full((1, len(seq), char_tok.vocab_size), -10.0)
    for t, tid in enumerate(seq):
        logits[0, t, tid] = 0.0
    hyps = subword_ctc.greedy_ctc_decode(logits, torch.tensor([len(seq)]), char_tok)
    assert hyps == ["hi"]

    sc = subword_ctc.score_ctc_predictions(["hello world", "hi"], ["hello word", "hi"], np.array([True, False]))
    assert 0.0 < sc["cer"] < 0.2
    assert sc["wer_unseen"] == 0.0


def test_aux_ctc_head_loss_and_grad():
    head = subword_ctc.AuxCTCHead(hidden_size=32, vocab_size=28, lambda_ctc=0.3)
    h = torch.randn(2, 20, 32, requires_grad=True)
    m = torch.ones(2, 20, dtype=torch.long)
    m[1, 15:] = 0
    tgt = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
    lens = torch.tensor([3, 2], dtype=torch.long)
    loss = head(h, m, tgt, lens)
    assert torch.isfinite(loss) and float(loss.item()) > 0
    loss.backward()
    assert h.grad is not None and h.grad.abs().sum() > 0


def test_clean_encoder_state_dict_unwraps_wrappers():
    import train_stage1_ctc
    from bit_experiments import stage1

    cfg = stage1.bit_sentence_config("willett_2023_text")
    ndt_ref, _ = stage1.build_encoder(cfg, None)
    ref_keys = set(ndt_ref.encoder.state_dict().keys())

    ndt, _ = stage1.build_encoder(cfg, None)
    ndt.encoder.smooth_and_noise = PadMaskedSmoothing(ndt.encoder.smooth_and_noise)
    encoder_augment.install_augment(ndt, "b2t_default")
    day_adapter.install_day_adapter(ndt, "ortho_post", num_days=4, dataset_idx=1)

    cleaned = train_stage1_ctc.clean_encoder_state_dict(ndt.encoder)
    assert set(cleaned.keys()) == ref_keys
    # Verify clean state dict loads strictly into a stock NDT encoder
    ndt_ref.encoder.load_state_dict(cleaned, strict=True)


def test_block_diagonal_orthogonal_adapter_4x128_wire_pairing_and_orthogonality():
    ad = day_adapter.BlockDiagonalOrthogonalDayAdapter(
        num_days=4, dim=16, num_blocks=4, wire_paired=True, scale_mode="channel", l2_identity=1e-3,
    )
    x = torch.randn(3, 6, 16)
    days = torch.tensor([0, 2, 99])
    # Identity at init
    assert torch.allclose(ad(x, day_idx=days), x, atol=1e-6)
    assert float(ad.reg_loss().item()) == 0.0

    # Verify wire pairing: block 0 pairs channels [0,1] (TX) with [8,9] (SBP)
    assert ad.perm[:4].tolist() == [0, 1, 8, 9]
    assert ad.perm[4:8].tolist() == [2, 3, 10, 11]

    with torch.no_grad():
        ad.skew_raw.normal_(0, 0.3)
    rots = ad.rotation_matrices(torch.arange(4))
    assert rots.shape == (4, 4, 4, 4)
    eye = torch.eye(4).view(1, 1, 4, 4).expand(4, 4, -1, -1)
    assert torch.allclose(rots @ rots.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.det(rots), torch.ones(4, 4), atol=1e-5)

    y = ad(x, day_idx=days)
    # Block-wise norms preserved (no cross-array mixing), unseen day 99 unchanged
    assert torch.allclose(y[:2].norm(dim=-1), x[:2].norm(dim=-1), atol=1e-5)
    assert torch.equal(y[2], x[2])
    # Verify zero cross-array leakage: perturbing block 1 inputs cannot affect block 0 outputs
    x_mod = x.clone()
    x_mod[:, :, [2, 3, 10, 11]] += 5.0
    y_mod = ad(x_mod, day_idx=days)
    assert torch.allclose(y_mod[:, :, [0, 1, 8, 9]], y[:, :, [0, 1, 8, 9]], atol=1e-6)
    (y.sum() + ad.reg_loss()).backward()
    assert ad.skew_raw.grad is not None and ad.skew_raw.grad[0].abs().sum() > 0


def test_stage2_day_adapter_preserves_forward_signature_and_scales_losses(tmp_path: Path):
    import inspect
    import types
    from bit_experiments import stage1, stage2
    from utils.eval_phoneme import get_model_inputs

    cfg = stage1.bit_sentence_config("willett_2023_text")
    ndt, _ = stage1.build_encoder(cfg, None)

    class _FakeStage2(torch.nn.Module):
        def __init__(self, ndt_mod):
            super().__init__()
            self.neural_encoder = ndt_mod
            self.llm = torch.nn.Linear(4, 4)
            for p in self.llm.parameters():
                p.requires_grad_(False)

        def prepare_neural_embeds(self, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
            h, m, *_ = self.neural_encoder.encoder(spikes, spikes_mask, spikes_timestamp, dataset_name, force_mask=False)
            return h, m

        def forward(self, input_ids, attention_mask, input_split, spikes, spikes_mask, spikes_timestamp,
                    spikes_lengths, targets=None, dataset_name=None, day_idx=None):
            h, m = self.prepare_neural_embeds(spikes, spikes_mask, spikes_timestamp, dataset_name, day_idx)
            # Simulate batch-summed main loss with n_examples=50
            loss = (h.sum() * 0.0) + 10.0
            return types.SimpleNamespace(loss=loss, n_examples=50)

    class _FakeLLMTok:
        def decode(self, ids, skip_special_tokens=True):
            return "hello"

    m = _FakeStage2(ndt)
    m.neural_encoder.encoder.smooth_and_noise = PadMaskedSmoothing(m.neural_encoder.encoder.smooth_and_noise)
    day_adapter.install_day_adapter(m, "ortho_pre", num_days=4, dataset_idx=1)

    # 1. Even WITHOUT aux_ctc, inspect.signature and BIT's get_model_inputs must see all exact named args!
    params = list(inspect.signature(m.forward).parameters.keys())
    assert params == [
        "input_ids", "attention_mask", "input_split", "spikes", "spikes_mask",
        "spikes_timestamp", "spikes_lengths", "targets", "dataset_name", "day_idx",
    ]
    assert "day_idx" in get_model_inputs(m) and "input_ids" in get_model_inputs(m)

    # 2. reg_loss must be scaled by out.n_examples (50x), not left at 1x
    ad = day_adapter.find_day_adapter(m)
    with torch.no_grad():
        ad.skew_raw.fill_(0.2)
        ad.shift.fill_(0.5)
    m.train()
    spikes = torch.randn(2, 20, 256)
    smask = torch.ones(2, 20, dtype=torch.long)
    ts = torch.arange(20).unsqueeze(0).expand(2, -1)
    out = m(
        input_ids=torch.zeros(2, 4, dtype=torch.long),
        attention_mask=torch.ones(2, 4, dtype=torch.long),
        input_split=torch.tensor([1, 1]),
        spikes=spikes, spikes_mask=smask, spikes_timestamp=ts,
        spikes_lengths=torch.tensor([20, 20]),
        targets=torch.tensor([[1, 2], [1, 2]]),
        dataset_name=torch.tensor([1, 1]),
        day_idx=torch.tensor([0, 1]),
    )
    expected_reg = 50.0 * float(ad.reg_loss().item())
    assert abs(float(out.loss.item()) - (10.0 + expected_reg)) < 1e-4

    # 3. Pretrained ctc_head.bin loads into aux_ctc_head.proj and aux_ctc loss is scaled by n_examples
    char_tok = subword_ctc.build_tokenizer("char")
    head_ref = torch.nn.Sequential(torch.nn.LayerNorm(384), torch.nn.Linear(384, char_tok.vocab_size))
    with torch.no_grad():
        head_ref[1].bias.fill_(0.123)
    head_file = tmp_path / "ctc_head.bin"
    torch.save(head_ref.state_dict(), head_file)

    ctc_rep = subword_ctc.install_aux_ctc_with_llm_tokenizer(
        m, "char", char_tok, _FakeLLMTok(), init_head_path=head_file
    )
    assert ctc_rep["head_loaded_from_init"] is True
    assert torch.allclose(m.aux_ctc_head.proj[1].bias, head_ref[1].bias)

    # 4. slim_checkpoint saved WITH aux_ctc_head must load cleanly into an eval-only model WITHOUT aux_ctc_head!
    ckpt_dir = tmp_path / "BEST"
    ckpt_dir.mkdir()
    stage2.save_slim_resume_state(m, ckpt_dir, epoch=1)
    ndt2, _ = stage1.build_encoder(cfg, None)
    m_eval = _FakeStage2(ndt2)
    m_eval.neural_encoder.encoder.smooth_and_noise = PadMaskedSmoothing(m_eval.neural_encoder.encoder.smooth_and_noise)
    day_adapter.install_day_adapter(m_eval, "ortho_pre", num_days=4, dataset_idx=1)
    load_rep = stage2.load_model_state(m_eval, ckpt_dir)
    assert load_rep["ignored_aux_ctc"] == 4
    assert torch.allclose(day_adapter.find_day_adapter(m_eval).shift, ad.shift)
