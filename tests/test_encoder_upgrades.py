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
