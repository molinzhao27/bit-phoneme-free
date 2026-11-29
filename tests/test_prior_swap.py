"""Unit tests for P1 Diffusion Prior-Swap / Internal LM Subtraction and novel-word alignment."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_prior_swap as eps  # noqa: E402
from bit_experiments import prior_swap  # noqa: E402


def test_combine_prior_swap_identity_and_eos_protection():
    torch.manual_seed(0)
    V, ord_lim, mask_id = 30, 25, 29
    lc = torch.randn(4, V) * 2.0
    ln = torch.randn(4, V) * 2.0
    lb = torch.randn(4, V) * 2.0

    # 1. alpha=0, beta=0 matches exact log_softmax(lc) with mask_id=-inf
    lp0 = prior_swap.combine_prior_swap_logits(lc, ln, lb, alpha=0.0, beta=0.0, ordinary_limit=ord_lim, mask_id=mask_id)
    lc_m = lc.clone()
    lc_m[:, mask_id] = -torch.inf
    ref = F.log_softmax(lc_m, dim=-1)
    assert torch.allclose(lp0, ref, atol=1e-6)

    # 2. eos_protect=True preserves EXACT special/EOS probability mass for ANY alpha, beta!
    lp_ps = prior_swap.combine_prior_swap_logits(
        lc, ln, lb, alpha=0.7, beta=0.5, ordinary_limit=ord_lim, eos_protect=True, mask_id=mask_id
    )
    assert torch.allclose(lp_ps.exp().sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(lp_ps[:, ord_lim:].exp().sum(dim=-1), ref[:, ord_lim:].exp().sum(dim=-1), atol=1e-5)
    assert torch.allclose(lp_ps[:, ord_lim:], ref[:, ord_lim:], atol=1e-5)
    assert torch.isneginf(lp_ps[:, mask_id]).all()


def test_combine_prior_swap_rescues_novel_word_over_warped_b2t_prior():
    """Toy proof of mechanism: neural evidence supports novel token 5, warped ILM favors known token 2."""
    V, ord_lim = 20, 18
    # Known word token=2 has huge B2T prior (+4.0); novel word token=5 has lower B2T prior (-2.0)
    # Conditional LoRA slightly prefers known token 2 (3.0 vs 2.6) because of the warped prior!
    lc = torch.full((1, V), -5.0)
    lc[0, 2] = 3.0
    lc[0, 5] = 2.6

    ln = torch.full((1, V), -5.0)
    ln[0, 2] = 4.0
    ln[0, 5] = -2.0

    lb = torch.full((1, V), -2.0)
    lb[0, 2] = 0.0
    lb[0, 5] = 0.5  # open-vocab base LM finds novel word 5 natural in context

    assert lc.argmax().item() == 2  # baseline snaps to known B2T word
    out = prior_swap.combine_prior_swap_logits(lc, ln, lb, alpha=0.5, beta=0.5, ordinary_limit=ord_lim, eos_protect=True)
    assert out.argmax().item() == 5  # prior-swap rescues novel word!

    # Top-K gating + raw 1D penalty + conf_gate check
    seen_pen = torch.zeros(V)
    seen_pen[2] = 1.0  # token 2 seen in train, token 5 novel
    out_tk = prior_swap.combine_prior_swap_logits(
        lc, seen_pen, lb, alpha=2.0, beta=0.4, ordinary_limit=ord_lim, eos_protect=True,
        top_k_cond=5, prior_is_raw_penalty=True,
    )
    assert out_tk.argmax().item() == 5
    # Token 17 (outside top-5) must have -inf log-prob under top_k_cond=5
    assert torch.isneginf(out_tk[0, 17]).item()
    # EOS/special mass strictly preserved
    assert torch.allclose(out_tk[:, ord_lim:], F.log_softmax(lc, dim=-1)[:, ord_lim:], atol=1e-5)

    # Top-K placebo (alpha=0, beta=0, force_topk=True) MUST truncate outside top-K while preserving EOS mass
    out_pl = prior_swap.combine_prior_swap_logits(
        lc, None, None, alpha=0.0, beta=0.0, ordinary_limit=ord_lim, eos_protect=True,
        top_k_cond=5, force_topk=True,
    )
    assert torch.isneginf(out_pl[0, 17]).item()
    assert out_pl.argmax().item() == 2  # same argmax as baseline
    assert torch.allclose(out_pl[:, ord_lim:], F.log_softmax(lc, dim=-1)[:, ord_lim:], atol=1e-5)

    # apply_only_on_base_valid=True leaves base_pos_mask=False rows untouched
    lc2 = lc.repeat(2, 1)
    lb2 = lb.repeat(2, 1)
    bmask = torch.tensor([[True], [False]])
    out_bv = prior_swap.combine_prior_swap_logits(
        lc2, seen_pen, lb2, alpha=2.0, beta=0.4, ordinary_limit=ord_lim, eos_protect=True,
        top_k_cond=5, prior_is_raw_penalty=True, base_pos_mask=bmask, apply_only_on_base_valid=True,
    )
    assert out_bv[0].argmax().item() == 5  # base_valid row modified
    assert torch.allclose(out_bv[1], F.log_softmax(lc, dim=-1)[0], atol=1e-6)  # non-valid row untouched!


def test_setting_tag_distinguishes_threshold_and_placebo():
    t09 = eps.setting_tag(0.5, 0.35, "unigram_b2t", "base_causal", False, True, 32, None, True, False, 0.9, 713, False)
    t10 = eps.setting_tag(0.5, 0.35, "unigram_b2t", "base_causal", False, True, 32, None, True, False, 1.0, 713, False)
    pl0 = eps.setting_tag(0.0, 0.0, "placebo", "none", True, True, 32, None, False, False, 0.9, 713, False)
    pl1 = eps.setting_tag(0.0, 0.0, "placebo", "none", True, True, 32, None, True, False, 0.9, 713, False)
    pl_cg = eps.setting_tag(0.0, 0.0, "placebo", "none", True, True, 32, 0.9, True, False, 0.9, 713, False)
    b0 = eps.setting_tag(0.0, 0.0, "none", "none", False, True, 32, None, False, False, 0.9, 713, False)
    assert len({t09, t10, pl0, pl1, pl_cg, b0}) == 6
    assert "t0.9" in t09 and "t1" in t10 and "placebo" in pl0 and "bv1" in pl1 and "cg0.9" in pl_cg and "baseline" in b0


def test_guardrails_for_force_topk_and_split_test():
    import pytest

    lc = torch.randn(2, 20)
    with pytest.raises(ValueError, match="force_topk"):
        prior_swap.combine_prior_swap_logits(lc, force_topk=True, eos_protect=False, top_k_cond=5)
    with pytest.raises(ValueError, match="force_topk"):
        prior_swap.combine_prior_swap_logits(lc, force_topk=True, eos_protect=True, top_k_cond=None)
    with pytest.raises(ValueError, match="force_topk"):
        prior_swap.combine_prior_swap_logits(lc, force_topk=True, eos_protect=True, top_k_cond=0)

    ap = eps.build_arg_parser()
    args_blocked = ap.parse_args(["--run", "A_ssl_aero-1-audio-diffusion_s42", "--split", "test", "--out", "/tmp/x"])
    with pytest.raises(SystemExit):
        eps.validate_args(args_blocked)
    args_ok = ap.parse_args(["--run", "A_ssl_aero-1-audio-diffusion_s42", "--split", "test", "--allow-test-once", "--out", "/tmp/x"])
    eps.validate_args(args_ok)


def test_sentence_derived_priors_and_vocab_isolate_datasets():
    class _ToyTok:
        def __init__(self):
            self.m = {"alpha": 1, "beta": 2, "gamma": 3, "delta": 4}
        def encode(self, text, add_special_tokens=False):
            return [self.m[w] for w in text.split() if w in self.m]

    tok = _ToyTok()
    t15_sents = ["alpha alpha beta", "alpha beta"]
    t12_sents = ["gamma gamma delta", "delta"]
    p15 = prior_swap.build_token_priors_from_sentences(t15_sents, tok, vocab_size=10, ordinary_limit=8, device=torch.device("cpu"))
    p12 = prior_swap.build_token_priors_from_sentences(t12_sents, tok, vocab_size=10, ordinary_limit=8, device=torch.device("cpu"))
    assert p15["seen_b2t"][1].item() == 1.0 and p15["seen_b2t"][3].item() == 0.0
    assert p12["seen_b2t"][3].item() == 1.0 and p12["seen_b2t"][1].item() == 0.0
    v15 = eps.build_train_vocab_from_sentences(t15_sents)
    v12 = eps.build_train_vocab_from_sentences(t12_sents)
    assert v15["alpha"] == 3 and v15["gamma"] == 0
    assert v12["gamma"] == 2 and v12["alpha"] == 0


def test_denoise_loop_bv1_mask_for_beta0_and_base_diff_guard():
    import contextlib
    import types
    import pytest

    V, D, bs = 16, 4, 4
    FILLER_ID, EOS_ID, MASK_ID = 12, 13, 15

    class _FakeLLM:
        dtype = torch.float32
        def __init__(self):
            self.adapter_disabled = False
        @contextlib.contextmanager
        def disable_adapter(self):
            prev = self.adapter_disabled
            self.adapter_disabled = True
            try:
                yield
            finally:
                self.adapter_disabled = prev

    class _FakeModel:
        block_size = bs
        sampler = {"small_block_size": 4, "threshold": 0.99}
        eos_id = EOS_ID
        filler_id = FILLER_ID
        mask_id = MASK_ID

        def __init__(self):
            self.llm = _FakeLLM()
            self.emb = torch.nn.Embedding(V, D)
            self.head = torch.nn.Linear(D, V, bias=False)
            self.seen_calls = []

        def _parts(self):
            def _dec(inputs_embeds, past_key_values=None, use_cache=False, update_past_key_values=False, block_size=4):
                # Deterministic hidden state: encode slot index pattern via inputs_embeds shape
                self.seen_calls.append((int(inputs_embeds.shape[1]), block_size, self.llm.adapter_disabled))
                h = torch.zeros_like(inputs_embeds)
                return types.SimpleNamespace(last_hidden_state=h)

            def _lm_head(h):
                B, T, _ = h.shape
                out = torch.full((B, T, V), -5.0)
                if self.llm.adapter_disabled:
                    out[:, :, 5] = 2.0  # base prefers novel token 5
                else:
                    # Conditional slightly prefers seen token 2 (3.0) over novel token 5 (2.5);
                    # final position prefers EOS so loop terminates in 1 block
                    out[:, :, 2] = 3.0
                    out[:, :, 5] = 2.5
                    if T >= 3:
                        out[:, -2, EOS_ID] = 6.0  # shifted to last slot of block
                return out

            return _dec, _lm_head, self.emb

        def prepare_embeds(self, input_ids, spikes, spikes_mask, spikes_ts, ds_name, day_idx):
            return spikes, torch.zeros((1, 2, D)), spikes_mask, None

        def _prefix(self, txt0, sp, sm, split, n_prompt):
            return torch.zeros((bs, D))

        def _align(self, x):
            return x

        @contextlib.contextmanager
        def _layout(self, training=False):
            yield

        def _finished(self, slots, eos):
            return bool((slots == eos).any() and (slots[: (slots == eos).nonzero(as_tuple=False)[0].item()] != self.mask_id).all()) if (slots == eos).any() else False

    model = _FakeModel()
    batch = {
        "input_ids": torch.zeros((1, 2), dtype=torch.long),
        "spikes": torch.zeros((1, 2, D)),
        "spikes_mask": torch.ones((1, 2), dtype=torch.bool),
        "spikes_timestamp": torch.zeros((1, 2)),
        "input_split": torch.tensor([1]),
    }
    priors = {
        "unigram_b2t": torch.zeros(V),
        "seen_b2t": torch.zeros(V),
    }
    priors["seen_b2t"][2] = 1.0

    # base_diff + apply_only_on_base_valid must raise ValueError
    with pytest.raises(ValueError, match="base_diff"):
        prior_swap.prior_swap_denoise_trial(
            model, batch, alpha=1.0, beta=0.5, prior_mode="seen_b2t", base_mode="base_diff",
            apply_only_on_base_valid=True, b2t_priors=priors, top_k_cond=4, max_new_tokens=8,
        )

    # beta=0 with bv1=True must run cleanly without crashing and rescue novel token 5 via seen_b2t
    ids_b0, passes_b0 = prior_swap.prior_swap_denoise_trial(
        model, batch, alpha=2.0, beta=0.0, prior_mode="seen_b2t", base_mode="base_causal",
        apply_only_on_base_valid=True, b2t_priors=priors, top_k_cond=4, max_new_tokens=8,
    )
    assert passes_b0 >= 1 and 5 in ids_b0

    # beta>0 with bv1=True exercises disable_adapter() block_size=1 causal path
    model.seen_calls.clear()
    ids_both, passes_both = prior_swap.prior_swap_denoise_trial(
        model, batch, alpha=2.0, beta=0.5, prior_mode="seen_b2t", base_mode="base_causal",
        apply_only_on_base_valid=True, b2t_priors=priors, top_k_cond=4, max_new_tokens=8,
    )
    assert passes_both >= 1 and 5 in ids_both
    assert any(bs_call == 1 and dis for (_t, bs_call, dis) in model.seen_calls)


def test_align_null_prefix_modulo_block_size():
    bs = 32
    filler = torch.ones((1, 8))
    for cond_len in (32, 33, 47, 64, 95):
        for null_len in (5, 11, 32, 37):
            p_null = torch.zeros((null_len, 8))
            aligned = prior_swap._align_null_prefix_to_cond(p_null, cond_len, bs, filler)
            assert aligned.shape[0] % bs == cond_len % bs
            assert aligned.shape[0] >= null_len


def test_novel_word_alignment_and_metrics():
    vocab = Counter({"the": 500, "cat": 50, "sat": 20, "mat": 10, "bat": 5})
    # "raccoon" is novel (count=0)
    df = pd.DataFrame([
        {"reference": "the raccoon sat", "decoded": "the cat sat", "seen_in_train": False, "passes": 3},
        {"reference": "the raccoon sat", "decoded": "the raccoon sat", "seen_in_train": False, "passes": 3},
    ])
    m = eps.per_trial_metrics(df, vocab)
    assert m["novel_recall"][:, 0].sum() == 1.0  # 1 hit out of 2 novel tokens
    assert m["novel_recall"][:, 1].sum() == 2.0
    assert m["novel_snap_known"][:, 0].sum() == 1.0  # wrong novel "raccoon" -> known word "cat"
    assert m["novel_snap_known"][:, 1].sum() == 1.0
