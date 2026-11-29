"""P1: Diffusion Prior-Swap / Internal LM Subtraction (ILME / Empirical B2T Prior + Base Causal LM).

Core discovery from Novel-Word Logit X-Ray on T15 Stage-2 Diffusion (`A_ssl_aero-1-audio-diffusion_s42` &
`B_ssl_aero-1-audio-diffusion_s42`):
  - On Arm A Diffusion, the true novel word (absent from the 3,744-word B2T training vocab) is ALREADY at
    median rank 3.0 (64.6% Top-5, 72.3% Top-20) inside P_LoRA(y | x)'s own logits — losing by ~2 nats to
    phonetically similar memorized B2T training words (`eggs` vs `aids`, `distances` vs `dictionaries`).
  - Naive contextual null subtraction (`-a * log P_LoRA(null, canvas)`) destroys bidirectional right-context
    modeling (`the ___ canyon -> grand`), whereas **Top-K Acoustic-Gated Context-Preserving Prior-Swap**:
        u_tilde[topK] = u_cond[topK] - alpha * prior_pen[topK] + beta * u_base_causal[topK]
    with `prior_pen` = empirical B2T training token log-prior (`unigram_b2t`, `log1p_b2t`, or `seen_b2t`)
    and `u_base_causal` from `disable_adapter()` (`block_size=1`, zero extra VRAM, zero `<MASK>` OOD)
    rescues novel words while preserving bidirectional context and exact `P_cond(EOS)`.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

PriorMode = Literal["unigram_b2t", "log1p_b2t", "seen_b2t", "prompt_only", "mean_neural", "zero_neural"]
BaseMode = Literal["base_causal", "base_diff"]


def build_token_priors_from_sentences(
    sentences,
    tokenizer,
    vocab_size: int,
    ordinary_limit: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute exact training BPE token priors from an iterable of training sentences.

    Returns float32 tensors of shape `[vocab_size]` on `device`:
      - `unigram_b2t`: smoothed `log P_train(tok)` over `[0, ordinary_limit)`
      - `log1p_b2t`: `log(1 + count(tok))` (0 for novel tokens, smooth frequency penalty for seen tokens)
      - `seen_b2t`: binary `1.0` if `count(tok) > 0` else `0.0`
    """
    trans = str.maketrans("", "", string.punctuation.replace("'", ""))
    counts = np.zeros(vocab_size, dtype=np.float64)
    K = min(int(ordinary_limit), int(vocab_size))
    n_sent = 0
    for raw in sentences:
        if raw is None:
            continue
        s = str(raw).translate(trans).lower().strip()
        n_sent += 1
        for tid in tokenizer.encode(s, add_special_tokens=False):
            if 0 <= tid < K:
                counts[tid] += 1.0
    if n_sent == 0:
        raise ValueError("build_token_priors_from_sentences received 0 non-empty training sentences")

    p_uni = (counts[:K] + 0.5) / (counts[:K].sum() + 0.5 * K)
    unigram = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    unigram[:K] = torch.from_numpy(np.log(p_uni)).float().to(device)

    log1p = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    log1p[:K] = torch.from_numpy(np.log1p(counts[:K])).float().to(device)

    seen = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    seen[:K] = torch.from_numpy((counts[:K] > 0).astype(np.float32)).float().to(device)

    return {"unigram_b2t": unigram, "log1p_b2t": log1p, "seen_b2t": seen}


def build_b2t_token_priors(
    data_root: Path,
    tokenizer,
    vocab_size: int,
    ordinary_limit: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute exact B2T training BPE token priors over all T15 training sentences (`data_train.hdf5`)."""
    import h5py

    h5_root = data_root / "brandman_2024_text" / "hdf5_data_final"
    files = sorted(h5_root.glob("*/data_train.hdf5"))
    if not files:
        raise FileNotFoundError(f"No data_train.hdf5 found under {h5_root}")

    sentences: list[str] = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            for k in f.keys():
                if not k.startswith("trial_"):
                    continue
                raw = f[k].attrs.get("sentence_label", "")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="ignore")
                elif isinstance(raw, np.ndarray):
                    raw = bytes(raw.tolist()).decode("utf-8", errors="ignore").rstrip("\x00")
                sentences.append(str(raw))
    return build_token_priors_from_sentences(sentences, tokenizer, vocab_size, ordinary_limit, device)


def combine_prior_swap_logits(
    logits_cond: torch.Tensor,
    logits_null: torch.Tensor | None = None,
    logits_base: torch.Tensor | None = None,
    *,
    alpha: float = 0.0,
    beta: float = 0.0,
    ordinary_limit: int = 151643,
    eos_protect: bool = True,
    mask_id: int | None = None,
    base_pos_mask: torch.Tensor | None = None,
    top_k_cond: int | None = None,
    force_topk: bool = False,
    prior_is_raw_penalty: bool = False,
    apply_only_on_base_valid: bool = False,
    conf_gate: float | None = None,
    renorm_temp: bool = False,
) -> torch.Tensor:
    """Combine conditional, internal/empirical prior, and base-LM logits in log-probability space.

    Key protections:
      - `alpha == 0 and beta == 0 and not force_topk`: returns exact `F.log_softmax(logits_cond, dim=-1)`.
      - `force_topk=True` with `alpha == 0 and beta == 0`: runs the exact Top-K truncation + EOS-preserving
        renormalization placebo control (isolating commit-schedule effects from prior-swap).
      - `eos_protect=True`: modifies strictly inside `[0, ordinary_limit)` and preserves exact `P_cond(special)`
        and `P_cond(ordinary)` masses.
      - `top_k_cond=K`: restricts prior-swap reweighting strictly to the top-`K` ordinary acoustic candidates
        of `logits_cond`, preventing rare non-word / subword hallucinations outside the neural support.
      - `prior_is_raw_penalty=True`: treats `logits_null` directly as an already-computed penalty vector
        (e.g. `log P_B2T`, `log1p(count)`, or `I[seen]`) instead of applying `log_softmax` to it.
      - `apply_only_on_base_valid=True`: restricts `-alpha`, `+beta`, and Top-K truncation strictly to
        `base_pos_mask`. Because committed slots before `first_mask` are ignored by the sampler, inside
        block denoising this applies only to the first masked slot per pass (plus slot 0 of each new block).
      - `conf_gate`: if set (e.g. `0.95`), leaves positions whose baseline `max P_cond >= conf_gate` untouched.
    """
    lc = logits_cond.float().clone()
    if mask_id is not None:
        lc[..., mask_id] = -torch.inf
    lp_cond = F.log_softmax(lc, dim=-1)

    if force_topk and (not eos_protect or top_k_cond is None or int(top_k_cond) <= 0):
        raise ValueError("force_topk=True requires eos_protect=True and top_k_cond > 0")

    if alpha == 0.0 and beta == 0.0 and not force_topk:
        return lp_cond

    ln = None
    if alpha != 0.0:
        if logits_null is None:
            raise ValueError("alpha != 0 requires logits_null")
        ln = logits_null.float()
        if not prior_is_raw_penalty:
            ln = ln.clone()
            if mask_id is not None:
                ln[..., mask_id] = -torch.inf

    lb = None
    if beta != 0.0:
        if logits_base is None:
            raise ValueError("beta != 0 requires logits_base")
        lb = logits_base.float().clone()
        if mask_id is not None:
            lb[..., mask_id] = -torch.inf

    temp_div = (1.0 - alpha + beta) if (renorm_temp and (1.0 - alpha + beta) > 0.1) else 1.0

    # Determine which positions are eligible for modification
    active_mask = None
    if apply_only_on_base_valid and base_pos_mask is not None:
        active_mask = base_pos_mask.bool()
    if conf_gate is not None:
        max_p = lp_cond.exp().max(dim=-1, keepdim=True).values
        uncertain = max_p < float(conf_gate)
        active_mask = uncertain if active_mask is None else (active_mask & uncertain)

    if not eos_protect:
        comb = lp_cond.clone()
        if ln is not None:
            pen = ln if prior_is_raw_penalty else F.log_softmax(ln, dim=-1)
            comb = comb - alpha * pen
        if lb is not None:
            term_b = beta * F.log_softmax(lb, dim=-1)
            if base_pos_mask is not None:
                term_b = torch.where(base_pos_mask, term_b, torch.zeros_like(term_b))
            comb = comb + term_b
        if temp_div != 1.0:
            comb = comb / temp_div
        if mask_id is not None:
            comb[..., mask_id] = -torch.inf
        out = F.log_softmax(comb, dim=-1)
        return torch.where(active_mask, out, lp_cond) if active_mask is not None else out

    # EOS-protected prior-swap inside ordinary vocabulary [0, K)
    K = min(int(ordinary_limit), lc.shape[-1])
    u_cond = F.log_softmax(lc[..., :K], dim=-1)

    if top_k_cond is not None and 0 < int(top_k_cond) < K:
        tk = int(top_k_cond)
        top_vals, top_idx = torch.topk(u_cond, tk, dim=-1)
        s = top_vals.clone()
        if ln is not None:
            pen_full = ln[..., :K] if prior_is_raw_penalty else F.log_softmax(ln[..., :K], dim=-1)
            # Broadcast pen_full if 1D [K] to match top_idx shape
            if pen_full.ndim == 1:
                pen_sel = pen_full[top_idx]
            else:
                pen_sel = pen_full.gather(-1, top_idx)
            s = s - alpha * pen_sel
        if lb is not None:
            lb_lp = F.log_softmax(lb[..., :K], dim=-1)
            lb_sel = lb_lp.gather(-1, top_idx)
            term_b = beta * lb_sel
            if base_pos_mask is not None:
                term_b = torch.where(base_pos_mask, term_b, torch.zeros_like(term_b))
            s = s + term_b
        if temp_div != 1.0:
            s = s / temp_div
        s_lp = F.log_softmax(s, dim=-1)
        u_tilde = torch.full_like(u_cond, -torch.inf)
        u_tilde.scatter_(-1, top_idx, s_lp)
    else:
        u_comb = u_cond.clone()
        if ln is not None:
            pen_full = ln[..., :K] if prior_is_raw_penalty else F.log_softmax(ln[..., :K], dim=-1)
            u_comb = u_comb - alpha * pen_full
        if lb is not None:
            term_b = beta * F.log_softmax(lb[..., :K], dim=-1)
            if base_pos_mask is not None:
                term_b = torch.where(base_pos_mask, term_b, torch.zeros_like(term_b))
            u_comb = u_comb + term_b
        if temp_div != 1.0:
            u_comb = u_comb / temp_div
        u_tilde = F.log_softmax(u_comb, dim=-1)

    log_p_ord = torch.logsumexp(lp_cond[..., :K], dim=-1, keepdim=True)
    out = lp_cond.clone()
    out[..., :K] = u_tilde + log_p_ord
    if active_mask is not None:
        out = torch.where(active_mask, out, lp_cond)
    return out


def _align_null_prefix_to_cond(
    prefix_null: torch.Tensor,
    cond_len: int,
    block_size: int,
    filler_embed: torch.Tensor,
) -> torch.Tensor:
    """Left-pad `prefix_null` with `<|endoftext|>` so `len(prefix_null) % block_size == cond_len % block_size`."""
    pad_n = (cond_len - int(prefix_null.shape[0])) % block_size
    if pad_n == 0:
        return prefix_null
    return torch.cat([filler_embed.expand(pad_n, -1).to(prefix_null.dtype), prefix_null], dim=0)


@torch.no_grad()
def compute_mean_neural_embed(model, decoder_helper, train_dataset_split, n_trials: int = 64) -> torch.Tensor:
    """Compute global mean projected neural-token embedding [D] over the first `n_trials` training trials."""
    total = None
    count = 0
    n = min(int(n_trials), len(train_dataset_split))
    for i in range(n):
        inp = decoder_helper.inputs(train_dataset_split, i)
        spikes_embeds, _text_embeds, spikes_mask, _ = model.prepare_embeds(
            inp["input_ids"], inp["spikes"], inp["spikes_mask"], inp["spikes_timestamp"],
            inp.get("dataset_name"), inp.get("day_idx"),
        )
        valid = spikes_embeds[0][spikes_mask[0].bool()].float()
        if valid.numel() == 0:
            continue
        s = valid.sum(dim=0)
        total = s if total is None else (total + s)
        count += int(valid.shape[0])
    if total is None or count == 0:
        raise RuntimeError("No valid neural tokens found when computing mean_neural_embed")
    return (total / float(count)).to(dtype=model.llm.dtype)


@torch.no_grad()
def prior_swap_denoise_trial(
    model,
    batch: dict,
    *,
    alpha: float = 0.0,
    beta: float = 0.0,
    prior_mode: PriorMode = "unigram_b2t",
    base_mode: BaseMode = "base_causal",
    eos_protect: bool = True,
    top_k_cond: int | None = 32,
    force_topk: bool = False,
    apply_only_on_base_valid: bool = False,
    conf_gate: float | None = None,
    renorm_temp: bool = False,
    b2t_priors: dict[str, torch.Tensor] | None = None,
    mean_neural_embed: torch.Tensor | None = None,
    max_new_tokens: int = 25,
    threshold: float | None = None,
) -> tuple[list[int], int]:
    """Run block-diffusion decoding with Prior-Swap / Empirical B2T Prior Subtraction on a single trial."""
    decoder, lm_head, embed = model._parts()
    bs = int(model.block_size)
    sbs = int(model.sampler["small_block_size"])
    thr = float(model.sampler["threshold"] if threshold is None else threshold)
    eos = int(model.eos_id)
    mask_id = int(model.mask_id)
    ordinary_limit = min(int(model.filler_id), eos)

    spikes_embeds, text_embeds, spikes_mask, _ = model.prepare_embeds(
        batch["input_ids"], batch["spikes"], batch["spikes_mask"], batch["spikes_timestamp"],
        batch.get("dataset_name"), batch.get("day_idx"),
    )
    split = int(batch["input_split"][0])
    n_prompt = int(text_embeds.shape[1])
    dtype = model.llm.dtype
    dev = text_embeds.device

    sp_real = spikes_embeds[0].to(dtype)
    txt0 = text_embeds[0].to(dtype)
    sm0 = spikes_mask[0]
    prefix_cond = model._align(model._prefix(txt0, sp_real, sm0, split, n_prompt)).to(dtype)

    is_empirical = prior_mode in ("unigram_b2t", "log1p_b2t", "seen_b2t")
    use_null_model = (alpha != 0.0) and (not is_empirical)
    use_base = beta != 0.0
    if apply_only_on_base_valid and use_base and base_mode == "base_diff":
        raise ValueError("apply_only_on_base_valid=True is only defined for base_mode='base_causal', not 'base_diff'")
    if force_topk and (not eos_protect or top_k_cond is None or int(top_k_cond) <= 0):
        raise ValueError("force_topk=True requires eos_protect=True and top_k_cond > 0")
    static_prior = None
    if alpha != 0.0 and is_empirical:
        if b2t_priors is None or prior_mode not in b2t_priors:
            raise ValueError(f"prior_mode={prior_mode!r} requires b2t_priors dict")
        static_prior = b2t_priors[prior_mode].to(dev)

    filler_emb = embed(torch.tensor([model.filler_id], device=dev)).to(dtype)

    prefix_null = None
    if use_null_model:
        if prior_mode == "prompt_only":
            prefix_null = _align_null_prefix_to_cond(txt0[:n_prompt], int(prefix_cond.shape[0]), bs, filler_emb)
        elif prior_mode == "zero_neural":
            prefix_null = model._align(model._prefix(txt0, torch.zeros_like(sp_real), sm0, split, n_prompt)).to(dtype)
        elif prior_mode == "mean_neural":
            if mean_neural_embed is None:
                raise ValueError("prior_mode='mean_neural' requires mean_neural_embed")
            sp_mean = mean_neural_embed.to(dev, dtype).view(1, -1).expand_as(sp_real).clone()
            prefix_null = model._align(model._prefix(txt0, sp_mean, sm0, split, n_prompt)).to(dtype)

    prefix_base_diff = None
    if use_base and base_mode == "base_diff":
        prefix_base_diff = _align_null_prefix_to_cond(txt0[:n_prompt], int(prefix_cond.shape[0]), bs, filler_emb)

    cache_cond = DynamicCache()
    cache_null = DynamicCache() if use_null_model else None
    cache_base_diff = DynamicCache() if (use_base and base_mode == "base_diff") else None

    def _run_one(x: torch.Tensor, cache: DynamicCache, commit: bool, disable_lora: bool = False) -> torch.Tensor:
        if disable_lora:
            with model.llm.disable_adapter():
                h = decoder(
                    inputs_embeds=x[None], past_key_values=cache, use_cache=True,
                    update_past_key_values=commit, block_size=bs,
                ).last_hidden_state
                logits = lm_head(h)[0].float()
        else:
            h = decoder(
                inputs_embeds=x[None], past_key_values=cache, use_cache=True,
                update_past_key_values=commit, block_size=bs,
            ).last_hidden_state
            logits = lm_head(h)[0].float()
        logits[:, mask_id] = -torch.inf
        return logits

    def _run_base_causal_for_block(committed_out: list[int], cur_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_slots = int(cur_slots.shape[0])
        masks_at = (cur_slots == mask_id).nonzero(as_tuple=False).flatten()
        first_mask = int(masks_at[0].item()) if masks_at.numel() > 0 else (n_slots - 1)
        seq_ids = [model.filler_id] + list(committed_out) + cur_slots[:first_mask].tolist()
        seq_t = torch.tensor(seq_ids, device=dev, dtype=torch.long)
        x_base = embed(seq_t).to(dtype)
        with model.llm.disable_adapter():
            h = decoder(
                inputs_embeds=x_base[None], past_key_values=None, use_cache=False, block_size=1,
            ).last_hidden_state
            all_logits = lm_head(h)[0].float()
        offset = len(committed_out)
        pred_slice = all_logits[offset : offset + first_mask + 1]
        out_logits = torch.zeros((n_slots, pred_slice.shape[-1]), device=dev, dtype=torch.float32)
        out_logits[: first_mask + 1] = pred_slice
        valid_mask = torch.zeros((n_slots, 1), device=dev, dtype=torch.bool)
        valid_mask[: first_mask + 1] = True
        return out_logits, valid_mask

    def _run_base_causal_single_next(committed_out: list[int]) -> torch.Tensor:
        seq_ids = [model.filler_id] + list(committed_out)
        seq_t = torch.tensor(seq_ids, device=dev, dtype=torch.long)
        x_base = embed(seq_t).to(dtype)
        with model.llm.disable_adapter():
            h = decoder(
                inputs_embeds=x_base[None], past_key_values=None, use_cache=False, block_size=1,
            ).last_hidden_state
            return lm_head(h)[0, -1].float()

    with model._layout(training=False):
        n_full_c = (prefix_cond.shape[0] // bs) * bs
        tail_c = prefix_cond[n_full_c:]
        slots = torch.full((bs - tail_c.shape[0],), mask_id, device=dev, dtype=torch.long)

        tail_n = None
        if use_null_model and prefix_null is not None:
            n_full_n = (prefix_null.shape[0] // bs) * bs
            tail_n = prefix_null[n_full_n:]
            assert tail_n.shape[0] == tail_c.shape[0]

        tail_b = None
        if use_base and base_mode == "base_diff" and prefix_base_diff is not None:
            n_full_b = (prefix_base_diff.shape[0] // bs) * bs
            tail_b = prefix_base_diff[n_full_b:]
            assert tail_b.shape[0] == tail_c.shape[0]

        logits_c_pre = _run_one(prefix_cond[:n_full_c], cache_cond, commit=True) if n_full_c else None
        logits_n_pre = None
        if use_null_model and prefix_null is not None and (prefix_null.shape[0] // bs) * bs > 0:
            logits_n_pre = _run_one(prefix_null[: (prefix_null.shape[0] // bs) * bs], cache_null, commit=True)  # type: ignore[arg-type]
        logits_b_pre = None
        if use_base and base_mode == "base_diff" and prefix_base_diff is not None and (prefix_base_diff.shape[0] // bs) * bs > 0:
            logits_b_pre = _run_one(prefix_base_diff[: (prefix_base_diff.shape[0] // bs) * bs], cache_base_diff, commit=True, disable_lora=True)  # type: ignore[arg-type]

        if n_full_c and tail_c.shape[0] == 0:
            lc0 = logits_c_pre[-1]
            ln0 = static_prior if is_empirical else (logits_n_pre[-1] if logits_n_pre is not None else None)
            lb0 = None
            if use_base:
                lb0 = _run_base_causal_single_next([]) if base_mode == "base_causal" else (
                    logits_b_pre[-1] if logits_b_pre is not None else None
                )
            comb0 = combine_prior_swap_logits(
                lc0, ln0, lb0,
                alpha=alpha if ln0 is not None else 0.0,
                beta=beta if lb0 is not None else 0.0,
                ordinary_limit=ordinary_limit, eos_protect=eos_protect, mask_id=mask_id,
                top_k_cond=top_k_cond, force_topk=force_topk, prior_is_raw_penalty=is_empirical,
                conf_gate=conf_gate, renorm_temp=renorm_temp,
            )
            slots[0] = comb0.argmax()

        out: list[int] = []
        n_passes = 0
        while True:
            chunks = [(max(s - tail_c.shape[0], 0), max(s + sbs - tail_c.shape[0], 0)) for s in range(0, bs, sbs)]
            while True:
                finished = model._finished(slots, eos)
                lo, hi = next(((lo, hi) for lo, hi in chunks
                               if not finished and bool((slots[lo:hi] == mask_id).any())), (0, 0))
                if hi == lo:
                    break
                n_passes += 1
                slot_emb = embed(slots).to(dtype)

                lc_raw = _run_one(torch.cat([tail_c, slot_emb]), cache_cond, commit=False)
                lc_blk = torch.cat([lc_raw[:1], lc_raw[:-1]])[tail_c.shape[0]:]

                if is_empirical and alpha != 0.0:
                    ln_blk = static_prior
                elif use_null_model and tail_n is not None:
                    ln_raw = _run_one(torch.cat([tail_n, slot_emb]), cache_null, commit=False)  # type: ignore[arg-type]
                    ln_blk = torch.cat([ln_raw[:1], ln_raw[:-1]])[tail_n.shape[0]:]
                else:
                    ln_blk = None

                lb_blk = None
                b_mask = None
                if use_base:
                    if base_mode == "base_causal":
                        lb_blk, b_mask = _run_base_causal_for_block(out, slots)
                    elif tail_b is not None:
                        lb_raw = _run_one(torch.cat([tail_b, slot_emb]), cache_base_diff, commit=False, disable_lora=True)  # type: ignore[arg-type]
                        lb_blk = torch.cat([lb_raw[:1], lb_raw[:-1]])[tail_b.shape[0]:]
                elif apply_only_on_base_valid:
                    # Compute left-contiguous unmasked mask even when beta==0 so ablations match slot masking
                    n_slots = int(slots.shape[0])
                    masks_at = (slots == mask_id).nonzero(as_tuple=False).flatten()
                    first_mask = int(masks_at[0].item()) if masks_at.numel() > 0 else (n_slots - 1)
                    b_mask = torch.zeros((n_slots, 1), device=dev, dtype=torch.bool)
                    b_mask[: first_mask + 1] = True

                lp_blk = combine_prior_swap_logits(
                    lc_blk, ln_blk, lb_blk,
                    alpha=alpha if ln_blk is not None else 0.0,
                    beta=beta if lb_blk is not None else 0.0,
                    ordinary_limit=ordinary_limit, eos_protect=eos_protect, mask_id=mask_id,
                    base_pos_mask=b_mask, top_k_cond=top_k_cond, force_topk=force_topk,
                    prior_is_raw_penalty=is_empirical,
                    apply_only_on_base_valid=apply_only_on_base_valid,
                    conf_gate=conf_gate, renorm_temp=renorm_temp,
                )
                probs_sub = lp_blk[lo:hi].exp()
                prob_max, prop = probs_sub.max(dim=-1)
                is_masked = slots[lo:hi] == mask_id
                confidence = torch.where(is_masked, prob_max, -torch.inf)
                accept = confidence > thr
                accept[confidence.argmax()] = True
                accept &= is_masked
                slots[lo:hi] = torch.where(accept, prop, slots[lo:hi])

            out += slots.tolist()
            if eos in out or len(out) >= max_new_tokens:
                break

            slot_emb = embed(slots).to(dtype)
            lc_com = _run_one(torch.cat([tail_c, slot_emb]), cache_cond, commit=True)
            ln_com = None
            if is_empirical and alpha != 0.0:
                ln_com = static_prior
            elif use_null_model and tail_n is not None:
                ln_com = _run_one(torch.cat([tail_n, slot_emb]), cache_null, commit=True)[-1]  # type: ignore[arg-type]
            lb_com = None
            if use_base:
                if base_mode == "base_causal":
                    lb_com = _run_base_causal_single_next(out)
                elif tail_b is not None:
                    lb_com = _run_one(torch.cat([tail_b, slot_emb]), cache_base_diff, commit=True, disable_lora=True)[-1]  # type: ignore[arg-type]

            tail_c = prefix_cond[:0]
            if tail_n is not None:
                tail_n = prefix_null[:0]  # type: ignore[index]
            if tail_b is not None:
                tail_b = prefix_base_diff[:0]  # type: ignore[index]

            slots = torch.full((bs,), mask_id, device=dev, dtype=torch.long)
            comb_next = combine_prior_swap_logits(
                lc_com[-1], ln_com, lb_com,
                alpha=alpha if ln_com is not None else 0.0,
                beta=beta if lb_com is not None else 0.0,
                ordinary_limit=ordinary_limit, eos_protect=eos_protect, mask_id=mask_id,
                top_k_cond=top_k_cond, force_topk=force_topk, prior_is_raw_penalty=is_empirical,
                conf_gate=conf_gate, renorm_temp=renorm_temp,
            )
            slots[0] = comb_next.argmax()

    if eos in out:
        out = out[: out.index(eos) + 1]
    return out[:max_new_tokens], n_passes
