"""P3. Text-only causal KL to the shared, adapter-disabled Stage 2 diffusion decoder."""

import functools
import inspect
import math
import types
from contextlib import contextmanager

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint


@contextmanager
def _causal_eval(llm):
    # Fast-dLLM selects its attention/RoPE layout by mode. Disable LoRA dropout
    # in both passes as well, retaining gradients and any previously mixed modes.
    modes = [(m, m.training) for m in llm.modules()]
    try:
        llm.eval()
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def text_prior_kl(model, targets, attention_mask):
    """Token-mean KL(adapted || base) on [BOS, sentence prefix] up to and including prediction of EOS."""
    valid = targets.ne(-100) & attention_mask.bool()
    labels = pad_sequence([row[keep] for row, keep in zip(targets, valid)], batch_first=True, padding_value=-100)
    if labels.numel() == 0:
        return targets.new_zeros((), dtype=torch.float32)
    inputs = torch.full_like(labels, model.filler_id)  # Fast-dLLM's causal BOS
    inputs[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] == -100, model.filler_id)
    keep = labels.ne(-100)
    decoder, head, _ = model._parts()

    def hidden(ids):
        with _causal_eval(model.llm):
            return decoder(input_ids=ids, block_size=1, use_cache=False).last_hidden_state[keep]

    with torch.no_grad(), model.llm.disable_adapter():
        base = hidden(inputs)
    adapted = checkpoint(hidden, inputs, use_reentrant=False)

    def kl_sum(student, teacher):
        # The Stage 2 head is frozen and shared. Limit the temporary vocab-wide
        # tensors and recompute them in backward instead of saving all logits.
        with torch.no_grad():
            log_q = head(teacher).float().log_softmax(-1)
        log_p = head(student).float().log_softmax(-1)
        return (log_p.exp() * (log_p - log_q)).sum()

    total = sum(checkpoint(kl_sum, p, q, use_reentrant=False)
                for p, q in zip(adapted.split(32), base.split(32)))
    return (total / adapted.shape[0]).clamp_min(0)


def install_prior_anchor(model, weight: float | None = None):
    """Install once before the optimizer/collator. Zero leaves the original method intact."""
    if weight is None or weight == 0:
        return
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("KL anchor weight must be finite and nonnegative")
    from bit_experiments.diffusion_llm import BCI_DiffusionLLM

    if not isinstance(model, BCI_DiffusionLLM) or not hasattr(model.llm, "disable_adapter"):
        raise ValueError("KL anchor requires a Stage 2 diffusion model with LoRA")
    trainable = [n for n, p in model.llm.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n in trainable) or any(
        p.requires_grad for p in model._parts()[1].parameters()
    ):
        raise ValueError("KL anchor requires a frozen base and output head with only decoder LoRA trainable")
    orig_fwd = model.forward
    if getattr(orig_fwd, "_prior_anchor", False):
        raise ValueError("KL anchor is already installed")
    signature = inspect.signature(orig_fwd)

    @functools.wraps(orig_fwd.__func__)
    def forward(self, *args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        if self.training and out.loss is not None:
            batch = signature.bind(*args, **kwargs).arguments
            if batch.get("targets") is not None:
                kl = text_prior_kl(self, batch["targets"], batch["attention_mask"])
                out.loss = out.loss + weight * kl * out.n_examples
        return out

    forward._prior_anchor = True
    model.forward = types.MethodType(forward, model)
