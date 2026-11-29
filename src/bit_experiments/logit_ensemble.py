"""E9. Pool continuous token distributions before every block-diffusion commit."""

from __future__ import annotations

import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from bit_experiments import stage2


@dataclass
class AdapterSeed:
    """A private BCI frontend and a named adapter on the shared PEFT model."""
    model: torch.nn.Module
    adapter: str
    cuda_bf16: bool = False

    def activate(self):
        if self.model.llm.active_adapter != self.adapter:
            self.model.llm.set_adapter(self.adapter)


@torch.no_grad()
def load_seed_weights(seed: AdapterSeed, checkpoint: Path):
    """Load a stage2 slim/full BEST on CPU. Verify any supplied frozen tensors against the base."""
    path = checkpoint / stage2.SLIM
    if not path.is_file():
        path = checkpoint / "model.safetensors"
    state = seed.model.state_dict()
    # Stage 2 saves one PEFT adapter under 'default'. Other installed adapters
    # must never be overwritten or counted as missing when loading this seed.
    targets = {k: k for k in state if not k.startswith("llm.")}
    for key in state:
        if key.startswith("llm.") and "lora_" in key and f".{seed.adapter}." in key:
            targets[key.replace(f".{seed.adapter}.", ".default.")] = key
    if not any(key.startswith("llm.") for key in targets):
        raise ValueError(f"{path}: no LoRA parameters for {seed.adapter}")
    with safe_open(path, framework="pt", device="cpu") as f:
        missing = targets.keys() - set(f.keys())
        if missing:
            raise ValueError(f"{path}: missing seed weights {sorted(missing)[:5]}")
        for key in f.keys():
            if key.startswith("aux_ctc_head.") and key not in targets:
                continue  # training-only, as in stage2.load_model_state
            value = f.get_tensor(key)
            if key in targets:
                dest = state[targets[key]]
                if dest.shape != value.shape:
                    raise ValueError(f"{path}: incompatible shape for {key}")
                dest.copy_(value)
            elif key not in state or not key.startswith("llm.") or "lora_" in key:
                raise ValueError(f"{path}: unexpected checkpoint key {key}")
            elif not torch.equal(state[key], value):
                raise ValueError(f"{path}: frozen base mismatch at {key}")


def build_shared_seeds(configs, checkpoints, device, *, configure_frontend=None):
    """Build one base on CPU, attach all adapters/frontends, then move to the target device."""
    from bit_experiments import stage1
    from bit_experiments.diffusion_llm import BCI_DiffusionLLM

    if not configs:
        raise ValueError("At least one seed configuration is required")
    cuda_bf16 = torch.device(device).type == "cuda"
    shared = None

    class SharedBaseSeedModel(BCI_DiffusionLLM):
        def load_llm(self, llm_path, pt_path, lora, freeze_llm):
            return shared

    seeds = []
    first = configs[0].method.model_kwargs
    for i, (cfg, ckpt) in enumerate(zip(configs, checkpoints, strict=True)):
        kw = cfg.method.model_kwargs
        if (cfg.model.model_class != "BCI_DiffusionLLM" or not kw.get("lora")
                or kw.lora.get("modules_to_save") or cfg.model.get("from_pt")):
            raise ValueError("Expected a diffusion run with a frozen snapshot and LoRA-only LLM updates")
        if Path(kw.llm_path).resolve() != Path(first.llm_path).resolve() or kw.lora != first.lora:
            raise ValueError("Seeds must share the same base snapshot and LoRA configuration")
        name = "default" if i == 0 else f"seed_{i}"
        if shared is not None:
            shared.add_adapter(name, deepcopy(shared.peft_config["default"]))
        cls = BCI_DiffusionLLM if i == 0 else SharedBaseSeedModel
        with stage1.in_bit_dir(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            model = cls(cfg.model, **kw, **cfg.method.dataset_kwargs, features="all")
            stage2.fix_padding(model)
            if configure_frontend is not None:
                configure_frontend(i, model)
        shared = model.llm
        seed = AdapterSeed(model, name, cuda_bf16=cuda_bf16)
        load_seed_weights(seed, ckpt)
        seeds.append(seed)
    if cuda_bf16:
        _store_bf16_linears(shared)
    for seed in seeds:
        seed.model.to(device).eval()
    return seeds


def _store_bf16_linears(shared):
    """Store frozen transformer linears in their autocast dtype. Keep tied embeddings, norms and LoRA fp32."""
    for name, layer in shared.get_base_model().model.layers.named_modules():
        if isinstance(layer, torch.nn.Linear) and ".lora_" not in name and not layer.weight.requires_grad:
            layer.to(dtype=torch.bfloat16)


def _pool(logits, weights, combine):
    """Stream the pool. Preserve original logits for identical distributions, including ties."""
    first = next(logits)
    if len(weights) == 1:
        return first
    same = torch.ones_like(first[..., :1], dtype=torch.bool)
    total = first.log_softmax(-1)
    if combine == "prob_mean":
        total.add_(math.log(weights[0]))
    else:
        total.mul_(weights[0])
    for weight, raw in zip(weights[1:], logits, strict=True):
        if raw.shape != first.shape:
            raise ValueError("Seed logit shapes differ")
        same &= (raw == first).all(-1, keepdim=True)
        lp = raw.log_softmax(-1)
        if combine == "prob_mean":
            total = torch.logaddexp(total, lp.add_(math.log(weight)))
        else:
            total.add_(lp, alpha=weight)
    # _denoise applies softmax, normalizing the geometric pool for confidence.
    return torch.where(same, first, total)


@torch.no_grad()
def ensemble_denoise_trial(models, batches, *, weights=None, combine="logprob_mean",
                           threshold=None, max_new_tokens=25):
    """Return (greedy token IDs including EOS, denoising passes) for one trial.

    Supply one prompt-only batch per independent eval model or AdapterSeed, in the
    same tokenizer's coordinate system. Positive weights are normalized; zero
    excludes a seed. Shared CUDA seeds use the native bf16 autocast policy.
    A threshold override applies only to this decode.
    """
    if not models or len(models) != len(batches):
        raise ValueError("Expected one batch per model and at least one model")
    if combine not in ("prob_mean", "logprob_mean"):
        raise ValueError(f"Unknown combine mode {combine!r}")
    ws = [1.] * len(models) if weights is None else list(map(float, weights))
    if len(ws) != len(models) or any(not math.isfinite(w) or w < 0 for w in ws) or not any(ws):
        raise ValueError("Expected one finite nonnegative weight per seed with positive total")
    # Scale before summing to avoid overflow for finite large weights.
    maximum = max(ws)
    total = sum(w / maximum for w in ws)
    ws = [(w / maximum) / total for w in ws]
    active = [(m, b, w) for m, b, w in zip(models, batches, ws) if w > 0]
    ws = [w for _, _, w in active]
    forwards = []
    n_passes = 0

    with ExitStack() as stack:
        if any(isinstance(m, AdapterSeed) and m.cuda_bf16 for m, _, _ in active):
            stack.enter_context(torch.autocast("cuda", torch.bfloat16, cache_enabled=False))
        shared_llms = set()
        for member, batch, _ in active:
            seed = member if isinstance(member, AdapterSeed) else None
            model = seed.model if seed else member
            if seed:
                if model.llm not in shared_llms:
                    stack.callback(model.llm.set_adapter, model.llm.active_adapter)
                    shared_llms.add(model.llm)
                seed.activate()
            prefix = model._generation_prefix(
                batch["input_ids"], batch["input_split"], batch["spikes"], batch["spikes_mask"],
                batch["spikes_timestamp"], batch.get("dataset_name"), batch.get("day_idx"), batch.get("inputs_embeds"),
            )
            criteria = (model.block_size, model.mask_id, model.eos_id, model.sampler["small_block_size"],
                        *(model.revision[k] for k in ("editing_threshold", "max_edits", "max_post_steps",
                                                       "remask_threshold", "remask_rounds")),
                        prefix.shape[0] % model.block_size, prefix.shape[0] >= model.block_size, prefix.device)
            if not forwards:
                leader, first_prefix, expected = model, prefix, criteria
                thr = float(model.sampler["threshold"] if threshold is None else threshold)
                if not 0 <= thr <= 1:
                    raise ValueError("threshold must be between 0 and 1")
            elif criteria != expected or (threshold is None and model.sampler["threshold"] != thr):
                raise ValueError("Incompatible sampler, prefix block alignment, device or default threshold across seeds")
            stack.enter_context(model._layout(training=False))
            forwards.append((seed, model._block_forward(prefix)))

        def predict(slots, *, first_block, commit, need_logits=True):
            nonlocal n_passes
            n_passes += int(not commit)
            # A partial prefix only initializes KV. For any committed block only
            # its last row is consumed, so never pool prefix-length vocab tensors.
            need_logits = need_logits and (slots is not None or first_prefix.shape[0] % leader.block_size == 0)

            def forward_one(seed, forward):
                if seed:
                    seed.activate()
                raw = forward(slots, first_block=first_block, commit=commit, need_logits=need_logits)
                return raw[-1:].clone() if need_logits and commit else raw

            if not need_logits:
                for seed, forward in forwards:
                    forward_one(seed, forward)
                return None
            pooled = _pool((forward_one(seed, forward) for seed, forward in forwards), ws, combine)
            pooled[..., leader.mask_id] = -torch.inf
            return pooled

        ids = leader._denoise(first_prefix, max_new_tokens, False, 1., 1., leader.eos_id,
                              block_forward=predict, threshold=thr)
    return ids, n_passes
