"""Hard CTC transcripts and text-only Aero correction for the Stage-2 control."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import editdistance
import torch
from torch import nn
from torch.nn import functional as F

from bit_experiments import day_adapter, stage2, subword_ctc
from bit_experiments.diffusion_llm import BCI_DiffusionLLM, EPS, aero_language_model
from bit_experiments.text_llm import apply_lora

DIFFUSION = "aero-1-audio-diffusion-fast-syncfree"
AR = "aero-1-audio"
PROMPT = "Correct this noisy transcription. Return only the English sentence.\nTranscription: {}\nSentence:"


@dataclass(frozen=True)
class Transcript:
    trial_id: int
    ref: str
    hyp: str


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial_id", "ref", "hyp"))
        writer.writerows((r.trial_id, r.ref, r.hyp) for r in rows)
    tmp.replace(path)


def decode_cer(rows):
    """Pooled CER with Stage-1's exact CTC alphabet normalization."""
    edits = chars = 0
    for r in rows:
        ref = subword_ctc.clean_for_ctc(r.ref)
        edits += editdistance.eval(ref, subword_ctc.clean_for_ctc(r.hyp))
        chars += len(ref)
    return edits / max(chars, 1)


@torch.inference_mode()
def decode_draws(group, encoder, head, tok, collate, *, dataset_idx, device, batch_size, seed,
                 stochastic=False, draws=1, indices=None):
    """Return draw-major transcripts. Read at most one neural batch from the named HDF5 group."""
    if draws < 1 or batch_size < 1 or (not stochastic and draws != 1):
        raise ValueError("expected a positive batch/draw count and exactly one deterministic draw")
    if stochastic and group.name != "/train":
        raise ValueError("stochastic decoding requires the training split")
    encoder.train(stochastic)
    head.train(stochastic)
    # Keep pretrained running statistics fixed while sampling dropout.
    for module in encoder.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    adapter = day_adapter.find_day_adapter(encoder)
    refs = group["sentence"].asstr()[:]
    days, offsets = group["day_idx"][:], group["offsets"][:]
    indices = list(range(len(refs))) if indices is None else list(indices)
    spikes = group["spikes"]
    transcripts = [[] for _ in range(draws)]
    torch.manual_seed(seed)
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        # collate_ctc also accepts training labels. Keep that path empty during decoding.
        rows = [dict(spikes=spikes[offsets[i]:offsets[i + 1]], day_idx=days[i], sentence="") for i in ids]
        b = collate(rows, tok, dataset_idx, device)
        with day_adapter.using_batch(adapter, b["day_idx"], b["dataset_name"]), torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            for sample in transcripts:
                h, mask, *_ = encoder(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"],
                                      force_mask=False)
                hyps = subword_ctc.greedy_ctc_decode(head(h), mask.sum(1), tok)
                sample.extend(Transcript(int(i), str(refs[i]), hyp) for i, hyp in zip(ids, hyps, strict=True))
    return transcripts


class TrialDropout(nn.Dropout):
    """Keep LoRA dropout independent of neighbouring trials and checkpoint recomputation."""

    def __init__(self, p, stream):
        super().__init__(p)
        self.stream = stream
        self.layout = None

    def forward(self, x):
        if not self.training or self.layout is None:
            return super().forward(x)
        # Each span contains one trial's real tokens in AR or packed diffusion order.
        keep = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
        flat = keep.view(-1, x.shape[-1])
        generator = torch.Generator(device=x.device)
        for start, length, seed in self.layout:
            generator.manual_seed(seed + self.stream)
            flat[start:start + length].bernoulli_(1 - self.p, generator=generator)
        return x * keep / (1 - self.p)


def set_dropout_layout(model, starts, lengths, seeds):
    spans = list(zip(starts, lengths, seeds, strict=True)) if seeds is not None else None
    for dropout in model.trial_dropouts:
        dropout.layout = spans


def real_lengths(labels):
    # The last supervised token is EOS (or the last supervised block-tail EOS).
    return (labels.size(1) - labels.flip([1]).ne(-100).long().argmax(1)).tolist()


class ARCorrector(nn.Module):
    def __init__(self, llm):
        super().__init__()
        self.llm = llm
        self.trial_dropouts = []

    def sentence_loss(self, ids, labels, seeds=None):
        device = self.llm.device
        lengths = real_lengths(labels)
        set_dropout_layout(self, range(0, ids.numel(), ids.size(1)), lengths, seeds)
        mask = labels[:, 1:].ne(-100).to(device)
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        hidden = base.model(input_ids=ids.to(device), use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[:, :-1][mask])
        return F.cross_entropy(logits.float(), labels[:, 1:].to(device)[mask], reduction="sum")

    def greedy(self, ids, eos):
        pred = self.llm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), eos_token_id=eos,
                                 pad_token_id=eos, **stage2.GREEDY)
        return pred[:, ids.shape[1]:]


class DiffusionCorrector(BCI_DiffusionLLM):
    """Reuse the Stage-2 sampler on a tokenized transcript prefix, without building an NDT."""

    def __init__(self, llm, sampler):
        nn.Module.__init__(self)
        self.llm = llm
        self.trial_dropouts = []
        self._configure(sampler)

    def _parts(self):
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        return base.model, base.lm_head, base.get_input_embeddings()

    def sentence_loss(self, ids, labels, seeds=None):
        from bit_experiments.fast_block_diffusion import pack_plan
        from bit_experiments.sync_free_step import sync_free_ce

        device = self.llm.device
        decoder, head, embed = self._parts()
        masked = None
        if seeds is not None:
            masked = torch.zeros_like(labels, dtype=torch.bool)
            for i, (length, seed) in enumerate(zip(real_lengths(labels), seeds, strict=True)):
                generator = torch.Generator().manual_seed(seed)
                blocks = length // self.block_size
                ratio = (1 - EPS) * torch.rand(blocks, 1, generator=generator) + EPS
                draws = torch.rand(blocks, self.block_size, generator=generator)
                masked[i, :length] = (draws < ratio).flatten()
            masked = masked.to(device)

        # Both packed complementary copies are contiguous within each trial.
        plan = pack_plan(labels, self.block_size)
        trials = plan.grp[:plan.n_real] % len(ids)
        lengths = trials.bincount(minlength=len(ids))
        set_dropout_layout(self, (lengths.cumsum(0) - lengths).tolist(), lengths.tolist(), seeds)

        ce, *_ = sync_free_ce(decoder, head, embed, embed(ids.to(device)), labels.to(device), labels,
                              self.block_size, self.mask_id, masked=masked, plan_cpu=plan)
        return ce

    def greedy(self, ids, eos):
        prefixes = self._parts()[2](ids)
        limit = stage2.GREEDY["max_new_tokens"]
        with self._layout(training=False):
            if len(ids) == 1:
                return [self._denoise(self._align(prefixes[0]), limit, False, 1., 1., eos)]
            return self._greedy_batch(prefixes, limit, eos)

    def _greedy_batch(self, prefixes, limit, eos):
        """Baseline fast-syncfree greedy sampler for a bucket of equal prompt lengths."""
        if any(self.revision[key] for key in ("align_sentence_block", "editing_threshold", "remask_threshold")):
            raise ValueError("batched correction requires the baseline diffusion sampler")
        bs, sub = self.block_size, self.sampler["small_block_size"]
        batch, length = prefixes.shape[:2]
        tail = length % bs
        run = self._batched_block_forward(prefixes)
        slots = torch.full((batch, bs - tail), self.mask_id, device=prefixes.device)
        if length >= bs:
            logits = run(None, first_block=True, commit=True, need_logits=tail == 0, last_only=True)
            if tail == 0:
                slots[:, 0] = logits[:, 0].argmax(-1)
        output = []
        done = torch.zeros(batch, device=slots.device, dtype=torch.bool)
        generated = 0
        while generated < limit:
            positions = torch.arange(slots.size(1), device=slots.device)
            for start in range(0, bs, sub):
                lo, hi = max(0, start - tail), max(0, start + sub - tail)
                while lo < hi:
                    # An EOS ends this row once every earlier slot is filled.
                    first_eos = torch.where(slots == eos, positions, bs).amin(1)
                    unresolved = ((slots == self.mask_id) & (positions < first_eos[:, None])).any(1)
                    finished = done | ((first_eos < bs) & ~unresolved)
                    pending = (slots[:, lo:hi] == self.mask_id) & ~finished[:, None]
                    if not pending.any():
                        break
                    logits = run(slots, first_block=not output, commit=False)
                    shifted = (positions[lo:hi] + tail - 1).clamp_min(0)
                    proposal, confidence = self._propose(logits[:, shifted], False, 1., 1.)
                    confidence = confidence.masked_fill(~pending, -torch.inf)
                    accept = confidence > self.sampler["threshold"]
                    accept.scatter_(1, confidence.argmax(1, keepdim=True), True)
                    slots[:, lo:hi] = torch.where(accept & pending, proposal, slots[:, lo:hi])
            first_block = not output
            output.append(slots)
            generated += slots.size(1)
            done |= (slots == eos).any(1)
            if generated >= limit or done.all():
                break
            logits = run(slots, first_block=first_block, commit=True, last_only=True)
            tail = 0
            slots = slots.new_full((batch, bs), self.mask_id)
            slots[:, 0] = logits[:, 0].argmax(-1)
        rows = torch.cat(output, dim=1)[:, :limit].tolist()
        return [row[:row.index(eos) + 1] if eos in row else row for row in rows]


def build_corrector(entry, config, device, *, trainable):
    from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

    diffusion = entry["name"] == DIFFUSION
    if diffusion:
        llm = BCI_DiffusionLLM.from_pretrained(entry["path"])
    else:
        cfg, weights = aero_language_model(entry["path"])
        llm = Qwen2ForCausalLM.from_pretrained(None, config=Qwen2Config(**cfg), state_dict=weights)
    llm.generation_config = GenerationConfig.from_model_config(llm.config)
    llm.requires_grad_(False)
    llm.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    if trainable:
        llm = apply_lora(llm, config.method.model_kwargs.lora)
        for p in llm.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model = DiffusionCorrector(llm, dict(entry["sampler"], mask_id=entry["mask_id"])) if diffusion else ARCorrector(llm)
    for layer in llm.modules():
        for key, dropout in getattr(layer, "lora_dropout", {}).items():
            if isinstance(dropout, nn.Dropout):
                replacement = TrialDropout(dropout.p, 1 + len(model.trial_dropouts))
                layer.lora_dropout[key] = replacement
                model.trial_dropouts.append(replacement)
    return model


def prompt_ids(tokenizer, transcript):
    return tokenizer.encode(PROMPT.format(transcript), add_special_tokens=False)


def training_batch(examples, eos, block_size):
    """Each (prompt ids, sentence+EOS ids) pair supervises only the answer and diffusion block-tail EOS."""
    inputs, labels = [], []
    for prefix, target in examples:
        seq = prefix + target
        pad = (-len(seq)) % block_size
        inputs.append(torch.tensor(seq + [eos] * pad))
        labels.append(torch.tensor([-100] * len(prefix) + target + [eos] * pad))
    return (nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=eos),
            nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100))


@torch.inference_mode()
def correct(model, tokenizer, rows, device, batch_size=1):
    model.eval()
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        ids = prompt_ids(tokenizer, row.hyp)
        buckets[len(ids)].append((i, ids))
    predictions = [None] * len(rows)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for bucket in buckets.values():
            for j in range(0, len(bucket), batch_size):
                batch = bucket[j:j + batch_size]
                ids = torch.tensor([prefix for _, prefix in batch], device=device)
                tokens = model.greedy(ids, tokenizer.eos_token_id)
                for (index, _), answer in zip(batch, tokens, strict=True):
                    hyp = tokenizer.decode(answer, skip_special_tokens=True).strip()
                    predictions[index] = Transcript(rows[index].trial_id, rows[index].ref, hyp)
    return predictions
