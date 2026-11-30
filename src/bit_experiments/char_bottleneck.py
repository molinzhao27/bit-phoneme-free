"""Hard CTC transcripts and text-only Aero correction for the Stage-2 control."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import editdistance
import torch
from torch import nn
from torch.nn import functional as F

from bit_experiments import day_adapter, stage2, subword_ctc
from bit_experiments.diffusion_llm import BCI_DiffusionLLM, aero_language_model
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


class ARCorrector(nn.Module):
    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    def sentence_loss(self, ids, labels):
        device = self.llm.device
        mask = labels[:, 1:].ne(-100).to(device)
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        hidden = base.model(input_ids=ids.to(device), use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[:, :-1][mask])
        return F.cross_entropy(logits.float(), labels[:, 1:].to(device)[mask], reduction="sum")

    def greedy(self, ids, eos):
        pred = self.llm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), eos_token_id=eos,
                                 pad_token_id=eos, **stage2.GREEDY)
        return pred[0, ids.shape[1]:]


class DiffusionCorrector(BCI_DiffusionLLM):
    """Reuse the Stage-2 sampler on a tokenized transcript prefix, without building an NDT."""

    def __init__(self, llm, sampler):
        nn.Module.__init__(self)
        self.llm = llm
        self._configure(sampler)

    def _parts(self):
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        return base.model, base.lm_head, base.get_input_embeddings()

    def sentence_loss(self, ids, labels):
        from bit_experiments.sync_free_step import sync_free_ce

        device = self.llm.device
        decoder, head, embed = self._parts()
        ce, *_ = sync_free_ce(decoder, head, embed, embed(ids.to(device)), labels.to(device), labels,
                              self.block_size, self.mask_id)
        return ce

    def greedy(self, ids, eos):
        prefix = self._align(self._parts()[2](ids[0]))
        with self._layout(training=False):
            return self._denoise(prefix, stage2.GREEDY["max_new_tokens"], False, 1.0, 1.0, eos)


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
    if diffusion:
        return DiffusionCorrector(llm, dict(entry["sampler"], mask_id=entry["mask_id"]))
    return ARCorrector(llm)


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
def correct(model, tokenizer, rows, device):
    model.eval()
    predictions = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for row in rows:
            ids = torch.tensor([prompt_ids(tokenizer, row.hyp)], device=device)
            tokens = model.greedy(ids, tokenizer.eos_token_id)
            hyp = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            predictions.append(Transcript(row.trial_id, row.ref, hyp))
    return predictions
