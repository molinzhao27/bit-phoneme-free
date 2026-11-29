"""CPU checks for the Stage-B3 training modules."""

import inspect
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external" / "bit")]

from bit_experiments import prior_anchor
from bit_experiments.synthetic_latents import (
    AlignedTrial, Char2LatentGenerator, build_synthetic_arms, filter_external_sentences,
)


def test_prior_anchor_diffusion_loss_and_generation(tmp_path, monkeypatch):
    from test_aero_diffusion import NAME, REGISTRY, batch, build_entry, write_aero_snapshot
    from bit_experiments import stage2

    # Reuse the tiny local Aero integration model, its PEFT adapter, and a padded BIT batch.
    import models
    trainer = types.ModuleType("models.trainer")
    trainer.NAME2MODEL = {}
    monkeypatch.setitem(sys.modules, "models.trainer", trainer)
    monkeypatch.setattr(models, "trainer", trainer, raising=False)
    path = tmp_path / REGISTRY[NAME]["local_dir"]
    write_aero_snapshot(path)
    model = build_entry(NAME, path, monkeypatch, trainer)
    inputs, targets, one, _ = batch()
    model.train()
    params = [(n, id(p), p.requires_grad) for n, p in model.named_parameters()]
    orig = model.forward
    generate = model.generate
    prior_anchor.install_prior_anchor(model)
    prior_anchor.install_prior_anchor(model, 0)
    assert model.forward == orig

    torch.manual_seed(7)
    baseline = orig(**inputs, targets=targets)
    prior_anchor.install_prior_anchor(model, 0.35)
    assert inspect.signature(model.forward) == inspect.signature(orig)
    assert params == [(n, id(p), p.requires_grad) for n, p in model.named_parameters()]
    torch.manual_seed(7)
    anchored = model(**inputs, targets=targets)
    assert torch.equal(anchored.loss, baseline.loss)
    assert prior_anchor.text_prior_kl(model, targets, inputs["attention_mask"]).item() == 0.

    with torch.no_grad():
        for n, p in model.llm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.2)
    original_modes = [m.training for m in model.modules()]
    kl = prior_anchor.text_prior_kl(model, targets, inputs["attention_mask"])
    assert torch.isfinite(kl) and kl > 0
    # Independent per-prefix oracle checks direction, token weighting, BOS, and the absence of
    # prompts, other batch rows, padding and future tokens from the conditioning set.
    terms = []
    model.llm.eval()
    decoder, head, _ = model._parts()
    with torch.no_grad():
        for row in targets:
            prefix = [model.filler_id]
            for tgt in row[row != -100].tolist():
                ids = torch.tensor([prefix])
                p = head(decoder(input_ids=ids, block_size=1, use_cache=False).last_hidden_state[0, -1]).softmax(-1)
                with model.llm.disable_adapter():
                    q = head(decoder(input_ids=ids, block_size=1, use_cache=False).last_hidden_state[0, -1]).softmax(-1)
                terms.append(torch.distributions.kl_divergence(torch.distributions.Categorical(p),
                                                              torch.distributions.Categorical(q)))
                prefix.append(tgt)
    model.llm.train()
    torch.testing.assert_close(kl, torch.stack(terms).mean())
    kl.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert grads and all("lora_" in n and g.isfinite().all() and g.abs().sum() > 0 for n, g in grads.items())
    assert original_modes == [m.training for m in model.modules()]

    torch.manual_seed(11)
    baseline = orig(**inputs, targets=targets)
    torch.manual_seed(11)
    # BIT supports positional as well as keyword targets.
    anchored = model(*(inputs.get(k, targets) for k in inspect.signature(orig).parameters if k != "day_idx"))
    torch.testing.assert_close(anchored.loss, baseline.loss + 0.35 * kl * baseline.n_examples)
    assert torch.equal(anchored.n_examples, baseline.n_examples)
    monkeypatch.setattr(prior_anchor, "text_prior_kl", lambda *a: pytest.fail("anchor called during inference"))
    model.eval()
    with torch.no_grad():
        torch.manual_seed(13)
        baseline = orig(**inputs, targets=targets)
        torch.manual_seed(13)
        assert torch.equal(model(**inputs, targets=targets).loss, baseline.loss)
        assert model.generate == generate
        assert model.generate(**one, **stage2.DECODINGS["greedy"]).shape[0] == 1


@pytest.mark.parametrize("weight", [-1, float("inf"), float("nan")])
def test_invalid_anchor_weight(weight):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        prior_anchor.install_prior_anchor(None, weight)


def aligned(sentence, states, values):
    frames = np.broadcast_to(np.array(values, dtype=np.float32)[:, None], (len(states), 384))
    return AlignedTrial("train", "real", sentence, np.array(states), frames)


@pytest.fixture
def training_trial():
    # End silence does not enter the fit. Two separate 'a' tokens flank a blank,
    # assigned to the first a; 'b' begins directly after the second a.
    return aligned("aab", [0, 1, 2, 3, 5, 6], [999, 1, 3, 2, 8, 999])


def test_fit_and_sample_empirical_character_distributions(training_trial):
    gen = Char2LatentGenerator.fit([training_trial])
    assert gen.durations["a"].tolist() == [2, 1] and gen.durations["b"].tolist() == [1]
    np.testing.assert_allclose(gen.embeddings["a"], 2)
    np.testing.assert_allclose(gen.residual_sd["a"], np.sqrt(2 / 3), rtol=1e-6)
    rng = np.random.default_rng(5)
    sizes, parts = [], []
    for _ in range(250):
        trial = gen.sample("ab", forbidden_eval_sents=["other"], rng=rng)
        assert trial.dtype == np.float32 and trial.shape in {(2, 384), (3, 384)}
        np.testing.assert_array_equal(trial[-1], 8)
        sizes.append(len(trial))
        parts.append(trial[:-1])
    noise = np.concatenate(parts) - 2
    assert abs(noise.mean()) < 0.01 and abs(noise.std() - np.sqrt(2 / 3)) < 0.01
    assert 0.4 < np.mean(np.array(sizes) == 3) < 0.6


def test_fit_rejects_leakage_and_invalid_alignments(training_trial):
    for row in [replace(training_trial, split="val"), replace(training_trial, split="test"),
                replace(training_trial, source="synthetic")]:
        with pytest.raises(ValueError, match="real training"):
            Char2LatentGenerator.fit([training_trial, row])
    broken = replace(training_trial, ctc_states=np.array([0, 1, 3, 3, 5, 6]))
    with pytest.raises(ValueError, match="transition"):
        Char2LatentGenerator.fit([broken])
    with pytest.raises(ValueError, match="384"):
        Char2LatentGenerator.fit([replace(training_trial, encoder_outputs=np.zeros((6, 64)))])


def test_decontamination_removes_exact_and_near_duplicates():
    heldout = ["Turn the little lamp off", "bring four blue cups", "rain falls softly", "don’t stop"]
    external = ["TURN   the little lamp off!", "off the little lamp turn",  # normalized exact and token Jaccard
                "I will gladly bring four blue cups to the table early",  # 4-gram containment
                "turn\tthe/little—lamp off", "DONT STOP", "rain falls softlx", "Piano music.", "piano MUSIC", "wind from the west"]
    assert filter_external_sentences(external, heldout) == ["Piano music.", "wind from the west"]


@pytest.mark.parametrize("external", [["a", "b"], ["a", "b", "aa", "ba"], ["a", "b", "aa", "bb", "ababa"]])
def test_arms_are_exact_length_derangements_of_one_bank(training_trial, external):
    gen = Char2LatentGenerator.fit([training_trial])
    # These held-out strings contain unknown characters; sampling them would fail.
    arms = build_synthetic_arms(gen, external + ["forbidden!", "another"], val_sentences=["forbidden"],
                                test_sentences=["another"], seed=19)
    paired, control = arms["paired"], arms["shuffled_control"]
    assert arms["real_only"] == []
    assert [r.sentence for r in paired] == [r.sentence for r in control] == external
    bank = {r.sentence: r.latents for r in paired}
    assert sorted(r.latent_sentence for r in control) == sorted(external)
    for p, c in zip(paired, control):
        assert p.sentence == p.latent_sentence and c.latent_sentence != c.sentence
        assert c.latents is bank[c.latent_sentence]
        assert p.latents.shape == c.latents.shape and p.latents.shape[1] == 384


def test_generation_gates_precede_sampling(training_trial):
    gen = Char2LatentGenerator.fit([training_trial])
    with pytest.raises(ValueError, match="derangement"):
        build_synthetic_arms(gen, ["x", "X!", "leak"], val_sentences=["leak"], test_sentences=["hello"], seed=0)
    with pytest.raises(ValueError, match="both val and test"):
        build_synthetic_arms(gen, ["a", "b"], val_sentences=["held"], test_sentences=[], seed=0)
    with pytest.raises(ValueError, match="failed decontamination"):
        gen.sample("held!", forbidden_eval_sents=["HELD"], rng=np.random.default_rng(0))


@pytest.mark.parametrize(("ref", "embedded", "safe"), [
    ("am", "Today I am quite ready", "Today we camp by the lake"),
    ("go home", "They will GO/home later today", "They will go straight home later today"),
    ("I am thirsty", "Sometimes, I—am thirsty after lunch", "Sometimes I am thirstier after lunch"),
])
def test_short_protected_prompts_require_contiguous_whole_words(ref, embedded, safe):
    assert filter_external_sentences([embedded, safe], [ref]) == [safe]
