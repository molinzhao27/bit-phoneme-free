"""E9 tests with tiny CPU Fast-dLLM, BIT frontends and real named PEFT adapters."""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_logit_ensemble as ev
from bit_experiments import logit_ensemble as e9, stage1, stage2
from bit_experiments.diffusion_llm import BCI_DiffusionLLM
from test_aero_diffusion import batch as neural_batch, write_aero_snapshot
from test_diffusion_revision import BS, EOS, MASK, V, bci, prompt, scripted, tiny_llm


@pytest.mark.parametrize("threshold", [.9, 1.])
@pytest.mark.parametrize("neural", [3, BS - 8, BS + 2])
@pytest.mark.parametrize("combine", ["prob_mean", "logprob_mean"])
def test_identity_including_commit_trace(neural, threshold, combine):
    # Short, block-aligned and full-block-plus-tail prefixes. Long enough to cross blocks.
    model = bci(tiny_llm().eval(), threshold=threshold)
    twin = bci(deepcopy(model.llm), threshold=threshold)
    batch = prompt(neural, 9)
    model.trace = []
    expected = model.generate(**batch, max_new_tokens=45)[0].tolist()
    trace = model.trace[-1]
    passes = sum("m" in event for event in trace["events"])
    for models in ([model], [model, twin]):
        actual = e9.ensemble_denoise_trial(models, [batch] * len(models), max_new_tokens=45, combine=combine)
        assert actual == (expected, passes)
        assert model.trace[-1] == trace


@pytest.mark.parametrize("combine", ["prob_mean", "logprob_mean"])
def test_complementary_models_recover_both_tokens(combine):
    def member(first):
        def policy(_, n):
            logits = torch.full((n, V), -15.)
            logits[:, MASK] = 100  # would win every slot if mask suppression were lost
            logits[0, 1:3] = torch.tensor([6., 0.] if first else [1., 2.])
            logits[1, 3:5] = torch.tensor([1., 2.] if first else [6., 0.])
            logits[2:, EOS] = 10
            return logits
        model, _ = scripted(policy)
        model._layout = lambda training: nullcontext()
        return model
    a, b = member(True), member(False)
    batch = prompt(0, 0) | {"inputs_embeds": torch.zeros(1, 1, V)}
    def decode(models, weights=None):
        return e9.ensemble_denoise_trial(models, [batch] * len(models), weights=weights, combine=combine)[0]
    assert decode([a]) == [1, 4, EOS]
    assert decode([b]) == [2, 3, EOS]
    assert decode([a, b]) == [1, 3, EOS]
    assert decode([a, b], [1, 0]) == decode([a])
    assert decode([a, b], [0, 42]) == decode([b])


def test_weighted_pools_differ_and_match_distribution_formulas():
    # The mixture picks the first token, the geometric pool picks the second.
    p = torch.tensor([[.98, .02], [.01, .99]])
    weights = [.51, .49]
    logits = [row.log().reshape(1, -1) for row in p]
    arithmetic = e9._pool(iter(logits), weights, "prob_mean").softmax(-1)
    geometric = e9._pool(iter(logits), weights, "logprob_mean").softmax(-1)
    w = torch.tensor(weights)[:, None]
    torch.testing.assert_close(arithmetic[0], (w*p).sum(0))
    torch.testing.assert_close(geometric[0], (w*p.log()).sum(0).softmax(-1))
    assert arithmetic.argmax() == 0 and geometric.argmax() == 1


def test_compact_frozen_linears_preserve_autocast_forward():
    model = bci(tiny_llm().eval())
    prefix = prompt(25, 0)
    model.trace = []
    with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
        baseline = model.generate(**prefix, max_new_tokens=45)
    original_trace = model.trace[-1]
    e9._store_bf16_linears(model.llm)
    base = model.llm.get_base_model()
    assert base.model.layers[0].mlp.up_proj.base_layer.weight.dtype == torch.bfloat16
    assert base.model.embed_tokens.weight.dtype == torch.float32
    assert all(p.dtype == torch.float32 for n, p in base.named_parameters() if ".lora_" in n)
    with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
        assert torch.equal(model.generate(**prefix, max_new_tokens=45), baseline)
    assert model.trace[-1] == original_trace


@pytest.mark.parametrize("weights", [[], [1, 2], [-1], [float("nan")], [float("inf")], [0]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        e9.ensemble_denoise_trial([None], [None], weights=weights)


def test_test_split_locked_before_checkpoint_or_output_access(tmp_path):
    cli = ["--runs", "a", "b", "--split", "test", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="--allow-test-once"):
        ev.main(cli)
    assert not (tmp_path / "out").exists()
    ev.validate_args(ev.build_arg_parser().parse_args(cli + ["--allow-test-once"]))


def test_archived_seed_resolution():
    args = ev.build_arg_parser().parse_args(["--runs", "a", "b", "--out", "unused"])
    for i in (42, 43, 44):
        name = f"B_ssl_aero-1-audio-diffusion_s{i}"
        run, ckpt, path = ev.run_paths(name, args)
        assert run["args"]["seed"] == i and ckpt.parent.name == name
        assert path.name == "val_greedy_real.csv" and path.is_file()


def test_real_shared_loader_and_cache_isolation(tmp_path, monkeypatch):
    snapshot = tmp_path / "aero"
    write_aero_snapshot(snapshot)
    cfg = stage1.bit_sentence_config()
    cfg["model"]["model_class"] = "BCI_DiffusionLLM"
    cfg["model"]["projector"]["embed_size"] = 32
    kw = cfg["method"]["model_kwargs"]
    kw.update(llm_path=str(snapshot), diffusion_sampler=dict(block_size=BS, small_block_size=8,
                                                            mask_id=MASK, threshold=.9))
    reference, paths = [], []
    for i in range(3):
        with stage1.in_bit_dir():
            torch.manual_seed(i)
            m = BCI_DiffusionLLM(cfg.model, **kw, **cfg.method.dataset_kwargs, features="all")
        stage2.fix_padding(m)
        m.eval()
        with torch.no_grad():
            for name, value in m.llm.named_parameters():
                if "lora_B" in name:
                    value.normal_(std=.08)
        path = tmp_path / str(i)
        path.mkdir()
        state = m.state_dict() if i == 1 else stage2.slim_state(m)
        filename = "model.safetensors" if i == 1 else stage2.SLIM
        save_file({k: v.clone() for k, v in state.items()}, path / filename)
        reference.append(m)
        paths.append(path)

    loads = []
    original = BCI_DiffusionLLM.from_pretrained
    def load(path):
        loads.append(path)
        return original(path)
    monkeypatch.setattr(BCI_DiffusionLLM, "from_pretrained", staticmethod(load))
    seeds = e9.build_shared_seeds([cfg] * 3, paths, "cpu")
    assert loads == [str(snapshot)]
    a = seeds[0].model
    assert len({s.model.llm for s in seeds}) == 1
    assert len({s.model.neural_encoder for s in seeds}) == len({s.model.projector for s in seeds}) == 3
    batch = neural_batch()[2]
    # Decode the same input repeatedly as adapters alternate. Compare against
    # models loaded independently, then trace both caches on a shared canvas.
    for i in (1, 0, 2, 1):
        assert e9.ensemble_denoise_trial([seeds[i]], [batch])[0] == reference[i].generate(**batch)[0].tolist()
    seen = {}
    def observe(module, args, kw):
        seen.setdefault(a.llm.active_adapter, []).append(kw["past_key_values"])
    hook = a._parts()[0].register_forward_pre_hook(observe, with_kwargs=True)
    try:
        a.trace = []
        result = e9.ensemble_denoise_trial(seeds, [batch] * 3, max_new_tokens=50)
    finally:
        hook.remove()
    reference[0].trace = []
    assert result == e9.ensemble_denoise_trial(reference, [batch] * 3, max_new_tokens=50)
    assert a.trace == reference[0].trace
    assert set(seen) == {s.adapter for s in seeds}
    assert len({id(events[0]) for events in seen.values()}) == 3
    assert all(len(events) > 1 and all(cache is events[0] for cache in events) for events in seen.values())
    assert a.llm.active_adapter == "default"

    # A full checkpoint that changed a frozen weight cannot share this base.
    state = reference[1].state_dict()
    key = next(k for k in state if k.startswith("llm.") and "base_layer.weight" in k)
    state[key] = state[key] + 1
    save_file({k: v.clone() for k, v in state.items()}, paths[1] / "model.safetensors")
    with pytest.raises(ValueError, match="frozen base mismatch"):
        e9.load_seed_weights(seeds[1], paths[1])


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_gate_and_paired_report(tmp_path, monkeypatch, fail):
    args = ev.build_arg_parser().parse_args(["--runs", "a", "b", "--threshold", "1", "--out", str(tmp_path)])
    seeds = [SimpleNamespace(model=SimpleNamespace(sampler={"threshold": .9})) for _ in range(2)]
    decoder = SimpleNamespace(device=torch.device("cpu"), inputs=lambda ds, i: i)
    refs = ["one", "two three four"]
    words = refs + ["two", "wrong"]
    tok = SimpleNamespace(decode=lambda ids, **kw: words[ids[0]], encode=lambda *a, **kw: [1])
    calls = []
    def decode(members, inputs, *, threshold, **kw):
        calls.append((len(members), threshold))
        trial = inputs[0]
        if len(members) == 2 or threshold == .9:
            return [trial], 1
        error = 3 if trial == 0 else 2
        return [error if members[0] is seeds[trial] else trial], 1
    monkeypatch.setattr(ev, "ensemble_denoise_trial", decode)
    host = pd.DataFrame({"reference": refs, "decoded": [refs[0], "wrong"] if fail else refs})
    result = ev.evaluate(args, seeds, [None, None], decoder, tok, [host, host], ["one two three four"],
                         dict(dataset="toy", setup_seconds=0.))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (tmp_path / "report.md").is_file()
    assert summary["peak_cuda_allocated_gib"] is None
    if fail:
        assert result == 3 and summary["status"] == "failed_rule1" and calls == [(1, .9)] * 2
    else:
        assert result == 0 and all(g["passed"] for g in summary["reproduction"].values())
        assert summary["bootstrap_resamples"] == 10000 and summary["seed_mean_wer"] == .375
        assert summary["vs_seed_mean"] == {"delta_pp": -37.5, "ci95": [-50., -33.33], "sig": True}
        assert [summary["vs_seeds"][n]["delta_pp"] for n in args.runs] == [-25., -50.]
        assert calls == [(1, .9)] * 4 + [(1, 1.)] * 4 + [(2, 1.)] * 2


def test_default_asset_roots_follow_checkout():
    args = ev.build_arg_parser().parse_args(["--runs", "a", "b", "--out", "unused"])
    assert args.data_root == ROOT / "data/raw"
    assert args.hf_root == ROOT / "checkpoints/hf"
    assert args.ckpt_root == ROOT / "checkpoints/stage2"
