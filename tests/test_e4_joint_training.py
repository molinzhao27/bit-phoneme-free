"""CPU integration tests for the frozen E4 protocol and both training entry points."""

import csv
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/bit"), str(ROOT / "scripts")]

import train_stage1_ctc as ctc
import train_stage2 as sentence
from bit_experiments import day_adapter as da
from bit_experiments import joint_data, stage1, stage2, t12_data, temporal_frontend
from torch.utils.data import ConcatDataset
from utils.datasets import GroupBatchSampler, SpikingDatasetForDecoding


@pytest.fixture
def caches(tmp_path):
    rng = np.random.default_rng(42)
    prompts = [
        {"train": ["x", "b", "c"], "val": ["z", "h", "i"], "test": ["q"]},
        {"train": ["h", "d", "e"], "val": ["q", "x"], "test": ["z"]},
    ]
    sources = []
    for (participant, name), source, width in zip(joint_data.DATASETS.items(), prompts, (512, 256), strict=True):
        ds = {split: [dict(sentence=ref, spikes=rng.standard_normal((24 + i, width)).astype(np.float32),
                           block=1, block_idx=np.array(0), day=("session", str(i)), day_idx=np.array(i))
                      for i, ref in enumerate(refs)] for split, refs in source.items()}
        sources.append(ds)
        t12_data.save_cache(ds, tmp_path / f"{participant}.h5", dataset=name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(joint_data.build_decontamination_manifest(*sources)))
    return ["--t15-cache", str(tmp_path / "t15.h5"), "--t12-cache", str(tmp_path / "t12.h5"),
            "--joint-manifest", str(manifest)]


@pytest.mark.parametrize("participant", ["t15", "t12"])
def test_control_uses_frozen_indices_without_opening_test_or_other_participant(caches, participant, tmp_path):
    args = SimpleNamespace(t15_cache=caches[1], t12_cache=caches[3], joint_manifest=Path(caches[5]),
                           limit=None, e4_decontaminated=True, val_only=True)
    expected = json.loads(args.joint_manifest.read_text())["kept_indices"][participant]
    other = "t12" if participant == "t15" else "t15"
    setattr(args, f"{other}_cache", tmp_path / "absent.h5")
    with h5py.File(getattr(args, f"{participant}_cache"), "r+") as cache:
        del cache["test"]
    rows, counts = joint_data.load_training_splits(args, participant)
    assert set(rows) == {"train", "val"} and counts == {participant: 3}
    for split, trials in rows.items():
        assert [r["trial_id"] for r in trials] == expected[split]
        assert {int(r["dataset_name"]) for r in trials} == {0 if participant == "t15" else 1}


@pytest.fixture
def tiny_config(monkeypatch):
    original = stage1.bit_sentence_config

    def make(*args):
        config = original(*args)
        encoder = config["model"]["encoder"]["encoder"]
        encoder["transformer"].update(hidden_size=16, inter_size=24, n_heads=2, n_layers=1, dropout=0.)
        encoder["embedder"].update(max_F=64, dropout=0.)
        config["model"]["projector"].update(embed_size=32, inter_size=24)
        config["training"].update(mixed_precision=None, train_batch_size=2, test_batch_size=2)
        return config

    monkeypatch.setattr(stage1, "bit_sentence_config", make)
    return make


def test_raw_dispatch_identity_and_isolated_gradients(tiny_config):
    ndt, _ = stage1.build_encoder(tiny_config())
    da.install_day_adapter(ndt, "ortho_pre_joint_4x", {"t15": 45, "t12": 24})
    adapter = da.find_day_adapter(ndt)
    assert isinstance(adapter, da.MultiParticipantDayAdapter)
    for idx, (width, n_days) in enumerate(((512, 45), (256, 24))):
        local = adapter.adapters[str(idx)]
        assert (local.num_days, local.num_blocks, local.block_dim) == (n_days, 4, width // 4)
        x = torch.randn(1, 20, width)
        ds, days = torch.tensor([idx]), torch.tensor([0])
        ndt.zero_grad(set_to_none=True)
        mask = torch.ones(1, 20, dtype=torch.long)
        with adapter.using(days, ds):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert (adapter(x) - x).abs().max().item() == 0.
            assert adapter.reg_loss().item() == 0.
            h = ndt.encoder(x, mask, torch.arange(20)[None], ds, force_mask=False)[0]
            (h * torch.randn_like(h)).mean().backward()
        assert local.skew_raw.grad[0].abs().sum() > 0
        assert next(ndt.encoder.layers[0].mlp.parameters()).grad.abs().sum() > 0
        assert all(p.grad is None for p in adapter.adapters[str(1 - idx)].parameters())
        with torch.no_grad():
            local.shift[0].fill_(0.5)
        assert adapter.reg_loss(ds) > 0
        with adapter.using(torch.tensor([-1]), ds):
            assert torch.equal(adapter(x), x)
    with pytest.raises(ValueError, match="homogeneous"):
        with adapter.using(torch.tensor([0, 0]), torch.tensor([0, 1])):
            pass


def test_post_readin_maps_local_days_to_joint_ids(tiny_config):
    ndt, _ = stage1.build_encoder(tiny_config())
    da.install_day_adapter(ndt, "affine_post", {"t15": 45, "t12": 24})
    adapter = da.find_day_adapter(ndt)
    assert adapter.num_days == 69
    x = torch.zeros(2, 3, 16)
    with torch.no_grad():
        adapter.bias[0].fill_(1)
        adapter.bias[45].fill_(2)
    for idx in (0, 1):
        with da.using_batch(adapter, torch.tensor([0, -1]), torch.tensor([idx, idx])):
            output = adapter(x)
            assert (output[0] == idx + 1).all() and torch.equal(output[1], x[1])


@pytest.mark.parametrize("preset", ["affine_pre", "affine_post"])
def test_missing_participant_is_rejected(tiny_config, preset):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.neural_encoder, _ = stage1.build_encoder(tiny_config())

        def prepare_neural_embeds(self, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
            pytest.fail("ambiguous participant reached the encoder")

        def forward(self, dataset_name=None):
            pytest.fail("ambiguous participant reached the model")

    model = Model()
    da.install_day_adapter(model, preset, {"t15": 2, "t12": 2})
    with pytest.raises(ValueError, match="dataset_name"):
        model.prepare_neural_embeds(None, None, None, day_idx=torch.tensor([0]))
    with pytest.raises(ValueError, match="dataset_name"):
        model()
    with pytest.raises(ValueError, match="dataset_name"):
        da.batch_reg_loss(da.find_day_adapter(model), None)


def test_stage2_regularizer_scales_only_the_current_bank(tiny_config):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.neural_encoder, _ = stage1.build_encoder(tiny_config())

        def prepare_neural_embeds(self, spikes, spikes_mask, spikes_timestamp, dataset_name, day_idx):
            return self.neural_encoder.encoder(spikes, spikes_mask, spikes_timestamp, dataset_name, force_mask=False)[0]

        def forward(self, spikes, dataset_name, day_idx):
            mask = torch.ones(spikes.shape[:2], dtype=torch.long)
            h = self.prepare_neural_embeds(spikes, mask, torch.arange(mask.size(1))[None], dataset_name, day_idx)
            return SimpleNamespace(loss=h.sum() * 0., n_examples=7)

    model = Model()
    da.install_day_adapter(model, "affine_pre", {"t15": 2, "t12": 2})
    adapter = da.find_day_adapter(model)
    with torch.no_grad():
        adapter.adapters["0"].bias.fill_(1)
        adapter.adapters["1"].bias.fill_(4)
    total = 0
    for idx, width in enumerate((512, 256)):
        names = torch.tensor([idx])
        expected = adapter.adapters[str(idx)].reg_loss()
        out = model(torch.randn(1, 10, width), names, torch.tensor([0]))
        torch.testing.assert_close(out.loss, 7 * expected)
        total += expected
    torch.testing.assert_close(adapter.reg_loss(torch.tensor([1, 0, 1])), total)


def run_cli(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [module.__file__, *map(str, argv)])
    monkeypatch.chdir(ROOT)
    assert module.main() == 0


@pytest.fixture
def trained_ctc(caches, tiny_config, tmp_path, monkeypatch):
    original = joint_data.load_cache_split

    def guarded(group, indices):
        assert group.name in ("/train", "/val"), "val-only opened test trial features"
        return original(group, indices)

    monkeypatch.setattr(joint_data, "load_cache_split", guarded)
    out = tmp_path / "stage1"
    run_cli(ctc, ["--out", out, "--dataset", joint_data.JOINT, "--device", "cpu", "--init", "none",
                  "--epochs", 1, "--eval-every", 1, "--batch-size", 2, "--day-adapter", "ortho_pre_joint_4x",
                  "--temporal-frontend", "multiscale_conformer", "--val-only", *caches], monkeypatch)
    return out


@pytest.mark.parametrize("participant", ["t15", "t12"])
def test_single_control_cli_selects_audited_trials(participant, caches, tiny_config, monkeypatch, tmp_path):
    expected = json.loads(Path(caches[-1]).read_text())["kept_indices"][participant]
    with h5py.File(tmp_path / f"{participant}.h5", "r+") as cache:
        del cache["test"]
    out = tmp_path / "control"
    run_cli(ctc, ["--out", out, "--dataset", participant, "--e4-decontaminated", "--device", "cpu",
                  "--init", "none", "--epochs", 1, "--eval-every", 1, "--val-only", *caches], monkeypatch)
    run = json.loads((out / "run.json").read_text())
    assert run["n"] == {s: len(expected[s]) for s in ("train", "val")}
    with (out / "val_decodes.csv").open() as f:
        assert [int(r["trial"]) for r in csv.DictReader(f)] == expected["val"]


def test_stage1_two_steps_and_joint_checkpoint_eval(trained_ctc, caches, tmp_path, monkeypatch):
    record = json.loads((trained_ctc / "log.jsonl").read_text())
    assert record["step"] == 2 and record["skipped_train"] == 0
    assert (record["val_t15_n"], record["val_t12_n"]) == (2, 1)
    assert record["val_macro_cer"] == (record["val_t15_cer"] + record["val_t12_cer"]) / 2
    assert not list(trained_ctc.glob("test*"))
    for dataset in ("t15", "t12", joint_data.JOINT):
        out = tmp_path / f"eval_{dataset}"
        run_cli(ctc, ["--out", out, "--eval-only", trained_ctc / "BEST", "--dataset", dataset,
                      "--val-only", "--device", "cpu", *caches], monkeypatch)
        result = json.loads((out / "summary.json").read_text())
        if dataset == joint_data.JOINT:
            assert result["val_macro_cer"] == record["val_macro_cer"]
        else:
            assert result["val"]["cer"] == record[f"val_{dataset}_cer"]
            assert (out / "val_decodes.csv").read_bytes() == (trained_ctc / f"val_{dataset}_decodes.csv").read_bytes()


def test_stage2_two_steps_strict_transfer_and_slim_eval(trained_ctc, caches, tiny_config, monkeypatch, tmp_path):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from bit_experiments.text_llm import BCI_TextLLM

    # BIT imports these unused logging/plotting backends even for CPU sentence runs.
    for name in ("wandb", "deepspeed", "utils.eval_spike"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    plots = sys.modules["utils.eval_spike"]
    plots.plot_gt_pred = plots.plot_neurons_r2 = None
    from models import trainer
    monkeypatch.delitem(sys.modules, "deepspeed")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setitem(trainer.NAME2MODEL, "BCI_AudioLLM", BCI_TextLLM)
    lm_path = tmp_path / "llm"
    Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=64, intermediate_size=80, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2)).save_pretrained(lm_path)

    def config(*args):
        cfg = tiny_config(*args)
        cfg["method"]["model_kwargs"]["llm_path"] = str(lm_path)
        return cfg

    monkeypatch.setattr(stage1, "bit_sentence_config", config)

    class Tokenizer:
        vocab_size, eos_token_id, eos_token = 31, 30, "~"

        def __call__(self, text, **kwargs):
            return {"input_ids": np.array([[self.eos_token_id if c == "~" else ord(c) % 26 for c in text]])}

        def decode(self, ids, **kwargs):
            return "".join(chr(97 + int(i) % 26) for i in ids if i != self.eos_token_id)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    for k, decoding in stage2.DECODINGS.items():
        monkeypatch.setitem(stage2.DECODINGS, k, dict(decoding, max_new_tokens=2))

    init = trained_ctc / "BEST"
    checkpoints, results = tmp_path / "models", tmp_path / "results"
    captured = []
    build = sentence.joint_dataloaders

    def check_loaders(tr):
        assert tr.accelerator.device.type == "cpu"
        build(tr)
        for ds, loader in ((tr.train_dataset, tr.train_dataloader), (tr.val_dataset, tr.val_dataloader)):
            assert isinstance(ds, ConcatDataset)
            assert all(isinstance(w, SpikingDatasetForDecoding) for w in ds.datasets)
            assert [w.dataset_name for w in ds.datasets] == [0, 1]
            assert isinstance(loader.batch_sampler, GroupBatchSampler)
            for indices in loader.batch_sampler:
                assert len({int(ds[i]["dataset_name"]) for i in indices}) == 1
        if tr.eval_mode:
            return
        model = tr.model
        # Compare every transferred tensor before the optimizer sees it.
        parts = [("encoder.bin", ctc.clean_encoder_state_dict(model.neural_encoder.encoder)),
                 ("day_adapter.bin", da.find_day_adapter(model).state_dict()),
                 ("ctc_head.bin", model.aux_ctc_head.proj.state_dict())]
        for filename, weights in parts:
            expected = torch.load(init / filename, weights_only=True)
            assert expected.keys() == weights.keys()
            assert all(torch.equal(weights[k], tensor) for k, tensor in expected.items())
        expected = torch.load(init / temporal_frontend.CHECKPOINT, weights_only=True)["state"]
        front = temporal_frontend._modules(model.neural_encoder.encoder).state_dict()
        assert expected.keys() == front.keys() and all(torch.equal(front[k], v) for k, v in expected.items())
        for idx, adapter in da.find_day_adapter(model).adapters.items():
            adapter.shift.register_hook(lambda grad, idx=idx: captured.append((idx, grad.abs().sum().item())))

    monkeypatch.setattr(sentence, "joint_dataloaders", check_loaders)
    common = ["--arm", "E", "--checkpoint-dir", checkpoints, "--out-dir", results, "--val-only", *caches]
    run_cli(sentence, ["--name", "joint", "--dataset", joint_data.JOINT, "--init", init, "--day-adapter",
                       "ortho_pre_joint_4x", "--temporal-frontend", "multiscale_conformer", "--aux-ctc", "char",
                       "--epochs", 1, "--eval-every", 1, "--slim-checkpoints", *common], monkeypatch)
    assert sorted(idx for idx, grad in captured if grad > 0) == ["0", "1"]
    best = checkpoints / "joint/BEST"
    weights = load_file(str(best / stage2.SLIM))
    assert any("aux_ctc_head" in k for k in weights)
    record = json.loads((results / "joint/log.jsonl").read_text())
    assert record["val_macro_wer"] == (record["val_t15_wer"] + record["val_t12_wer"]) / 2
    baseline = json.loads((results / "joint/summary.json").read_text())["results"]
    assert all(key.startswith("val_") for key in baseline)

    for dataset in ("t15", "t12", joint_data.JOINT):
        run_cli(sentence, ["--name", dataset, "--dataset", dataset, "--eval-only", best, *common], monkeypatch)
        restore = json.loads((results / dataset / "run.json").read_text())["eval_checkpoint"]["load"]
        assert restore["file"] == "slim.safetensors" and restore["ignored_aux_ctc"] == 4
        scores = json.loads((results / dataset / "summary.json").read_text())["results"]
        key = "val_t12_greedy_real" if dataset == joint_data.JOINT else "val_greedy_real"
        source = key if dataset == joint_data.JOINT else f"val_{dataset}_greedy_real"
        assert scores[key]["wer"] == baseline[source]["wer"]
        assert all(k.startswith("val_") for k in scores)
        with (results / dataset / "decodes" / f"{key}.csv").open() as f:
            assert [int(row["trial"]) for row in csv.DictReader(f)] == ([1, 2] if dataset == "t15" else [1])

    run_cli(sentence, ["--name", "control", "--dataset", "t12", "--e4-decontaminated", "--no-train",
                       *common], monkeypatch)
    control = json.loads((results / "control/run.json").read_text())
    assert control["n"] == {"train": 2, "val": 1}

    # A partly present read-in cannot fall back to a fresh SSL initialization.
    state = torch.load(init / "encoder.bin", weights_only=True)
    del state["embedder.read_in.embed_dict.1.1.weight"]
    torch.save(state, init / "encoder.bin")
    with pytest.raises(RuntimeError, match="both complete read-ins"):
        run_cli(sentence, ["--name", "incomplete", "--dataset", joint_data.JOINT, "--init", init,
                           "--allow-drop-init-sidecars", *common], monkeypatch)
    (init / "day_adapter.bin").unlink()
    with pytest.raises(FileNotFoundError, match="day_adapter.bin"):
        run_cli(sentence, ["--name", "no_adapters", "--dataset", joint_data.JOINT, "--init", init,
                           "--day-adapter", "ortho_pre_joint_4x", *common], monkeypatch)


@pytest.mark.parametrize("module", [ctc, sentence])
def test_e4_entrypoints_reject_unrecognized_supervised_init(module, caches, tmp_path, monkeypatch):
    init = tmp_path / "alignment"
    init.mkdir()
    (init / "encoder.bin").touch()
    (init / "align_head.pt").touch()
    args = (["--out", tmp_path / "stage1", "--device", "cpu"] if module is ctc else
            ["--name", "stage2", "--arm", "E", "--out-dir", tmp_path])
    with pytest.raises(ValueError, match="SSL-only"):
        run_cli(module, [*args, "--dataset", joint_data.JOINT, "--init", init, *caches], monkeypatch)


def test_supervised_joint_stage2_requires_joint_training(caches, tmp_path, monkeypatch):
    init = tmp_path / "ctc"
    init.mkdir()
    run = dict(dataset="t15", e4_decontaminated=True, manifest_sha256=joint_data.manifest_digest(caches[-1]))
    (init / "meta.json").write_text(json.dumps({"run": run}))
    with pytest.raises(ValueError, match="training on joint_t15_t12"):
        run_cli(sentence, ["--name", "joint", "--arm", "E", "--dataset", joint_data.JOINT,
                           "--init-from", init, *caches], monkeypatch)


@pytest.mark.parametrize("name", ["day_adapter", "temporal_frontend"])
def test_init_sidecar_policy_checks_metadata_and_disk(tmp_path, name):
    path = tmp_path / f"{name}.bin"
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"run": {name: {"preset": "trained"}}}))
    with pytest.raises(ValueError, match="allow-drop-init-sidecars"):
        sentence.init_sidecars(tmp_path, {name: None})
    with pytest.raises(FileNotFoundError, match=name):
        sentence.init_sidecars(tmp_path, {name: "trained"})
    torch.save({"preset": "trained"} if name == "temporal_frontend" else {}, path)
    assert sentence.init_sidecars(tmp_path, {name: "trained"}) == {name}
    for preset in (None, "different"):
        with pytest.raises(ValueError, match="allow-drop-init-sidecars"):
            sentence.init_sidecars(tmp_path, {name: preset})
        assert sentence.init_sidecars(tmp_path, {name: preset}, allow_drop=True) == set()
    meta.unlink()
    with pytest.raises(ValueError, match="allow-drop-init-sidecars"):
        sentence.init_sidecars(tmp_path, {name: None})
    assert sentence.init_sidecars(tmp_path, {name: "trained"}) == {name}
    if name == "temporal_frontend":
        with pytest.raises(ValueError, match="allow-drop-init-sidecars"):
            sentence.init_sidecars(tmp_path, {name: "different"})
        assert not sentence.init_sidecars(tmp_path, {name: "different"}, allow_drop=True)


def test_aux_tokenizer_mismatch_is_rejected_before_non_e4_transfer(tmp_path, monkeypatch):
    from bit_experiments import subword_ctc
    subword_ctc.save_tokenizer(subword_ctc.CharTokenizer(), tmp_path / "subword_vocab.json")
    with pytest.raises(ValueError, match="tokenizer differs from --aux-ctc bpe128"):
        run_cli(sentence, ["--name", "non_e4", "--arm", "E", "--init-from", tmp_path,
                           "--aux-ctc", "bpe128", "--out-dir", tmp_path], monkeypatch)


def test_legacy_day_sidecar_requires_compatible_tensors_or_explicit_drop(tmp_path):
    path = tmp_path / "day_adapter.bin"
    source, target = torch.nn.Linear(2, 3), torch.nn.Linear(2, 4)
    torch.save(source.state_dict(), path)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="day_adapter state differs"):
        sentence.load_init_day_adapter(target, path, allow_drop=False)
    assert not sentence.load_init_day_adapter(target, path, allow_drop=True)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, initial[key])
    matching = torch.nn.Linear(2, 3)
    assert sentence.load_init_day_adapter(matching, path, allow_drop=True)
    torch.testing.assert_close(matching.weight, source.weight)
