from pathlib import Path

import pytest
import reproduce
from recipes.wan14b_f81_gb16 import preset


def test_command_selects_original_nextgan_and_only_the_two_training_overrides(capsys):
    args = [
        "plan",
        "--preset",
        preset.NAME,
        "--nnodes",
        "2",
        "--nproc-per-node",
        "8",
        "--node-rank",
        "1",
        "--master-addr",
        "node0",
    ]
    assert reproduce.main(args) == 0
    output = capsys.readouterr().out
    assert "--config=method/configs/experiments/nextgan/wan21_14b_latent_dit.py" in output
    options = reproduce.parser().parse_args(args)
    preset.prepare(options, "train")
    (experiment,) = reproduce.select_experiments(options)
    command = reproduce.build_command(options, experiment, "train")
    assert command[command.index("--") + 1 :] == [
        "dataloader_train.batch_size=2",
        "trainer.grad_accum_iter=4",
    ]
    assert reproduce.main([*args, "--set", "model.config.tokenizer.chunk_duration=33"]) != 0
    assert reproduce.main([*args, "--nnodes", "1"]) != 0


def test_fresh_run_rejects_implicit_resume():
    preset.verify_start(None, None)
    with pytest.raises(ValueError, match="G0"):
        preset.verify_start("/old/iter_000000500", None)
    with pytest.raises(ValueError, match="different checkpoint"):
        preset.verify_start(None, Path("/requested/iter_000000500"))


def test_feature_extraction_enters_module_hooks():
    import torch
    from method.backbones.wan21 import WanModel

    class Probe(torch.nn.Module):
        num_layers = 40
        forward_features = WanModel.forward_features

        def forward(self, **kw):
            return kw["x_B_C_T_H_W"] * len(kw["return_features"])

    model = Probe()
    calls = []
    model.register_forward_pre_hook(lambda *_: calls.append("pre"))
    model.register_forward_hook(lambda *_: calls.append("post"))
    x = torch.tensor(1.0, requires_grad=True)
    model.forward_features(x, None, None, return_layers=(7, 11, 15)).backward()
    assert x.grad.item() == 3 and calls == ["pre", "post"]


@pytest.mark.parametrize("resume", [None, Path("/example/iter_000000500")])
def test_reference_config_matches_full_native_recipe_and_rejects_frame_drift(monkeypatch, resume):
    from method.configs.pretrained_paths import VIDEO_DATA_ROOT

    args = reproduce.parser().parse_args(
        [
            "plan",
            "--preset",
            preset.NAME,
            "--nnodes",
            "2",
            "--nproc-per-node",
            "8",
            "--node-rank",
            "0",
            "--master-addr",
            "node0",
            "--data-root",
            str(VIDEO_DATA_ROOT),
        ]
    )
    args.resume = resume
    preset.prepare(args, "train")
    (experiment,) = reproduce.select_experiments(args)
    env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
    for key in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(key, env[key])
    cfg = reproduce.load_config(args, experiment, "train", env)
    preset.verify_config(cfg, env["RCM_DATA_ROOT"], resume)
    cfg.model.config.tokenizer.chunk_duration = 33
    with pytest.raises(ValueError, match="Configuration differs"):
        preset.verify_config(cfg, env["RCM_DATA_ROOT"], resume)


def test_logical_dcp_identity_across_shard_layouts(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import torch
    import torch.distributed.checkpoint as dcp
    from recipes.wan14b_f81_gb16.base_weights import tensor_fingerprint

    params = {"net": {"bias": torch.zeros(4), "weight": torch.arange(16).reshape(4, 4)}}
    for name, joined in (("combined", True), ("separate", False)):
        writer = dcp.FileSystemWriter(tmp_path / name, single_file_per_rank=joined)
        dcp.save(params, storage_writer=writer)
    assert len(list((tmp_path / "combined").glob("*.distcp"))) != len(list((tmp_path / "separate").glob("*.distcp")))
    expected = tensor_fingerprint(tmp_path / "combined")
    assert tensor_fingerprint(tmp_path / "separate") == expected
    params["net"]["bias"][0] = 1
    dcp.save(params, checkpoint_id=tmp_path / "changed")
    assert tensor_fingerprint(tmp_path / "changed") != expected
    (tmp_path / "shard-00000.tar").write_bytes(b"fixture")
    (tmp_path / "provenance.json").write_text(json.dumps({"base_tensor_sha256": expected}))
    monkeypatch.setattr(preset, "DIRECTORY", tmp_path)
    monkeypatch.setitem(preset.RECIPE, "training_shards", 1)
    cfg = SimpleNamespace(
        dataloader_train=SimpleNamespace(tar_path_pattern=str(tmp_path / "shard-*.tar")),
        model=SimpleNamespace(config=SimpleNamespace(pretrained_dcp=tmp_path / "separate")),
    )
    preset.verify_assets(cfg)
    cfg.model.config.pretrained_dcp = tmp_path / "changed"
    with pytest.raises(ValueError, match="weights differ"):
        preset.verify_assets(cfg)
