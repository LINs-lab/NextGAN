"""Unified entry: selection, literal commands, path isolation and early errors."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

import reproduce as entry


PUBLIC = "nextgan2/wan21_1p3b"


def test_relative_import_paths_keep_the_callers_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["custom encoders", ""]))
    env = entry.runtime_environment(arguments())
    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(entry.ROOT), str(tmp_path / "custom encoders"), str(tmp_path),
    ]


def arguments(*extra):
    return entry.parser().parse_args(["plan", "--experiment", PUBLIC, "--nproc-per-node", "8", *extra])


def test_list_is_stdlib_only_and_complete_from_another_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", str(entry.ROOT / "reproduce.py"), "list", "--json"],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    rows = json.loads(result.stdout)
    assert len(rows) == 21
    assert {row["identifier"] for row in rows} == {item.identifier for item in entry.catalog()}
    assert not any(row["native"] for row in rows)


def test_all_plan_covers_public_recipes_and_preserves_training_values(capsys):
    assert entry.main(["plan", "--all", "--nproc-per-node", "8"]) == 0
    output = capsys.readouterr().out
    assert output.count("# ") == 21
    assert "registry_distill" not in output
    assert "grad_accum_iter=" not in output and "context_parallel_size=" not in output
    assert "PYTHONPATH=" in output
    for experiment in entry.catalog():
        assert "--config=" + experiment.config in output


def test_multiple_selection_deduplicates_ids():
    args = arguments("--experiment", "1", PUBLIC)
    selected = entry.select_experiments(args)
    assert len(selected) == 2
    assert selected[0].identifier == PUBLIC


def test_unknown_and_exclusive_selections_fail(capsys):
    assert entry.main(["plan", "-e", "unknown", "--nproc-per-node", "8"]) == 2
    assert "Unknown experiment" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        entry.parser().parse_args(["plan", "--all", "--experiment", PUBLIC])


def test_multinode_command_requires_explicit_topology_and_preserves_overrides():
    args = arguments("--nnodes", "4", "--node-rank", "2", "--master-addr", "node0", "--master-port", "23456",
                     "--set", "trainer.grad_accum_iter=4")
    command = entry.build_command(args, entry.select_experiments(args)[0], "train")
    assert "--nnodes=4" in command and "--node_rank=2" in command
    assert "--master_addr=node0" in command and "--master_port=23456" in command
    assert command[-2:] == ["--", "trainer.grad_accum_iter=4"]
    assert entry.topology(args) == (8, 32)
    with pytest.raises(entry.ReproductionError, match="node-rank"):
        entry.topology(arguments("--nnodes", "2"))


def test_missing_resources_fail_without_runtime_import(monkeypatch, capsys):
    monkeypatch.delenv("NPROC_PER_NODE", raising=False)
    assert entry.main(["plan", "-e", PUBLIC]) == 2
    assert "nproc-per-node" in capsys.readouterr().err


def test_strict_full_resume_command_and_paths_with_spaces(tmp_path):
    checkpoint = tmp_path / "old job" / "iter_000000100"
    args = arguments("--resume", str(checkpoint), "--data-root", str(tmp_path / "shared assets"),
                     "--output-root", str(tmp_path / "new output"))
    experiment, = entry.select_experiments(args)
    command = entry.build_command(args, experiment, "train")
    assert "checkpoint.load_path=" + json.dumps(str(checkpoint)) in command
    for option in ("checkpoint.load_training_state=True", "checkpoint.strict_resume=True",
                   "checkpoint.keys_not_to_resume=[]", "checkpoint.dcp_allow_mismatched_size=False"):
        assert option in command
    env = entry.experiment_environment(entry.runtime_environment(args), experiment)
    printed = entry.printable(command, env)
    words = shlex.split(printed.removeprefix("(").removesuffix(")"))
    assert "RCM_DATA_ROOT=" + str(tmp_path / "shared assets") in words
    assert "IMAGINAIRE_OUTPUT_ROOT=" + str(tmp_path / "new output" / experiment.identifier) in words
    assert "checkpoint.load_path=" + json.dumps(str(checkpoint)) in words


def test_restore_overrides_cannot_bypass_full_resume():
    for option in ("checkpoint.strict_resume=False", "++checkpoint.load_training_state=False"):
        args = arguments("--set", option)
        with pytest.raises(entry.ReproductionError, match="Use --resume"):
            entry.train_overrides(args, entry.select_experiments(args)[0])


def test_public_output_roots_are_distinct_even_with_identical_job_names(tmp_path):
    env = entry.runtime_environment(arguments("--output-root", str(tmp_path)))
    roots = [entry.experiment_environment(env, item)["IMAGINAIRE_OUTPUT_ROOT"] for item in entry.catalog()]
    assert len(set(roots)) == 21
    assert all(Path(path).is_relative_to(tmp_path) for path in roots)


def test_sample_routes_to_existing_sampler_with_strict_loading(tmp_path):
    args = arguments("--action", "sample", "--checkpoint", str(tmp_path / "checkpoint"),
                     "--sample-output", str(tmp_path / "sample output"), "--sample-cp", "4", "--sample-fsdp", "4",
                     "--prompt", "A dog runs; $(no shell).")
    command = entry.build_command(args, entry.select_experiments(args)[0], "sample")
    assert "scripts.sample_checkpoint" in command and "--strict-checkpoint" in command
    assert command[command.index("--prompt") + 1] == "A dog runs; $(no shell)."
    assert command[command.index("--output-dir") + 1] == str(tmp_path / "sample output")
    assert "--steps" in command and "81" not in command
    args.sample_cp = 3
    with pytest.raises(entry.ReproductionError, match="multiple"):
        entry.build_command(args, entry.select_experiments(args)[0], "sample")


def test_native_is_explicit_and_never_sent_to_representation_sampler():
    args = entry.parser().parse_args(["plan", "--rcm-experiment", "wan2pt1_1pt3B_res480p_t2v_rCM", "--nproc-per-node", "8"])
    experiment, = entry.select_experiments(args)
    command = entry.build_command(args, experiment, "train")
    assert "--config=method/configs/experiments/rcm/registry_distill.py" in command
    assert command[-1] == "experiment=wan2pt1_1pt3B_res480p_t2v_rCM"
    with pytest.raises(entry.ReproductionError, match="Native rCM sampling"):
        entry.build_command(args, experiment, "sample")
    args.rcm_experiment = "../invalid"
    with pytest.raises(entry.ReproductionError):
        entry.select_experiments(args)


def test_dry_run_never_checks_assets_or_launches(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("dry-run executed work")
    monkeypatch.setattr(entry, "check_runtime", unexpected)
    monkeypatch.setattr(entry.subprocess, "run", unexpected)
    assert entry.main(["train", "-e", PUBLIC, "--nproc-per-node", "8", "--dry-run"]) == 0


def test_multi_run_checks_everything_before_starting_first_gpu_process(monkeypatch, tmp_path):
    checked = []
    launched = []
    def check(args, experiment, action, env, **kwargs):
        checked.append(experiment.identifier)
        raise entry.ReproductionError("missing asset")
    monkeypatch.setattr(entry, "check_runtime", check)
    monkeypatch.setattr(entry.subprocess, "run", lambda *args, **kwargs: launched.append(args))
    assert entry.main(["train", "--all", "--nproc-per-node", "8", "--output-root", str(tmp_path)]) == 2
    assert len(checked) == 1 and not launched


def test_actual_execution_uses_literal_argv_and_selected_environment(monkeypatch, tmp_path):
    launches = []
    monkeypatch.setattr(entry, "check_runtime", lambda *args, **kwargs: {"ready": True})
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kwargs: (launches.append((command, kwargs)) or SimpleNamespace(returncode=0)))
    assert entry.main(["train", "-e", PUBLIC, "--nproc-per-node", "8", "--output-root", str(tmp_path / "out space")]) == 0
    command, kwargs = launches[0]
    assert isinstance(command, list) and kwargs["cwd"] == entry.ROOT
    assert kwargs["env"]["IMAGINAIRE_OUTPUT_ROOT"] == str(tmp_path / "out space" / PUBLIC)
    assert "shell" not in kwargs


def test_dataset_presence_rejects_directories_empty_files_and_excluded_shards(tmp_path):
    directory = tmp_path / "shard-directory.tar"
    directory.mkdir()
    empty = tmp_path / "shard-empty.tar"
    empty.touch()
    loader = {"tar_path_pattern": str(tmp_path / "shard-*.tar")}
    with pytest.raises(entry.ReproductionError, match="No validation shards"):
        entry.check_data(loader, "validation")
    payload = tmp_path / "shard-real.tar"
    payload.write_bytes(b"nonempty test placeholder")
    entry.check_data(loader, "training", required=True)
    loader["exclude_path_patterns"] = [str(payload)]
    with pytest.raises(entry.ReproductionError):
        entry.check_data(loader, "training", required=True)
    with pytest.raises(entry.ReproductionError, match="real configured dataset"):
        entry.check_data({}, "training", required=True)


def test_missing_dcp_components_and_output_file_fail(tmp_path):
    with pytest.raises(entry.ReproductionError, match="metadata"):
        entry.check_checkpoint(tmp_path / "missing")
    component = tmp_path / "checkpoint/model"
    _save_component(component)
    payload = next(component.glob("*.distcp"))
    contents = payload.read_bytes()
    payload.unlink()
    with pytest.raises(entry.ReproductionError, match="payload"):
        entry.check_checkpoint(tmp_path / "checkpoint")
    payload.write_bytes(contents)
    entry.check_checkpoint(tmp_path / "checkpoint")
    with pytest.raises(entry.ReproductionError, match="optim_net"):
        entry.check_checkpoint(tmp_path / "checkpoint", full=True)
    with pytest.raises(entry.ReproductionError, match="not a directory"):
        entry.check_output(component / ".metadata")


def _save_component(path):
    import torch
    from torch.distributed.checkpoint import save

    save({"weight": torch.ones(1)}, checkpoint_id=path)


def test_setup_command_is_locked_and_does_not_download_models(monkeypatch, capsys):
    monkeypatch.setattr(entry.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("setup dry-run executed")))
    assert entry.main(["setup", "--baseline", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "uv sync --locked --extra representors --extra baseline" in output


def _runtime_fixture(monkeypatch, tmp_path, *, val=True, fixed=True):
    import scripts.preflight
    experiment, = entry.select_experiments(arguments())
    args = arguments("--output-root", str(tmp_path / "output"), "--data-root", str(tmp_path / "assets"))
    env = entry.experiment_environment(entry.runtime_environment(args), experiment)
    base = tmp_path / "assets/base.dcp"
    _save_component(base)
    vae = tmp_path / "assets/vae.pt"
    vae.write_bytes(b"asset")
    train = tmp_path / "training.tar"
    train.write_bytes(b"train")
    validation = tmp_path / "validation.tar"
    if val:
        validation.write_bytes(b"val")
    cfg = SimpleNamespace(
        model=SimpleNamespace(_target_="method.models.nextgan2.NextGAN2VideoModel", config=SimpleNamespace(
            tokenizer={"vae_pth": str(vae)}, pretrained_dcp=str(base), unconditional_embedding_path="",
            fsdp_shard_size=4, matchers=[], net_fake_score=None,
        )),
        model_parallel=SimpleNamespace(context_parallel_size=4),
        trainer=SimpleNamespace(grad_accum_iter=2, run_validation=False,
                                callbacks={"sample": {"fixed_prompt": "A fixed prompt"}} if fixed else {}),
        optimizer={"optim_type": "adamw"},
        dataloader_train={"tar_path_pattern": str(train), "batch_size": 1},
        dataloader_val={"tar_path_pattern": str(validation)},
        job=SimpleNamespace(path="project/group/unchanged-name", path_local=str(Path(env["IMAGINAIRE_OUTPUT_ROOT"]) / "project/group/unchanged-name")),
    )
    monkeypatch.setattr(entry, "load_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(scripts.preflight, "verify_training_recipe", lambda *args, **kwargs: None)
    monkeypatch.setattr(entry, "check_training_restore", lambda *args: None)
    return args, experiment, env, cfg


def test_training_checks_validation_loader_even_when_metrics_are_disabled(monkeypatch, tmp_path):
    args, experiment, env, _ = _runtime_fixture(monkeypatch, tmp_path, val=False, fixed=False)
    with pytest.raises(entry.ReproductionError, match="No validation shards"):
        entry.check_runtime(args, experiment, "train", env, cpu_only=True)


def test_training_fixed_prompt_requires_its_own_encoder_and_reports_job_path(monkeypatch, tmp_path):
    args, experiment, env, cfg = _runtime_fixture(monkeypatch, tmp_path)
    with pytest.raises(entry.ReproductionError, match="fixed-prompt tokenizer"):
        entry.check_runtime(args, experiment, "train", env, cpu_only=True)
    text = tmp_path / "callback text encoder"
    for folder in ("tokenizer", "text_encoder"):
        (text / folder).mkdir(parents=True)
        (text / folder / "local-asset").write_bytes(b"asset")
    env["RCM_WAN_TEXT_ENCODER_DIR"] = str(text)
    report = entry.check_runtime(args, experiment, "train", env, cpu_only=True)
    assert report["job_output"] == cfg.job.path_local
    assert report["job"] == cfg.job.path
    assert report["cp"] == 4 and report["grad_accum"] == 2 and report["world_size"] == 8
    assert report["global_batch"] == 4


def test_actual_training_cannot_silently_fall_back_from_fused_adam(monkeypatch):
    cfg = SimpleNamespace(optimizer={"optim_type": "fusedadam"})
    model = SimpleNamespace(net_fake_score=None)
    monkeypatch.setattr(entry.importlib, "import_module", lambda name: (_ for _ in ()).throw(ModuleNotFoundError("transformer_engine")))
    with pytest.raises(entry.ReproductionError, match="not silently fall back"):
        entry.check_optimizer(cfg, model)
    assert entry.check_optimizer(cfg, model, cpu_only=True) == ["fusedadam"]


def test_native_listing_is_explicit_and_lazy(monkeypatch, capsys):
    rows = [entry.Experiment("rcm/native-name", entry.REGISTRY, "registry.py", "native-name")]
    monkeypatch.setattr(entry, "native_catalog", lambda: rows)
    assert entry.main(["list", "--native", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["native"] == "native-name"
