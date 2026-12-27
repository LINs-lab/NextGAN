"""Check readiness against actual optimizer and native callback dependencies."""

import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import reproduce as entry


def test_output_parent_must_be_a_directory_before_launch(tmp_path):
    blocker = tmp_path / "ordinary file"
    blocker.write_bytes(b"file")
    with pytest.raises(entry.ReproductionError, match="directory|parent"):
        entry.check_output(blocker / "new run" / "checkpoints")


@pytest.fixture(scope="module")
def dcp_template(tmp_path_factory):
    import torch
    import torch.distributed.checkpoint as dcp

    root = tmp_path_factory.mktemp("reproduce-training-audit-dcp")
    dcp.save({"net.weight": torch.tensor([1.0, 2.0])}, checkpoint_id=root)
    return root


def test_printed_command_preserves_relative_pythonpath_before_changing_directory(monkeypatch, tmp_path):
    dependency = tmp_path / "private relative dependencies"
    dependency.mkdir()
    (dependency / "reproduce_audit_dependency.py").write_text("MARKER = 'caller dependency survived'\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", dependency.name)
    args = entry.parser().parse_args([
        "plan", "--experiment", "nextgan2/wan21_1p3b", "--nproc-per-node", "8",
    ])
    env = entry.runtime_environment(args)
    command = [sys.executable, "-c", "from reproduce_audit_dependency import MARKER; print(MARKER)"]
    actual = subprocess.run(command, cwd=entry.ROOT, env=env, text=True, capture_output=True, check=True)
    printed = entry.printable(command, env)
    copied = subprocess.run(
        ["/bin/sh", "-c", printed], cwd=tmp_path, env=dict(os.environ),
        text=True, capture_output=True, check=False,
    )
    assert copied.returncode == 0, copied.stderr
    assert copied.stdout == actual.stdout == "caller dependency survived\n"


def _load(monkeypatch, tmp_path, identifier, *, native=False):
    selection = ["--rcm-experiment" if native else "--experiment", identifier]
    args = entry.parser().parse_args([
        "check", *selection, "--nproc-per-node", "8", "--cpu-only",
        "--data-root", str(tmp_path / "assets"), "--output-root", str(tmp_path / "output"),
    ])
    experiment, = entry.select_experiments(args)
    env = entry.experiment_environment(entry.runtime_environment(args), experiment)
    for key in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(key, env[key])
    cfg = entry.load_config(args, experiment, "train", env)
    return args, experiment, env, cfg


def _asset(path, *, dcp=None):
    path = Path(path)
    if dcp is not None:
        shutil.copytree(dcp, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"presence-only fixture")
    return str(path)


def _prepare_native(monkeypatch, tmp_path, dcp_template, *, sample_fix=None, callable_target=False):
    args, experiment, env, cfg = _load(
        monkeypatch, tmp_path, "wan2pt1_1pt3B_res480p_t2v_rCM", native=True,
    )
    model = cfg.model.config
    model.tokenizer.vae_pth = _asset(tmp_path / "Wan2.1_VAE.pth")
    model.teacher_ckpt = _asset(tmp_path / "teacher.dcp", dcp=dcp_template)
    model.neg_embed_path = _asset(tmp_path / "negative.pt")
    model.text_encoder_path = _asset(tmp_path / "models_t5_umt5-xxl-enc-bf16.pth")
    shard = _asset(tmp_path / "shard-00000.tar")
    cfg.dataloader_train.tar_path_pattern = shard
    callback = cfg.trainer.callbacks.every_n_sample_reg
    cfg.trainer.callbacks = {"sample": callback}
    if sample_fix is not None:
        callback.sample_fix = sample_fix
    if callable_target:
        from method.sampling.rcm_callbacks import EveryNDrawSample_Distill

        callback._target_ = EveryNDrawSample_Distill
    monkeypatch.setattr(entry, "load_config", lambda *args, **kwargs: cfg)
    return args, experiment, env, cfg


@pytest.mark.parametrize("method", ["nextgan", "nextgan2", "logistic", "tbsm"])
@pytest.mark.parametrize("missing_path", [None, ""])
def test_external_representor_path_cannot_be_silently_skipped(
    monkeypatch, tmp_path, dcp_template, method, missing_path,
):
    args, experiment, env, cfg = _load(
        monkeypatch, tmp_path, f"{method}/wan21_1p3b_dinov3_vjepa2_videomaev2",
    )
    model = cfg.model.config
    model.tokenizer.vae_pth = _asset(tmp_path / "vae.pth")
    model.pretrained_dcp = _asset(tmp_path / "base.dcp", dcp=dcp_template)
    model.unconditional_embedding_path = _asset(tmp_path / "negative.pt")
    fields = entry.get(model, "discriminators", entry.get(model, "matchers", []))
    for index, field in enumerate(fields):
        field.representor.model_path = _asset(tmp_path / f"encoder-{index}.pt")
    fields[-1].representor.model_path = missing_path
    shard = _asset(tmp_path / "shard-00000.tar")
    for loader in (cfg.dataloader_train, cfg.dataloader_val):
        loader.tar_path_pattern = shard
        loader.exclude_path_patterns = []
    text_root = Path(env["RCM_DATA_ROOT"]) / "pretrained/wan_base/diffusers/Wan2.1-T2V-1.3B-Diffusers"
    for subdir in ("tokenizer", "text_encoder"):
        _asset(text_root / subdir / "local-asset")
    monkeypatch.setattr(entry, "load_config", lambda *args, **kwargs: cfg)
    with pytest.raises(entry.ReproductionError, match="representor"):
        entry.check_runtime(args, experiment, "train", env, cpu_only=True)


@pytest.mark.parametrize("identifier", [
    "nextgan/wan21_14b_dinov3_vjepa2_videomaev2",
    "nextgan/wan21_14b_latent_dit",
    "logistic/wan21_14b_dinov3_vjepa2_videomaev2",
    "logistic/wan21_14b_internvideo_next_dinov3",
    "logistic/wan21_14b_latent_dit",
])
def test_default_adamw_generator_still_requires_fused_discriminator(monkeypatch, tmp_path, identifier):
    _, _, _, cfg = _load(monkeypatch, tmp_path, identifier)
    assert cfg.optimizer.optim_type == "adamw"
    original_import = importlib.import_module

    def missing_backend(name, *args, **kwargs):
        if name == "method.runtime.fused_adam_dtensor":
            raise ModuleNotFoundError("No module named 'transformer_engine'", name="transformer_engine")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(entry.importlib, "import_module", missing_backend)
    with pytest.raises(entry.ReproductionError, match="fusedadam|Transformer Engine"):
        entry.check_optimizer(cfg, cfg.model.config)
    assert entry.check_optimizer(cfg, cfg.model.config, cpu_only=True) == ["adamw", "fusedadam"]


@pytest.mark.parametrize("identifier", ["nextgan2/wan21_14b", "tbsm/wan21_14b_latent_dit"])
def test_vector_tracker_does_not_gain_gan_optimizer_requirement(monkeypatch, tmp_path, identifier):
    _, _, _, cfg = _load(monkeypatch, tmp_path, identifier)
    cfg.optimizer.optim_type = "adamw"
    original_import = importlib.import_module

    def unexpected_backend(name, *args, **kwargs):
        if name == "method.runtime.fused_adam_dtensor":
            raise AssertionError("vector tracker uses ordinary AdamW")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(entry.importlib, "import_module", unexpected_backend)
    assert entry.check_optimizer(cfg, cfg.model.config) == ["adamw"]


@pytest.mark.parametrize("callable_target", [False, True])
@pytest.mark.parametrize("sample_fix", [None, True])
def test_native_fixed_sampling_requires_cached_tokenizer_before_training(
    monkeypatch, tmp_path, dcp_template, callable_target, sample_fix,
):
    from transformers import AutoTokenizer

    args, experiment, env, _ = _prepare_native(
        monkeypatch, tmp_path, dcp_template, sample_fix=sample_fix, callable_target=callable_target,
    )
    attempts = []

    def absent(name, **kwargs):
        attempts.append((name, kwargs))
        raise OSError("no cached tokenizer in this offline test")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", absent)
    with pytest.raises(entry.ReproductionError, match="tokenizer|cache|UMT5"):
        entry.check_runtime(args, experiment, "train", env, cpu_only=True)
    assert attempts == [("google/umt5-xxl", {"local_files_only": True})]


@pytest.mark.parametrize("callable_target", [False, True])
def test_native_fixed_sampling_accepts_offline_tokenizer_without_loading_encoder(
    monkeypatch, tmp_path, dcp_template, callable_target,
):
    from transformers import AutoTokenizer

    args, experiment, env, cfg = _prepare_native(
        monkeypatch, tmp_path, dcp_template, callable_target=callable_target,
    )
    attempts = []
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained",
        lambda name, **kwargs: attempts.append((name, kwargs)) or SimpleNamespace(),
    )
    report = entry.check_runtime(args, experiment, "train", env, cpu_only=True)
    assert report["job"] == cfg.job.path
    assert attempts == [("google/umt5-xxl", {"local_files_only": True})]


@pytest.mark.parametrize("no_callbacks", [False, True])
def test_native_without_fixed_sampling_needs_no_text_encoder_or_tokenizer(
    monkeypatch, tmp_path, dcp_template, no_callbacks,
):
    from transformers import AutoTokenizer

    args, experiment, env, cfg = _prepare_native(monkeypatch, tmp_path, dcp_template, sample_fix=False)
    Path(cfg.model.config.text_encoder_path).unlink()
    if no_callbacks:
        cfg.trainer.callbacks = {}

    def unexpected(*args, **kwargs):
        raise AssertionError("unused native fixed-prompt tokenizer must not be loaded")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", unexpected)
    report = entry.check_runtime(args, experiment, "train", env, cpu_only=True)
    assert report["experiment"] == experiment.identifier
