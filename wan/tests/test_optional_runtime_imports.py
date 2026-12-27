"""Cached-feature workflows import without optional encoder/evaluation packages."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
BLOCK_OPTIONAL = r'''
import importlib
import importlib.abc
import importlib.util
import sys

blocked = {
    "transformers", "timm", "diffusers", "safetensors", "ftfy",
    "vbench", "clip", "open_clip", "pyiqa", "decord", "cv2",
}
blocked_attempts = []
original_find_spec = importlib.util.find_spec

def find_spec(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        return None
    return original_find_spec(name, *args, **kwargs)

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            blocked_attempts.append(fullname)
            raise ModuleNotFoundError("Blocked optional package " + fullname, name=fullname)

importlib.util.find_spec = find_spec
sys.meta_path.insert(0, BlockOptional())
'''


def _fresh_process(code):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_OPTIONAL + "\n" + textwrap.dedent(code)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_builders_and_four_methods_prepare_without_optional_encoders():
    output = _fresh_process('''
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        from method.representations.factory import build_representor
        from scripts.preflight import verify_training_recipe

        representor = build_representor(
            {"type": "latent_dit", "layers": [11], "feat_dim": 1536}, torch.device("cpu")
        )
        assert representor.feature_input_signature == ("noisy", (0., 1000.), 1.)
        for name in ("logistic", "logistic_streaming", "nextgan_video", "nextgan_latent", "nextgan2", "tbsm"):
            cfg = importlib.import_module("method.configs.builders." + name).make_config()
            verify_training_recipe(cfg)
        for method in ("nextgan", "nextgan2", "logistic", "tbsm"):
            suffix = "" if method == "nextgan2" else "_latent_dit"
            module = f"method.configs.experiments.{method}.wan21_1p3b{suffix}"
            args = SimpleNamespace(
                config_module=module, config_file=None, checkpoint=Path("/not-loaded/checkpoint"),
                num_frames=81, context_parallel_size=1, fsdp_shard_size=1,
                guidance_scale=1.0, unconditional_embedding_path=None,
                strict_checkpoint=False, retain_matchers=False, sigma_max=None, steps=4,
            )
            for entry in ("sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"):
                sampler = importlib.import_module("scripts." + entry)
                cfg = sampler.prepare_config(args)[0] if entry == "generate_vbench" else sampler.prepare_config(args, [1, 2, 4])
                verify_training_recipe(cfg, world_size=1)
                assert cfg.checkpoint.load_training_state is False
        assert not blocked_attempts, blocked_attempts
        print("OPTIONAL_FREE_PREPARATION_OK")
    ''')
    assert "OPTIONAL_FREE_PREPARATION_OK" in output


def test_training_and_sampling_help_do_not_import_optional_encoders():
    output = _fresh_process('''
        import runpy
        for name in ("train", "sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"):
            sys.argv = [name, "--help"]
            try:
                runpy.run_module("scripts." + name, run_name="__main__")
            except SystemExit as exc:
                assert exc.code == 0, (name, exc.code)
            else:
                raise AssertionError(name + " did not parse --help")
        assert not blocked_attempts, blocked_attempts
        print("OPTIONAL_FREE_HELP_OK")
    ''')
    assert "OPTIONAL_FREE_HELP_OK" in output
    assert output.count("usage:") == 4


def test_actual_text_encoding_reports_missing_transformers_without_fallback():
    output = _fresh_process('''
        from pathlib import Path
        import torch
        from method.sampling.callbacks import _encode_fixed_prompt
        from scripts.sample_checkpoint import encode_prompt_cpu as encode_checkpoint
        from scripts.sample_gan_checkpoint import encode_prompt_cpu as encode_gan
        from scripts.generate_vbench import _load_text_encoder

        calls = (
            lambda: _encode_fixed_prompt("hello"),
            lambda: encode_checkpoint("hello", Path("/not-loaded/text")),
            lambda: encode_gan("hello", Path("/not-loaded/text")),
            lambda: _load_text_encoder(Path("/not-loaded/text"), torch.device("cpu")),
        )
        for call in calls:
            try:
                call()
            except ModuleNotFoundError as exc:
                assert exc.name == "transformers", exc
            else:
                raise AssertionError("Text encoding silently ignored a missing dependency")
        assert blocked_attempts == ["transformers"] * 4, blocked_attempts
        print("REQUIRED_TEXT_DEPENDENCY_OK")
    ''')
    assert "REQUIRED_TEXT_DEPENDENCY_OK" in output


@pytest.mark.parametrize("entry", ["callback", "callback_default", "sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"])
def test_text_helpers_preserve_hf_paths_mask_dtype_and_loading_options(entry, monkeypatch, tmp_path):
    records = {"tokenizer": [], "encoder": [], "tokens": [], "forward": [], "tie": []}
    model_dir = tmp_path / "explicit-text"
    if entry == "callback_default":
        from method.configs.pretrained_paths import WAN_1P3B_DIFFUSERS
        model_dir = WAN_1P3B_DIFFUSERS
        monkeypatch.delenv("RCM_WAN_TEXT_ENCODER_DIR", raising=False)
    else:
        monkeypatch.setenv("RCM_WAN_TEXT_ENCODER_DIR", str(model_dir))

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            records["tokenizer"].append((Path(path), kwargs))
            return cls()

        def __call__(self, prompt, **kwargs):
            records["tokens"].append((prompt, kwargs))
            return SimpleNamespace(
                input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]])
            )

    class Encoder:
        def __init__(self):
            self.shared = object()
            self.encoder = SimpleNamespace(embed_tokens=object())

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            records["encoder"].append((Path(path), kwargs))
            return cls()

        def eval(self):
            return self

        def to(self, device):
            assert device == torch.device("cpu")
            return self

        def set_input_embeddings(self, shared):
            assert shared is self.shared
            records["tie"].append(True)

        def __call__(self, *, input_ids, attention_mask):
            records["forward"].append(torch.is_grad_enabled())
            torch.testing.assert_close(input_ids, torch.tensor([[1, 2, 0]]))
            torch.testing.assert_close(attention_mask, torch.tensor([[1, 1, 0]]))
            return SimpleNamespace(last_hidden_state=torch.arange(1, 13).reshape(1, 3, 4).to(torch.bfloat16))

    fake = ModuleType("transformers")
    fake.AutoTokenizer = Tokenizer
    fake.UMT5EncoderModel = Encoder
    monkeypatch.setitem(sys.modules, "transformers", fake)
    if entry.startswith("callback"):
        from method.sampling.callbacks import _encode_fixed_prompt
        encoded = _encode_fixed_prompt("hello")
    elif entry == "generate_vbench":
        module = importlib.import_module("scripts." + entry)
        tokenizer, encoder = module._load_text_encoder(model_dir, torch.device("cpu"))
        encoded = module._encode_prompt("hello", tokenizer, encoder, torch.device("cpu"))
    else:
        module = importlib.import_module("scripts." + entry)
        encoded = module.encode_prompt_cpu("hello", model_dir)

    assert encoded.dtype == torch.bfloat16 and encoded.is_contiguous()
    torch.testing.assert_close(encoded[:, :2], torch.arange(1, 9).reshape(1, 2, 4).to(torch.bfloat16))
    assert not encoded[:, 2].any()
    assert records["tokenizer"][0][0] == model_dir / "tokenizer"
    assert records["encoder"][0][0] == model_dir / "text_encoder"
    local_only = entry in {"sample_checkpoint", "generate_vbench"}
    assert records["tokenizer"][0][1] == ({"local_files_only": True} if local_only else {})
    assert records["encoder"][0][1] == {
        "torch_dtype": torch.bfloat16, **({"local_files_only": True} if local_only else {}),
    }
    assert records["tokens"][0] == (
        ["hello"] if entry.startswith("callback") else "hello",
        dict(add_special_tokens=True, padding="max_length", truncation=True,
             max_length=512, return_attention_mask=True, return_tensors="pt"),
    )
    assert records["forward"] == [False]
    assert records["tie"] == ([True] if entry == "sample_checkpoint" else [])


@pytest.mark.parametrize("entry", ["sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"])
def test_cli_text_model_defaults_and_explicit_values_ignore_callback_override(entry, monkeypatch, tmp_path):
    from method.configs.pretrained_paths import WAN_1P3B_DIFFUSERS
    module = importlib.import_module("scripts." + entry)
    monkeypatch.setenv("RCM_WAN_TEXT_ENCODER_DIR", str(tmp_path / "callback-only"))
    argv = [entry, "--checkpoint", str(tmp_path / "checkpoint"), "--output-dir", str(tmp_path / "out")]
    if entry == "sample_gan_checkpoint":
        argv += ["--prompt", "hello"]
    elif entry == "generate_vbench":
        argv += ["--group-index", "0", "--group-count", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    assert module.parse_args().text_model == WAN_1P3B_DIFFUSERS
    explicit = tmp_path / "cli-text"
    monkeypatch.setattr(sys, "argv", [*argv, "--text-model", str(explicit)])
    assert module.parse_args().text_model == explicit
