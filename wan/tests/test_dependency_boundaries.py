"""Core configurations and retained I/O work without optional evaluation packages."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def test_core_configs_and_video_io_without_optional_packages(tmp_path):
    source = textwrap.dedent("""
        import importlib
        import importlib.abc
        import importlib.util
        import io
        import sys
        from pathlib import Path

        blocked = {
            'pandas', 'pyarrow', 'psutil', 'scipy', 'timm', 'easydict', 'diffusers',
        }
        original_find_spec = importlib.util.find_spec

        def find_spec(name, *args, **kwargs):
            # Availability probes return None for an uninstalled package.
            # Raising here instead breaks TorchDynamo's optional skiplist scan.
            if name.split('.')[0] in blocked:
                return None
            return original_find_spec(name, *args, **kwargs)

        importlib.util.find_spec = find_spec
        assert all(importlib.util.find_spec(name) is None for name in blocked)

        class BlockOptional(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise ModuleNotFoundError(fullname, name=fullname)

        sys.meta_path.insert(0, BlockOptional())
        import torch
        from scripts.preflight import verify_training_recipe
        for method, recipe in (
            ('nextgan', 'wan21_1p3b_latent_dit'),
            ('nextgan2', 'wan21_1p3b'),
            ('logistic', 'wan21_1p3b_latent_dit'),
            ('tbsm', 'wan21_1p3b_latent_dit'),
        ):
            cfg = importlib.import_module(
                'method.configs.experiments.' + method + '.' + recipe
            ).make_config()
            verify_training_recipe(cfg, world_size=32)

        from third_party.imaginaire.utils.easy_io import easy_io
        from third_party.imaginaire.utils.easy_io.handlers import file_handlers
        from third_party.imaginaire.utils.io import save_image_or_video
        assert 'pandas' not in file_handlers
        root = Path(sys.argv[1])
        payload = {'iteration': 7, 'roles': ['model', 'optim']}
        easy_io.dump(payload, root / 'state.json')
        assert easy_io.load(root / 'state.json') == payload
        rows = [['field', 'value'], ['iteration', '7']]
        easy_io.dump(rows, root / 'state.csv')
        assert easy_io.load(root / 'state.csv') == rows
        tensor = torch.arange(6).reshape(2, 3)
        easy_io.dump(tensor, root / 'state.pt')
        torch.testing.assert_close(easy_io.load(root / 'state.pt'), tensor)
        save_image_or_video(torch.zeros(3, 2, 16, 16), str(root / 'sample.mp4'), fps=16)
        frames, metadata = easy_io.load(root / 'sample.mp4')
        assert frames.shape == (2, 16, 16, 3)
        assert metadata['fps'] == 16
    """)
    result = subprocess.run(
        [sys.executable, "-c", source, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], env=os.environ.copy(),
        text=True, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
