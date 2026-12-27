"""Check DINO's offline loading contract without importing GPU dependencies."""
import ast
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock


class DinoOfflineTest(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / 'third_party/vbench/vbench/subject_consistency.py'
        if not source.is_file():
            self.skipTest("Run python scripts/prepare_vbench.py to test the optional VBench evaluator")
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'load_dino_model')
        self.model = Mock()
        self.torch = types.SimpleNamespace(hub=types.SimpleNamespace(load=Mock(return_value=self.model)),
                                          load=Mock(return_value={'weight': 'checkpoint'}))
        scope = {'os': os, 'torch': self.torch}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
        self.load = scope['load_dino_model']

    def test_local_checkpoint_disables_hub_download_and_loads_strictly(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'dino.pth'
            checkpoint.write_bytes(b'checkpoint')
            options = dict(repo_or_dir='/local/dino', source='local', model='dino_vitb16',
                           path=str(checkpoint), read_frame=False)
            self.assertIs(self.load(options), self.model)
            self.torch.hub.load.assert_called_once_with(repo_or_dir='/local/dino', source='local',
                                                       model='dino_vitb16', pretrained=False)
            self.torch.load.assert_called_once_with(str(checkpoint), map_location='cpu', weights_only=True)
            self.model.load_state_dict.assert_called_once_with({'weight': 'checkpoint'}, strict=True)
            self.assertEqual(options['path'], str(checkpoint))
            self.assertIn('read_frame', options)

    def test_missing_local_checkpoint_never_falls_back_to_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self.load(dict(repo_or_dir='/local/dino', source='local', model='dino_vitb16',
                               path=str(Path(tmp) / 'missing.pth')))
            self.torch.hub.load.assert_not_called()

    def test_incompatible_state_fails_strictly(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'dino.pth'
            checkpoint.write_bytes(b'checkpoint')
            self.model.load_state_dict.side_effect = RuntimeError('size mismatch')
            with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
                self.load(dict(repo_or_dir='/local/dino', source='local', model='dino_vitb16',
                               path=str(checkpoint)))

    def test_online_mode_keeps_upstream_pretrained_default(self):
        self.load(dict(repo_or_dir='facebookresearch/dino:main', source='github',
                       model='dino_vitb16', read_frame=False))
        self.torch.hub.load.assert_called_once_with(repo_or_dir='facebookresearch/dino:main',
                                                   source='github', model='dino_vitb16')


if __name__ == '__main__':
    unittest.main()
