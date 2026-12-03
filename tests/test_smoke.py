import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import main as main_module
from model import ResNet18
from utils import load_model, save_model


class SmokeTests(unittest.TestCase):
    def test_model_output_shape(self):
        model = ResNet18().cpu().eval()
        with torch.no_grad():
            output = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(output.shape, (2, 10))

    def test_save_and_load_checkpoint_paths(self):
        model = ResNet18()
        with tempfile.TemporaryDirectory() as temporary_dir:
            previous_dir = os.getcwd()
            os.chdir(temporary_dir)
            try:
                save_model(model, 'model.pth')
                nested_path = Path('checkpoints') / 'model.pth'
                save_model(model, nested_path)
                self.assertTrue(Path('model.pth').is_file())
                self.assertTrue(nested_path.is_file())
                load_model(model, nested_path, 'cpu')
            finally:
                os.chdir(previous_dir)

    def test_eval_mode_loads_only_test_set(self):
        model = ResNet18()
        loader = object()
        with patch.object(sys, 'argv', [
            'main.py', '--mode', 'eval', '--data_dir', 'unused',
            '--model_path', 'model.pth', '--batch_size', '2'
        ]), \
                patch('main.torch.cuda.is_available', return_value=False), \
                patch('main.load_model', return_value=model), \
                patch('main.get_test_loader', return_value=loader) as test_loader_mock, \
                patch('main.evaluate', return_value=(0.0, 0.0)), \
                patch('data_loader.get_loaders', side_effect=AssertionError('train loader must not be loaded')):
            main_module.main()

        test_loader_mock.assert_called_once_with('unused', batch_size=2)


if __name__ == '__main__':
    unittest.main()
