import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn, optim

import main as main_module
import train as train_module
from data_loader import get_test_loader
from evaluate import evaluate
from model import BasicBlock, ResNet, ResNet18
from utils import load_model, save_model


def make_small_model():
    return ResNet(BasicBlock, [1, 1, 1, 1])


class FixedPredictionModel(nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.predictions = torch.tensor(predictions)

    def forward(self, inputs):
        logits = torch.full((inputs.size(0), 10), -10.0)
        logits[torch.arange(inputs.size(0)), self.predictions] = 10.0
        return logits


class SmokeTests(unittest.TestCase):
    def test_resnet18_output_shape(self):
        model = ResNet18().cpu().eval()
        with torch.no_grad():
            outputs = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(outputs.shape, (2, 10))
        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_single_training_step_updates_parameters(self):
        torch.manual_seed(0)
        model = make_small_model()
        loader = [(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))]
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        before = [parameter.detach().clone() for parameter in model.parameters()]

        with patch('train.tqdm', side_effect=lambda items: items):
            loss, accuracy = train_module.train_epoch(
                model, loader, criterion, optimizer, torch.device('cpu')
            )

        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(before, model.parameters())
            )
        )

    def test_evaluation_metrics(self):
        loader = [(torch.randn(4, 3, 32, 32), torch.tensor([0, 0, 1, 1]))]
        accuracy, f1 = evaluate(
            FixedPredictionModel([0, 1, 1, 1]), loader, torch.device('cpu')
        )
        self.assertAlmostEqual(accuracy, 0.75)
        self.assertAlmostEqual(f1, 11 / 15)

    def test_save_and_load_checkpoint_paths(self):
        model = make_small_model()
        with tempfile.TemporaryDirectory() as temporary_dir:
            previous_dir = os.getcwd()
            os.chdir(temporary_dir)
            try:
                save_model(model, 'model.pth')
                nested_path = Path('checkpoints') / 'nested' / 'model.pth'
                save_model(model, nested_path)

                self.assertTrue(Path('model.pth').is_file())
                self.assertTrue(nested_path.is_file())
                restored = load_model(make_small_model(), nested_path, 'cpu')
                for expected, actual in zip(model.state_dict().values(), restored.state_dict().values()):
                    self.assertTrue(torch.equal(expected, actual))
            finally:
                os.chdir(previous_dir)

    def test_train_reuses_save_model(self):
        model = make_small_model()
        loader = [(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))]
        with patch('train.get_loaders', return_value=(loader, loader)), \
                patch('train.torch.cuda.is_available', return_value=False), \
                patch('train.ResNet18', return_value=model), \
                patch('train.train_epoch', return_value=(1.0, 0.5)), \
                patch('train.evaluate', return_value=(0.5, 0.5)), \
                patch('train.save_model') as save_model_mock:
            train_module.train('unused', epochs=1, batch_size=2, save_path='nested/model.pth')

        save_model_mock.assert_called_once_with(model, 'nested/model.pth')

    def test_get_test_loader_uses_only_test_dataset(self):
        with patch('data_loader.CIFAR10Dataset') as dataset_mock, \
                patch('data_loader.DataLoader') as loader_mock:
            result = get_test_loader('unused', batch_size=2)

        dataset_mock.assert_called_once()
        self.assertFalse(dataset_mock.call_args.kwargs['train'])
        loader_mock.assert_called_once_with(
            dataset_mock.return_value, batch_size=2, shuffle=False
        )
        self.assertIs(result, loader_mock.return_value)

    def test_eval_mode_loads_only_test_set(self):
        model = make_small_model()
        loader = object()
        with patch.object(sys, 'argv', [
            'main.py', '--mode', 'eval', '--data_dir', 'unused',
            '--model_path', 'model.pth', '--batch_size', '2'
        ]), \
                patch('main.torch.cuda.is_available', return_value=False), \
                patch('main.train') as train_mock, \
                patch('main.ResNet18', return_value=model), \
                patch('main.load_model', return_value=model) as load_model_mock, \
                patch('main.get_test_loader', return_value=loader) as test_loader_mock, \
                patch('main.evaluate', return_value=(0.25, 0.5)) as evaluate_mock, \
                patch('data_loader.get_loaders', side_effect=AssertionError('train loader must not be loaded')):
            main_module.main()

        train_mock.assert_not_called()
        load_model_mock.assert_called_once()
        test_loader_mock.assert_called_once_with('unused', batch_size=2)
        evaluate_mock.assert_called_once()
        self.assertIs(evaluate_mock.call_args.args[0], model)
        self.assertIs(evaluate_mock.call_args.args[1], loader)
        self.assertEqual(evaluate_mock.call_args.args[2], torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
