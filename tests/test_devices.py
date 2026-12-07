from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, Scenario, run
from stocks_benchmark_ultima.adapters import AuroraAdapter, Chronos2Adapter, resolve_device


class Model:
    def __init__(self, device='cpu'):
        self.device = device
        self.to = Mock()
        self.eval = Mock()
        self.tokenizer = Mock(return_value={key: Mock() for key in (
            'input_ids', 'attention_mask', 'token_type_ids')})
        self.generate = Mock()
        self.generate.return_value.detach.return_value.cpu.return_value.numpy.return_value = (
            np.array([[[101, 104], [103, 110]]]))


class DeviceTest(TestCase):
    def setUp(self):
        self.dates = tuple(pd.date_range('2025-02-03', periods=3))
        self.dataset = Dataset({
            'market': pd.DataFrame({'at': self.dates, 'close': [100, 102, 105]}),
            'news': pd.DataFrame({'at': self.dates[:2], 'headline': ['Known', 'Future']})},
            {'market': 'at', 'news': 'at'})
        self.scenario = Scenario('s', self.dates[0], (self.dates[2],), {
            'market.close': timedelta(days=10), 'news.headline': timedelta(days=10)})

    def test_explicit_devices_need_no_torch_import(self):
        with patch('stocks_benchmark_ultima.adapters.device.import_module') as importer:
            for device in ('cpu', 'cuda', 'cuda:1'):
                self.assertEqual(resolve_device(device), device)
            importer.assert_not_called()

    def test_invalid_devices_fail_clearly(self):
        for device in (None, '', '  ', 42, 'gpu', 'cuda:-1', 'cuda:x', 'cpu:1'):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, 'device'):
                resolve_device(device)

    def test_same_auto_policy_reaches_both_loaders(self):
        for available, expected in ((True, 'cuda'), (False, 'cpu')):
            torch, chronos, aurora = Mock(), Mock(), Mock()
            torch.cuda.is_available.return_value = available
            torch.cuda.current_device.return_value = 1
            aurora.load_model.return_value = Model('cuda:1' if available else 'cpu')
            with patch('stocks_benchmark_ultima.adapters.device.import_module', return_value=torch), patch(
                    'stocks_benchmark_ultima.adapters.chronos.import_module', return_value=chronos), patch(
                    'stocks_benchmark_ultima.adapters.aurora.import_module', side_effect={
                        'aurora': aurora, 'torch': torch}.__getitem__):
                device = resolve_device('auto')
                Chronos2Adapter.from_pretrained(device=device)
                AuroraAdapter.from_pretrained(device=device)
            torch.cuda.is_available.assert_called_once_with()
            chronos.Chronos2Pipeline.from_pretrained.assert_called_once_with('amazon/chronos-2', device_map=expected)
            aurora.load_model.assert_called_once_with(device=expected)
            aurora.load_model.return_value.to.assert_not_called()

    def test_injected_models_are_never_moved_and_mismatch_is_rejected(self):
        model = Model('cuda:1')
        AuroraAdapter(model)
        AuroraAdapter(model, device='cuda:1', name='text', headlines=('news', 'headline'))
        with self.assertRaisesRegex(ValueError, 'cuda:1.*cpu'):
            AuroraAdapter(model, device='cpu')
        model.to.assert_not_called()
        self.assertEqual(model.eval.call_count, 2)

    def test_aurora_requires_positive_integer_sample_count_and_token_length(self):
        model = Model()
        for parameter in ('num_samples', 'inference_token_len'):
            for value in (0, -1, True, np.bool_(True), 2.0, '2', None, np.timedelta64(2, 'D')):
                with self.subTest(parameter=parameter, value=value), self.assertRaisesRegex(ValueError, parameter):
                    AuroraAdapter(model, **{parameter: value})
        model.eval.assert_not_called()

    def test_injected_auto_validates_without_relocating(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.current_device.return_value = 1
        with patch('stocks_benchmark_ultima.adapters.device.import_module', return_value=torch), patch(
                'stocks_benchmark_ultima.adapters.aurora.import_module', return_value=torch):
            model = Model('cuda:1')
            AuroraAdapter(model, device='auto')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                AuroraAdapter(Model('cpu'), device='auto')
        model.to.assert_not_called()

    def test_bare_cuda_means_current_device_not_zero(self):
        torch = Mock()
        torch.cuda.current_device.return_value = 1
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=torch):
            AuroraAdapter(Model('cuda:1'), device='cuda')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                AuroraAdapter(Model('cuda:0'), device='cuda')
        torch.cuda.current_device.assert_called()

    def test_parameter_device_inference_and_unknown_or_split_devices(self):
        model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device='cuda:1')]), eval=Mock())
        AuroraAdapter(model, device='cuda:1')
        for model in (Mock(), SimpleNamespace(parameters=lambda: iter([])),
                      SimpleNamespace(parameters=lambda: iter([
                          SimpleNamespace(device='cpu'), SimpleNamespace(device='cuda:1')]))):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'infer'):
                AuroraAdapter(model)

    def test_numeric_and_text_transfer_to_same_device_as_shared_weights(self):
        model, torch = Model('cuda:1'), Mock()
        numeric = AuroraAdapter(model, device='cuda:1', name='numeric', num_samples=2)
        text = AuroraAdapter(model, device='cuda:1', name='text', headlines=('news', 'headline'), num_samples=2)
        torch.as_tensor.side_effect = lambda values, *, device: values
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=torch):
            report = run(self.dataset, [numeric, text], 'market.close', [self.scenario])
        model.to.assert_not_called()
        for call in torch.as_tensor.call_args_list:
            self.assertEqual(call.kwargs['device'], 'cuda:1')
            np.testing.assert_array_equal(call.args[0], [[100]])
        for tensor in model.tokenizer.return_value.values():
            tensor.to.assert_called_once_with('cuda:1')
        model.tokenizer.assert_called_once_with('Known', padding='max_length', truncation=True,
                                                max_length=125, return_tensors='pt')
        self.assertEqual(report.predictions.prediction.tolist(), [107, 107])
        for call in model.generate.call_args_list:
            self.assertEqual(call.kwargs['max_output_length'], 2)
        self.assertNotIn('text_input_ids', model.generate.call_args_list[0].kwargs)
        self.assertIn('text_input_ids', model.generate.call_args_list[1].kwargs)
        model.generate.return_value.detach.return_value.cpu.assert_called()

    def test_external_device_move_detected_before_inference(self):
        model = Model('cpu')
        adapter = AuroraAdapter(model)
        model.device = 'cuda:1'
        with self.assertRaisesRegex(ValueError, 'device changed'):
            run(self.dataset, [adapter], 'market.close', [self.scenario])
        model.generate.assert_not_called()

    def test_loader_loads_once_across_scenarios(self):
        sdk = Mock()
        model = Model('cpu')
        model.generate.return_value.detach.return_value.cpu.return_value.numpy.return_value = np.array([[[104]]])
        sdk.load_model.return_value = model
        sdk.as_tensor.side_effect = lambda values, *, device: values
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=sdk):
            adapter = AuroraAdapter.from_pretrained(device='cpu', num_samples=1)
            scenarios = [Scenario(str(i), self.dates[i], (self.dates[i + 1],),
                                  {'market.close': timedelta(days=10)}) for i in range(2)]
            run(self.dataset, [adapter], 'market.close', scenarios)
        sdk.load_model.assert_called_once_with(device='cpu')
        model.to.assert_not_called()
        self.assertEqual(model.generate.call_count, 2)

    def test_gpu_loader_failure_has_no_cpu_retry(self):
        sdk = Mock()
        sdk.load_model.side_effect = RuntimeError('CUDA out of memory')
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
                AuroraAdapter.from_pretrained(device='cuda:1')
        sdk.load_model.assert_called_once_with(device='cuda:1')

    def test_empty_text_and_bad_aurora_output(self):
        model, torch = Model(), Mock()
        torch.as_tensor.side_effect = lambda values, *, device: values
        empty = Dataset({'market': pd.DataFrame({'at': self.dates, 'close': [100, 102, 105]}),
                         'news': pd.DataFrame({'at': pd.Series([], dtype='datetime64[ns]'),
                                               'headline': pd.Series([], dtype=object)})},
                        {'market': 'at', 'news': 'at'})
        adapter = AuroraAdapter(model, headlines=('news', 'headline'), num_samples=2)
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=torch):
            run(empty, [adapter], 'market.close', [self.scenario])
            model.tokenizer.assert_not_called()
            for paths in (np.zeros((1, 1, 2)), np.full((1, 2, 2), np.nan)):
                model.generate.return_value.detach.return_value.cpu.return_value.numpy.return_value = paths
                with self.assertRaisesRegex(ValueError, 'aurora.*s.*cutoff.*shape'):
                    run(empty, [adapter], 'market.close', [self.scenario])

    def test_aware_cutoff_accepts_empty_naive_text_table(self):
        dates = pd.DatetimeIndex(self.dates).tz_localize('UTC')
        dataset = Dataset({'market': pd.DataFrame({'at': dates, 'close': [100, 102, 105]}),
                           'news': pd.DataFrame({'at': pd.Series([], dtype='datetime64[ns]'),
                                                'headline': pd.Series([], dtype=object)})},
                          {'market': 'at', 'news': 'at'})
        history = dataset.slice(dates[0], self.scenario.history_windows)
        self.assertTrue(history.series('news.headline').empty)

    def test_aurora_quantiles_over_samples_preserve_device_and_history(self):
        from stocks_benchmark_ultima import ForecastRequest

        model, torch = Model('cuda:1'), Mock()
        tensor = model.generate.return_value
        torch.as_tensor.side_effect = lambda values, *, device: values
        adapter = AuroraAdapter(model, device='cuda:1', num_samples=np.int64(2), inference_token_len=np.int64(24),
                                quantiles={0.25: 'lower', 0.75: 'upper'})
        request = ForecastRequest('s', self.dates[0], 'market.close', (self.dates[2],),
                                  self.dates[1:], self.dates[0])
        history = self.dataset.slice(request.cutoff, self.scenario.history_windows)
        before = history.series(request.anchor)
        with patch('stocks_benchmark_ultima.adapters.aurora.import_module', return_value=torch):
            response = adapter.named('band').predict(history, request)
        self.assertEqual(response.columns.tolist(), ['target_at', 'lower', 'upper'])
        self.assertEqual(response.lower.tolist(), [105.5])
        self.assertEqual(response.upper.tolist(), [108.5])
        self.assertEqual(torch.as_tensor.call_args.kwargs['device'], 'cuda:1')
        self.assertEqual(model.generate.call_args.kwargs['max_output_length'], 2)
        self.assertEqual(model.generate.call_args.kwargs['num_samples'], 2)
        self.assertEqual(model.generate.call_args.kwargs['inference_token_len'], 24)
        tensor.detach.return_value.cpu.assert_called_once_with()
        model.to.assert_not_called()
        pd.testing.assert_series_equal(history.series(request.anchor), before)
