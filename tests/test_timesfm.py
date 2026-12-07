from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, ForecastRequest, History, Scenario, run
from stocks_benchmark_ultima.adapters import TimesFM3Adapter

DAY = timedelta(days=1)


class TimesFM3Test(TestCase):
    def setUp(self):
        self.dates = tuple(pd.to_datetime([
            '2025-01-30', '2025-01-31', '2025-02-03', '2025-02-05', '2025-02-06']))
        self.market = pd.DataFrame({'at': self.dates, 'close': [100, 102, 103, 105, 107],
                                   'volume': [200, 220, 230, 250, 270],
                                   'open': [99, 101, 102, 104, 106]})
        self.dataset = Dataset({'market': self.market}, {'market': 'at'})
        # Match the SDK's single-series API, including its keyword and output names.
        def predict(context, horizon, past_only_covariates=None):
            return SimpleNamespace(forecast=np.arange(horizon, dtype=float) + context[-1])
        self.forecaster = SimpleNamespace(predict=Mock(side_effect=predict))

    def backtest(self, adapter=None, *, target='market.close', windows=None, dataset=None):
        scenario = Scenario('s', self.dates[1], (self.dates[4], self.dates[2]),
                            windows if windows is not None else {
                                'market.close': 10 * DAY, 'market.volume': 10 * DAY,
                                'market.open': 10 * DAY})
        return run(dataset or self.dataset, [adapter or TimesFM3Adapter(self.forecaster)],
                   target, [scenario])

    def test_target_units_existing_steps_and_sparse_requested_order(self):
        for target, context in [('market.close', [100, 102]), ('market.volume', [200, 220])]:
            with self.subTest(target=target):
                report = self.backtest(target=target)
                call = self.forecaster.predict.call_args
                np.testing.assert_array_equal(call.args[0], context)
                self.assertEqual(call.args[0].dtype, np.float32)
                self.assertEqual(call.kwargs, {'horizon': 3})
                self.assertEqual(report.metrics.anchor.tolist(), [target])
                self.assertEqual(report.predictions.target_at.tolist(), [self.dates[4], self.dates[2]])
                self.assertEqual(report.predictions.prediction.tolist(), [context[-1] + 2, context[-1]])
        reduced = Dataset({'market': self.market.drop(index=3)}, {'market': 'at'})
        self.backtest(dataset=reduced)
        self.assertEqual(self.forecaster.predict.call_args.kwargs['horizon'], 2)

    def test_ordered_past_covariates_contain_only_available_history(self):
        adapter = TimesFM3Adapter(self.forecaster, past_covariates=['market.open', 'market.volume'])
        self.backtest(adapter)
        call = self.forecaster.predict.call_args
        self.assertEqual(set(call.kwargs), {'horizon', 'past_only_covariates'})
        np.testing.assert_array_equal(call.kwargs['past_only_covariates'], [[99, 101], [200, 220]])

    def test_aligned_covariates_accept_equivalent_timezones_and_resolutions(self):
        dates = pd.DatetimeIndex(self.dates).tz_localize('UTC')
        dataset = Dataset({
            'market': self.market.assign(at=dates),
            'other': pd.DataFrame({'at': dates.tz_convert('Europe/Moscow').as_unit('us'),
                                   'x': [1, 2, 3, 4, 5]})}, {'market': 'at', 'other': 'at'})
        scenario = Scenario('s', dates[1], (dates[4],), {'market.close': 10 * DAY, 'other.x': 10 * DAY})
        run(dataset, [TimesFM3Adapter(self.forecaster, past_covariates=['other.x'])],
            'market.close', [scenario])
        np.testing.assert_array_equal(
            self.forecaster.predict.call_args.kwargs['past_only_covariates'], [[1, 2]])

    def test_missing_overlapping_and_misaligned_covariates_fail_before_sdk(self):
        for ref, windows in [
            ('market.close', {'market.close': 10 * DAY}),
            ('market.volume', {'market.close': 10 * DAY}),
            ('market.volume', {'market.close': 10 * DAY, 'market.volume': DAY}),
        ]:
            with self.subTest(ref=ref, windows=windows), self.assertRaisesRegex(
                    ValueError, 'timesfm3.*s.*cutoff'):
                self.backtest(TimesFM3Adapter(self.forecaster, past_covariates=[ref]), windows=windows)
        shifted = Dataset({
            'market': self.market,
            'other': pd.DataFrame({'at': [self.dates[0] - DAY, self.dates[0]], 'x': [1, 2]})},
            {'market': 'at', 'other': 'at'})
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            self.backtest(TimesFM3Adapter(self.forecaster, past_covariates=['other.x']),
                          dataset=shifted, windows={'market.close': 10 * DAY, 'other.x': 10 * DAY})
        self.forecaster.predict.assert_not_called()

    def test_empty_missing_stale_and_invalid_history_never_reaches_sdk(self):
        for windows in ({}, {'market.volume': DAY}):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                self.backtest(windows=windows)
        request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                  self.dates[2:], self.dates[1])
        for values in ([], [100, np.nan], [100, np.inf], ['100', '102'], [True, False], [1j, 2j]):
            history = History({'market.close': pd.Series(values, index=self.dates[:len(values)])})
            with self.subTest(values=values), self.assertRaises(ValueError):
                TimesFM3Adapter(self.forecaster).predict(history, request)
        with self.assertRaisesRegex(ValueError, 'final target observation'):
            TimesFM3Adapter(self.forecaster).predict(
                self.dataset.slice(self.dates[0], {'market.close': 10 * DAY}), request)
        invalid = self.market.copy()
        invalid.loc[0, 'volume'] = np.nan
        with self.assertRaises(ValueError):
            self.backtest(TimesFM3Adapter(self.forecaster, past_covariates=['market.volume']),
                          dataset=Dataset({'market': invalid}, {'market': 'at'}))
        self.forecaster.predict.assert_not_called()

    def test_malformed_outputs_are_rejected_with_scenario_context(self):
        self.forecaster.predict.side_effect = None
        for value in (None, [], np.zeros((1, 3)), np.zeros(2), np.zeros(4),
                      np.full(3, np.nan), np.full(3, np.inf), np.full(3, '1'),
                      np.ones(3, dtype=bool), np.ones(3, dtype=complex)):
            self.forecaster.predict.return_value = SimpleNamespace(forecast=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'timesfm3.*s.*cutoff'):
                self.backtest()
        self.forecaster.predict.return_value = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, 'forecast shape'):
            self.backtest()

    def test_tensor_forecast_returns_to_cpu_and_history_remains_unchanged(self):
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([103, 105, 107])
        self.forecaster.predict.side_effect = None
        self.forecaster.predict.return_value = SimpleNamespace(forecast=tensor)
        history = self.dataset.slice(self.dates[1], {'market.close': 10 * DAY})
        before = history.series('market.close')
        request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                  self.dates[2:], self.dates[1])
        response = TimesFM3Adapter(self.forecaster).predict(history, request)
        self.assertEqual(response['prediction'].tolist(), [103, 105, 107])
        tensor.detach.return_value.cpu.assert_called_once_with()
        pd.testing.assert_series_equal(history.series('market.close'), before)

    def test_loader_forwards_checkpoint_options_and_loads_once(self):
        sdk = Mock()
        sdk.TimesFM3Forecaster.from_pretrained.return_value = self.forecaster
        with patch('stocks_benchmark_ultima.adapters.timesfm.import_module', return_value=sdk) as importer:
            adapter = TimesFM3Adapter.from_pretrained(
                model_id='/tmp/model', device='cuda:1', name='custom', revision='weight-sha',
                cache_dir='/tmp/hf-cache', local_files_only=True, past_covariates=['market.volume'])
            self.backtest(adapter)
            self.backtest(adapter)
        self.assertEqual(adapter.name, 'custom')
        importer.assert_called_once_with('timesfm3')
        sdk.TimesFM3Forecaster.from_pretrained.assert_called_once_with(
            '/tmp/model', device='cuda:1', revision='weight-sha', cache_dir='/tmp/hf-cache',
            local_files_only=True, per_core_batch_size=1)
        self.assertEqual(self.forecaster.predict.call_count, 2)

    def test_auto_device_and_explicit_device_policy(self):
        for available, device in [(False, 'cpu'), (True, 'cuda')]:
            torch, sdk = Mock(), Mock()
            torch.cuda.is_available.return_value = available
            with patch('stocks_benchmark_ultima.adapters.device.import_module', return_value=torch), patch(
                    'stocks_benchmark_ultima.adapters.timesfm.import_module', return_value=sdk):
                TimesFM3Adapter.from_pretrained(device='auto')
            sdk.TimesFM3Forecaster.from_pretrained.assert_called_once_with(
                'google/timesfm-3.0-pytorch', device=device, revision=None, cache_dir=None,
                local_files_only=False, per_core_batch_size=1)
        with patch('stocks_benchmark_ultima.adapters.device.import_module') as torch, patch(
                'stocks_benchmark_ultima.adapters.timesfm.import_module'):
            TimesFM3Adapter.from_pretrained(device='cpu')
            torch.assert_not_called()

    def test_wrapping_never_loads_or_moves_model_and_errors_never_retry_on_cpu(self):
        forecaster = Mock()
        with patch('stocks_benchmark_ultima.adapters.timesfm.import_module') as importer:
            TimesFM3Adapter(forecaster)
            importer.assert_not_called()
        forecaster.to.assert_not_called()
        forecaster.model.to.assert_not_called()
        sdk = Mock()
        sdk.TimesFM3Forecaster.from_pretrained.side_effect = RuntimeError('CUDA out of memory')
        with patch('stocks_benchmark_ultima.adapters.timesfm.import_module', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
                TimesFM3Adapter.from_pretrained(device='cuda:1')
        self.assertEqual(sdk.TimesFM3Forecaster.from_pretrained.call_count, 1)
        self.forecaster.predict.side_effect = RuntimeError('CUDA out of memory')
        with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
            self.backtest()
        self.forecaster.predict.assert_called_once()

    def test_invalid_covariate_configuration(self):
        for refs in ('market.volume', None, {'market.volume'}, {'market.volume': 1},
                     ['market.volume', 'market.volume'], ['volume'], [1]):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                TimesFM3Adapter(self.forecaster, past_covariates=refs)

    def test_native_quantile_matrix_sparse_positions_and_validation(self):
        from stocks_benchmark_ultima import PinballLoss

        tensor = Mock()
        levels = {0.9: 'high', 0.1: 'low'}
        values = np.arange(27).reshape(3, 9)
        tensor.detach.return_value.cpu.return_value.numpy.return_value = values
        self.forecaster.predict.side_effect = None
        self.forecaster.predict.return_value = SimpleNamespace(quantiles=tensor)
        adapter = TimesFM3Adapter(self.forecaster, quantiles=levels)
        scenario = Scenario('s', self.dates[1], (self.dates[4], self.dates[2]), {
            'market.close': 10 * DAY})
        report = run(self.dataset, [adapter], 'market.close', [scenario],
                     metrics={'pinball': PinballLoss(levels)})
        self.assertEqual(self.forecaster.predict.call_args.kwargs, {'horizon': 3, 'return_quantiles': True})
        self.assertEqual(report.predictions.high.tolist(), [26, 8])
        self.assertEqual(report.predictions.low.tolist(), [18, 0])
        tensor.detach.return_value.cpu.assert_called_once_with()
        for malformed in (values.T, values.astype(str), np.full((3, 9), np.nan)):
            self.forecaster.predict.return_value = SimpleNamespace(quantiles=malformed)
            with self.assertRaisesRegex(ValueError, 'timesfm3.*s.*cutoff'):
                run(self.dataset, [adapter], 'market.close', [scenario], metrics={})
        for level in (0.25, 0.99):
            with self.assertRaisesRegex(ValueError, 'unsupported'):
                TimesFM3Adapter(self.forecaster, quantiles=[level])
