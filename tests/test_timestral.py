from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, ForecastRequest, History, Scenario, run
from stocks_benchmark_ultima.adapters import TimestralAdapter

DAY = timedelta(days=1)


class TimestralTest(TestCase):
    def setUp(self):
        self.dates = tuple(pd.to_datetime([
            '2025-01-30', '2025-01-31', '2025-02-03', '2025-02-05', '2025-02-06']))
        self.market = pd.DataFrame({'at': self.dates, 'close': [100, 102, 103, 105, 107],
                                   'volume': [200, 220, 230, 250, 270], 'open': [99, 101, 102, 104, 106]})
        self.dataset = Dataset({'market': self.market}, {'market': 'at'})
        self.forecaster = Mock()
        self.forecaster.forecast.return_value = SimpleNamespace(median=np.array([[[103, 105, 107]]]))

    def backtest(self, adapter=None, *, dataset=None, windows=None, target='market.close', dates=None):
        scenario = Scenario('s', self.dates[1], dates or (self.dates[4], self.dates[2]),
                            windows if windows is not None else {
                                'market.close': 10 * DAY, 'market.volume': 10 * DAY, 'market.open': 10 * DAY})
        return run(dataset or self.dataset, [adapter or TimestralAdapter(self.forecaster)], target, [scenario])

    def test_existing_rows_define_horizon_sparse_requested_order_and_units(self):
        report = self.backtest()
        args, kwargs = self.forecaster.forecast.call_args
        np.testing.assert_array_equal(args[0], [[[100, 102]]])
        self.assertEqual(kwargs, {'prediction_length': 3})
        self.assertEqual(report.predictions.target_at.tolist(), [self.dates[4], self.dates[2]])
        self.assertEqual(report.predictions.prediction.tolist(), [107, 103])
        self.assertEqual(report.metrics.value.tolist(), [0])
        self.forecaster.forecast.return_value.median = np.array([[[230000, 250000, 270000]]])
        report = self.backtest(target='market.volume')
        np.testing.assert_array_equal(self.forecaster.forecast.call_args.args[0], [[[200, 220]]])
        self.assertEqual(report.metrics.anchor.tolist(), ['market.volume'])
        self.assertEqual(report.predictions.prediction.tolist(), [270000, 230000])

    def test_unrequested_intermediate_row_is_still_forecast(self):
        self.backtest(dates=(self.dates[4],))
        self.assertEqual(self.forecaster.forecast.call_args.kwargs['prediction_length'], 3)
        reduced = Dataset({'market': self.market.drop(index=3)}, {'market': 'at'})
        self.forecaster.forecast.return_value.median = np.array([[[103, 107]]])
        self.backtest(dataset=reduced, dates=(self.dates[4],))
        self.assertEqual(self.forecaster.forecast.call_args.kwargs['prediction_length'], 2)

    def test_covariates_are_historical_ordered_numeric_rows_only(self):
        adapter = TimestralAdapter(self.forecaster, past_covariates=['market.volume', 'market.open'])
        self.backtest(adapter)
        args, kwargs = self.forecaster.forecast.call_args
        np.testing.assert_array_equal(args[0], [[[100, 102]]])
        self.assertEqual(set(kwargs), {'prediction_length', 'past_covariates'})
        np.testing.assert_array_equal(kwargs['past_covariates'], [[[200, 220], [99, 101]]])

    def test_covariates_align_by_instant_across_timezones_and_resolution(self):
        dates = pd.DatetimeIndex(self.dates).tz_localize('UTC')
        other = pd.DataFrame({'at': dates.tz_convert('Europe/Moscow').as_unit('us'), 'x': [1, 2, 3, 4, 5]})
        dataset = Dataset({'market': self.market.assign(at=dates), 'other': other},
                          {'market': 'at', 'other': 'at'})
        scenario = Scenario('s', dates[1], (dates[4],), {'market.close': 10 * DAY, 'other.x': 10 * DAY})
        run(dataset, [TimestralAdapter(self.forecaster, past_covariates=['other.x'])], 'market.close', [scenario])
        np.testing.assert_array_equal(self.forecaster.forecast.call_args.kwargs['past_covariates'], [[[1, 2]]])

    def test_misaligned_covariate_windows_rejected_without_shortening(self):
        with self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff.*timestamps'):
            self.backtest(TimestralAdapter(self.forecaster, past_covariates=['market.volume']),
                          windows={'market.close': 10 * DAY, 'market.volume': DAY})
        self.forecaster.forecast.assert_not_called()

    def test_equal_length_shifted_covariates_rejected(self):
        other = pd.DataFrame({'at': [self.dates[0] - DAY, self.dates[0]], 'x': [7, 8]})
        dataset = Dataset({'market': self.market, 'other': other}, {'market': 'at', 'other': 'at'})
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            self.backtest(TimestralAdapter(self.forecaster, past_covariates=['other.x']), dataset=dataset,
                          windows={'market.close': 10 * DAY, 'other.x': 10 * DAY})
        self.forecaster.forecast.assert_not_called()

    def test_overlapping_unavailable_and_invalid_covariates_rejected(self):
        for ref in ('market.close', 'market.open'):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff'):
                self.backtest(TimestralAdapter(self.forecaster, past_covariates=[ref]),
                              windows={'market.close': 10 * DAY})
        for values in (['1', '2'], [np.nan, 2], [np.inf, 2], [True, False], [1j, 2j]):
            market = self.market.copy()
            market['open'] = pd.Series(list(values) + [1, 2, 3])
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff'):
                self.backtest(TimestralAdapter(self.forecaster, past_covariates=['market.open']),
                              dataset=Dataset({'market': market}, {'market': 'at'}))
        self.forecaster.forecast.assert_not_called()

    def test_missing_empty_and_nonfinite_target_history(self):
        for windows in ({}, {'market.volume': DAY}, {'market.close': DAY / 2}):
            cutoff = self.dates[1] + DAY / 2
            scenario = Scenario('s', cutoff, (self.dates[4],), windows)
            with self.subTest(windows=windows), self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff'):
                run(self.dataset, [TimestralAdapter(self.forecaster)], 'market.close', [scenario])
        for values in (['100', '102'], [100, np.nan], [100, np.inf], [True, False], [1j, 2j]):
            request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                      self.dates[2:], self.dates[1])
            with self.subTest(values=values), self.assertRaises(ValueError):
                TimestralAdapter(self.forecaster).predict(
                    History({'market.close': pd.Series(values, index=self.dates[:2])}), request)
        self.forecaster.forecast.assert_not_called()

    def test_stale_context_and_missing_future_position_rejected(self):
        history = self.dataset.slice(self.dates[0], {'market.close': 10 * DAY})
        request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                  self.dates[2:], self.dates[1])
        with self.assertRaisesRegex(ValueError, 'final target observation'):
            TimestralAdapter(self.forecaster).predict(history, request)
        history = self.dataset.slice(self.dates[1], {'market.close': 10 * DAY})
        request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                  self.dates[3:], self.dates[1])
        with self.assertRaisesRegex(ValueError, 'future_index'):
            TimestralAdapter(self.forecaster).predict(history, request)
        self.forecaster.forecast.assert_not_called()

    def test_tensor_median_moves_to_cpu_and_shared_history_is_preserved(self):
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([[[103, 105, 107]]])
        self.forecaster.forecast.return_value.median = tensor
        history = self.dataset.slice(self.dates[1], {'market.close': 10 * DAY, 'market.volume': 10 * DAY})
        before = {ref: history.series(ref) for ref in ('market.close', 'market.volume')}
        request = ForecastRequest('s', self.dates[1], 'market.close', self.dates[2:],
                                  self.dates[2:], self.dates[1])
        TimestralAdapter(self.forecaster, past_covariates=['market.volume']).predict(history, request)
        tensor.detach.return_value.cpu.assert_called_once_with()
        for ref, series in before.items():
            pd.testing.assert_series_equal(history.series(ref), series)

    def test_malformed_outputs_have_model_scenario_cutoff_context(self):
        for median in (None, [], np.zeros((1, 3)), np.zeros((2, 1, 3)), np.zeros((1, 2, 3)),
                       np.zeros((1, 1, 2)), np.full((1, 1, 3), np.nan), np.full((1, 1, 3), np.inf),
                       np.full((1, 1, 3), '103'), np.ones((1, 1, 3), dtype=bool),
                       np.ones((1, 1, 3), dtype=complex)):
            self.forecaster.forecast.return_value = SimpleNamespace(median=median)
            with self.subTest(median=median), self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff'):
                self.backtest()
        self.forecaster.forecast.return_value = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff.*median'):
            self.backtest()

    def test_loader_once_forwards_model_device_revision_and_cache_options(self):
        sdk = Mock()
        sdk.TimestralForecaster.from_pretrained.return_value = self.forecaster
        with patch('stocks_benchmark_ultima.adapters.timestral.import_module', return_value=sdk) as importer:
            adapter = TimestralAdapter.from_pretrained(
                model_id='local/model', device='cuda:1', name='custom', revision='pinned',
                cache_dir='/tmp/timestral-cache', local_files_only=True, past_covariates=['market.volume'])
            self.backtest(adapter)
            self.backtest(adapter)
        importer.assert_called_once_with('timestral')
        sdk.TimestralForecaster.from_pretrained.assert_called_once_with(
            'local/model', device='cuda:1', revision='pinned', cache_dir='/tmp/timestral-cache',
            local_files_only=True)
        self.assertEqual(adapter.name, 'custom')
        self.assertEqual(self.forecaster.forecast.call_count, 2)

    def test_auto_device_cpu_and_cuda_use_shared_policy(self):
        for available, device in ((False, 'cpu'), (True, 'cuda')):
            torch, sdk = Mock(), Mock()
            torch.cuda.is_available.return_value = available
            with patch('stocks_benchmark_ultima.adapters.device.import_module', return_value=torch), patch(
                    'stocks_benchmark_ultima.adapters.timestral.import_module', return_value=sdk):
                TimestralAdapter.from_pretrained(device='auto')
            sdk.TimestralForecaster.from_pretrained.assert_called_once_with(
                'mistralai/Timestral-209M', device=device, revision=None, cache_dir=None, local_files_only=False)

    def test_explicit_cpu_needs_no_torch_import_and_injection_never_loads_or_moves(self):
        with patch('stocks_benchmark_ultima.adapters.timestral.import_module') as sdk, patch(
                'stocks_benchmark_ultima.adapters.device.import_module') as torch:
            self.backtest(TimestralAdapter(self.forecaster))
            sdk.assert_not_called()
            TimestralAdapter.from_pretrained()
            torch.assert_not_called()
        self.forecaster.to.assert_not_called()
        self.forecaster.model.to.assert_not_called()

    def test_loading_and_inference_gpu_errors_have_no_cpu_retry(self):
        sdk = Mock()
        sdk.TimestralForecaster.from_pretrained.side_effect = RuntimeError('CUDA out of memory')
        with patch('stocks_benchmark_ultima.adapters.timestral.import_module', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
                TimestralAdapter.from_pretrained(device='cuda:1')
        sdk.TimestralForecaster.from_pretrained.assert_called_once_with(
            'mistralai/Timestral-209M', device='cuda:1', revision=None, cache_dir=None, local_files_only=False)
        self.forecaster.forecast.side_effect = RuntimeError('CUDA inference failed')
        with self.assertRaisesRegex(RuntimeError, 'CUDA inference failed'):
            self.backtest()
        self.forecaster.forecast.assert_called_once()

    def test_invalid_covariate_configuration(self):
        for refs in ('market.open', ['market.open', 'market.open'], ['open'], [123], None,
                     {'market.open'}, {'market.open': 1}):
            with self.subTest(refs=refs), self.assertRaisesRegex(ValueError, 'past_covariates'):
                TimestralAdapter(self.forecaster, past_covariates=refs)

    def test_native_quantile_accessor_validates_all_steps(self):
        from stocks_benchmark_ultima import PinballLoss

        output = Mock()
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([[[101, 103, 105]]])
        output.quantile.side_effect = {0.01: tensor, 0.99: np.array([[[105, 107, 109]]])}.__getitem__
        self.forecaster.forecast.return_value = output
        quantiles = {0.01: 'q0.01', 0.99: 'q0.99'}
        adapter = TimestralAdapter(self.forecaster, quantiles=tuple(quantiles))
        scenario = Scenario('s', self.dates[1], (self.dates[4], self.dates[2]), {
            'market.close': 10 * DAY})
        report = run(self.dataset, [adapter], 'market.close', [scenario],
                     metrics={'pinball': PinballLoss(quantiles)})
        self.assertEqual([call.args for call in output.quantile.call_args_list], [(0.01,), (0.99,)])
        self.assertEqual(report.predictions['q0.01'].tolist(), [105, 101])
        self.assertEqual(report.predictions['q0.99'].tolist(), [109, 105])
        tensor.detach.return_value.cpu.assert_called_once_with()
        for invalid in (np.ones((3, 1, 1)), np.full((1, 1, 3), True),
                        np.array([[[1, np.inf, 3]]])):
            output.quantile.side_effect = None
            output.quantile.return_value = invalid
            with self.assertRaisesRegex(ValueError, 'timestral.*s.*cutoff'):
                run(self.dataset, [adapter], 'market.close', [scenario], metrics={})
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            TimestralAdapter(self.forecaster, quantiles=[0.6, 0.92])
