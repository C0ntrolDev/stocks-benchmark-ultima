from datetime import timedelta
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, Scenario, run
from stocks_benchmark_ultima.adapters import Chronos2Adapter

DAY = timedelta(days=1)


class ChronosTest(TestCase):
    def setUp(self):
        self.dates = tuple(pd.date_range('2025-02-03', periods=4))
        self.market = pd.DataFrame({'at': self.dates, 'close': [100, 102, 103, 105],
                                   'volume': [200, 220, 230, 250], 'open': [99, 101, 102, 104]})
        self.pipeline = Mock()
        self.pipeline.predict_quantiles.return_value = ([np.array([[[103], [105]]])], None)

    def backtest(self, adapter, dataset=None, windows=None):
        scenario = Scenario('s', self.dates[1], (self.dates[3], self.dates[2]), windows or {
            'market.close': 10 * DAY, 'market.volume': 10 * DAY, 'market.open': 10 * DAY})
        return run(dataset or Dataset({'market': self.market}, {'market': 'at'}),
                   [adapter], 'market.close', [scenario])

    def test_single_target_sparse_dates_context_and_horizon(self):
        report = self.backtest(Chronos2Adapter(self.pipeline))
        args, kwargs = self.pipeline.predict_quantiles.call_args
        np.testing.assert_array_equal(args[0], [[[100, 102]]])
        self.assertEqual(kwargs, {'prediction_length': 2, 'quantile_levels': [0.5]})
        self.assertEqual(report.predictions.prediction.tolist(), [105, 103])
        self.assertEqual(report.metrics.value.tolist(), [0])

    def test_covariates_use_only_cutoff_history(self):
        adapter = Chronos2Adapter(self.pipeline, past_covariates=['market.volume', 'market.open'])
        self.backtest(adapter)
        task = self.pipeline.predict_quantiles.call_args.args[0][0]
        self.assertEqual(set(task), {'target', 'past_covariates'})
        np.testing.assert_array_equal(task['target'], [[100, 102]])
        np.testing.assert_array_equal(task['past_covariates']['market.volume'], [200, 220])
        np.testing.assert_array_equal(task['past_covariates']['market.open'], [99, 101])

    def test_misaligned_covariate_windows_rejected_without_shortening(self):
        adapter = Chronos2Adapter(self.pipeline, past_covariates=['market.volume'])
        with self.assertRaisesRegex(ValueError, 'chronos2.*s.*cutoff.*timestamps'):
            self.backtest(adapter, windows={'market.close': 10 * DAY, 'market.volume': DAY})
        self.pipeline.predict_quantiles.assert_not_called()

    def test_equal_length_shifted_covariates_rejected(self):
        other = pd.DataFrame({'at': [self.dates[0] - DAY, self.dates[0]], 'x': [7, 8]})
        dataset = Dataset({'market': self.market, 'other': other}, {'market': 'at', 'other': 'at'})
        adapter = Chronos2Adapter(self.pipeline, past_covariates=['other.x'])
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            self.backtest(adapter, dataset, {'market.close': 10 * DAY, 'other.x': 10 * DAY})
        self.pipeline.predict_quantiles.assert_not_called()

    def test_covariates_align_by_instant_across_timezones_and_resolution(self):
        dates = pd.DatetimeIndex(self.dates).tz_localize('UTC')
        market = self.market.assign(at=dates)
        other = pd.DataFrame({'at': dates.tz_convert('Europe/Moscow').as_unit('us'), 'x': [1, 2, 3, 4]})
        dataset = Dataset({'market': market, 'other': other}, {'market': 'at', 'other': 'at'})
        scenario = Scenario('s', dates[1], (dates[3],), {'market.close': 10 * DAY, 'other.x': 10 * DAY})
        run(dataset, [Chronos2Adapter(self.pipeline, past_covariates=['other.x'])], 'market.close', [scenario])
        task = self.pipeline.predict_quantiles.call_args.args[0][0]
        np.testing.assert_array_equal(task['past_covariates']['other.x'], [1, 2])

    def test_invalid_or_unrequested_covariates_rejected_before_inference(self):
        for ref in ('market.close', 'market.missing'):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, 'chronos2.*s.*cutoff'):
                self.backtest(Chronos2Adapter(self.pipeline, past_covariates=[ref]))
        self.pipeline.predict_quantiles.assert_not_called()

    def test_missing_target_history_rejected_before_inference(self):
        with self.assertRaisesRegex(ValueError, 'missing history'):
            self.backtest(Chronos2Adapter(self.pipeline), windows={'market.volume': DAY})
        self.pipeline.predict_quantiles.assert_not_called()

    def test_tensor_outputs_move_to_cpu(self):
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([[[103], [105]]])
        self.pipeline.predict_quantiles.return_value = ([tensor], None)
        self.backtest(Chronos2Adapter(self.pipeline))
        tensor.detach.return_value.cpu.assert_called_once()

    def test_malformed_sdk_outputs_have_context(self):
        for result in ([], [np.zeros((2, 2, 1))], [np.full((1, 2, 1), np.nan)]):
            self.pipeline.predict_quantiles.return_value = (result, None)
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, 'chronos2.*s.*cutoff'):
                self.backtest(Chronos2Adapter(self.pipeline))

    def test_loader_loads_once_and_preserves_explicit_gpu_errors(self):
        with patch('stocks_benchmark_ultima.adapters.chronos.import_module') as sdk:
            sdk.return_value.Chronos2Pipeline.from_pretrained.return_value = self.pipeline
            adapter = Chronos2Adapter.from_pretrained(device='cuda:1', past_covariates=['market.open'])
            self.backtest(adapter)
            self.backtest(adapter)
            sdk.return_value.Chronos2Pipeline.from_pretrained.assert_called_once_with(
                'amazon/chronos-2', device_map='cuda:1')
            sdk.return_value.Chronos2Pipeline.from_pretrained.side_effect = RuntimeError('CUDA unavailable')
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
                Chronos2Adapter.from_pretrained(device='cuda')

    def test_covariate_configuration_validated_and_joint_removed(self):
        for refs in ('market.open', ['market.open', 'market.open'], ['open'], [123], None):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                Chronos2Adapter(self.pipeline, past_covariates=refs)
        with self.assertRaises(TypeError):
            Chronos2Adapter(self.pipeline, joint=True)

    def test_arbitrary_quantiles_in_requested_order_and_fluent_reuse(self):
        from stocks_benchmark_ultima import MAE

        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([
            [[104, 100], [106, 102]]])
        self.pipeline.predict_quantiles.return_value = ([tensor], None)
        adapter = Chronos2Adapter(self.pipeline, quantiles=(0.73, 0.19), series='market.open')
        dataset = Dataset({'market': self.market}, {'market': 'at'})
        scenario = Scenario('s', self.dates[1], (self.dates[3],), {'market.open': 10 * DAY})
        high = adapter.select('q0.73').named('high')
        low = adapter.drop('q0.73').rename({'q0.19': 'low'}).named('low')
        with self.assertRaises(TypeError):
            adapter.output_schema['new'] = int
        report = run(dataset, [high, low], 'market.close', [scenario], metrics={
            'high': MAE('q0.73'), 'low': MAE('low')}, strict_metrics=False)
        self.assertEqual(adapter.output_schema, {'q0.73': float, 'q0.19': float})
        self.assertEqual(report.predictions.loc[0, 'q0.73'], 106)
        self.assertEqual(report.predictions.loc[1, 'low'], 102)
        for call in self.pipeline.predict_quantiles.call_args_list:
            self.assertEqual(call.kwargs, {'prediction_length': 2, 'quantile_levels': [0.73, 0.19]})
            np.testing.assert_array_equal(call.args[0], [[[99, 101]]])
        self.assertEqual(tensor.detach.return_value.cpu.call_count, 2)

    def test_invalid_quantile_configuration(self):
        for values in ((), [0], [1], [True], [np.bool_(True)], [np.inf], [np.nan],
                       [0.2, 0.2], {0.1: 'target_at'}, {0.1: 'q', 0.2: 'q'},
                       [0.12345671, 0.12345672], {0.1: ''}, {0.1: []}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Chronos2Adapter(self.pipeline, quantiles=values)
        self.pipeline.predict_quantiles.assert_not_called()
