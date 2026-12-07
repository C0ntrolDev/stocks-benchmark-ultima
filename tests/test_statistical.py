from datetime import timedelta
from unittest import TestCase

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, ForecastRequest, History, Scenario, run
from stocks_benchmark_ultima.adapters import MeanAdapter, MedianAdapter

DAY = timedelta(days=1)
ADAPTERS = (MeanAdapter, MedianAdapter)


class StatisticalAdapterTest(TestCase):
    def setUp(self):
        self.dates = tuple(pd.to_datetime([
            '2025-01-20', '2025-01-29', '2025-01-31', '2025-02-03', '2025-02-04']))
        self.dataset = Dataset({'market': pd.DataFrame({
            'at': self.dates, 'close': [2, 4, 30, 2000, 3000],
            'volume': [100, 400, 1000, 2000, 3000]})}, {'market': 'at'})

    def backtest(self, model, target='market.close', windows=None):
        scenario = Scenario('s', self.dates[2], self.dates[3:][::-1],
                            windows if windows is not None else {target: 30 * DAY})
        return run(self.dataset, [model], target, [scenario])

    def test_all_permitted_history_and_requested_target_in_original_units(self):
        for adapter, close, volume in ((MeanAdapter, 12, 500), (MedianAdapter, 4, 400)):
            for target, expected in (('market.close', close), ('market.volume', volume)):
                with self.subTest(adapter=adapter, target=target):
                    # The unrelated field has an independent, shorter window.
                    report = self.backtest(adapter(), target, {
                        target: 30 * DAY,
                        ('market.volume' if target == 'market.close' else 'market.close'): DAY})
                    self.assertEqual(report.predictions.target_at.tolist(), list(self.dates[3:][::-1]))
                    self.assertEqual(report.metrics.anchor.tolist(), [target])
                    self.assertEqual(report.predictions.prediction.tolist(), [expected, expected])

    def test_window_counts_observations_and_never_extends_scenario_history(self):
        for adapter in ADAPTERS:
            for window, duration, expected in ((2, 30, 17), (20, 30, 12 if adapter is MeanAdapter else 4),
                                                (20, 5, 17), (None, 5, 17), (1, 30, 30)):
                with self.subTest(adapter=adapter, window=window, duration=duration):
                    report = self.backtest(adapter(window), windows={'market.close': duration * DAY})
                    self.assertEqual(report.predictions.prediction.tolist(), [expected, expected])

    def test_one_observation_and_window_larger_than_history(self):
        for adapter in ADAPTERS:
            for window in (None, 1, 100):
                with self.subTest(adapter=adapter, window=window):
                    report = self.backtest(adapter(window), windows={'market.close': DAY})
                    self.assertEqual(report.predictions.prediction.tolist(), [30, 30])

    def test_default_and_custom_configuration_names(self):
        self.assertEqual(MeanAdapter().name, 'mean')
        self.assertEqual(MedianAdapter().name, 'median')
        models = [MeanAdapter(), MeanAdapter(2, name='mean_2'),
                  MedianAdapter(), MedianAdapter(2, name='median_2')]
        scenario = Scenario('s', self.dates[2], (self.dates[4],), {'market.close': 30 * DAY})
        report = run(self.dataset, models, 'market.close', [scenario])
        self.assertEqual(report.predictions.model.tolist(), ['mean', 'mean_2', 'median', 'median_2'])
        self.assertEqual(report.predictions.prediction.tolist(), [12, 17, 4, 17])

    def test_invalid_window_configuration(self):
        for adapter in ADAPTERS:
            for window in (True, False, np.bool_(True), 0, -1, 1.0, 1.5, '2', [], np.nan):
                with self.subTest(adapter=adapter, window=window), self.assertRaisesRegex(
                        ValueError, 'window_size'):
                    adapter(window)

    def test_missing_and_empty_target_history(self):
        for adapter in ADAPTERS:
            for windows in ({}, {'market.volume': DAY}, {'market.close': DAY / 2}):
                # Move the cutoff past the last history row to make the half-day slice empty.
                cutoff = self.dates[2] + DAY / 2
                scenario = Scenario('s', cutoff, (self.dates[4],), windows)
                with self.subTest(adapter=adapter, windows=windows), self.assertRaises(ValueError):
                    run(self.dataset, [adapter()], 'market.close', [scenario])

    def test_invalid_numeric_history_is_not_silently_dropped(self):
        request = ForecastRequest('s', self.dates[2], 'market.close', self.dates[3:], (), None)
        for adapter in ADAPTERS:
            for values in ([np.nan, 30], [np.inf, 30], ['2', '30'], [True, False], [2j, 30j],
                           pd.array([pd.NA, 30], dtype='Float64')):
                history = History({'market.close': pd.Series(values, index=self.dates[1:3])})
                for window in (None, 1):
                    with self.subTest(adapter=adapter, values=values, window=window), self.assertRaises(
                            ValueError):
                        adapter(window).predict(history, request)

    def test_constant_forecast_needs_no_continuation_metadata_and_preserves_history(self):
        history = self.dataset.slice(self.dates[1], {'market.close': 30 * DAY})
        before = history.series('market.close')
        # A statistic requires neither context_end nor an SDK future trajectory.
        request = ForecastRequest('s', self.dates[2], 'market.close', self.dates[3:][::-1], (), None)
        for adapter in ADAPTERS:
            with self.subTest(adapter=adapter):
                response = adapter().predict(history, request)
                self.assertEqual(response.columns.tolist(), ['target_at', 'prediction'])
                self.assertEqual(response.target_at.tolist(), list(request.forecast_dates))
                self.assertEqual(response['prediction'].tolist(), [3, 3])
                pd.testing.assert_series_equal(history.series('market.close'), before)

    def test_declared_columns_are_read_only(self):
        for kind in ADAPTERS:
            adapter = kind(output_col='value')
            self.assertEqual(adapter.output_schema, {'value': float})
            with self.assertRaises(TypeError):
                adapter.output_schema['value'] = int
