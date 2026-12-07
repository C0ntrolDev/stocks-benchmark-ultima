from datetime import timedelta
from unittest import TestCase

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, Scenario, run
from stocks_benchmark_ultima.adapters import LastValueAdapter, LinearTrendAdapter

DAY = timedelta(days=1)


class AdapterTest(TestCase):
    def setUp(self):
        self.dates = tuple(pd.to_datetime(['2025-01-29', '2025-01-30', '2025-01-31',
                                           '2025-02-03', '2025-02-04']))
        self.market = pd.DataFrame({'at': self.dates, 'close': [98, 103, 102, 200, 300],
                                   'volume': [350, 300, 250, 40, 20]})
        self.dataset = Dataset({'market': self.market}, {'market': 'at'})

    def backtest(self, model, target='market.close', windows=None, cutoff=None):
        scenario = Scenario('s', cutoff or self.dates[2], self.dates[3:][::-1],
                            windows if windows is not None else {target: 10 * DAY})
        return run(self.dataset, [model], target, [scenario])

    def test_last_value_uses_requested_target_in_its_units(self):
        for target, expected in [('market.close', 102), ('market.volume', 250)]:
            with self.subTest(target=target):
                report = self.backtest(LastValueAdapter(), target)
                self.assertEqual(report.predictions.prediction.tolist(), [expected, expected])

    def test_linear_trend_uses_existing_observation_steps_and_sparse_order(self):
        report = self.backtest(LinearTrendAdapter())
        self.assertEqual(report.predictions.target_at.tolist(), list(self.dates[3:][::-1]))
        np.testing.assert_allclose(report.predictions.prediction, [107, 105])
        volume = self.backtest(LinearTrendAdapter(), 'market.volume')
        np.testing.assert_allclose(volume.predictions.prediction, [150, 200])

    def test_one_observation_gives_constant_linear_forecast(self):
        report = self.backtest(LinearTrendAdapter(), windows={'market.close': DAY})
        self.assertEqual(report.predictions.prediction.tolist(), [102, 102])

    def test_continuation_rejects_missing_or_stale_target_history(self):
        for windows in ({}, {'market.volume': DAY}):
            with self.subTest(windows=windows), self.assertRaisesRegex(ValueError, 'missing history'):
                self.backtest(LinearTrendAdapter(), windows=windows)
        # Direct limited view may be externally supplied; date metadata detects staleness.
        from stocks_benchmark_ultima import ForecastRequest
        request = ForecastRequest('s', self.dates[2], 'market.close', self.dates[3:],
                                  self.dates[3:], self.dates[2])
        history = self.dataset.slice(self.dates[1], {'market.close': 10 * DAY})
        with self.assertRaisesRegex(ValueError, 'final target observation'):
            LinearTrendAdapter().predict(history, request)

    def test_no_calendar_gap_inference(self):
        market = self.market.drop(index=3)
        dataset = Dataset({'market': market}, {'market': 'at'})
        scenario = Scenario('s', self.dates[2], (self.dates[4],), {'market.close': 10 * DAY})
        report = run(dataset, [LinearTrendAdapter()], 'market.close', [scenario])
        self.assertEqual(report.predictions.prediction.tolist(), [105])

    def test_non_numeric_or_nonfinite_context_rejected(self):
        for value in ('102', np.nan, np.inf, True, 2j):
            frame = self.market.copy()
            frame['close'] = frame.close.astype(object)
            frame.loc[2, 'close'] = value
            dataset = Dataset({'market': frame}, {'market': 'at'})
            scenario = Scenario('s', self.dates[2], (self.dates[4],), {'market.close': 10 * DAY})
            with self.subTest(value=value), self.assertRaises(ValueError):
                run(dataset, [LinearTrendAdapter()], 'market.close', [scenario])

    def test_explicit_series_and_output_column(self):
        from stocks_benchmark_ultima import MAE
        from stocks_benchmark_ultima.adapters import MeanAdapter, MedianAdapter

        scenario = Scenario('s', self.dates[2], self.dates[3:], {'market.volume': 10 * DAY})
        models = [kind(series='market.volume', output_col='volume') for kind in
                  (LastValueAdapter, LinearTrendAdapter, MeanAdapter, MedianAdapter)]
        report = run(self.dataset, models, 'market.close', [scenario], metrics={'error': MAE('volume')})
        self.assertEqual(report.predictions.volume.tolist(), [250, 250, 200, 150, 300, 300, 300, 300])
        self.assertEqual(report.actuals.actual.tolist(), [200, 300])
