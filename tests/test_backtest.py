from dataclasses import FrozenInstanceError
from datetime import timedelta
from unittest import TestCase

import numpy as np
import pandas as pd

from forecast_benchmark import Dataset, Scenario, evaluate, mae, mse, run

MONDAY, TUESDAY, WEDNESDAY, THURSDAY = pd.date_range('2025-02-03', periods=4)
DAY = timedelta(days=1)


class Model:
    def __init__(self, name='stub', transform=None):
        self.name, self.transform, self.calls = name, transform, []

    def predict(self, history, request):
        self.calls.append((history, request))
        response = pd.DataFrame({'target_at': request.forecast_dates[::-1],
                                 request.target: 103 if request.cutoff == MONDAY else 106})
        return self.transform(response) if self.transform else response


class BacktestTest(TestCase):
    def setUp(self):
        self.market = pd.DataFrame({'at': [THURSDAY, MONDAY, WEDNESDAY, TUESDAY],
                                   'close': [109, 101, 105, 102],
                                   'volume': [360000, 200000, 300000, 220000]})
        self.news = pd.DataFrame({'at': [TUESDAY, MONDAY, MONDAY + DAY / 24, MONDAY - DAY],
                                 'headline': ['next day', 'on time', 'after close', 'boundary'],
                                 'private': ['secret'] * 4})
        self.dataset = Dataset({'market': self.market, 'news': self.news},
                               {'market': 'at', 'news': 'at'})
        self.model = Model()

    def scenario(self, name='monday', cutoff=MONDAY, dates=(WEDNESDAY,), windows=None):
        return Scenario(name, cutoff, dates, windows if windows is not None else
                        {'market.close': 2 * DAY, 'news.headline': DAY})

    def backtest(self, **overrides):
        options = dict(dataset=self.dataset, models=[self.model], target='market.close',
                       scenarios=[self.scenario('tuesday', TUESDAY), self.scenario()])
        return run(**(options | overrides))

    def test_scoped_shared_history_and_scenario_metrics(self):
        other = Model('other')
        report = self.backtest(models=[self.model, other])
        for (history, request), (second_history, second_request) in zip(self.model.calls, other.calls):
            self.assertIs(history, second_history)
            self.assertIs(request, second_request)
            self.assertEqual(request.target, 'market.close')
            self.assertEqual(request.forecast_dates, (WEDNESDAY,))
            with self.assertRaisesRegex(ValueError, 'missing history'):
                history.series('market.volume')
            with self.assertRaisesRegex(ValueError, 'missing history'):
                history.series('news.private')
            series = history.series('market.close')
            self.assertTrue((series.index <= request.cutoff).all())
            series.iloc[:] = -999
            self.assertFalse((history.series('market.close') == -999).any())
        tuesday, monday = [call[0] for call in self.model.calls]
        self.assertEqual(tuesday.series('market.close').tolist(), [101, 102])
        self.assertEqual(monday.series('market.close').tolist(), [101])
        self.assertEqual(tuesday.series('news.headline').tolist(), ['after close', 'next day'])
        self.assertEqual(monday.series('news.headline').tolist(), ['on time'])
        self.assertEqual(report.predictions.columns.tolist(),
                         ['model', 'scenario', 'cutoff', 'target_at', 'target', 'prediction', 'actual'])
        self.assertEqual(len(report.predictions), 4)
        scored = report.metrics[report.metrics.model == 'stub']
        self.assertEqual(scored.scenario.tolist(), ['tuesday', 'monday'])
        self.assertEqual(scored.value.tolist(), [1, 2])
        self.assertEqual(scored.n_scored.tolist(), [1, 1])

    def test_same_dates_different_per_field_windows_stay_independent(self):
        scenarios = [self.scenario('long', TUESDAY, windows={
            'market.close': 3 * DAY, 'market.volume': DAY}),
            self.scenario('short', TUESDAY, windows={'market.close': DAY})]
        self.backtest(scenarios=scenarios)
        long, short = [call[0] for call in self.model.calls]
        self.assertEqual(long.series('market.close').tolist(), [101, 102])
        self.assertEqual(long.series('market.volume').tolist(), [220000])
        self.assertEqual(short.series('market.close').tolist(), [102])
        self.assertTrue(long.series('market.volume').notna().all())

    def test_scenario_freezes_inputs(self):
        dates, windows = [WEDNESDAY], {'market.close': DAY}
        scenario = self.scenario(dates=dates, windows=windows)
        dates.append(THURSDAY)
        windows['market.close'] = 10 * DAY
        self.assertEqual(scenario.forecast_dates, (WEDNESDAY,))
        self.assertEqual(scenario.history_windows['market.close'], DAY)
        with self.assertRaises(TypeError):
            scenario.history_windows['market.close'] = DAY
        with self.assertRaises(FrozenInstanceError):
            scenario.name = 'changed'

    def test_labels_and_chronological_metric_inputs(self):
        calls = []
        def metric(actual, predicted):
            self.assertEqual(actual.ndim, 1)
            self.assertEqual(predicted.ndim, 1)
            calls.append((actual.tolist(), predicted.tolist()))
            return float(predicted[0] - actual[0])
        model = Model(transform=lambda frame: frame.assign(**{
            'market.close': frame.target_at.map({WEDNESDAY: 100, THURSDAY: 110})}))
        report = self.backtest(models=[model], scenarios=[
            self.scenario(dates=(THURSDAY, WEDNESDAY))], metrics={'first': metric})
        self.assertEqual(calls, [([105, 109], [100, 110])])
        self.assertEqual(report.predictions.target_at.tolist(), [THURSDAY, WEDNESDAY])
        self.assertEqual(report.metrics.value.tolist(), [-5])
        self.assertEqual(evaluate(report.predictions).value.tolist(), [3])

    def test_mae_mse_and_original_units_for_separate_runs(self):
        report = self.backtest(metrics={'mae': mae, 'mse': mse})
        self.assertEqual(report.metrics.value.tolist(), [1, 1, 2, 4])
        pd.testing.assert_frame_equal(report.metrics, evaluate(report.predictions, {'mae': mae, 'mse': mse}))
        volume = Model(transform=lambda frame: frame.assign(**{'market.volume': 290000}))
        report = self.backtest(target='market.volume', models=[volume], scenarios=[self.scenario()])
        self.assertEqual(report.predictions.actual.tolist(), [300000])
        self.assertEqual(report.metrics.value.tolist(), [10000])

    def test_empty_history_retains_field_dtype_and_datetime_index(self):
        history = self.dataset.slice(MONDAY - 5 * DAY, {'market.close': DAY, 'news.headline': DAY})
        self.assertEqual(history.series('market.close').dtype, self.market.close.dtype)
        self.assertIsInstance(history.series('market.close').index, pd.DatetimeIndex)
        self.assertTrue(history.series('news.headline').empty)

    def test_future_index_is_date_only_existing_rows_in_order(self):
        self.backtest(scenarios=[self.scenario(dates=(THURSDAY, WEDNESDAY))])
        _, request = self.model.calls[0]
        self.assertEqual(request.future_index, (TUESDAY, WEDNESDAY, THURSDAY))
        self.assertEqual(request.context_end, MONDAY)
        with self.assertRaises(FrozenInstanceError):
            request.target = 'changed'

    def test_all_scenarios_actuals_and_fields_checked_before_any_model(self):
        invalid = [
            {'target': ['market.close']}, {'target': 'market.missing'},
            {'models': []}, {'models': [self.model, Model()]}, {'scenarios': []},
            {'scenarios': [self.scenario(), self.scenario()]},
            {'scenarios': [self.scenario(), self.scenario('bad', dates=(THURSDAY + DAY,))]},
            {'scenarios': [self.scenario(), self.scenario('bad', windows={'unknown.x': DAY})]},
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.backtest(**options)
            self.assertEqual(self.model.calls, [])
        for value in (np.nan, np.inf, '105'):
            market = self.market.copy()
            market['close'] = market.close.astype(object)
            market.loc[market['at'].eq(WEDNESDAY), 'close'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'market.close.*finite'):
                self.backtest(dataset=Dataset({'market': market, 'news': self.news},
                                             {'market': 'at', 'news': 'at'}))
            self.assertEqual(self.model.calls, [])

    def test_invalid_scenario_definitions(self):
        for options in [dict(name=''), dict(dates=()), dict(dates=(WEDNESDAY, WEDNESDAY)),
                        dict(dates=(MONDAY,)), dict(dates={WEDNESDAY}),
                        dict(windows={'market': DAY}), dict(windows={'market.close': timedelta(0)}),
                        dict(dates=(WEDNESDAY.tz_localize('UTC'),))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.scenario(**options)

    def test_target_duplicates_rejected_but_duplicate_news_allowed(self):
        market = pd.concat([self.market, self.market.iloc[[1]]])
        with self.assertRaisesRegex(ValueError, 'market.close.*ambiguous'):
            self.backtest(dataset=Dataset({'market': market, 'news': self.news},
                                         {'market': 'at', 'news': 'at'}))
        self.assertEqual(self.model.calls, [])
        news = pd.concat([self.news, self.news.iloc[[1]]])
        self.backtest(dataset=Dataset({'market': self.market, 'news': news},
                                     {'market': 'at', 'news': 'at'}))
        self.assertEqual(len(self.model.calls), 2)

    def test_malformed_answers_identify_model_scenario_cutoff(self):
        transforms = [lambda f: f.drop(columns='market.close'), lambda f: f.assign(extra=1),
                      lambda f: pd.concat([f, f[['market.close']]], axis=1),
                      lambda f: f.iloc[:0], lambda f: pd.concat([f, f]),
                      lambda f: f.assign(target_at=THURSDAY),
                      lambda f: f.assign(**{'market.close': '106'}),
                      lambda f: f.assign(**{'market.close': np.inf}),
                      lambda f: f.assign(**{'market.close': np.nan})]
        for transform in transforms:
            with self.subTest(transform=transform), self.assertRaisesRegex(ValueError, 'broken.*tuesday.*2025-02-04'):
                self.backtest(models=[Model('broken', transform), self.model])
            self.assertEqual(self.model.calls, [])

    def test_timezone_matching_and_validation(self):
        market = self.market.assign(at=self.market['at'].dt.tz_localize('UTC'))
        dataset = Dataset({'market': market}, {'market': 'at'})
        cutoff = MONDAY.tz_localize('UTC').tz_convert('Asia/Tokyo')
        target_at = WEDNESDAY.tz_localize('UTC').tz_convert('Asia/Tokyo')
        scenario = self.scenario(cutoff=cutoff, dates=(target_at,), windows={'market.close': DAY})
        report = self.backtest(dataset=dataset, scenarios=[scenario])
        self.assertEqual(report.predictions.actual.tolist(), [105])
        with self.assertRaisesRegex(ValueError, 'time zone'):
            self.backtest(dataset=dataset)
        self.assertEqual(len(self.model.calls), 1)

    def test_evaluate_validates_standalone_input(self):
        predictions = self.backtest().predictions
        invalid = [predictions.drop(columns='scenario'), pd.concat([predictions, predictions]),
                   predictions.assign(prediction=np.inf), predictions.assign(actual='105'),
                   predictions.assign(target_at=MONDAY), predictions.assign(model='')]
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate(frame)
        self.assertTrue(evaluate(predictions.iloc[:0]).empty)
