from dataclasses import FrozenInstanceError
from datetime import timedelta
from decimal import Decimal
from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import Dataset, ForecastStep, History, Scenario, MAE, MSE, evaluate, rolling, run
from stocks_benchmark_ultima.core import runner as runner_module

MONDAY, TUESDAY, WEDNESDAY, THURSDAY = pd.date_range('2025-02-03', periods=4)
DAY = timedelta(days=1)


class Model:
    output_schema = {"prediction": float}

    def __init__(self, name='stub', transform=None):
        self.name, self.transform, self.calls = name, transform, []

    def predict(self, history, request):
        self.calls.append((history, request))
        response = pd.DataFrame({'target_at': request.forecast_dates[::-1],
                                 "prediction": 103 if request.cutoff == MONDAY else 106})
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
        options = dict(dataset=self.dataset, models=[self.model], anchor='market.close',
                       scenarios=[self.scenario('tuesday', TUESDAY), self.scenario()])
        return run(**(options | overrides))

    def test_scoped_shared_history_and_scenario_metrics(self):
        other = Model('other')
        report = self.backtest(models=[self.model, other])
        for (history, request), (second_history, second_request) in zip(self.model.calls, other.calls):
            self.assertIs(history, second_history)
            self.assertIs(request, second_request)
            self.assertEqual(request.anchor, 'market.close')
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
                         ['model', 'scenario', 'cutoff', 'target_at', 'prediction'])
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

    def test_row_count_windows_use_existing_rows_in_stable_time_order(self):
        news = pd.DataFrame({'at': [TUESDAY, MONDAY - 4 * DAY, TUESDAY, WEDNESDAY],
                             'headline': ['first', 'old', 'second', 'future']})
        dataset = Dataset({'market': self.market, 'news': news}, {'market': 'at', 'news': 'at'})
        scenario = self.scenario(cutoff=TUESDAY, windows={
            'market.close': np.uint64(1), 'market.volume': pd.Timedelta(days=2), 'news.headline': 2,
        })
        self.backtest(dataset=dataset, scenarios=[scenario])
        history, _ = self.model.calls[0]
        self.assertEqual(history.series('market.close').tolist(), [102])
        self.assertEqual(history.series('market.volume').tolist(), [200000, 220000])
        headlines = history.series('news.headline')
        self.assertEqual(headlines.tolist(), ['first', 'second'])
        self.assertEqual(headlines.index.tolist(), [TUESDAY, TUESDAY])
        self.assertEqual(dataset.slice(TUESDAY, {'news.headline': 1}).series('news.headline').tolist(),
                         ['second'])
        gap = dataset.slice(TUESDAY - DAY / 2, {'news.headline': 10**30})
        self.assertEqual(gap.series('news.headline').tolist(), ['old'])

    def test_history_windows_reject_invalid_durations_and_row_counts(self):
        for value in (0, -1, np.int64(-1), True, np.bool_(True), 2.0, '2', np.timedelta64(2, 'D'),
                      timedelta(0), pd.Timedelta(days=-1), pd.NaT):
            windows = {'market.close': value}
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'positive duration or integer row count'):
                    self.scenario(windows=windows)
                with self.assertRaisesRegex(ValueError, 'positive duration or integer row count'):
                    self.dataset.slice(MONDAY, windows)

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
        def metric(evaluation):
            points = evaluation.predictions
            actual = evaluation.actuals.actual.to_numpy()
            predicted = points.prediction.to_numpy()
            self.assertEqual(actual.ndim, 1)
            self.assertEqual(predicted.ndim, 1)
            calls.append((actual.tolist(), predicted.tolist()))
            return float(predicted[0] - actual[0])
        model = Model(transform=lambda frame: frame.assign(**{
            'prediction': frame.target_at.map({WEDNESDAY: 100, THURSDAY: 110})}))
        report = self.backtest(models=[model], scenarios=[
            self.scenario(dates=(THURSDAY, WEDNESDAY))], metrics={'first': metric})
        self.assertEqual(calls, [([105, 109], [100, 110])])
        self.assertEqual(report.predictions.target_at.tolist(), [THURSDAY, WEDNESDAY])
        self.assertEqual(report.metrics.value.tolist(), [-5])
        self.assertEqual(evaluate(report.predictions, dataset=self.dataset, anchor='market.close',
                                  scenarios=[self.scenario(dates=(THURSDAY, WEDNESDAY))]).value.tolist(), [3])

    def test_mae_mse_and_original_units_for_separate_runs(self):
        report = self.backtest(metrics={'mae': MAE(), 'mse': MSE()})
        self.assertEqual(report.metrics.value.tolist(), [1, 1, 2, 4])
        pd.testing.assert_frame_equal(report.metrics, evaluate(
            report.predictions, dataset=self.dataset, anchor='market.close',
            scenarios=[self.scenario('tuesday', TUESDAY), self.scenario()],
            metrics={'mae': MAE(), 'mse': MSE()}))
        volume = Model(transform=lambda frame: frame.assign(**{'prediction': 290000}))
        report = self.backtest(anchor='market.volume', models=[volume], scenarios=[self.scenario()])
        self.assertEqual(report.actuals.actual.tolist(), [300000])
        self.assertEqual(report.metrics.value.tolist(), [10000])

    def test_metrics_do_not_overflow_integer_arithmetic(self):
        for actual, predicted in ((0, 2**32), (2**63 - 1, -(2**63))):
            market = self.market.copy()
            market.loc[market['at'].eq(WEDNESDAY), 'close'] = actual
            dataset = Dataset({'market': market}, {'market': 'at'})
            model = Model(transform=lambda frame: frame.assign(**{'prediction': predicted}))
            report = run(dataset, [model], 'market.close',
                         [self.scenario(windows={'market.close': 2 * DAY})],
                         metrics={'mae': MAE(), 'mse': MSE()})
            difference = float(predicted) - float(actual)
            self.assertEqual(report.metrics.value.tolist(),
                             [abs(difference), difference ** 2])

    def test_run_prepares_scenarios_once(self):
        with patch.object(runner_module, '_prepare', wraps=runner_module._prepare) as prepare:
            self.backtest()
        self.assertEqual(prepare.call_count, 1)

    def test_blank_model_name_rejected_before_inference(self):
        for name in ('', '   ', '\t\n'):
            model = Model(name)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Invalid adapter'):
                self.backtest(models=[self.model, model])
            self.assertEqual(self.model.calls, [])
            self.assertEqual(model.calls, [])

    def test_empty_history_retains_field_dtype_and_datetime_index(self):
        for window in (DAY, 3):
            with self.subTest(window=window):
                history = self.dataset.slice(MONDAY - 5 * DAY, {'market.close': window, 'news.headline': window})
                self.assertEqual(history.series('market.close').dtype, self.market.close.dtype)
                self.assertIsInstance(history.series('market.close').index, pd.DatetimeIndex)
                self.assertTrue(history.series('news.headline').empty)

    def test_history_isolates_constructor_inputs_and_dataset_slices(self):
        ref = 'market.close'
        source = pd.Series([101, 102], index=pd.DatetimeIndex([MONDAY, TUESDAY]), name=ref)
        fields = {ref: source}
        direct = History(fields)
        fields.clear()

        def mutate(series):
            series.iloc[0] = -999
            index_values = series.index.values
            index_values.setflags(write=True)
            index_values[0] = np.datetime64('2000-01-01')

        mutate(source)
        for history in (direct, self.dataset.slice(TUESDAY, {ref: 2, 'market.volume': DAY})):
            mutate(history.series(ref))
            read = history.series(ref)
            self.assertEqual(read.tolist(), [101, 102])
            self.assertEqual(read.index.tolist(), [MONDAY, TUESDAY])
        fresh = self.dataset.slice(TUESDAY, {ref: 2, 'market.volume': DAY})
        self.assertEqual(fresh.series(ref).tolist(), [101, 102])
        self.assertEqual(fresh.series('market.volume').index.tolist(), [TUESDAY])

    def test_dataset_reads_tables_and_exact_rows_as_copies(self):
        table = self.dataset.table('market')
        self.assertIsInstance(table.index, pd.DatetimeIndex)
        self.assertEqual(table.index.name, 'at')
        self.assertEqual(tuple(table.index), (MONDAY, TUESDAY, WEDNESDAY, THURSDAY))
        target = self.dataset.rows_at(table='market', dates=(THURSDAY.date(), '2025-02-04', THURSDAY))
        self.assertEqual(tuple(target.index), (THURSDAY, TUESDAY, THURSDAY))
        self.assertEqual(target.close.tolist(), [109, 102, 109])
        row = self.dataset.row_at(table='market', timestamp=np.datetime64('2025-02-03'))
        self.assertEqual(row.name, MONDAY)
        self.assertEqual(row['close'], 101)
        self.assertIsNone(self.dataset.row_at('market', None))
        with self.assertRaisesRegex(ValueError, '[Uu]nknown table'):
            self.dataset.row_at('unknown', None)
        pd.testing.assert_frame_equal(self.dataset.rows_at('market', []), table.iloc[:0])
        window = self.dataset.window('market')
        for read in (table, target, window):
            read.loc[:, 'close'] = -1
            index_values = read.index.values
            index_values.setflags(write=True)
            index_values[0] = np.datetime64('2000-01-01')
        row['close'] = -1
        fresh = self.dataset.table('market')
        self.assertEqual(tuple(fresh.index), (MONDAY, TUESDAY, WEDNESDAY, THURSDAY))
        self.assertEqual(fresh.close.tolist(), [101, 102, 105, 109])
        with self.assertRaisesRegex(ValueError, 'missing actual row'):
            self.dataset.rows_at('market', [MONDAY, '2025-03-01'])
        with self.assertRaisesRegex(ValueError, '[Uu]nknown table'):
            self.dataset.table('unknown')

    def test_dataset_window_keeps_duplicate_rows_with_open_or_inclusive_bounds(self):
        news = pd.DataFrame({'at': ['2025-02-04', '2025-02-03', '2025-02-04', '2025-02-05'],
                             'headline': ['first', 'old', 'second', 'new']})
        dataset = Dataset({'news': news}, {'news': 'at'})
        self.assertEqual(dataset.table('news').headline.tolist(), ['old', 'first', 'second', 'new'])
        self.assertEqual(dataset.window('news', after=MONDAY, through=TUESDAY).headline.tolist(),
                         ['first', 'second'])
        self.assertEqual(dataset.window('news', after=TUESDAY).headline.tolist(), ['new'])
        self.assertEqual(dataset.window('news', through=MONDAY).headline.tolist(), ['old'])
        self.assertTrue(dataset.window('news', after=WEDNESDAY, through=MONDAY).empty)
        for timestamp in (MONDAY, None):
            with self.subTest(timestamp=timestamp), self.assertRaisesRegex(ValueError, 'ambiguous timestamp'):
                dataset.row_at('news', timestamp)
        with self.assertRaisesRegex(ValueError, 'ambiguous timestamp'):
            dataset.rows_at('news', [WEDNESDAY])

    def test_dataset_exact_reads_and_windows_validate_time_zones(self):
        dates = pd.date_range(MONDAY, periods=4, tz='UTC', unit='us')
        market = self.market.assign(at=dates.take([3, 0, 2, 1]))
        dataset = Dataset({'market': market, 'empty': market.iloc[:0]}, {'market': 'at', 'empty': 'at'})
        self.assertEqual(dataset.row_at('market', '2025-02-03T09:00:00+09:00')['close'], 101)
        target = dataset.rows_at('market', [dates[2].tz_convert('Asia/Tokyo'), dates[1]])
        self.assertEqual(tuple(target.index), (dates[2], dates[1]))
        window = dataset.window('market', after=dates[0].tz_convert('Asia/Tokyo'),
                                through=dates[2] + pd.Timedelta(1, unit='ns'))
        self.assertEqual(window.close.tolist(), [102, 105])
        self.assertEqual(dataset.window('market', through='3000-01-01T00:00:00Z').close.tolist(),
                         [101, 102, 105, 109])
        for table in ('market', 'empty'):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, 'time zone'):
                dataset.row_at(table, MONDAY)
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, 'time zone'):
                dataset.window(table, after=dates[0], through=WEDNESDAY)
        self.assertTrue(dataset.window('empty', through=dates[0]).empty)

    def test_history_slices_validate_time_zones_and_keep_exact_boundaries(self):
        dates = pd.date_range(MONDAY, periods=4, tz='UTC', unit='us')
        aware_news = self.news.assign(at=dates)
        dataset = Dataset({'news': aware_news, 'empty': aware_news.iloc[:0], 'market': self.market},
                          {'news': 'at', 'empty': 'at', 'market': 'at'})
        cutoff = dates[1].tz_convert('Asia/Tokyo') + pd.Timedelta(nanoseconds=1)
        for window, expected in ((2, ['next day', 'on time']),
                                 (pd.Timedelta(days=1, nanoseconds=1), ['on time']),
                                 (pd.Timedelta(days=1, nanoseconds=2), ['next day', 'on time'])):
            with self.subTest(window=window):
                history = dataset.slice(cutoff, {'news.headline': window})
                self.assertEqual(history.series('news.headline').tolist(), expected)
                self.assertTrue(dataset.slice(MONDAY, {'empty.headline': window}).series('empty.headline').empty)
                with self.assertRaisesRegex(ValueError, r'news\.headline.*time zone'):
                    self.backtest(dataset=dataset, scenarios=[self.scenario(windows={'news.headline': window})])
                with self.assertRaisesRegex(ValueError, r'market\.close.*time zone'):
                    dataset.slice(cutoff, {'market.close': window})
                self.assertEqual(self.model.calls, [])

    def test_submicrosecond_cutoff_on_microsecond_anchor(self):
        dates = pd.date_range('2025-02-03', periods=3, freq='D', unit='us')
        dataset = Dataset({'market': pd.DataFrame({'at': dates, 'close': [101, 102, 103]})},
                          {'market': 'at'})
        cutoff = dates[0] + pd.Timedelta(1, unit='ns')
        for steps in ((ForecastStep(cutoff, (dates[2],)),),
                      rolling(cutoffs=(cutoff,), steps_ahead=2, target_dates='last')):
            with self.subTest(steps=steps):
                model = Model()
                scenario = Scenario('s', history_windows={'market.close': 2 * DAY}, steps=steps)
                report = run(dataset, [model], 'market.close', [scenario])
                self.assertEqual(model.calls[0][1].future_index, (dates[1], dates[2]))
                self.assertEqual(report.predictions.target_at.tolist(), [dates[2]])

    def test_future_index_is_date_only_existing_rows_in_order(self):
        self.backtest(scenarios=[self.scenario(dates=(THURSDAY, WEDNESDAY))])
        _, request = self.model.calls[0]
        self.assertEqual(request.future_index, (TUESDAY, WEDNESDAY, THURSDAY))
        self.assertEqual(request.context_end, MONDAY)
        with self.assertRaises(FrozenInstanceError):
            request.anchor = 'changed'

    def test_all_scenarios_actuals_and_fields_checked_before_any_model(self):
        invalid = [
            {'anchor': ['market.close']}, {'anchor': 'market.missing'},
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
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'actual.*finite'):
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
        transforms = [lambda f: f.drop(columns='prediction'), lambda f: f.assign(extra=1),
                      lambda f: pd.concat([f, f[['prediction']]], axis=1),
                      lambda f: f.iloc[:0], lambda f: pd.concat([f, f]),
                      lambda f: f.assign(target_at=THURSDAY),
                      lambda f: f.assign(**{'prediction': '106'}),
                      lambda f: f.assign(**{'prediction': np.inf}),
                      lambda f: f.assign(**{'prediction': np.nan})]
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
        self.assertEqual(report.actuals.actual.tolist(), [105])
        with self.assertRaisesRegex(ValueError, 'time zone'):
            self.backtest(dataset=dataset)
        self.assertEqual(len(self.model.calls), 1)

    def test_evaluate_validates_standalone_input(self):
        predictions = self.backtest().predictions
        invalid = [predictions.drop(columns='scenario'), pd.concat([predictions, predictions]),
                   predictions.assign(prediction=np.inf), predictions.assign(prediction='105'),
                   predictions.assign(target_at=MONDAY), predictions.assign(model='')]
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate(frame, dataset=self.dataset, anchor='market.close',
                         scenarios=[self.scenario('tuesday', TUESDAY), self.scenario()])
        self.assertTrue(evaluate(predictions.iloc[:0], dataset=self.dataset, anchor='market.close',
                                 scenarios=[self.scenario('tuesday', TUESDAY), self.scenario()]).empty)

    def test_explicit_and_rolling_steps_share_one_scenario_score(self):
        steps = [ForecastStep(MONDAY, (TUESDAY, WEDNESDAY)),
                 ForecastStep(TUESDAY, (WEDNESDAY, THURSDAY))]
        definitions = [steps, rolling(cutoffs=(MONDAY, TUESDAY), steps_ahead=2),
                       rolling(start_date=MONDAY, end_date=TUESDAY, steps_ahead=2)]
        for definition in definitions:
            with self.subTest(definition=definition):
                model = Model()
                scenario = Scenario('week', history_windows={'market.close': 2 * DAY},
                                    steps=definition)
                report = run(self.dataset, [model], 'market.close', [scenario])
                self.assertEqual(report.predictions.cutoff.tolist(),
                                 [MONDAY, MONDAY, TUESDAY, TUESDAY])
                self.assertEqual(report.predictions.target_at.tolist(),
                                 [TUESDAY, WEDNESDAY, WEDNESDAY, THURSDAY])
                self.assertEqual(report.metrics.scenario.tolist(), ['week'])
                self.assertEqual(report.metrics.n_scored.tolist(), [4])
                self.assertEqual(report.metrics.value.tolist(), [1.75])
                self.assertEqual(model.calls[0][0].series('market.close').tolist(), [101])
                self.assertEqual(model.calls[1][0].series('market.close').tolist(), [101, 102])

    def test_period_cutoffs_use_existing_target_rows_and_include_end(self):
        sparse = self.market[~self.market['at'].eq(TUESDAY)]
        dataset = Dataset({'market': sparse}, {'market': 'at'})
        model = Model()
        scenario = Scenario('s', history_windows={'market.close': 10 * DAY},
                            steps=rolling(start_date=MONDAY, end_date=WEDNESDAY, steps_ahead=1))
        report = run(dataset, [model], 'market.close', [scenario])
        self.assertEqual(report.predictions.cutoff.tolist(), [MONDAY, WEDNESDAY])
        self.assertEqual(report.predictions.target_at.tolist(), [WEDNESDAY, THURSDAY])

    def test_invalid_later_rolling_step_fails_before_inference(self):
        scenario = Scenario('s', history_windows={'market.close': DAY},
                            steps=rolling(start_date=MONDAY, end_date=THURSDAY, steps_ahead=1))
        with self.assertRaisesRegex(ValueError, 'need 1 future anchor rows'):
            run(self.dataset, [self.model], 'market.close', [scenario])
        self.assertEqual(self.model.calls, [])

    def test_rolling_and_explicit_step_validation(self):
        for options in [dict(steps_ahead=0, cutoffs=(MONDAY,)),
                        dict(steps_ahead=True, cutoffs=(MONDAY,)),
                        dict(steps_ahead=1, cutoffs=(MONDAY, MONDAY)),
                        dict(steps_ahead=1, cutoffs=()),
                        dict(steps_ahead=1, start_date=TUESDAY, end_date=MONDAY),
                        dict(steps_ahead=1, cutoffs=(MONDAY,), start_date=MONDAY, end_date=TUESDAY)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                rolling(**options)
        with self.assertRaisesRegex(ValueError, 'duplicate cutoff'):
            Scenario('s', steps=[ForecastStep(MONDAY, (TUESDAY,)),
                                 ForecastStep(MONDAY, (WEDNESDAY,))])
        dates = [TUESDAY]
        step = ForecastStep(MONDAY, dates)
        dates.append(WEDNESDAY)
        self.assertEqual(step.forecast_dates, (TUESDAY,))

    def test_context_metric_sees_every_step_and_can_be_recomputed(self):
        scenario = Scenario('week', history_windows={'market.close': 2 * DAY},
                            steps=[ForecastStep(MONDAY, (TUESDAY, WEDNESDAY)),
                                   ForecastStep(TUESDAY, (WEDNESDAY, THURSDAY))])
        seen = []

        def contextual(evaluation):
            self.assertEqual(evaluation.scenario, scenario)
            self.assertEqual(evaluation.model, 'stub')
            self.assertEqual(evaluation.anchor, 'market.close')
            first = list(evaluation.steps())
            second = list(evaluation.steps())
            self.assertEqual([step.request.cutoff for step in first], [MONDAY, TUESDAY])
            self.assertEqual([step.history.series('market.close').tolist() for step in first],
                             [[101], [101, 102]])
            self.assertEqual([step.predictions.target_at.tolist() for step in first],
                             [[TUESDAY, WEDNESDAY], [WEDNESDAY, THURSDAY]])
            for left, right in zip(first, second):
                pd.testing.assert_frame_equal(left.predictions, right.predictions)
            seen.append(evaluation.predictions.copy())
            altered = evaluation.predictions
            altered.loc[0, 'prediction'] = -999
            altered_step = first[0].predictions
            altered_step.loc[0, 'prediction'] = -999
            return 7.0

        report = run(self.dataset, [self.model], 'market.close', [scenario],
                     metrics={'context': contextual, 'mae': MAE()})
        self.assertEqual(len(seen), 1)
        self.assertEqual(report.metrics.value.tolist(), [7.0, 1.75])
        again = evaluate(report.predictions, dataset=self.dataset, anchor='market.close', scenarios=[scenario],
                         metrics={'context': contextual, 'mae': MAE()})
        pd.testing.assert_frame_equal(report.metrics, again)
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(self.model.calls), 2)

    def test_evaluate_checks_context(self):
        scenario = self.scenario()
        report = run(self.dataset, [self.model], 'market.close', [scenario])
        for frame in [report.predictions.assign(scenario='unknown'),
                      report.predictions.assign(target_at=THURSDAY)]:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate(frame, dataset=self.dataset, anchor='market.close', scenarios=[scenario])
    def test_metric_rejects_none_and_nonfinite_numeric_scalars(self):
        scenario = self.scenario()
        report = self.backtest(scenarios=[scenario])
        for result in (None, float('nan'), np.float32(np.nan), float('inf'), np.float64(-np.inf),
                       Decimal('NaN'), Decimal('sNaN'), Decimal('Infinity'), Decimal('-Infinity'),
                       np.timedelta64('NaT', 'D')):
            with self.subTest(result=result), self.assertRaisesRegex(
                    ValueError, "Metric 'bad'.*stub.*monday.*(None|finite number)"):
                evaluate(report.predictions, dataset=self.dataset, anchor='market.close', scenarios=[scenario],
                         metrics={'bad': lambda evaluation: result})

    def test_metric_preserves_result_objects_and_numeric_types(self):
        class Custom:
            def __array__(self, dtype=None, copy=None):
                raise AssertionError('The metric result must be stored as an object')

        scenario = self.scenario()
        results = {
            'int': 10**400,
            'int64': np.int64(2**53 + 1),
            'float32': np.float32(0.25),
            'longdouble': np.finfo(np.longdouble).max,
            'decimal': Decimal('1.00000000000000000001e+400'),
            'fraction': Fraction(1, 3),
            'timedelta64': np.timedelta64(4, 'D'),
            'bool': True,
            'numpy_bool': np.bool_(False),
            'string': 'high',
            'list': [1, np.nan],
            'dict': {'offset': 1},
            'array': np.array([4.5, np.inf]),
            'series': pd.Series([1, 2]),
            'dataframe': pd.DataFrame({'a': [1]}),
            'custom': Custom(),
        }
        metrics = {name: (lambda evaluation, value=value: value) for name, value in results.items()}
        metrics['mae'] = MAE()
        report = self.backtest(scenarios=[scenario], metrics=metrics)
        rescored = evaluate(report.predictions, dataset=self.dataset, anchor='market.close',
                            scenarios=[scenario], metrics=metrics)
        for scores in (report.metrics, rescored):
            self.assertEqual(scores.columns.tolist(), ['model', 'scenario', 'anchor', 'metric', 'value', 'n_scored'])
            self.assertEqual(scores.metric.tolist(), list(metrics))
            self.assertEqual(scores.n_scored.tolist(), [1] * len(metrics))
            scored = scores.set_index('metric')['value']
            for name, result in results.items():
                with self.subTest(name=name):
                    self.assertIs(scored[name], result)
            self.assertIs(type(scored['mae']), float)
        results['dict']['offset'] = 3
        self.assertEqual(report.metrics.set_index('metric').at['dict', 'value']['offset'], 3)
