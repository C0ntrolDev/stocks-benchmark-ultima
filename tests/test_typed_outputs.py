from dataclasses import dataclass, fields, replace
from datetime import timedelta
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from stocks_benchmark_ultima import (
    Accuracy, Actuals, Adapter, BrierScore, Dataset, Evaluation, ForecastStep, History, MAE, MSE,
    PinballLoss, Scenario, TruthContext, evaluate, rolling, run, wrap,
)
from stocks_benchmark_ultima.adapters import LastValueAdapter, LinearTrendAdapter


class Direction(Enum):
    UP = 'up'
    DOWN = 'down'


@dataclass(frozen=True)
class Signal:
    strength: int


class Model:
    def __init__(self, schema, outputs, name='test'):
        self.name = name
        self.output_schema = schema
        self.outputs = outputs
        self.calls = []

    def predict(self, history, request):
        self.calls.append((history, request))
        return pd.DataFrame({
            'target_at': request.forecast_dates,
            **{name: pd.Series([value] * len(request.forecast_dates), dtype=object)
               for name, value in self.outputs.items()},
        })


class TypedOutputsTest(TestCase):
    def setUp(self):
        self.dates = pd.to_datetime(['2025-02-03', '2025-02-04', '2025-02-07', '2025-02-10'])
        self.market = pd.DataFrame({
            'at': self.dates, 'close': [100, 92, 110, 108],
            'direction': [Direction.DOWN, Direction.DOWN, Direction.UP, Direction.DOWN],
        })
        self.labels = pd.DataFrame({'at': self.dates, 'signal': [Signal(1)] * len(self.dates)})
        self.dataset = Dataset({'market': self.market, 'labels': self.labels},
                               {'market': 'at', 'labels': 'at'})
        self.scenario = Scenario('s', history_windows={'market.close': timedelta(days=30)},
                                 steps=rolling(cutoffs=self.dates[:1], steps_ahead=2, target_dates='last'))

    def run_models(self, models, **kwargs):
        return run(self.dataset, models, 'market.close', [self.scenario], **kwargs)

    def test_schema_accepts_numeric_scalars_boolean_enum_string_and_user_classes(self):
        values = {'decimal': Decimal('1.2'), 'price': np.float32(1.0), 'count': np.int64(2),
                  'valid': np.bool_(True), 'label': 'up', 'direction': Direction.UP,
                  'signal': Signal(1), 'compound': [1, 2]}
        schema = {'decimal': float, 'price': float, 'count': int, 'valid': bool,
                  'label': str, 'direction': Direction, 'signal': Signal, 'compound': list}
        model = Model(schema, values)
        builder = Actuals().column('labels.signal', name='signal', dtype=Signal)
        report = self.run_models([model], actuals=builder, metrics={'match': Accuracy('signal', 'signal')})
        self.assertEqual(report.predictions.iloc[0][list(values)].to_dict(), values)
        self.assertEqual(report.metrics.value.tolist(), [1])
        self.assertIsInstance(report.actuals_schema, MappingProxyType)
        self.assertIsInstance(report.schemas['test'], MappingProxyType)
        with self.assertRaises(TypeError):
            report.schemas['test']['count'] = float

    def test_invalid_values_rejected_without_coercion(self):
        invalid = {
            float: [True, np.bool_(False), '1', 1j, np.nan, np.inf, -np.inf, None, pd.NA, np.timedelta64(1, 'D')],
            int: [True, np.bool_(True), 2.0, Decimal(2), np.nan, np.timedelta64(1, 'D')],
            bool: [0, 1, 'true', None],
            str: [1, np.nan, pd.NA],
            Direction: ['up', None],
            Signal: [1, np.nan, None],
        }
        for dtype, values in invalid.items():
            for value in values:
                with self.subTest(dtype=dtype, value=value), self.assertRaisesRegex(ValueError, 'test.*s.*cutoff'):
                    self.run_models([Model({'value': dtype}, {'value': value})], metrics={})

    def test_invalid_schemas_fail_before_inference(self):
        good = Model({'prediction': float}, {'prediction': 110})
        for schema in ({}, None, {'value': 'float'}, {'': float}, {' ': float}, {0: int},
                       *({name: float} for name in ('model', 'scenario', 'cutoff', 'target_at'))):
            bad = Model(schema, {}, name='bad')
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, 'bad.*output_schema'):
                self.run_models([good, bad])
            self.assertEqual(good.calls + bad.calls, [])

    def test_fluent_adapter_branches_share_model_and_validate_columns_immediately(self):
        source = Model({'raw': float, 'label': str}, {'raw': 109, 'label': 'mark'})
        wrapped = wrap(source)
        seen = []

        def derive(frame, history, request):
            seen.append((frame.columns.tolist(), history.fields, request.anchor, request.future_index))
            frame.loc[0, 'prediction'] = -1
            return pd.Series([Direction.UP], index=[999])

        mapping = {'raw': 'prediction'}
        price = wrapped.rename(mapping, label='tag')
        mapping['raw'] = 'updated_after_composition'
        mixed = price.derive('direction', Direction, derive)
        direction = mixed.named('direction').drop('tag').select('direction', 'prediction')
        self.assertIsInstance(direction, Adapter)
        self.assertEqual(wrapped.output_schema, {'raw': float, 'label': str})
        self.assertEqual(price.output_schema, {'prediction': float, 'tag': str})
        self.assertEqual(direction.name, 'direction')
        self.assertEqual(list(direction.output_schema), ['direction', 'prediction'])
        self.assertEqual(mixed.name, source.name)
        report = self.run_models([price, direction], metrics={'mae': MAE()})
        self.assertEqual(report.predictions.prediction.tolist(), [109, 109])
        self.assertTrue(pd.isna(report.predictions.direction.iloc[0]))
        self.assertEqual(report.predictions.direction.iloc[1], Direction.UP)
        self.assertEqual(seen, [(['target_at', 'prediction', 'tag'], frozenset({'market.close'}),
                                 'market.close', tuple(self.dates[1:3]))])
        self.assertIs(source.calls[0][0], source.calls[1][0])
        self.assertEqual(len(source.calls), 2)

        for compose in (
            lambda: wrapped.named(' '), lambda: wrapped.rename(raw='label'),
            lambda: wrapped.rename(raw='cutoff'), lambda: wrapped.rename(absent='name'),
            lambda: wrapped.rename({'raw': 'x'}, raw='y'), lambda: wrapped.rename(),
            lambda: wrapped.rename(raw=''), lambda: wrapped.rename([('raw', 'x')]),
            lambda: wrapped.select(), lambda: wrapped.select('raw', 'raw'),
            lambda: wrapped.select('missing'), lambda: wrapped.drop('raw', 'label'),
            lambda: wrapped.drop('miss'), lambda: wrapped.drop(), lambda: wrapped.drop('raw', 'raw'),
            lambda: wrapped.derive('raw', float, derive), lambda: wrapped.derive('new', str, None),
            lambda: wrapped.derive('model', bool, derive), lambda: wrapped.derive('new', 3, derive),
        ):
            with self.subTest(compose=compose), self.assertRaises(ValueError):
                compose()
        self.assertEqual(wrapped.rename(raw='label', label='raw').output_schema, {'label': float, 'raw': str})
        replaced = wrapped.drop('raw').derive('raw', str, lambda frame, history, request: ['new'])
        self.assertEqual(self.run_models([replaced], metrics={}).predictions.raw.tolist(), ['new'])

    def test_wrap_validates_third_party_contract_and_freezes_metadata(self):
        source = Model({'prediction': float}, {'prediction': 110})
        wrapped = wrap(source)
        self.assertIs(wrap(wrapped), wrapped)
        self.assertIsInstance(wrapped.output_schema, MappingProxyType)
        source.output_schema['prediction'] = str
        source.name = 'new_name'
        self.assertEqual(wrapped.output_schema, {'prediction': float})
        self.assertEqual(wrapped.name, 'test')
        for invalid in (object(), Model({}, {}), Model({'prediction': float}, {}, name=' ')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                wrap(invalid)
        model = LastValueAdapter()
        self.assertIs(wrap(model), model)

    def test_derive_checks_shape_and_rows(self):
        adapter = LastValueAdapter()
        for result in (9, 'text', b'x', [1, 2], np.zeros((1, 1)), {42}, {'a': 1}, [True]):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, 'last_value.*s.*cutoff.*derived'):
                self.run_models([adapter.derive('derived', float, lambda *_: result)])

    def test_only_final_columns_are_type_checked(self):
        base = wrap(Model({'prediction': float, 'scratch': float},
                          {'prediction': 110, 'scratch': 'intermediate'}))
        model = (base.rename(scratch='input')
                 .derive('detail', float, lambda frame, *_: frame['input'])
                 .drop('input').select('prediction'))
        self.assertEqual(self.run_models([model]).predictions.prediction.tolist(), [110])
        for invalid in (base, base.rename(scratch='detail'), model.derive('detail', float, lambda *_: ['bad'])):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'expected a finite number'):
                self.run_models([invalid])

    def test_custom_adapter_can_transform_history_and_restore_forecast_scale(self):
        observed = []
        original_histories = []

        class RecordingTrend(LinearTrendAdapter):
            def predict(self, history, request):
                observed.append((history, request))
                return super().predict(history, request)

        class LogScaleAdapter(Adapter):
            def __init__(self, inner):
                self._inner = inner
                self.name = f'{inner.name}_log'
                self._output_schema = inner.output_schema

            def predict(self, history, request):
                original_histories.append(history)
                transformed = {
                    ref: np.log(history.series(ref)) if ref == request.anchor else history.series(ref)
                    for ref in history.fields
                }
                forecast = self._inner.predict(History(transformed), request).copy()
                forecast['prediction'] = np.exp(forecast.prediction)
                return forecast

        base = RecordingTrend()
        scaled = (LogScaleAdapter(base).rename(prediction='price')
                  .derive('label', str, lambda frame, *_: ['log'] * len(frame)).named('log_trend'))
        scenario = Scenario('scale', cutoff=self.dates[1], forecast_dates=self.dates[2:],
                            history_windows=dict.fromkeys(('market.close', 'market.direction'), timedelta(days=30)))
        report = run(self.dataset, [scaled, base.rename(prediction='price')],
                     'market.close', [scenario], metrics={'mae': MAE('price')})
        logged, log_request = observed[0]
        original, direct_request = observed[1]
        self.assertIs(original, original_histories[0])
        self.assertIsNot(logged, original)
        self.assertIs(log_request, direct_request)
        self.assertEqual(logged.fields, original.fields)
        pd.testing.assert_series_equal(logged.series('market.close'), np.log(original.series('market.close')))
        pd.testing.assert_series_equal(logged.series('market.direction'), original.series('market.direction'))
        self.assertEqual(original.series('market.close').tolist(), [100, 92])
        self.assertEqual(tuple(logged.series('market.close').index), tuple(self.dates[:2]))
        forecasts = report.predictions.set_index('model')
        np.testing.assert_allclose(forecasts.loc['log_trend', 'price'], [92**2 / 100, 92**3 / 100**2])
        np.testing.assert_allclose(forecasts.loc[base.name, 'price'], [84, 76])
        self.assertEqual(forecasts.loc['log_trend', 'label'].tolist(), ['log', 'log'])

    def test_actuals_paths_context_and_one_build_per_step(self):
        calls = []

        def direction(frame, truth):
            self.assertIsInstance(truth, TruthContext)
            self.assertIs(truth.dataset, self.dataset)
            self.assertEqual(truth.target_rows.index.name, 'at')
            self.assertEqual(tuple(truth.target_rows.index), truth.request.forecast_dates)
            calls.append(truth.request.cutoff)
            return [Direction.UP if close > truth.cutoff_row.close else Direction.DOWN
                    for close in frame['price']]

        def drawdown(frame, truth):
            prices = truth.future_rows.close
            return [(prices.loc[:date] / prices.loc[:date].cummax() - 1).min()
                    for date in frame.target_at]

        builder = (Actuals().column('market.close', name='price')
                   .derive('direction', Direction, direction)
                   .derive('return', float, lambda frame, truth: frame.price / truth.cutoff_row.close - 1)
                   .derive('drawdown', float, drawdown)
                   .rename(price='actual')
                   .select('actual', 'direction', 'return', 'drawdown'))
        self.assertEqual(Actuals().schema, {})
        scenario = Scenario('test', steps=[
            ForecastStep(self.dates[0], (self.dates[2],)),
            ForecastStep(self.dates[1], (self.dates[3],)),
        ])
        first = Model({'prediction': float, 'direction': Direction},
                      {'prediction': 110, 'direction': Direction.UP}, 'first')
        second = Model(first.output_schema, first.outputs, 'second')
        report = run(self.dataset, [first, second], 'market.close', [scenario], actuals=builder,
                     metrics={'direction': Accuracy()})
        self.assertEqual(calls, list(self.dates[:2]))
        self.assertEqual(len(report.actuals), 2)
        self.assertEqual(report.actuals.direction.tolist(), [Direction.UP, Direction.UP])
        np.testing.assert_allclose(report.actuals['return'].to_numpy(dtype=float), [0.1, 108 / 92 - 1])
        np.testing.assert_allclose(report.actuals.drawdown.to_numpy(dtype=float), [0, 108 / 110 - 1])
        self.assertEqual(report.metrics.value.tolist(), [1, 1])
        self.assertEqual(builder.drop('direction').schema, {'actual': float, 'return': float, 'drawdown': float})

    def test_truth_context_reads_anchor_rows_only_when_accessed(self):
        self.assertEqual([field.name for field in fields(TruthContext)], ['scenario', 'request', 'dataset'])
        model = Model({'prediction': float}, {'prediction': 110})
        scenario = Scenario('before_first_row', self.dates[0] - timedelta(days=1), self.dates[[2, 0]])
        contexts = []

        def capture(frame, truth):
            contexts.append(truth)
            return [1] * len(frame)

        with (patch.object(self.dataset, 'rows_at', wraps=self.dataset.rows_at) as exact,
              patch.object(self.dataset, 'row_at', wraps=self.dataset.row_at) as cutoff,
              patch.object(self.dataset, 'window', wraps=self.dataset.window) as window):
            run(self.dataset, [model], 'market.close', [scenario], metrics={},
                actuals=Actuals().derive('constant', int, capture))
            exact.assert_not_called()
            cutoff.assert_not_called()
            window.assert_not_called()

            truth, = contexts
            self.assertIsNone(truth.cutoff_row)
            cutoff.assert_called_once_with('market', None)
            target_rows, future_rows = truth.target_rows, truth.future_rows
            self.assertEqual(target_rows.close.tolist(), [110, 100])
            self.assertEqual(future_rows.close.tolist(), [100, 92, 110])
            target_rows.loc[:, 'close'] = -1
            future_rows.loc[:, 'close'] = -1
            self.assertEqual(truth.target_rows.close.tolist(), [110, 100])
            self.assertEqual(truth.future_rows.close.tolist(), [100, 92, 110])

    def test_actuals_branching_and_positional_values(self):
        calls = []

        def rank(frame, ctx):
            calls.append(tuple(frame['price']))
            frame.loc[0, 'price'] = -1
            return pd.Series([1, 2], index=[99, 98])

        empty = Actuals()
        base = empty.column('market.close', name='price').derive('rank', int, rank)
        mapping = {'price': 'actual'}
        first = base.rename(mapping).select('rank', 'actual')
        mapping['price'] = 'updated_after_composition'
        stripped = base.drop('price', 'rank')
        second = stripped.column('market.direction', dtype=Direction)
        self.assertEqual(empty.schema, {})
        self.assertEqual(stripped.schema, {})
        self.assertEqual(base.schema, {'price': float, 'rank': int})
        self.assertEqual(list(first.schema), ['rank', 'actual'])
        self.assertIsInstance(first.schema, MappingProxyType)
        self.assertEqual(second.schema, {'market.direction': Direction})

        scenario = Scenario('s', cutoff=self.dates[0], forecast_dates=self.dates[[2, 1]])
        model = Model({'prediction': float}, {'prediction': 110})
        options = dict(dataset=self.dataset, anchor='market.close', scenarios=[scenario], metrics={})
        first_report = run(models=[model], actuals=first, **options)
        second_report = run(models=[model], actuals=second, **options)
        self.assertEqual(first_report.actuals['actual'].tolist(), [110, 92])
        self.assertEqual(first_report.actuals['rank'].tolist(), [1, 2])
        self.assertEqual(second_report.actuals['market.direction'].tolist(), [Direction.UP, Direction.DOWN])
        self.assertEqual(calls, [(110, 92), (110, 92)])
        self.assertEqual(len(model.calls), 2)

        for builder in (empty, stripped):
            with self.subTest(builder=builder):
                with self.assertRaisesRegex(ValueError, 'actuals.*at least one column'):
                    run(models=[model], actuals=builder, **options)
                with self.assertRaisesRegex(ValueError, 'actuals.*at least one column'):
                    evaluate(first_report.predictions, actuals=builder, **options)
        self.assertEqual(len(model.calls), 2)

        for compose in (
            lambda: base.column('market'), lambda: base.column('market.close', name=''),
            lambda: base.column('market.close', name='target_at'), lambda: base.rename(),
            lambda: base.rename(price='rank'), lambda: base.derive('invalid', 'int', rank),
            lambda: base.derive('invalid', int, False), lambda: base.drop('rank', 'rank'),
            lambda: base.select('rank', 'target_at'),
        ):
            with self.subTest(compose=compose), self.assertRaises(ValueError):
                compose()

    def test_actuals_fails_before_first_prediction_for_any_step_and_table(self):
        model = Model({'prediction': float}, {'prediction': 110})
        scenario = Scenario('two', steps=[
            ForecastStep(self.dates[0], (self.dates[1],)),
            ForecastStep(self.dates[1], (self.dates[2],)),
        ])
        for builder in (
            Actuals(), Actuals().column('market.missing'),
            Actuals().derive('value', bool, lambda frame, ctx: [True if ctx.request.cutoff == self.dates[0] else None]),
            Actuals().derive('value', int, lambda *_: pd.Series([1, 2], index=[99, 98])),
            Actuals().derive('value', int, lambda *_: {'a': 1}),
        ):
            with self.subTest(builder=builder), self.assertRaisesRegex(ValueError, '[Aa]ctuals'):
                run(self.dataset, [model], 'market.close', [scenario], actuals=builder, metrics={})
            self.assertEqual(model.calls, [])
        for labels in (self.labels.iloc[:2], pd.concat([self.labels, self.labels.iloc[[0]]])):
            dataset = Dataset({'market': self.market, 'labels': labels}, {'market': 'at', 'labels': 'at'})
            with self.assertRaisesRegex(ValueError, 'labels.signal'):
                run(dataset, [model], 'market.close', [scenario], metrics={},
                    actuals=Actuals().column('labels.signal', dtype=Signal))
        self.assertEqual(model.calls, [])

    def test_rolling_last_preserves_observed_trajectory_and_history_fields_are_read_only(self):
        model = Model({'prediction': float}, {'prediction': 110})
        report = self.run_models([model])
        self.assertEqual(report.predictions.target_at.tolist(), [self.dates[2]])
        history, request = model.calls[0]
        self.assertEqual(request.forecast_dates, (self.dates[2],))
        self.assertEqual(request.future_index, tuple(self.dates[1:3]))
        self.assertIn('market.close', history)
        self.assertNotIn('market.direction', history)
        with self.assertRaises(AttributeError):
            history.fields = frozenset()
        for target_dates in ('invalid', None):
            with self.subTest(target_dates=target_dates), self.assertRaisesRegex(ValueError, 'target_dates'):
                rolling(cutoffs=self.dates[:1], steps_ahead=2, target_dates=target_dates)

    def test_heterogeneous_schemas_require_metric_compatibility_and_support_rescoring(self):
        price = Model({'prediction': float, 'rank': int},
                      {'prediction': 109, 'rank': 2**63 - 1}, 'price')
        signal = Model({'direction': Direction, 'rank': str},
                       {'direction': Direction.UP, 'rank': 'high'}, 'signal')
        numbers = Actuals().column('market.close', name='actual')
        both = numbers.column('market.direction', name='direction', dtype=Direction)
        metrics = {'mae': MAE(), 'acc': Accuracy()}
        with self.assertRaisesRegex(ValueError, 'mae.*signal.*prediction'):
            self.run_models([price, signal], actuals=both, metrics=metrics)
        with self.assertRaisesRegex(ValueError, 'acc.*actuals.*direction'):
            self.run_models([price, signal], actuals=numbers, metrics=metrics, strict_metrics=False)
        with self.assertRaisesRegex(ValueError, 'absent.*every model'):
            self.run_models([price, signal], actuals=both, metrics={'absent': MAE('absent')}, strict_metrics=False)
        self.assertEqual(price.calls + signal.calls, [])

        report = self.run_models([price, signal], actuals=both, metrics=metrics, strict_metrics=False)
        self.assertEqual(report.predictions.columns.tolist(),
                         ['model', 'scenario', 'cutoff', 'target_at', 'prediction', 'rank', 'direction'])
        self.assertEqual(report.predictions['rank'].tolist(), [2**63 - 1, 'high'])
        self.assertTrue(pd.isna(report.predictions.loc[1, 'prediction']))
        self.assertEqual(report.metrics.metric.tolist(), ['mae', 'acc'])
        self.assertEqual(report.metrics.value.tolist(), [1, 1])

        facts = Actuals().derive('reference', int, lambda frame, ctx: [2**63 - 1])
        options = dict(dataset=self.dataset, anchor='market.close', scenarios=[self.scenario], actuals=facts,
                       metrics={'rank': Accuracy('rank', 'reference')}, strict_metrics=False)
        for schemas in (None, report.schemas):
            scored = evaluate(report.predictions, schemas=schemas, **options)
            self.assertEqual(scored.model.tolist(), ['price'])
            self.assertEqual(scored.value.tolist(), [1])
        self.assertEqual(len(price.calls + signal.calls), 2)

    def test_evaluate_rejects_partial_columns_missing_steps_and_schema_violations(self):
        model = Model({'prediction': float}, {'prediction': 110})
        scenario = Scenario('two', steps=[
            ForecastStep(self.dates[0], (self.dates[1], self.dates[2])),
            ForecastStep(self.dates[1], (self.dates[3],)),
        ])
        report = run(self.dataset, [model], 'market.close', [scenario])
        original = report.predictions
        options = dict(dataset=self.dataset, anchor='market.close', scenarios=[scenario])
        for frame in (original.iloc[:2], original.drop(index=0),
                      original.assign(prediction=[1, pd.NA, 4]),
                      original.assign(cutoff=self.dates[2])):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate(frame, **options)
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            evaluate(original.assign(extra=1), schemas=report.schemas, **options)
        with self.assertRaisesRegex(ValueError, 'missing schema'):
            evaluate(original, schemas={}, **options)
        self.assertEqual(len(model.calls), 2)

    def test_brier_direct_call_accepts_boolean_dtype_and_rejects_nonbinary_actuals(self):
        evaluation = Evaluation(
            model='test', anchor='market.close', scenario=self.scenario,
            predictions_schema={'prob_up': float}, actuals_schema={'is_up': bool}, dataset=self.dataset,
            _predictions=pd.DataFrame({'prob_up': [0.75, 0.125]}),
            _actuals=pd.DataFrame({'is_up': pd.Series([True, False], dtype=bool)}), _requests=(),
        )
        metric = BrierScore()
        self.assertAlmostEqual(metric(evaluation), 0.0390625)
        nonbinary = replace(evaluation, actuals_schema={'is_up': int}, _actuals=pd.DataFrame({'is_up': [2, 0]}))
        with self.assertRaisesRegex(ValueError, 'is_up.*binary'):
            metric(nonbinary)

    def test_brier_pinball_and_custom_validation(self):
        values = {'prediction': 109, 'prob_up': 0.75, 'low': 102, 'high': 112}
        model = Model(dict.fromkeys(values, float), values)
        builder = (Actuals().column('market.close', name='actual')
                   .derive('is_up', bool, lambda frame, ctx: frame.actual > ctx.cutoff_row.close))
        calls = []

        class Custom:
            def validate(self, pred_schema, actual_schema):
                calls.append((pred_schema, actual_schema))
                if 'prob_up' not in pred_schema:
                    raise ValueError('missing prob_up')

            def __call__(self, evaluation):
                self_step = next(evaluation.steps())
                assert self_step.realized.close.tolist() == [92, 110]
                return len(self_step.history.fields)

        report = self.run_models([model], actuals=builder, metrics={
            'mae': MAE(), 'mse': MSE(), 'prob': BrierScore(),
            'pinball': PinballLoss({0.1: 'low', 0.9: 'high'}), 'custom': Custom(),
        })
        np.testing.assert_allclose(report.metrics.value.tolist(), [1, 1, 0.0625, 0.5, 1])
        self.assertEqual(calls, [(report.schemas['test'], builder.schema)])
        with self.assertRaisesRegex(ValueError, 'prob.*binary'):
            self.run_models([model], actuals=Actuals().derive('is_up', int, lambda *_: [2]),
                            metrics={'prob': BrierScore()})
        self.assertEqual(len(model.calls), 1)
        for levels in ({}, {True: 'low'}, {np.nan: 'low'}, {1.0: 'low'}, {'0.5': 'low'}):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                PinballLoss(levels)
