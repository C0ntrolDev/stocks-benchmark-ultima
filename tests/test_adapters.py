from datetime import timedelta
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from forecast_benchmark import Dataset, run
from forecast_benchmark.adapters import (
    AuroraAdapter,
    Chronos2Adapter,
    LastValueAdapter,
    LinearTrendAdapter,
)


class AdapterTest(TestCase):
    def setUp(self) -> None:
        self.calendar = tuple(pd.date_range("2025-02-03", periods=3))
        monday, tuesday, wednesday = self.calendar
        market = pd.DataFrame(
            {
                "close_at": [wednesday, monday, tuesday],
                "close": [105, 100, 102],
                "volume": [300_000, 200_000, 220_000],
            }
        )
        news = pd.DataFrame(
            {"published_at": [tuesday, monday], "headline": ["Tuesday title", "Monday title"]}
        )
        self.time_columns = {"market": "close_at", "news": "published_at"}
        self.dataset = Dataset({"market": market, "news": news}, self.time_columns)
        self.forecasts = {monday: [wednesday]}
        self.history_window = timedelta(days=3)

    def test_last_value_supports_two_targets(self) -> None:
        report = run(
            self.dataset, [LastValueAdapter()], ["market.close", "market.volume"],
            self.forecasts, self.history_window,
        )
        self.assertEqual(report.predictions["prediction"].tolist(), [100, 200_000])
        self.assertEqual(report.predictions["actual"].tolist(), [105, 300_000])

    def test_linear_trend_uses_trading_steps_and_fits_each_target(self) -> None:
        calendar = tuple(pd.to_datetime(
            ["2025-01-29", "2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04"]
        ))
        market = pd.DataFrame(
            {
                "close_at": calendar,
                "close": [98, 103, 102, 200, 300],
                "volume": [350, 300, 250, 40, 20],
            }
        )
        adapter = LinearTrendAdapter(time_columns=self.time_columns, calendar=calendar)
        report = run(
            Dataset({"market": market}, {"market": "close_at"}),
            [adapter],
            ["market.close", "market.volume"],
            {calendar[2]: [calendar[4], calendar[3]]},
            self.history_window,
        )

        self.assertEqual(
            report.predictions["target_at"].tolist(),
            [calendar[4], calendar[4], calendar[3], calendar[3]],
        )
        self.assertEqual(report.predictions["prediction"].tolist(), [107, 150, 105, 200])

    def test_linear_trend_with_one_observation_repeats_it(self) -> None:
        adapter = LinearTrendAdapter(time_columns=self.time_columns, calendar=self.calendar)
        report = run(
            self.dataset, [adapter], ["market.close"], self.forecasts, self.history_window,
        )
        self.assertEqual(report.predictions["prediction"].tolist(), [100])

    def test_chronos_uses_second_step_for_wednesday(self) -> None:
        pipeline = Mock()
        pipeline.predict_quantiles.return_value = ([
            np.array([[[102.0], [104.0]]])
        ], None)
        adapter = Chronos2Adapter(
            pipeline, time_columns=self.time_columns, calendar=self.calendar
        )
        report = run(
            self.dataset, [adapter], ["market.close"], self.forecasts, self.history_window,
        )

        args, kwargs = pipeline.predict_quantiles.call_args
        np.testing.assert_array_equal(args[0], np.array([[[100]]]))
        self.assertEqual(kwargs, {"prediction_length": 2, "quantile_levels": [0.5]})
        self.assertEqual(report.predictions["prediction"].tolist(), [104])
        self.assertEqual(report.predictions["target_at"].tolist(), [self.calendar[2]])

    def test_aurora_configurations_share_weights_and_use_only_history(self) -> None:
        model = Mock()
        model.tokenizer.return_value = {
            "input_ids": Mock(), "attention_mask": Mock(), "token_type_ids": Mock()
        }
        model.generate.return_value.detach.return_value.cpu.return_value.numpy.return_value = (
            np.array([[[101.0, 104.0], [103.0, 110.0]]])
        )
        numeric = AuroraAdapter(
            model, time_columns=self.time_columns, calendar=self.calendar,
            name="aurora_numeric", num_samples=2,
        )
        with_headlines = AuroraAdapter(
            model, time_columns=self.time_columns, calendar=self.calendar,
            name="aurora_headlines", headlines=("news", "headline"), num_samples=2,
        )
        with patch("forecast_benchmark.adapters.aurora.import_module") as import_sdk:
            import_sdk.return_value.as_tensor.side_effect = lambda values, *, device: values
            report = run(
                self.dataset, [numeric, with_headlines], ["market.close"], self.forecasts,
                self.history_window,
            )

        model.tokenizer.assert_called_once_with(
            "Monday title", padding="max_length", truncation=True, max_length=125,
            return_tensors="pt",
        )
        numeric_call, headline_call = model.generate.call_args_list
        self.assertEqual(numeric_call.kwargs["max_output_length"], 2)
        self.assertEqual(headline_call.kwargs["max_output_length"], 2)
        np.testing.assert_array_equal(numeric_call.kwargs["inputs"], np.array([[100]]))
        np.testing.assert_array_equal(numeric_call.kwargs["inputs"], headline_call.kwargs["inputs"])
        self.assertNotIn("text_input_ids", numeric_call.kwargs)
        self.assertIn("text_input_ids", headline_call.kwargs)
        self.assertEqual(report.predictions["prediction"].tolist(), [107, 107])
