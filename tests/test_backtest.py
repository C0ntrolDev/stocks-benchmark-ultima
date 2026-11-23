from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any
from unittest import TestCase

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from forecast_benchmark import Dataset, ForecastRequest, Report, evaluate, mae, mse, run


MONDAY, TUESDAY, WEDNESDAY, THURSDAY = pd.date_range("2025-02-03", periods=4)
TARGETS = ("market.close", "market.volume")


class Model:
    def __init__(
        self,
        name: str = "stub",
        transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    ) -> None:
        self.name = name
        self.calls: list[tuple[Mapping[str, pd.DataFrame], ForecastRequest]] = []
        self.transform = transform

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest
    ) -> pd.DataFrame:
        self.calls.append((history, request))
        monday = request.cutoff == MONDAY
        response = pd.DataFrame(
            {
                "market.volume": 290_000 if monday else 302_000,
                "target_at": request.forecast_dates[::-1],
                "market.close": 103 if monday else 106,
            }
        )
        if self.transform:
            return self.transform(response)
        return response


class BacktestTest(TestCase):
    def setUp(self) -> None:
        self.market = pd.DataFrame(
            {
                "close_at": [THURSDAY, MONDAY, WEDNESDAY, TUESDAY],
                "close": [109, 101, 105, 102],
                "volume": [360_000, 200_000, 300_000, 220_000],
            }
        )
        self.news = pd.DataFrame(
            {
                "published_at": [
                    TUESDAY,
                    MONDAY,
                    MONDAY + timedelta(hours=1),
                    MONDAY - timedelta(days=1),
                ],
                "headline": ["next day", "on time", "after close", "lower boundary"],
            }
        )
        self.model = Model()
        self.options: dict[str, Any] = {
            "dataset": self.dataset(),
            "models": [self.model],
            "targets": TARGETS,
            "forecasts": {TUESDAY: [WEDNESDAY], MONDAY: [WEDNESDAY]},
            "history_window": timedelta(days=2),
            "history_windows": {"news": pd.Timedelta(days=1)},
        }

    def dataset(
        self, market: pd.DataFrame | None = None, news: pd.DataFrame | None = None
    ) -> Dataset:
        return Dataset(
            {
                "market": self.market if market is None else market,
                "news": self.news if news is None else news,
            },
            {"market": "close_at", "news": "published_at"},
        )

    def backtest(self, **overrides: Any) -> Report:
        return run(**(self.options | overrides))

    def test_window_and_request_are_shared_and_scoring_keeps_both_cutoffs(self) -> None:
        other = Model("other")
        report = self.backtest(models=[self.model, other])
        (tuesday, first), (monday, second) = self.model.calls
        for (history, request), (other_history, other_request) in zip(
            self.model.calls, other.calls
        ):
            self.assertIs(history, other_history)
            self.assertIs(request, other_request)
            self.assertEqual(request.forecast_dates, (WEDNESDAY,))
            self.assertEqual(request.targets, TARGETS)
        self.assertEqual((first.cutoff, second.cutoff), (TUESDAY, MONDAY))
        self.assertEqual(list(tuesday["market"]["close"]), [101, 102])
        self.assertEqual(list(monday["market"]["close"]), [101])
        self.assertEqual(list(tuesday["news"]["headline"]), ["after close", "next day"])
        self.assertEqual(list(monday["news"]["headline"]), ["on time"])

        self.assertEqual(
            list(report.predictions.columns),
            ["model", "cutoff", "target_at", "target", "prediction", "actual"],
        )
        self.assertEqual(len(report.predictions), 8)
        metrics = report.metrics.loc[report.metrics["model"] == "stub"]
        self.assertEqual(metrics["value"].tolist(), [1.5, 6000])
        self.assertEqual(metrics["n_scored"].tolist(), [2, 2])
        self.assertEqual(metrics["metric"].tolist(), ["mae", "mae"])

    def test_labels_and_chronological_metric_inputs(self) -> None:
        def by_date(response: pd.DataFrame) -> pd.DataFrame:
            response["market.close"] = response["target_at"].map({WEDNESDAY: 100, THURSDAY: 110})
            return response

        calls: list[tuple[list[float], list[float]]] = []

        def metric(actual: NDArray[np.float64], predicted: NDArray[np.float64]) -> float:
            self.assertEqual(actual.ndim, 1)
            self.assertEqual(predicted.ndim, 1)
            calls.append((actual.tolist(), predicted.tolist()))
            return float(predicted[0] - actual[0])

        report = self.backtest(
            forecasts={TUESDAY: [THURSDAY, WEDNESDAY], MONDAY: [THURSDAY, WEDNESDAY]},
            models=[Model(transform=by_date)],
            metrics={"first_error": metric},
        )
        self.assertEqual(calls, [
            ([105, 109, 105, 109], [100, 110, 100, 110]),
            ([300_000, 360_000, 300_000, 360_000], [290_000, 290_000, 302_000, 302_000]),
        ])
        self.assertEqual(list(report.metrics["value"]), [-5, -10_000])
        self.assertEqual(list(evaluate(report.predictions)["value"]), [3, 35_000])

    def test_can_score_mae_and_mse_together(self) -> None:
        metrics = {"mae": mae, "mse": mse}
        report = self.backtest(metrics=metrics)

        self.assertEqual(report.metrics["metric"].tolist(), ["mae", "mse", "mae", "mse"])
        self.assertEqual(report.metrics["value"].tolist(), [1.5, 2.5, 6_000, 52_000_000])
        pd.testing.assert_frame_equal(report.metrics, evaluate(report.predictions, metrics))

    def test_one_target_uses_same_named_response_contract(self) -> None:
        model = Model(transform=lambda response: response.drop(columns="market.volume"))
        report = self.backtest(
            targets=["market.close"], forecasts={MONDAY: [WEDNESDAY]}, models=[model]
        )
        history, request = model.calls[0]
        self.assertEqual(request.targets, ("market.close",))
        self.assertEqual(request.forecast_dates, (WEDNESDAY,))
        self.assertEqual(list(history["market"]["close"]), [101])
        self.assertEqual(list(report.predictions["prediction"]), [103])
        self.assertEqual(list(report.predictions["actual"]), [105])
        self.assertEqual(list(report.metrics["value"]), [2])

    def test_empty_history_preserves_schema(self) -> None:
        cutoff = MONDAY - timedelta(days=5)
        history = self.options["dataset"].slice(cutoff, timedelta(days=2))
        for name, frame in (("market", self.market), ("news", self.news)):
            pd.testing.assert_frame_equal(history[name], frame.iloc[:0])

    def test_all_requests_and_actuals_are_checked_before_any_prediction(self) -> None:
        for overrides in (
            {"targets": ["market.close", "market.close"]},
            {"targets": ["market.unknown"]},
            {"forecasts": {MONDAY: [WEDNESDAY], TUESDAY: []}},
            {"forecasts": {MONDAY: [WEDNESDAY, WEDNESDAY]}},
            {"forecasts": {MONDAY: [MONDAY]}},
            {"forecasts": {MONDAY: [WEDNESDAY], TUESDAY: [THURSDAY + timedelta(days=1)]}},
            {"history_window": timedelta(0)},
            {"history_windows": {"unknown": timedelta(1)}},
            {"models": [self.model, Model()]},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.backtest(**overrides)
            self.assertEqual(self.model.calls, [])

        market = pd.concat([self.market, self.market.iloc[[2]]])
        with self.assertRaisesRegex(ValueError, r"market\.close.*2025-02-05.*ambiguous"):
            self.backtest(dataset=self.dataset(market=market))
        market = self.market.assign(close=[109, 101, float("nan"), 102])
        with self.assertRaisesRegex(ValueError, r"market\.close.*2025-02-05.*finite"):
            self.backtest(dataset=self.dataset(market=market))
        self.assertEqual(self.model.calls, [])

    def test_bad_model_answers_identify_model_and_cutoff(self) -> None:
        transforms: tuple[Callable[[pd.DataFrame], pd.DataFrame], ...] = (
            lambda frame: frame.drop(columns="market.close"),
            lambda frame: frame.assign(extra=1),
            lambda frame: pd.concat([frame, frame[["market.close"]]], axis=1),
            lambda frame: frame.iloc[:0],
            lambda frame: pd.concat([frame, frame]),
            lambda frame: frame.assign(target_at=THURSDAY),
            lambda frame: frame.assign(**{"market.close": "106"}),
            lambda frame: frame.assign(**{"market.close": float("inf")}),
            lambda frame: frame.assign(**{"market.close": float("nan")}),
        )
        for transform in transforms:
            with self.subTest(transform=transform):
                model = Model("broken", transform=transform)
                with self.assertRaisesRegex(ValueError, "broken.*2025-02-04"):
                    self.backtest(models=[model, self.model])
                self.assertEqual(self.model.calls, [])

    def test_aware_timestamps_are_matched_by_instant(self) -> None:
        market = self.market.assign(close_at=self.market["close_at"].dt.tz_localize("UTC"))
        dataset = Dataset({"market": market}, {"market": "close_at"})
        cutoff = MONDAY.tz_localize("UTC").tz_convert("Asia/Tokyo")
        target_at = WEDNESDAY.tz_localize("UTC").tz_convert("Asia/Tokyo")
        model = Model(transform=lambda frame: frame.assign(
            target_at=pd.to_datetime(frame["target_at"], utc=True)
        ))
        report = self.backtest(
            dataset=dataset, forecasts={cutoff: [target_at]}, models=[model], history_windows=None
        )
        self.assertEqual(set(report.predictions["actual"]), {105, 300_000})
        with self.assertRaisesRegex(ValueError, "time zone"):
            self.backtest(dataset=dataset, models=[model], history_windows=None)
        self.assertEqual(len(model.calls), 1)
