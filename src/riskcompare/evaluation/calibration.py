"""Weighted calibration analysis."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from riskcompare.training.metrics import evaluation_table


@dataclass(frozen=True)
class CalibrationResult:
    """Calibration table and plot for one run and evaluation partition."""

    model_name: str
    evaluation_set: str
    table: pd.DataFrame

    def get_table(self) -> pd.DataFrame:
        """Return one weighted row per prediction bin."""

        return self.table.copy()

    def plot(self):
        """Plot observed versus predicted averages for the prediction bins."""

        _, axis = plt.subplots(figsize=(7, 5))
        axis.plot(
            self.table["predicted_average"],
            self.table["observed_average"],
            marker="o",
            label="prediction bins",
        )
        maximum = self.table[["predicted_average", "observed_average"]].to_numpy().max()
        axis.plot([0, maximum], [0, maximum], "k--", label="perfect calibration")
        axis.set(
            xlabel="Weighted predicted average",
            ylabel="Weighted observed average",
            title=f"Calibration: {self.model_name} ({self.evaluation_set})",
        )
        axis.legend()
        return axis


def _prediction_bins(prediction: pd.Series, n_bins: int) -> pd.Series:
    """Quantile bins of the prediction; a constant prediction (no distinct quantiles) is one bin."""

    return pd.qcut(prediction, q=n_bins, labels=False, duplicates="drop").fillna(0).astype(int)


def compute_calibration(
    model_name: str,
    *,
    catalog,
    training_set: str,
    coverage: str,
    n_bins: int = 10,
    set: str = "test",
) -> CalibrationResult:
    """Compare weighted observed and predicted averages by prediction bin, for a saved run.

    `model_name` is a trained model or a composition. `set` is a partition: `train`, `unused`, `calibration` or `test`.
    The configuration is the one of `catalog`.
    """

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    table = evaluation_table(
        catalog.config, catalog, model_name=model_name, training_set=training_set, coverage=coverage
    )
    evaluation = table[table["partition"] == set].copy()
    if evaluation.empty:
        raise ValueError(f"The saved run has no {set!r} rows.")
    if evaluation["prediction"].isna().any():
        raise ValueError(f"{model_name}: some {set!r} rows have no prediction.")

    evaluation["calibration_bin"] = _prediction_bins(evaluation["prediction"], n_bins)
    evaluation["weighted_prediction"] = evaluation["prediction"] * evaluation["weight"]
    evaluation["weighted_observed"] = evaluation["target"] * evaluation["weight"]
    result = (
        evaluation.groupby("calibration_bin", sort=True, observed=True)
        .agg(
            rows=("prediction", "size"),
            weight=("weight", "sum"),
            prediction_min=("prediction", "min"),
            prediction_max=("prediction", "max"),
            weighted_prediction=("weighted_prediction", "sum"),
            weighted_observed=("weighted_observed", "sum"),
        )
        .reset_index()
    )
    result["predicted_average"] = result.pop("weighted_prediction") / result["weight"]
    result["observed_average"] = result.pop("weighted_observed") / result["weight"]
    result["calibration_ratio"] = result["observed_average"] / result["predicted_average"]

    return CalibrationResult(model_name=model_name, evaluation_set=set, table=result)
