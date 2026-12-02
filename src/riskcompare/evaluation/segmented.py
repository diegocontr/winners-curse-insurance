"""Weighted model results by selected variables."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from pandas.api.types import is_numeric_dtype

from riskcompare.training.metrics import evaluation_table


@dataclass(frozen=True)
class SegmentedAnalysisResult:
    """Weighted prediction and observation tables by variable."""

    model_name: str
    evaluation_set: str
    tables: dict[str, pd.DataFrame]

    def get_table(self, variable: str | None = None) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Return one variable table, or all tables when several were requested."""

        if variable is not None:
            return self.tables[variable].copy()
        if len(self.tables) == 1:
            return next(iter(self.tables.values())).copy()
        return {name: table.copy() for name, table in self.tables.items()}

    def plot(self, variable: str | None = None):
        """Plot averages plus ratios and segment weight for `variable`, or for each variable."""

        tables = self.tables if variable is None else {variable: self.tables[variable]}
        figure, axes = plt.subplots(len(tables), 2, figsize=(12, 4 * len(tables)), squeeze=False)
        for (average_axis, ratio_axis), (variable, table) in zip(axes, tables.items(), strict=True):
            bins = table[variable].astype(str)
            average_axis.plot(bins, table["predicted_average"], marker="o", label="predicted")
            average_axis.plot(bins, table["observed_average"], marker="o", label="observed")
            average_axis.set(title=f"{variable}: averages", xlabel=variable, ylabel="Weighted average")
            average_axis.tick_params(axis="x", rotation=45)
            average_axis.legend()

            weight_axis = ratio_axis.twinx()
            weight_bars = weight_axis.bar(bins, table["weight"], alpha=0.3, color="tab:gray", label="weight")
            (ratio_line,) = ratio_axis.plot(
                bins,
                table["observed_to_predicted"],
                marker="o",
                color="tab:blue",
                label="observed / predicted",
            )
            ratio_axis.axhline(1, color="black", linestyle="--")
            ratio_axis.set(title=f"{variable}: observed / predicted", xlabel=variable, ylabel="Ratio")
            weight_axis.set_ylabel("Weight")
            ratio_axis.tick_params(axis="x", rotation=45)
            ratio_axis.legend([ratio_line, weight_bars], [ratio_line.get_label(), weight_bars.get_label()])
        figure.tight_layout()
        return axes


def _variable_groups(values: pd.Series, n_bins: int) -> pd.Series:
    """Keep categorical levels and quantile-bin numeric variables with many values."""

    if is_numeric_dtype(values) and values.nunique() > n_bins:
        return pd.qcut(values, q=n_bins, duplicates="drop")
    return values


def segmented_analysis(
    model_name: str,
    *,
    catalog,
    training_set: str,
    coverage: str,
    n_bins: int = 10,
    variables: list[str] | None = None,
    set: str = "test",
) -> SegmentedAnalysisResult:
    """Compare weighted predicted and observed averages by variable, for a saved run.

    `model_name` is a trained model or a composition. `set` is a partition: `train`, `unused`, `calibration` or `test`.
    Without `variables`, the feature set of the model (of both parts for a composition) is used.
    The configuration is the one of `catalog`.
    """

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    config = catalog.config
    if variables is None:
        variables = list(config.feature_set_of(model_name))
    if not variables:
        raise ValueError("At least one variable is required.")
    if missing := [variable for variable in variables if variable not in catalog.policies.columns]:
        raise ValueError(f"Unknown segmentation variables: {missing}.")

    table = evaluation_table(
        config, catalog, model_name=model_name, training_set=training_set, coverage=coverage, columns=variables
    )
    evaluation = table[table["partition"] == set].copy()
    if evaluation.empty:
        raise ValueError(f"No {set!r} rows are available for {model_name!r}.")

    evaluation["weighted_prediction"] = evaluation["prediction"] * evaluation["weight"]
    evaluation["weighted_observed"] = evaluation["target"] * evaluation["weight"]
    tables = {}
    for variable in variables:
        groups = _variable_groups(evaluation[variable], n_bins)
        group_column = "__segment_group"
        result = (
            evaluation.assign(**{group_column: groups})
            .groupby(group_column, sort=True, observed=True)
            .agg(
                rows=("prediction", "size"),
                weight=("weight", "sum"),
                weighted_prediction=("weighted_prediction", "sum"),
                weighted_observed=("weighted_observed", "sum"),
            )
            .reset_index()
            .rename(columns={group_column: variable})
        )
        result["predicted_average"] = result.pop("weighted_prediction") / result["weight"]
        result["observed_average"] = result.pop("weighted_observed") / result["weight"]
        result["observed_to_predicted"] = result["observed_average"] / result["predicted_average"]
        if not is_numeric_dtype(evaluation[variable]):
            result = result.sort_values("observed_average", kind="stable").reset_index(drop=True)
        tables[variable] = result

    return SegmentedAnalysisResult(model_name=model_name, evaluation_set=set, tables=tables)
