"""Metrics of saved runs on one partition, for several models and training sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from riskcompare.preprocessing import target_caps
from riskcompare.training.metrics import DEVIANCES, gini


def calibration_ratio(y, y_pred, w):
    """Observed over predicted total."""
    return float(np.sum(np.asarray(y) * np.asarray(w)) / np.sum(np.asarray(y_pred) * np.asarray(w)))


# name -> (task it applies to, or None for every task; function(y, y_pred, w))
METRICS = {
    **{name: (task, function) for task, (name, function) in DEVIANCES.items()},
    "gini": (None, gini),
    "calibration_ratio": (None, calibration_ratio),
}
DEFAULT_METRICS = {
    "frequency": ["deviance"],
    "severity": ["deviance"],
    "pure_premium": ["deviance", "gini"],
}


@dataclass(frozen=True)
class ScoresResult:
    """Scores of models on one partition: one row per model, training set, run coverage, evaluated coverage and metric."""

    task: str
    evaluation_set: str
    table: pd.DataFrame

    def get_table(self) -> pd.DataFrame:
        """Long table: model, training_set, trained_on, coverage, metric, value."""
        return self.table.copy()

    def summary(self, by=None) -> pd.DataFrame:
        """One row per `by` group and one column per metric, averaged over the other columns (the training sets).

        `by` defaults to the model, plus `trained_on` and `coverage` when they take several values.
        """
        if by is None:
            by = ["model"] + [column for column in ("trained_on", "coverage") if self.table[column].nunique() > 1]
        by = [by] if isinstance(by, str) else list(by)
        return self.table.pivot_table(index=by, columns="metric", values="value", aggfunc="mean", sort=False)


def compute_scores(
    models,
    *,
    catalog,
    training_set,
    coverage: str | None = None,
    trained_on: str | None = None,
    set: str = "test",
    metrics=None,
    predictions: str = "scaled",
    target: str | None = None,
) -> ScoresResult:
    """Score saved runs of models of one task (frequency, severity or pure premium) on a partition.

    `models` are trained models, compositions or recalibrated models, all with the same task. `training_set` is a
    training set name, a list, or a `training_set_groups` name of the YAML. `set` is a partition (`calibration`, `test`...).

    `trained_on` is the coverage of the run that gives the prediction and `coverage` the coverage (or combination)
    of the target. By default every saved run of a model is scored on its own coverage; give `coverage` to score it
    on another one (a severity or frequency target needs a coverage, not a combination).

    `metrics` is a list of built-in names (`deviance`, `poisson_deviance`, `gamma_deviance`, `tweedie_deviance`, `gini`,
    `calibration_ratio`) and `(label, function)` pairs, where `function(y, y_pred, w)` gets the target, prediction and
    weight arrays like `gini` does. `deviance` is the one of the task (Poisson, Gamma or Tweedie 1.5). The default is
    `deviance`, plus `gini` for pure premium. A severity score only uses the claims.

    `predictions` is `scaled` (the saved prediction) or `raw` (the unscaled one). `target` is `raw` (unclipped claims),
    `clipped` (claims capped at the training caps of the profile) or None, which follows the profile's `clip_test`.
    The configuration is the one of `catalog`.
    """

    config = catalog.config
    if predictions not in ("scaled", "raw"):
        raise ValueError(f"predictions must be 'scaled' or 'raw', got {predictions!r}")
    if target not in (None, "raw", "clipped"):
        raise ValueError(f"target must be 'raw', 'clipped' or None, got {target!r}")

    models = [models] if isinstance(models, str) else list(models)
    tasks = sorted({config.task_of(model) for model in models})
    if len(tasks) != 1:
        raise ValueError(f"Score models of one task at a time, got {tasks}")
    task = tasks[0]

    functions = []
    for metric in DEFAULT_METRICS[task] if metrics is None else metrics:
        if isinstance(metric, str):
            if metric == "deviance":
                functions.append((metric, DEVIANCES[task][1]))
                continue
            if metric not in METRICS:
                raise ValueError(
                    f"Unknown metric {metric!r}, choose from {['deviance', *METRICS]} or give a (label, function) pair"
                )
            metric_task, function = METRICS[metric]
            if metric_task not in (None, task):
                raise ValueError(f"{metric} is a {metric_task} metric, the models are {task}")
            functions.append((metric, function))
        else:
            functions.append(tuple(metric))

    groups = config.split.get("training_set_groups", {})
    names = [training_set] if isinstance(training_set, str) else list(training_set)
    training_sets = [ts for name in names for ts in groups.get(name, (name,))]

    runs = catalog.runs
    rows = []
    for model in models:
        clip = config.clip_profile(model).target_clip
        for ts in training_sets:
            caps = None
            if target == "clipped" or (target is None and clip is not None and clip.clip_test):
                caps = target_caps(config, catalog, model_name=model, training_set=ts)
                if caps is None:
                    raise ValueError(f"{model}: its preprocessing profile has no target_clip")
            if trained_on is not None:
                run_coverages = [trained_on]
            else:
                run_coverages = runs.loc[
                    (runs["model_name"] == model) & (runs["training_set"] == ts), "coverage"
                ].tolist()
                if not run_coverages:
                    raise KeyError(f"No completed run of {model!r} on training set {ts!r}")
            for run_coverage in run_coverages:
                evaluated = coverage or run_coverage
                table = catalog.table(task=task, coverage=evaluated, training_set=ts, partition=set, caps=caps)
                if table.empty:
                    raise ValueError(
                        f"No {task} rows of coverage {evaluated!r} in partition {set!r} of training set {ts!r}"
                    )
                saved = catalog.prediction(model, run_coverage, ts, raw=predictions == "raw")
                y, y_pred, w = (
                    table["target"].to_numpy(dtype=float),
                    table["row_id"].map(saved).to_numpy(dtype=float),
                    table["weight"].to_numpy(dtype=float),
                )
                for label, function in functions:
                    rows.append(
                        {
                            "model": model,
                            "training_set": ts,
                            "trained_on": run_coverage,
                            "coverage": evaluated,
                            "metric": label,
                            "value": float(function(y, y_pred, w)),
                        }
                    )
    return ScoresResult(task=task, evaluation_set=set, table=pd.DataFrame(rows))
