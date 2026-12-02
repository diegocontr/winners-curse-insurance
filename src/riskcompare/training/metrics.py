"""Metrics of the predictions of one model run."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance

from riskcompare.config import Config
from riskcompare.preprocessing import target_caps


def _floor(prediction):
    return np.clip(prediction, 1e-12, None)


# The deviance of each task: task -> (name, function(y, y_pred, w)). Used by the run metrics and `compute_scores`.
DEVIANCES = {
    "frequency": ("poisson_deviance", lambda y, p, w: mean_poisson_deviance(y, _floor(p), sample_weight=w)),
    "severity": ("gamma_deviance", lambda y, p, w: mean_gamma_deviance(y, _floor(p), sample_weight=w)),
    "pure_premium": (
        "tweedie_deviance",
        lambda y, p, w: mean_tweedie_deviance(y, _floor(p), power=1.5, sample_weight=w),
    ),
}


def gini(y: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series, w: np.ndarray | pd.Series | None = None) -> float:
    """Ordered Gini of `y` ranked by `y_pred`, using weighted midranks for ties."""

    y = np.asarray(y)
    y_pred = np.asarray(y_pred)
    w = np.ones_like(y) if w is None else np.asarray(w)

    groups = pd.DataFrame({"score": y_pred, "w": w, "wy": w * y})
    groups = groups.groupby("score", sort=True)[["w", "wy"]].sum()
    rank = (groups.w.cumsum() - groups.w / 2) / groups.w.sum()
    return float((groups.wy * (2 * rank - 1)).sum() / groups.wy.sum())


def evaluation_table(
    config: Config,
    catalog,
    *,
    model_name: str,
    training_set: str,
    coverage: str,
    predictions: pd.DataFrame | None = None,
    columns=(),
) -> pd.DataFrame:
    """Catalog table of the task (`target`, `weight`) with the `prediction` and `partition` of every row.

    `model_name` may be a trained model or a composition. Predictions come from `predictions` (indexed by `row_id`)
    or, when omitted, from the saved run. The target uses the raw claims, except when the profile of the model
    sets `target_clip.clip_test`: it is then clipped at the caps of the training set.
    """

    clip = config.clip_profile(model_name).target_clip
    caps = (
        target_caps(config, catalog, model_name=model_name, training_set=training_set)
        if clip and clip.clip_test
        else None
    )
    table = catalog.table(
        models=() if predictions is not None else [model_name],
        task=config.task_of(model_name),
        coverage=coverage,
        training_set=training_set,
        columns=columns,
        caps=caps,
    )
    if predictions is None:
        table = table.rename(columns={model_name: "prediction"})
    else:
        table["prediction"] = table["row_id"].map(predictions["prediction"]).to_numpy()
    table["partition"] = table["row_id"].map(catalog.partition(training_set)).to_numpy()
    return table


def evaluate_predictions(
    config: Config,
    catalog,
    predictions: pd.DataFrame,
    *,
    model_name: str,
    training_set: str,
    coverage: str,
) -> pd.DataFrame:
    """Evaluate the predictions of one run on every partition (`train`, `unused`, `calibration`, `test`).

    The table is `evaluation_table`. The output is deliberately tabular so that a run recorder can persist it unchanged.
    """

    task = config.task_of(model_name)
    table = evaluation_table(
        config, catalog, model_name=model_name, training_set=training_set, coverage=coverage, predictions=predictions
    )
    if not np.isfinite(table[["target", "weight", "prediction"]].to_numpy()).all():
        raise ValueError("Targets, weights and predictions must be finite.")
    metric_name, deviance = DEVIANCES[task]

    rows: list[dict[str, float | int | str]] = []
    for partition, frame in table.groupby("partition", sort=True):
        target = frame["target"].to_numpy(dtype=float)
        prediction = np.clip(frame["prediction"].to_numpy(dtype=float), 1e-12, None)
        weight = frame["weight"].to_numpy(dtype=float)
        observed = float(np.sum(target * weight))
        predicted = float(np.sum(prediction * weight))
        rows.append(
            {
                "partition": partition,
                "rows": len(frame),
                "sample_weight_total": float(weight.sum()),
                metric_name: float(deviance(target, prediction, weight)),
                "observed_total": observed,
                "predicted_total": predicted,
                "calibration_ratio": observed / predicted if predicted else np.nan,
                "gini": float(gini(target, prediction, weight)),
            }
        )
    return pd.DataFrame(rows)
