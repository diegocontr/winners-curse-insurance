"""Models derived from saved runs: compositions (frequency x severity) and recalibrations."""

from __future__ import annotations

import pandas as pd
from sklearn.isotonic import IsotonicRegression


def composed_prediction(catalog, frequency_model, severity_model, coverage, training_set) -> pd.Series:
    """Pure premium per policy of a coverage or combination: frequency x severity, summed over its coverages.

    The product uses the unscaled predictions of both models. A coverage the policy did not select contributes 0.
    Needs completed runs of both models on each coverage.
    """
    total = 0.0
    for name in catalog.coverages_of(coverage):
        frequency = catalog.prediction(frequency_model, name, training_set, raw=True)
        severity = catalog.prediction(severity_model, name, training_set, raw=True)
        total = total + frequency * severity * catalog.selected(name)
    return total.rename("prediction")


def isotonic_recalibration(base: pd.Series, x, y, w) -> tuple[pd.Series, dict]:
    """Weighted isotonic regression of the target `y` on the prediction `x`, applied to the predictions `base`.

    The fit is non-decreasing (it keeps the ranking of the base model, up to ties within a step), non-negative, and
    constant beyond the fitted range. Returns the recalibrated `base` and the fit: `n_knots`.
    """
    isotonic = IsotonicRegression(y_min=0.0, out_of_bounds="clip").fit(x, y, sample_weight=w)
    prediction = pd.Series(isotonic.predict(base.to_numpy()), index=base.index, name="prediction")
    return prediction, {"n_knots": len(isotonic.X_thresholds_)}


RECALIBRATIONS = {"isotonic": isotonic_recalibration}


def recalibrated_prediction(
    catalog,
    base_model,
    coverage,
    training_set,
    caps=None,
    method="isotonic",
    train_on="calibration",
    floor_quantile=0.02,
    floor_positive=False,
) -> tuple[pd.Series, dict]:
    """Recalibration of a pure premium model: regression of the target on its prediction.

    `method` is a key of `RECALIBRATIONS` (for now only `isotonic`). The recalibration is fitted on the `train_on`
    partition of `training_set`, on the same target as `catalog.table(caps=caps)`, and applied to every policy. The
    prediction is floored at its `floor_quantile` quantile over the fitted rows (so it is never 0). With
    `floor_positive`, a single coverage (not a combination) is then floored again at the `floor_quantile` quantile
    of the positive floored predictions over the fitted rows.
    The input is the unscaled prediction of the base run.
    Returns the prediction and the fit: the parameters of the method and the `floor`.
    """
    if method not in RECALIBRATIONS:
        raise ValueError(f"Unknown recalibration method {method!r}; available: {sorted(RECALIBRATIONS)}.")
    base = catalog.prediction(base_model, coverage, training_set, raw=True)
    fit = catalog.table(
        task="pure_premium", coverage=coverage, training_set=training_set, partition=train_on, caps=caps
    )
    x, y, w = fit["row_id"].map(base).to_numpy(), fit["target"].to_numpy(), fit["weight"].to_numpy()
    prediction, parameters = RECALIBRATIONS[method](base, x, y, w)
    floor = float(prediction.reindex(fit["row_id"]).quantile(floor_quantile))
    prediction = prediction.clip(lower=floor)
    if floor_positive and coverage in catalog.coverages:
        rates = prediction.reindex(fit["row_id"])
        floor = float(rates[rates > 0].quantile(floor_quantile))
        prediction = prediction.clip(lower=floor)
    return prediction, {**parameters, "floor": floor}
