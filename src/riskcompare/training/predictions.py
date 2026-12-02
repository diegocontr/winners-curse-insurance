"""Predictions of fitted estimators for every prepared row."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riskcompare.config import Config
from riskcompare.preprocessing import load_profile_features
from riskcompare.training.metrics import evaluation_table


def predict_all_rows(config: Config, model, *, model_name: str) -> pd.DataFrame:
    """Predict every row of the model's profile, indexed by `row_id` with one `prediction` column.

    Partitions are not stored: the catalog derives them from `split_number` and the training set.
    """

    model_config = config.model(model_name)
    features = load_profile_features(
        config, profile_name=model_config.preprocessing, feature_set_name=model_config.feature_set
    )
    prediction = np.asarray(model.predict(features), dtype=float)
    if prediction.ndim != 1 or len(prediction) != len(features):
        raise ValueError("The model returned an invalid prediction shape.")
    if not np.isfinite(prediction).all():
        raise ValueError("The model returned non-finite predictions.")
    return pd.DataFrame({"prediction": np.clip(prediction, a_min=0.0, a_max=None)}, index=features.index)


def match_weighted_means(
    config: Config, catalog, predictions: pd.DataFrame, *, model_name: str, training_set: str, coverage: str
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Rescale the predictions of each partition so that their weighted mean equals the weighted mean of the target.

    The target and weights are those of `evaluation_table` (the same rows that the metrics use), and the factor of a
    partition applies to every policy of that partition. Not standard ML practice: it removes level bias from an
    analysis. Returns the rescaled predictions and the factor of each partition; the run keeps the unscaled
    predictions and these factors (`scale_factors` in its manifest), and the catalog applies them on read.
    """

    table = evaluation_table(
        config, catalog, model_name=model_name, training_set=training_set, coverage=coverage, predictions=predictions
    )
    totals = (
        pd.DataFrame(
            {"observed": table["target"] * table["weight"], "predicted": table["prediction"] * table["weight"]}
        )
        .groupby(table["partition"])
        .sum()
    )
    if (totals["predicted"] <= 0).any():
        raise ValueError(
            f"{model_name}: a partition has a zero predicted total, so its weighted mean cannot be matched."
        )
    factor = totals["observed"] / totals["predicted"]
    row_factor = catalog.partition(training_set).reindex(predictions.index).map(factor)
    if row_factor.isna().any():
        raise ValueError(f"{model_name}: some rows belong to a partition without a scale factor.")
    return pd.DataFrame({"prediction": predictions["prediction"] * row_factor}, index=predictions.index), factor.astype(
        float
    ).to_dict()
