"""Configured estimator selection and fitting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from glum import GeneralizedLinearRegressor, TweedieDistribution
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor

from riskcompare.config import Config, ModelConfig
from riskcompare.preprocessing import load_model_data
from riskcompare.training.early_stopping import EarlyStoppedCatBoost
from riskcompare.training.statsmodels_glm import StatsmodelsGLMRegressor


EstimatorBuilder = Callable[..., Any]


ESTIMATOR_BUILDERS: dict[str, EstimatorBuilder] = {
    "dummy_regressor": DummyRegressor,
    "glum": GeneralizedLinearRegressor,
    "glm": StatsmodelsGLMRegressor,
    "explainable_boosting_regressor": ExplainableBoostingRegressor,
    "catboost_regressor": CatBoostRegressor,
    "random_forest_regressor": RandomForestRegressor,
}


def build_estimator(
    model_config: ModelConfig,
    *,
    config: Config,
    feature_names: pd.Index,
    categorical_features: list[str],
    contract_ids: pd.Series,
) -> Any:
    """Construct the configured estimator, with its feature types. Every estimator is fitted with
    `fit(X, y, sample_weight=w)`.

    A CatBoost model with `parameters.early_stopping` is an `EarlyStoppedCatBoost`: the mapping accepts
    `validation_fraction` (0.2), `patience` (50), `random_state` (the configured split seed) and
    `refit_full_training` (True); the validation contracts are drawn from the training rows, using `contract_ids`
    (indexed by row_id), and stratified by a positive target for frequency models.
    """

    try:
        estimator_class = ESTIMATOR_BUILDERS[model_config.estimator]
    except KeyError as error:
        available = ", ".join(sorted(ESTIMATOR_BUILDERS))
        raise ValueError(
            f"Unsupported estimator {model_config.estimator!r}. Available estimators: {available}."
        ) from error
    parameters = dict(model_config.parameters)
    early_stopping = parameters.pop("early_stopping", None)
    if early_stopping is not None and model_config.estimator != "catboost_regressor":
        raise ValueError("early_stopping is supported only for catboost_regressor.")
    if model_config.estimator == "glum" and parameters.get("family") == "tweedie":
        parameters["family"] = TweedieDistribution(parameters.pop("power"))
    if model_config.estimator == "explainable_boosting_regressor":
        parameters["feature_names"] = list(feature_names)
        parameters["feature_types"] = [
            "nominal" if feature_name in categorical_features else "continuous" for feature_name in feature_names
        ]
    if model_config.estimator == "catboost_regressor":
        parameters["cat_features"] = categorical_features
        if early_stopping is not None:
            return EarlyStoppedCatBoost(
                contract_ids,
                validation_fraction=early_stopping.get("validation_fraction", 0.2),
                patience=early_stopping.get("patience", 50),
                random_state=early_stopping.get("random_state", config.split["assignment"]["seed"]),
                refit_full_training=early_stopping.get("refit_full_training", True),
                stratify_positive=model_config.task == "frequency",
                **parameters,
            )
    return estimator_class(**parameters)


def _categorical_features(config: Config, model_config: ModelConfig, features: pd.DataFrame) -> list[str]:
    """Return configured native categorical feature names present in the data."""

    profile = config.profile(model_config.preprocessing)
    if not profile.parameters.get("estimator_handles_categoricals", False):
        return []
    configured = profile.parameters.get("categorical_columns", ())
    return [column for column in configured if column in features.columns]


def train_model(
    config: Config,
    catalog,
    *,
    model_name: str,
    training_set: str,
    coverage: str,
) -> Any:
    """Load the training rows of one coverage and training set, select the configured estimator, and fit it.

    ``model_name`` is required because one dataset configuration can define
    several models with different tasks, preprocessing profiles, and estimator
    families. ``coverage`` is a coverage for frequency and severity models and a
    combination for pure premium models.

    A model with ``weight_multiplier`` multiplies the weight of every training row (every claim of the
    policy for severity) by that positive policy-table column, e.g. a win-book indicator.
    """

    model_config = config.fitted_model(model_name, coverage)
    X_train, y_train, w_train = load_model_data(
        config, catalog, model_name=model_name, training_set=training_set, coverage=coverage
    )
    column = model_config.weight_multiplier
    if column is not None:
        multiplier = catalog.policies[column].reindex(w_train.index)
        if multiplier.isna().any():
            raise ValueError(f"{model_name}: weight multiplier {column!r} is missing for some training rows.")
        if not np.isfinite(multiplier).all() or (multiplier <= 0).any():
            raise ValueError(f"{model_name}: weight multiplier {column!r} must be finite and positive.")
        w_train = w_train * multiplier
    estimator = build_estimator(
        model_config,
        config=config,
        feature_names=X_train.columns,
        categorical_features=_categorical_features(config, model_config, X_train),
        contract_ids=catalog.policies["contract_id"],
    )
    return estimator.fit(X_train, y_train, sample_weight=w_train)
