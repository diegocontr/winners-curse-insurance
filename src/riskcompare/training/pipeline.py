"""Run the models of a configuration on one training set: fits, then compositions, then recalibrations."""

from __future__ import annotations

from pathlib import Path

from riskcompare.config import Config
from riskcompare.preprocessing import target_caps
from riskcompare.runs import RunRecorder
from riskcompare.training.derived import composed_prediction, recalibrated_prediction
from riskcompare.training.metrics import evaluate_predictions
from riskcompare.training.models import train_model
from riskcompare.training.predictions import match_weighted_means, predict_all_rows


def model_coverages(config: Config, catalog, model_name: str) -> list[str]:
    """Coverages on which a model runs.

    Frequency and severity fits run on each trained coverage and pure premium fits on each combination. Compositions
    run on both, except a coverage that is a combination by itself. A recalibration runs where its base model runs.
    """
    if model_name in config.recalibrated_models:
        return model_coverages(config, catalog, config.recalibrated_models[model_name].base_model)
    if model_name in config.composition_models:
        alone = [list(members) for members in catalog.combinations.values()]
        return [coverage for coverage in catalog.trained_coverages if [coverage] not in alone] + list(
            catalog.combinations
        )
    return (
        list(catalog.combinations)
        if config.model(model_name).task == "pure_premium"
        else list(catalog.trained_coverages)
    )


def pending_runs(models, config: Config, refit=()) -> list[tuple[str, str]]:
    """(model_name, coverage) of the rows of `models` (an `Experiment.models` table) still to run, in their order.

    Completed runs are skipped, except those of the models in `refit` and of the compositions and recalibrations
    built on them. The order of an experiment's table runs fits, then compositions, then recalibrations.
    """
    refit = set(refit)
    refit |= {name for name, c in config.composition_models.items() if {c.frequency_model, c.severity_model} & refit}
    refit |= {name for name, r in config.recalibrated_models.items() if r.base_model in refit}
    todo = models.table[~models.table["completed"] | models.table["name"].isin(refit)]
    return list(zip(todo["name"], todo["coverage"]))


def run_model(config: Config, catalog, model_name: str, training_set: str, coverage: str) -> Path:
    """Fit, compose or recalibrate one model on one coverage, evaluate it and save the run. Returns the run directory.

    Fitted models predict every row. A composition is frequency x severity of two saved fits, and a recalibration is
    fitted on the predictions of its saved base model (see `riskcompare.training.derived`).
    """
    caps = target_caps(config, catalog, model_name=model_name, training_set=training_set)
    run = RunRecorder.start(
        config, model_name=model_name, coverage=coverage, training_set=training_set, target_caps=caps
    )
    if model_name in config.composition_models:
        composition = config.composition_models[model_name]
        prediction = composed_prediction(
            catalog, composition.frequency_model, composition.severity_model, coverage, training_set
        )
        predictions = prediction.to_frame()
        model = {"frequency_model": composition.frequency_model, "severity_model": composition.severity_model}
    elif model_name in config.recalibrated_models:
        recalibrated = config.recalibrated_models[model_name]
        prediction, fit = recalibrated_prediction(
            catalog,
            recalibrated.base_model,
            coverage,
            training_set,
            caps=caps,
            method=recalibrated.method,
            train_on=recalibrated.train_on,
            floor_quantile=recalibrated.floor_quantile,
            floor_positive=recalibrated.floor_positive,
        )
        predictions = prediction.to_frame()
        model = {"base_model": recalibrated.base_model, "method": recalibrated.method, **fit}
    else:
        model = train_model(config, catalog, model_name=model_name, training_set=training_set, coverage=coverage)
        predictions = predict_all_rows(config, model, model_name=model_name)
    scaled, factors = predictions, None
    if config.match_weighted_mean:
        scaled, factors = match_weighted_means(
            config, catalog, predictions, model_name=model_name, training_set=training_set, coverage=coverage
        )
    metrics = evaluate_predictions(
        config, catalog, scaled, model_name=model_name, training_set=training_set, coverage=coverage
    )
    directory = run.complete(model=model, predictions=predictions, metrics=metrics, scale_factors=factors)
    catalog.forget(model_name, coverage, training_set)
    return directory
