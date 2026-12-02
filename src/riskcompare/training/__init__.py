"""Prediction and evaluation helpers for fitted model runs."""

from riskcompare.training.derived import composed_prediction, recalibrated_prediction
from riskcompare.training.metrics import evaluate_predictions, evaluation_table
from riskcompare.training.early_stopping import EarlyStoppedCatBoost
from riskcompare.training.models import build_estimator, train_model
from riskcompare.training.pipeline import model_coverages, pending_runs, run_model
from riskcompare.training.predictions import match_weighted_means, predict_all_rows

__all__ = [
    "EarlyStoppedCatBoost",
    "build_estimator",
    "composed_prediction",
    "recalibrated_prediction",
    "evaluate_predictions",
    "evaluation_table",
    "match_weighted_means",
    "model_coverages",
    "pending_runs",
    "predict_all_rows",
    "run_model",
    "train_model",
]
