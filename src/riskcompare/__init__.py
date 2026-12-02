"""Configuration-driven insurance model preparation and training tools."""

__version__ = "0.1.0"

from riskcompare.catalog import ResultsCatalog
from riskcompare.config import Config, ModelConfig, PreprocessingProfileConfig, load_config, load_rotations
import riskcompare.evaluation as evaluation
from riskcompare.experiment import Experiment, Models
from riskcompare.preprocessing import load_model_data, load_profile_features, preprocess_profiles, target_caps
from riskcompare.runs import RunRecorder
from riskcompare.training import (
    evaluate_predictions,
    evaluation_table,
    match_weighted_means,
    model_coverages,
    pending_runs,
    predict_all_rows,
    run_model,
    train_model,
)

__all__ = [
    "__version__",
    "Config",
    "ModelConfig",
    "PreprocessingProfileConfig",
    "ResultsCatalog",
    "Experiment",
    "Models",
    "evaluation",
    "load_config",
    "load_rotations",
    "load_model_data",
    "load_profile_features",
    "preprocess_profiles",
    "target_caps",
    "RunRecorder",
    "predict_all_rows",
    "evaluate_predictions",
    "evaluation_table",
    "match_weighted_means",
    "model_coverages",
    "pending_runs",
    "run_model",
    "train_model",
]
