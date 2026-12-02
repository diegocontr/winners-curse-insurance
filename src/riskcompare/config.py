"""Configuration loading for the configuration-driven modelling workflow."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Mapping

import yaml


RESERVED_COLUMNS = {"row_id", "contract_id", "split_number", "exposure", "claim_count", "loss"}
TOP_LEVEL_KEYS = {
    "dataset",
    "preprocessed_data",
    "training_artifacts",
    "features",
    "coverages",
    "constant_coverages",
    "combinations",
    "splits",
    "preprocessing_profiles",
    "models",
    "composition_models",
    "recalibrated_models",
    "predictions",
    "evaluation",
    "training_models",
}
PREPROCESSED_FILES = {"features", "preprocessor", "manifest"}
ARTIFACT_FILES = {"manifest", "resolved_config", "log", "model", "predictions", "metrics"}
PROFILE_KEYS = {"builder", "split_definition", "target_clip"}
BUILDER_KEYS = {
    "native_categorical": {"estimator_handles_categoricals", "categorical_columns"},
    "skrub_table_vectorizer": {"cardinality_threshold", "categorical_columns", "transformations"},
}


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    processed_dir: Path


@dataclass(frozen=True)
class PreprocessedDataConfig:
    directory: str
    files: Mapping[str, str]


@dataclass(frozen=True)
class TrainingArtifactsConfig:
    root_dir: Path
    run_layout: str
    files: Mapping[str, str]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    task: str
    train_on: str
    estimator: str
    preprocessing: str
    feature_set: str
    parameters: Mapping[str, Any]
    algorithm: str | None = None  # name of the entry of `algorithms` the model was built from
    weight_multiplier: str | None = None  # policy column that multiplies the training weights


@dataclass(frozen=True)
class CompositionModelConfig:
    """Configuration for a pure-premium prediction composed from two models."""

    name: str
    task: str
    frequency_model: str
    severity_model: str


@dataclass(frozen=True)
class RecalibratedModelConfig:
    """A pure-premium prediction recalibrated on the calibration partition, from a model or a composition."""

    name: str
    task: str
    base_model: str
    method: str = "isotonic"  # a key of riskcompare.training.derived.RECALIBRATIONS
    train_on: str = "calibration"  # partition on which the recalibration is fitted
    floor_quantile: float = 0.02  # predictions are floored at this quantile over the fitted rows
    floor_positive: bool = False  # single coverages are floored again over the positive floored predictions


@dataclass(frozen=True)
class TargetClipConfig:
    """Claims are clipped at the weighted `quantile` of the training claims of each coverage.

    The training target is always clipped. The evaluation target is clipped too when `clip_test` is true.
    """

    quantile: float
    clip_test: bool


@dataclass(frozen=True)
class PreprocessingProfileConfig:
    name: str
    split_definition: str
    target_clip: TargetClipConfig | None
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class Config:
    """Validated configuration plus the project root used to resolve paths."""

    path: Path
    project_root: Path
    dataset: DatasetConfig
    preprocessed_data: PreprocessedDataConfig
    training_artifacts: TrainingArtifactsConfig
    features: Mapping[str, tuple[str, ...]]
    splits: Mapping[str, Any]
    split_name: str
    preprocessing_profiles: Mapping[str, PreprocessingProfileConfig]
    models: Mapping[str, ModelConfig]
    composition_models: Mapping[str, CompositionModelConfig]
    recalibrated_models: Mapping[str, RecalibratedModelConfig]
    training_models: tuple[str, ...]
    coverages: tuple[str, ...]
    constant_coverages: tuple[str, ...]
    match_weighted_mean: bool
    raw: Mapping[str, Any]

    @property
    def split(self) -> Mapping[str, Any]:
        return self.splits[self.split_name]

    def model(self, model_name: str) -> ModelConfig:
        try:
            return self.models[model_name]
        except KeyError as error:
            available = ", ".join(sorted(self.models))
            raise KeyError(f"Unknown model {model_name!r}. Available models: {available}") from error

    def fitted_model(self, model_name: str, coverage: str) -> ModelConfig:
        """The model as fitted on one coverage: the weighted mean of the target on the `constant_coverages`."""
        model = self.model(model_name)
        if coverage in self.constant_coverages:
            return replace(model, estimator="dummy_regressor", parameters={"strategy": "mean"})
        return model

    def feature_set(self, feature_set_name: str) -> tuple[str, ...]:
        try:
            return self.features[feature_set_name]
        except KeyError as error:
            raise KeyError(f"Unknown feature set {feature_set_name!r}.") from error

    def profile(self, profile_name: str) -> PreprocessingProfileConfig:
        try:
            return self.preprocessing_profiles[profile_name]
        except KeyError as error:
            raise KeyError(f"Unknown preprocessing profile {profile_name!r}.") from error

    def composition_model(self, model_name: str) -> CompositionModelConfig:
        try:
            return self.composition_models[model_name]
        except KeyError as error:
            available = ", ".join(sorted(self.composition_models))
            raise KeyError(f"Unknown composition model {model_name!r}. Available models: {available}") from error

    def task_of(self, model_name: str) -> str:
        """Task of a model, a composition model or a recalibrated model."""
        return (
            self.recalibrated_models.get(model_name)
            or self.composition_models.get(model_name)
            or self.model(model_name)
        ).task

    def clip_profile(self, model_name: str) -> PreprocessingProfileConfig:
        """Profile whose `target_clip` applies to a model; a composition uses the one of its severity model."""
        if model_name in self.recalibrated_models:
            return self.clip_profile(self.recalibrated_models[model_name].base_model)
        if model_name in self.composition_models:
            model_name = self.composition_models[model_name].severity_model
        return self.profile(self.model(model_name).preprocessing)

    def feature_set_of(self, model_name: str) -> tuple[str, ...]:
        """Features of a model; a composition uses the ones of both its parts."""
        if model_name in self.recalibrated_models:
            return self.feature_set_of(self.recalibrated_models[model_name].base_model)
        if model_name in self.composition_models:
            composition = self.composition_models[model_name]
            return tuple(
                dict.fromkeys(
                    (
                        *self.feature_set_of(composition.frequency_model),
                        *self.feature_set_of(composition.severity_model),
                    )
                )
            )
        return self.feature_set(self.model(model_name).feature_set)

    def training_sets_of(self, model_name: str) -> tuple[str, ...]:
        """Training sets on which a model, composition or recalibrated model exists."""
        if model_name in self.recalibrated_models:
            return self.training_sets_of(self.recalibrated_models[model_name].base_model)
        if model_name in self.composition_models:
            composition = self.composition_models[model_name]
            common = set(self.training_sets_for(composition.frequency_model)) & set(
                self.training_sets_for(composition.severity_model)
            )
            return tuple(sorted(common))
        return self.training_sets_for(model_name)

    def training_sets_for(self, model_name: str) -> tuple[str, ...]:
        """Expand the `train_on` of a model: a training set name or a training set group name."""
        train_on = self.model(model_name).train_on
        return tuple(self.split.get("training_set_groups", {}).get(train_on, (train_on,)))

    def catalog(self):
        """The `ResultsCatalog` of this dataset: prepared tables and the saved runs."""
        from riskcompare.catalog import ResultsCatalog

        return ResultsCatalog.from_config(self)

    def with_artifacts(self, root_dir: str | Path) -> "Config":
        """Copy of this configuration whose runs are written and read under `root_dir` (relative to the project root)."""
        raw = {**self.raw, "training_artifacts": {**self.raw["training_artifacts"], "root_dir": str(root_dir)}}
        return replace(self, training_artifacts=replace(self.training_artifacts, root_dir=Path(root_dir)), raw=raw)

    def profile_data_dir(self, profile_name: str, feature_set_name: str) -> Path:
        return (
            self.project_root
            / self.dataset.processed_dir
            / self.preprocessed_data.directory
            / profile_name
            / feature_set_name
        )


def _find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not find the project root (pyproject.toml).")


def _resolve_config_path(config_file: str | Path) -> tuple[Path, Path]:
    requested = Path(config_file)
    working_root = _find_project_root(Path.cwd().resolve())

    candidates = [requested, working_root / requested, working_root / "paper/00_configuration" / requested]
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            return resolved, _find_project_root(resolved.parent)

    raise FileNotFoundError(f"Configuration file not found: {config_file}")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return value


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    return value


def _check_keys(value: Mapping[str, Any], allowed: set[str], name: str) -> None:
    if unknown := set(value) - allowed:
        raise ValueError(f"{name} has unknown keys {sorted(unknown)}. Allowed keys: {sorted(allowed)}.")


def _target_clip(value: Any, name: str) -> TargetClipConfig | None:
    if value is None:
        return None
    clip = _require_mapping(value, name)
    _check_keys(clip, {"quantile", "clip_test"}, name)
    quantile = clip.get("quantile")
    if not isinstance(quantile, (int, float)) or not 0 < quantile < 1:
        raise ValueError(f"{name}.quantile must be a number between 0 and 1.")
    return TargetClipConfig(quantile=float(quantile), clip_test=bool(clip.get("clip_test", False)))


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _expand_runs(raw: Mapping[str, Any], split: str | None) -> dict[str, Any]:
    """The configuration of one rotation, with one entry per fit, composition and recalibration."""

    splits = _require_mapping(raw.get("splits"), "splits")
    _check_keys(splits, {"assignment", "blocks", "rotations"}, "splits")
    rotations = _require_mapping(splits.get("rotations"), "splits.rotations")
    if split not in rotations:
        raise ValueError(f"This configuration needs split, one of {list(rotations)}; got {split!r}.")

    expanded = copy.deepcopy(
        {key: value for key, value in raw.items() if key not in {"algorithms", "runs", "compositions", "recalibration"}}
    )
    expanded["preprocessed_data"]["directory"] = raw["preprocessed_data"]["directory"].format(split=split)
    for profile in expanded["preprocessing_profiles"].values():
        profile["split_definition"] = split
    blocks = splits["blocks"]
    expanded["splits"] = {}
    for name, rotation in rotations.items():
        _check_keys(rotation, {"train", "calibration", "test"}, f"splits.rotations.{name}")
        expanded["splits"][name] = copy.deepcopy(
            {
                "assignment": splits["assignment"],
                "blocks": blocks,
                "training_sets": {name: rotation["train"]},
                "training_set_groups": {"all": [name]},
                "holdouts": {"calibration": [blocks[rotation["calibration"]]], "test": [blocks[rotation["test"]]]},
            }
        )

    models, fitted, to_recalibrate = {}, set(), []
    for index, entry in enumerate(raw["runs"]):
        _check_keys(entry, {"model", "feature_set", "split", "name", "recalibrate"}, f"runs[{index}]")
        run_splits = list(rotations) if entry["split"] == "all" else _as_list(entry["split"])
        if unknown := set(run_splits) - set(rotations):
            raise ValueError(f"runs[{index}] references unknown splits {sorted(unknown)}.")
        for model_name, feature_set in product(_as_list(entry["model"]), _as_list(entry["feature_set"])):
            name = entry.get("name", "{model}").format(model=model_name, feature_set=feature_set)
            fitted.add(name)
            if split not in run_splits:
                continue
            if name in models:
                raise ValueError(f"runs[{index}] repeats the model name {name!r} on {split}.")
            if model_name not in raw["models"]:
                raise ValueError(f"runs[{index}] references unknown model {model_name!r}.")
            model = raw["models"][model_name]
            _check_keys(model, {"algorithm", "task", "parameters", "weight_multiplier"}, f"models.{model_name}")
            if model["algorithm"] not in raw["algorithms"]:
                raise ValueError(f"models.{model_name} references unknown algorithm {model['algorithm']!r}.")
            algorithm = raw["algorithms"][model["algorithm"]]
            _check_keys(algorithm, {"estimator", "preprocessing", "parameters"}, f"algorithms.{model['algorithm']}")
            models[name] = copy.deepcopy(
                {
                    "algorithm": model["algorithm"],
                    "task": model["task"],
                    "train_on": "all",
                    "estimator": algorithm["estimator"],
                    "preprocessing": algorithm["preprocessing"],
                    "feature_set": feature_set,
                    "parameters": {**algorithm.get("parameters", {}), **model.get("parameters", {})},
                    "weight_multiplier": model.get("weight_multiplier"),
                }
            )
            if entry.get("recalibrate"):
                to_recalibrate.append(name)

    compositions = {}
    for index, entry in enumerate(raw.get("compositions", [])):
        fixed = {"name", "frequency", "severity", "recalibrate"}
        placeholders = {key: _as_list(value) for key, value in entry.items() if key not in fixed}
        for values in product(*placeholders.values()):
            fields = dict(zip(placeholders, values))
            name, frequency, severity = (entry[key].format(**fields) for key in ("name", "frequency", "severity"))
            if unknown := {frequency, severity} - fitted:
                raise ValueError(f"compositions[{index}] references models that no run fits: {sorted(unknown)}.")
            if frequency not in models or severity not in models:
                continue
            if name in compositions:
                raise ValueError(f"compositions[{index}] repeats the name {name!r}.")
            compositions[name] = {"task": "pure_premium", "frequency_model": frequency, "severity_model": severity}
            if entry.get("recalibrate"):
                to_recalibrate.append(name)

    expanded["models"] = models
    expanded["composition_models"] = compositions
    expanded["recalibrated_models"] = {
        f"{name}_recal": {"task": "pure_premium", "base_model": name, **raw["recalibration"]} for name in to_recalibrate
    }
    expanded["training_models"] = list(models)
    return expanded


def load_config(config_file: str | Path, split: str | None = None) -> Config:
    """Load and validate a dataset configuration.

    A short file name such as ``freMTPL2_paper_kfold5_cap995.yml`` resolves from the project's
    ``paper/00_configuration`` directory. A file with ``runs`` describes all its rotations, and
    ``split`` picks one of them; ``Config.raw`` then holds that rotation with one entry per model.
    The same form is saved as ``resolved_config.yml`` and loads without ``split``. The returned
    object resolves all runtime paths from the repository root. A key that no code reads raises an
    error, so every setting in the file has an effect. Only the ``parameters`` of models and
    algorithms are open: the estimator constructor checks them.
    """

    config_path, project_root, raw = _read(config_file)
    if "runs" in raw:
        raw = _expand_runs(raw, split)
    elif split is not None:
        raise ValueError("split applies only to a configuration with `runs`.")
    return _validated(raw, config_path, project_root)


def load_rotations(config_file: str | Path) -> dict[str, Config]:
    """Every rotation of a configuration with `runs`, read once: `{rotation: load_config(config_file, rotation)}`.

    A rotation is named after the training set it trains on (for example `fold_0`).
    """
    config_path, project_root, raw = _read(config_file)
    if "runs" not in raw:
        raise ValueError(f"{config_path.name} has no `runs`, so it has no rotations.")
    rotations = _require_mapping(_require_mapping(raw.get("splits"), "splits").get("rotations"), "splits.rotations")
    return {name: _validated(_expand_runs(raw, name), config_path, project_root) for name in rotations}


def _read(config_file: str | Path) -> tuple[Path, Path, Mapping[str, Any]]:
    """Path, project root and content of a configuration file."""
    config_path, project_root = _resolve_config_path(config_file)
    with config_path.open(encoding="utf-8") as stream:
        return config_path, project_root, _require_mapping(yaml.safe_load(stream), "configuration")


def _validated(raw: Mapping[str, Any], config_path: Path, project_root: Path) -> Config:
    """Validate the content of one configuration (in its expanded form) and build its `Config`."""
    _check_keys(raw, TOP_LEVEL_KEYS, "configuration")

    dataset_raw = _require_mapping(raw.get("dataset"), "dataset")
    preprocessed_data_raw = _require_mapping(raw.get("preprocessed_data"), "preprocessed_data")
    training_artifacts_raw = _require_mapping(raw.get("training_artifacts"), "training_artifacts")
    features_raw = _require_mapping(raw.get("features"), "features")
    feature_sets_raw = _require_mapping(features_raw.get("feature_sets"), "features.feature_sets")
    splits = _require_mapping(raw.get("splits"), "splits")
    profile_raw = _require_mapping(raw.get("preprocessing_profiles"), "preprocessing_profiles")
    model_raw = _require_mapping(raw.get("models"), "models")
    composition_model_raw = _require_mapping(raw.get("composition_models", {}), "composition_models")
    recalibrated_model_raw = _require_mapping(raw.get("recalibrated_models", {}), "recalibrated_models")
    predictions_raw = _require_mapping(raw.get("predictions", {}), "predictions")
    evaluation_raw = _require_mapping(raw.get("evaluation", {}), "evaluation")

    _check_keys(dataset_raw, {"name", "processed_dir"}, "dataset")
    _check_keys(preprocessed_data_raw, {"directory", "files"}, "preprocessed_data")
    _check_keys(training_artifacts_raw, {"root_dir", "run_layout", "files"}, "training_artifacts")
    _check_keys(features_raw, {"feature_sets"}, "features")
    _check_keys(predictions_raw, {"match_weighted_mean"}, "predictions")
    _check_keys(evaluation_raw, {"output_dir", "calibration_bins", "report_segments"}, "evaluation")
    for name, split_value in splits.items():
        split_raw = _require_mapping(split_value, f"splits.{name}")
        _check_keys(
            split_raw, {"assignment", "blocks", "training_sets", "training_set_groups", "holdouts"}, f"splits.{name}"
        )
        _check_keys(split_raw.get("assignment", {}), {"seed", "n_values"}, f"splits.{name}.assignment")

    dataset = DatasetConfig(
        name=_require_string(dataset_raw.get("name"), "dataset.name"),
        processed_dir=Path(_require_string(dataset_raw.get("processed_dir"), "dataset.processed_dir")),
    )
    preprocessed_data = PreprocessedDataConfig(
        directory=_require_string(preprocessed_data_raw.get("directory"), "preprocessed_data.directory"),
        files=_require_mapping(preprocessed_data_raw.get("files"), "preprocessed_data.files"),
    )
    if missing := PREPROCESSED_FILES - set(preprocessed_data.files):
        raise ValueError(f"preprocessed_data.files is missing: {sorted(missing)}")
    _check_keys(preprocessed_data.files, PREPROCESSED_FILES, "preprocessed_data.files")

    training_artifacts = TrainingArtifactsConfig(
        root_dir=Path(_require_string(training_artifacts_raw.get("root_dir"), "training_artifacts.root_dir")),
        run_layout=_require_string(training_artifacts_raw.get("run_layout"), "training_artifacts.run_layout"),
        files=_require_mapping(training_artifacts_raw.get("files"), "training_artifacts.files"),
    )
    if missing := ARTIFACT_FILES - set(training_artifacts.files):
        raise ValueError(f"training_artifacts.files is missing: {sorted(missing)}")
    _check_keys(training_artifacts.files, ARTIFACT_FILES, "training_artifacts.files")

    features = {
        name: tuple(_require_string(column, f"features.feature_sets.{name}") for column in columns)
        for name, columns in feature_sets_raw.items()
        if isinstance(columns, list) and columns
    }
    if len(features) != len(feature_sets_raw):
        raise ValueError("Every feature set must be a non-empty list of column names.")
    for name, columns in features.items():
        if reserved := RESERVED_COLUMNS & set(columns):
            raise ValueError(f"features.feature_sets.{name} contains reserved columns {sorted(reserved)}.")

    profiles: dict[str, PreprocessingProfileConfig] = {}
    for name, profile_value in profile_raw.items():
        profile = _require_mapping(profile_value, f"preprocessing_profiles.{name}")
        builder = _require_string(profile.get("builder"), f"preprocessing_profiles.{name}.builder")
        _check_keys(profile, PROFILE_KEYS | BUILDER_KEYS.get(builder, set()), f"preprocessing_profiles.{name}")
        split_definition = _require_string(
            profile.get("split_definition"), f"preprocessing_profiles.{name}.split_definition"
        )
        if split_definition not in splits:
            raise ValueError(f"preprocessing_profiles.{name} references unknown split {split_definition!r}.")
        profiles[name] = PreprocessingProfileConfig(
            name=name,
            split_definition=split_definition,
            target_clip=_target_clip(profile.get("target_clip"), f"preprocessing_profiles.{name}.target_clip"),
            parameters=profile,
        )
    split_names = {profile.split_definition for profile in profiles.values()}
    if len(split_names) != 1:
        raise ValueError(f"All preprocessing profiles must use the same split, found {sorted(split_names)}.")
    split_name = split_names.pop()
    split = splits[split_name]
    known_training_sets = set(split["training_sets"]) | set(split.get("training_set_groups", {}))

    models: dict[str, ModelConfig] = {}
    for name, model_value in model_raw.items():
        model = _require_mapping(model_value, f"models.{name}")
        _check_keys(
            model,
            {
                "algorithm",
                "task",
                "train_on",
                "estimator",
                "preprocessing",
                "feature_set",
                "parameters",
                "weight_multiplier",
            },
            f"models.{name}",
        )
        model_config = ModelConfig(
            name=name,
            algorithm=None
            if model.get("algorithm") is None
            else _require_string(model["algorithm"], f"models.{name}.algorithm"),
            task=_require_string(model.get("task"), f"models.{name}.task"),
            train_on=_require_string(model.get("train_on"), f"models.{name}.train_on"),
            estimator=_require_string(model.get("estimator"), f"models.{name}.estimator"),
            preprocessing=_require_string(model.get("preprocessing"), f"models.{name}.preprocessing"),
            feature_set=_require_string(model.get("feature_set"), f"models.{name}.feature_set"),
            parameters=_require_mapping(model.get("parameters", {}), f"models.{name}.parameters"),
            weight_multiplier=None
            if model.get("weight_multiplier") is None
            else _require_string(model["weight_multiplier"], f"models.{name}.weight_multiplier"),
        )
        if model_config.task not in {"frequency", "severity", "pure_premium"}:
            raise ValueError(f"models.{name} has unknown task {model_config.task!r}.")
        if model_config.train_on not in known_training_sets:
            raise ValueError(f"models.{name}.train_on {model_config.train_on!r} is not a training set or group.")
        if model_config.feature_set not in features:
            raise ValueError(f"models.{name} references unknown feature set {model_config.feature_set!r}.")
        if model_config.preprocessing not in profiles:
            raise ValueError(f"models.{name} references unknown preprocessing profile {model_config.preprocessing!r}.")
        _check_keys(
            model_config.parameters.get("early_stopping") or {},
            {"validation_fraction", "patience", "random_state", "refit_full_training"},
            f"models.{name}.parameters.early_stopping",
        )
        models[name] = model_config

    composition_models: dict[str, CompositionModelConfig] = {}
    for name, composition_value in composition_model_raw.items():
        composition = _require_mapping(composition_value, f"composition_models.{name}")
        _check_keys(composition, {"task", "frequency_model", "severity_model"}, f"composition_models.{name}")
        frequency_model = _require_string(
            composition.get("frequency_model"), f"composition_models.{name}.frequency_model"
        )
        severity_model = _require_string(composition.get("severity_model"), f"composition_models.{name}.severity_model")
        if name in models:
            raise ValueError(f"composition_models.{name} conflicts with a configured model name.")
        if models.get(frequency_model) is None or models[frequency_model].task != "frequency":
            raise ValueError(f"composition_models.{name}.frequency_model must be a frequency model.")
        if models.get(severity_model) is None or models[severity_model].task != "severity":
            raise ValueError(f"composition_models.{name}.severity_model must be a severity model.")
        composition_models[name] = CompositionModelConfig(
            name=name,
            task=_require_string(composition.get("task"), f"composition_models.{name}.task"),
            frequency_model=frequency_model,
            severity_model=severity_model,
        )

    recalibrated_models: dict[str, RecalibratedModelConfig] = {}
    for name, recalibrated_value in recalibrated_model_raw.items():
        recalibrated = _require_mapping(recalibrated_value, f"recalibrated_models.{name}")
        _check_keys(
            recalibrated,
            {"task", "base_model", "method", "train_on", "floor_quantile", "floor_positive"},
            f"recalibrated_models.{name}",
        )
        base_model = _require_string(recalibrated.get("base_model"), f"recalibrated_models.{name}.base_model")
        if name in models or name in composition_models:
            raise ValueError(f"recalibrated_models.{name} conflicts with a configured model name.")
        base = models.get(base_model) or composition_models.get(base_model)
        if base is None or base.task != "pure_premium":
            raise ValueError(
                f"recalibrated_models.{name}.base_model must be a pure premium model or composition model."
            )
        task = _require_string(recalibrated.get("task"), f"recalibrated_models.{name}.task")
        if task != "pure_premium":
            raise ValueError(f"recalibrated_models.{name}.task must be pure_premium.")
        method = recalibrated.get("method", "isotonic")
        if method != "isotonic":
            raise ValueError(f"recalibrated_models.{name}.method must be isotonic.")
        train_on = _require_string(recalibrated.get("train_on", "calibration"), f"recalibrated_models.{name}.train_on")
        floor_quantile = float(recalibrated.get("floor_quantile", 0.02))
        if not 0 <= floor_quantile < 1:
            raise ValueError(f"recalibrated_models.{name}.floor_quantile must be in [0, 1).")
        recalibrated_models[name] = RecalibratedModelConfig(
            name=name,
            task=task,
            base_model=base_model,
            method=method,
            train_on=train_on,
            floor_quantile=floor_quantile,
            floor_positive=bool(recalibrated.get("floor_positive", False)),
        )

    training_models = tuple(raw.get("training_models", ()))
    if unknown := set(training_models) - set(models):
        raise ValueError(f"training_models lists unknown models {sorted(unknown)}.")

    coverages = tuple(_require_string(coverage, "coverages") for coverage in raw.get("coverages", ()))
    constant_coverages = tuple(
        _require_string(coverage, "constant_coverages") for coverage in raw.get("constant_coverages", ())
    )
    if coverages and (unknown := set(constant_coverages) - set(coverages)):
        raise ValueError(f"constant_coverages lists coverages outside `coverages`: {sorted(unknown)}.")

    return Config(
        path=config_path,
        project_root=project_root,
        dataset=dataset,
        preprocessed_data=preprocessed_data,
        training_artifacts=training_artifacts,
        features=features,
        splits=splits,
        split_name=split_name,
        preprocessing_profiles=profiles,
        models=models,
        composition_models=composition_models,
        recalibrated_models=recalibrated_models,
        training_models=training_models,
        coverages=coverages,
        constant_coverages=constant_coverages,
        match_weighted_mean=bool(predictions_raw.get("match_weighted_mean", False)),
        raw=raw,
    )
