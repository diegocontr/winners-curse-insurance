"""Materialize reusable preprocessing profiles and load model data from them."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

import joblib
import pandas as pd

from riskcompare.catalog import ResultsCatalog
from riskcompare.config import Config, PreprocessingProfileConfig
from riskcompare.preprocessing.factory import build_preprocessor


ROW_ID_COLUMN = "row_id"


def _to_frame(values, *, preprocessor) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        return values.reset_index(drop=True)
    if hasattr(values, "toarray"):
        values = values.toarray()
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    return pd.DataFrame(values, columns=feature_names)


def _preprocessing_config_hash(config: Config, profile: PreprocessingProfileConfig, feature_set_name: str) -> str:
    """Hash only configuration that can change a profile artifact's contents (the target clip does not)."""

    specification = {
        "dataset": config.dataset.name,
        "feature_set": list(config.feature_set(feature_set_name)),
        "profile": {key: value for key, value in profile.parameters.items() if key != "target_clip"},
        "split": config.splits[profile.split_definition],
    }
    encoded = json.dumps(specification, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_manifest_hash(config: Config) -> str:
    """Hash the preparation manifest to invalidate changed inputs."""

    manifest_path = config.project_root / config.dataset.processed_dir / "manifest.json"
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _materialize(
    config: Config, catalog: ResultsCatalog, profile: PreprocessingProfileConfig, feature_set_name: str
) -> dict[str, object]:
    """Fit the profile on the non-holdout rows and transform every row."""

    feature_columns = config.feature_set(feature_set_name)
    if missing := set(feature_columns) - set(catalog.policies.columns):
        raise ValueError(f"{profile.name}: the prepared policies are missing {sorted(missing)}.")

    policies = catalog.policies
    labels = catalog.partition(next(iter(config.split["training_sets"])))
    fit_rows = policies[~labels.isin(list(config.split["holdouts"]))]
    preprocessor = build_preprocessor(config, profile, feature_columns)
    preprocessor.fit(fit_rows.loc[:, feature_columns])
    features = _to_frame(preprocessor.transform(policies.loc[:, feature_columns]), preprocessor=preprocessor)
    features.insert(0, ROW_ID_COLUMN, policies.index.to_numpy())

    output_dir = config.profile_data_dir(profile.name, feature_set_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = config.preprocessed_data.files
    features.to_parquet(output_dir / files["features"], index=False)
    joblib.dump(preprocessor, output_dir / files["preprocessor"])
    manifest = {
        "dataset": config.dataset.name,
        "profile": profile.name,
        "feature_set": feature_set_name,
        "split_definition": profile.split_definition,
        "preprocessing_config_sha256": _preprocessing_config_hash(config, profile, feature_set_name),
        "source_manifest_sha256": _source_manifest_hash(config),
        "feature_columns": list(features.columns[1:]),
        "fit_rows": len(fit_rows),
        "rows": len(features),
        "files": {
            name: str((output_dir / filename).relative_to(config.project_root)) for name, filename in files.items()
        },
    }
    (output_dir / files["manifest"]).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "profile": profile.name,
        "feature_set": feature_set_name,
        "fit_rows": len(fit_rows),
        "rows": len(features),
        "n_features": features.shape[1] - 1,
        "output_dir": str(output_dir.relative_to(config.project_root)),
    }


def preprocess_profiles(
    config: Config, catalog: ResultsCatalog, model_names: Iterable[str] | None = None
) -> pd.DataFrame:
    """Fit and save each unique profile-and-feature-set pair exactly once.

    Each profile is fitted on the rows outside the holdouts and applied to all rows,
    so one `features` file serves every training set and every coverage.
    """

    models = tuple(model_names) if model_names is not None else tuple(config.models)
    if not models:
        raise ValueError("At least one model name is required.")
    requested_pairs = {(config.model(name).preprocessing, config.model(name).feature_set) for name in models}
    return pd.DataFrame(
        [
            _materialize(config, catalog, config.profile(profile_name), feature_set_name)
            for profile_name, feature_set_name in sorted(requested_pairs)
        ]
    )


def load_profile_features(config: Config, *, profile_name: str, feature_set_name: str) -> pd.DataFrame:
    """Load the transformed features of every row, indexed by `row_id`."""

    profile = config.profile(profile_name)
    output_dir = config.profile_data_dir(profile.name, feature_set_name)
    files = config.preprocessed_data.files
    manifest_path = output_dir / files["manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No materialized inputs for {profile.name!r}/{feature_set_name!r}. Run preprocess_profiles first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("preprocessing_config_sha256") != _preprocessing_config_hash(config, profile, feature_set_name):
        raise ValueError(
            f"{profile.name}: materialized data does not match the current preprocessing inputs. Run preprocess_profiles again."
        )
    if manifest.get("source_manifest_sha256") != _source_manifest_hash(config):
        raise ValueError(
            f"{profile.name}: materialized data does not match the current prepared dataset. Run preprocess_profiles again."
        )
    return pd.read_parquet(output_dir / files["features"]).set_index(ROW_ID_COLUMN)


def target_caps(
    config: Config, catalog: ResultsCatalog, *, model_name: str, training_set: str
) -> dict[str, float] | None:
    """Claim caps of the model's profile for one training set, or None when the profile has no `target_clip`."""

    clip = config.clip_profile(model_name).target_clip
    return None if clip is None else catalog.target_caps(training_set, clip.quantile)


def load_model_data(
    config: Config, catalog: ResultsCatalog, *, model_name: str, training_set: str, coverage: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features, target and sample weight of the training rows of one model, training set and coverage.

    The rows and the target come from `catalog.table`, with the claims clipped at the caps of the profile
    (computed on the same training rows). The preprocessor is never refitted here.
    """

    model = config.model(model_name)
    caps = target_caps(config, catalog, model_name=model_name, training_set=training_set)
    table = catalog.table(task=model.task, coverage=coverage, training_set=training_set, partition="train", caps=caps)
    features = load_profile_features(config, profile_name=model.preprocessing, feature_set_name=model.feature_set)
    X = features.loc[table[ROW_ID_COLUMN]]
    y = pd.Series(table["target"].to_numpy(dtype=float), index=X.index)
    w = pd.Series(table["weight"].to_numpy(dtype=float), index=X.index)
    if X.empty:
        raise ValueError(f"{model_name}: no training rows for coverage {coverage!r} in training set {training_set!r}.")
    if not (y.notna() & (y >= 0)).all():
        raise ValueError(f"{model_name}: training target must be finite and non-negative.")
    return X, y, w
