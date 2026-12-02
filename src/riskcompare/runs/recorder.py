"""Local, self-contained recording of one configured training run."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import yaml

from riskcompare.config import Config
from riskcompare.runs.summary import build_summary_tables


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }


class RunRecorder:
    """Own all artifacts and reproducibility metadata for one model fit."""

    def __init__(self, *, config: Config, model_name: str, run_id: str, directory: Path) -> None:
        self.config = config
        self.model_name = model_name
        self.run_id = run_id
        self.directory = directory
        self._completed = False

    @classmethod
    def start(
        cls,
        config: Config,
        *,
        model_name: str,
        coverage: str,
        training_set: str,
        target_caps: dict[str, float] | None = None,
    ) -> "RunRecorder":
        """Create a unique run directory and write its initial provenance."""

        now = datetime.now(timezone.utc)
        run_id = f"{now:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        layout = config.training_artifacts.run_layout.format(
            dataset=config.dataset.name,
            model_name=model_name,
            coverage=coverage,
            training_set=training_set,
            run_id=run_id,
        )
        directory = config.project_root / config.training_artifacts.root_dir / layout
        directory.mkdir(parents=True, exist_ok=False)
        recorder = cls(config=config, model_name=model_name, run_id=run_id, directory=directory)
        recorder._write_initial_files(
            coverage=coverage, training_set=training_set, target_caps=target_caps, started_at=now
        )
        return recorder

    def _path(self, file_name: str) -> Path:
        return self.directory / self.config.training_artifacts.files[file_name]

    def _write_initial_files(
        self, *, coverage: str, training_set: str, target_caps: dict[str, float] | None, started_at: datetime
    ) -> None:
        resolved_config_path = self._path("resolved_config")
        resolved_config_path.write_text(yaml.safe_dump(dict(self.config.raw), sort_keys=False), encoding="utf-8")

        log_path = self._path("log")
        log_path.write_text(
            f"{started_at.isoformat()} started model={self.model_name} coverage={coverage} training_set={training_set}\n",
            encoding="utf-8",
        )

        composition = self.config.composition_models.get(self.model_name)
        recalibrated = self.config.recalibrated_models.get(self.model_name)
        if composition is None and recalibrated is None:
            model = self.config.fitted_model(self.model_name, coverage)
            profile = self.config.profile(model.preprocessing)
            preprocessing_manifest = (
                self.config.profile_data_dir(profile.name, model.feature_set)
                / self.config.preprocessed_data.files["manifest"]
            )
            model_block = {
                "task": model.task,
                "estimator": model.estimator,
                "preprocessing": model.preprocessing,
                "feature_set": model.feature_set,
                "parameters": dict(model.parameters),
                "weight_multiplier": model.weight_multiplier,
            }
            preprocessed_inputs = {
                "profile": profile.name,
                "feature_set": model.feature_set,
                "manifest": str(preprocessing_manifest.relative_to(self.config.project_root)),
                "manifest_sha256": _file_hash(preprocessing_manifest) if preprocessing_manifest.is_file() else None,
            }
        elif recalibrated is not None:
            model_block = {
                "task": recalibrated.task,
                "base_model": recalibrated.base_model,
                "method": recalibrated.method,
                "train_on": recalibrated.train_on,
                "floor_quantile": recalibrated.floor_quantile,
                "floor_positive": recalibrated.floor_positive,
            }
            preprocessed_inputs = None
        else:
            model_block = {
                "task": composition.task,
                "frequency_model": composition.frequency_model,
                "severity_model": composition.severity_model,
            }
            preprocessed_inputs = None
        processed_manifest = self.config.project_root / self.config.dataset.processed_dir / "manifest.json"
        manifest = {
            "run_id": self.run_id,
            "status": "running",
            "started_at_utc": started_at.isoformat(),
            "dataset": self.config.dataset.name,
            "model_name": self.model_name,
            "coverage": coverage,
            "training_set": training_set,
            "task": model_block["task"],
            "target_caps": target_caps,
            "model": model_block,
            "configuration": {
                "path": str(self.config.path.relative_to(self.config.project_root)),
                "sha256": _file_hash(self.config.path),
            },
            "processed_data": {
                "path": str(processed_manifest.parent.relative_to(self.config.project_root)),
                "manifest": str(processed_manifest.relative_to(self.config.project_root)),
                "manifest_sha256": _file_hash(processed_manifest) if processed_manifest.is_file() else None,
            },
            "preprocessed_inputs": preprocessed_inputs,
            "environment": _environment(),
            "git_revision": _git_revision(self.config.project_root),
        }
        self._write_manifest(manifest)

    def _write_manifest(self, manifest: dict) -> None:
        self._path("manifest").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def complete(
        self, *, model, predictions: pd.DataFrame, metrics: pd.DataFrame, scale_factors: dict[str, float] | None = None
    ) -> Path:
        """Persist fitted model, outputs, hashes, and a completed manifest.

        `predictions` are the unscaled predictions. `scale_factors` maps a partition to the factor that makes the
        weighted mean of the predictions match the target (see `match_weighted_means`); the catalog applies it on read.
        """

        if self._completed:
            raise RuntimeError("This run has already been completed.")
        if predictions.empty or metrics.empty:
            raise ValueError("Predictions and metrics must not be empty.")

        model_path = self._path("model")
        predictions_path = self._path("predictions")
        metrics_path = self._path("metrics")
        joblib.dump(model, model_path)
        predictions.to_parquet(predictions_path)
        metrics.to_parquet(metrics_path, index=False)

        manifest_path = self._path("manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                "status": "completed",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "artifacts": {
                    "model": {"path": model_path.name, "sha256": _file_hash(model_path)},
                    "predictions": {"path": predictions_path.name, "sha256": _file_hash(predictions_path)},
                    "metrics": {"path": metrics_path.name, "sha256": _file_hash(metrics_path)},
                },
                "prediction_rows": len(predictions),
                "metrics_rows": len(metrics),
                "scale_factors": scale_factors,
            }
        )
        self._write_manifest(manifest)
        with self._path("log").open("a", encoding="utf-8") as stream:
            stream.write(f"{manifest['completed_at_utc']} completed model={self.model_name}\n")
        self._completed = True
        return self.directory

    def show_summary(self, *, sections: tuple[str, ...] = ("metrics",)) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Return persisted summary tables for display in a notebook.

        The default returns the metrics table directly, so a notebook's final
        expression renders it as a table. Requesting multiple sections returns
        a mapping of section names to tables, allowing future summary content
        without changing the recorder API.
        """

        tables = build_summary_tables(
            self.directory,
            dict(self.config.training_artifacts.files),
            sections=sections,
        )
        return tables["metrics"] if sections == ("metrics",) else tables
