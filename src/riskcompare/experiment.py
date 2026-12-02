"""An experiment: one configuration with all its rotations, its catalogs and the table of its models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from riskcompare.config import load_rotations
from riskcompare.training.pipeline import model_coverages


@dataclass(frozen=True)
class Models:
    """Table of models, one row per (model, coverage, training set), to select models with `filter`.

    Columns:
    - `name`: model name in the configuration (`glm_freq`, `cb_fs`, `ebm_tw_recal`, ...);
    - `algorithm`: entry of `algorithms` it was built from (`glm`, `cb`, `ebm`; `glm+cb` for a composition of two);
    - `task`: `frequency`, `severity` or `pure_premium`;
    - `form`: for pure premium models, `direct` (fitted on the pure premium) or `composed` (frequency x severity);
    - `recalibrated` and `base_model`: whether it is the recalibration of `base_model`;
    - `coverage` and `training_set`: where it runs;
    - `completed` and `run_dir`: whether a completed run is saved, and its directory.
    """

    table: pd.DataFrame

    def filter(self, **criteria) -> Models:
        """The rows that match every criterion `column=value`; a list, tuple or set of values matches any of them.

        For example `models.filter(coverage="total", recalibrated=True, algorithm=["ebm", "cb"])`.
        """
        if unknown := set(criteria) - set(self.table.columns):
            raise KeyError(f"Unknown columns {sorted(unknown)}; the columns are {list(self.table.columns)}.")
        keep = pd.Series(True, index=self.table.index)
        for column, value in criteria.items():
            keep &= self.table[column].isin(list(value) if isinstance(value, (list, tuple, set)) else [value])
        return Models(self.table[keep].reset_index(drop=True))

    @property
    def names(self) -> list[str]:
        """Distinct model names, in the order of the configuration: fits, compositions, recalibrations."""
        return list(dict.fromkeys(self.table["name"]))

    def __len__(self):
        return len(self.table)

    def __repr__(self):
        return f"Models({len(self.names)} models, {len(self)} rows)\n{self.table.drop(columns='run_dir')}"


class Experiment:
    """One configuration with `runs`, read once: the configuration and catalog of each rotation, and its models.

    `config_file` is resolved as in `load_config`. `output` names the folder of `results/` where the training script
    writes the resolved configuration of each rotation and the analyses write their tables.
    The policies and claims are read once and shared by the catalogs of all rotations.
    """

    def __init__(self, config_file, output=None):
        self.configs = load_rotations(config_file)
        self.project_root = next(iter(self.configs.values())).project_root
        self.results_dir = None if output is None else self.project_root / "results" / output
        self._catalogs = {}

    def __repr__(self):
        return f"Experiment({next(iter(self.configs.values())).path.name}, training sets {self.training_sets})"

    @property
    def training_sets(self) -> list[str]:
        """Names of the rotations, which are the names of the training sets they train on (`fold_0`, ...)."""
        return list(self.configs)

    def config(self, training_set):
        return self.configs[training_set]

    def catalog(self, training_set):
        """The `ResultsCatalog` of one rotation."""
        if training_set not in self._catalogs:
            config = self.configs[training_set]
            first = next(iter(self._catalogs.values()), None)
            self._catalogs[training_set] = config.catalog() if first is None else first.for_config(config)
        return self._catalogs[training_set]

    @property
    def models(self) -> Models:
        """Every model of every rotation, with the runs saved at the time of the call (read again on each call)."""
        runs = self.catalog(self.training_sets[0]).runs
        run_dirs = runs.set_index(["model_name", "coverage", "training_set"])["path"]
        rows = []
        for training_set, config in self.configs.items():
            catalog = self.catalog(training_set)
            for name in [*config.training_models, *config.composition_models, *config.recalibrated_models]:
                description = _describe(config, name)
                for coverage in model_coverages(config, catalog, name):
                    run_dir = run_dirs.get((name, coverage, training_set))
                    rows.append(
                        {
                            "name": name,
                            **description,
                            "coverage": coverage,
                            "training_set": training_set,
                            "completed": run_dir is not None,
                            "run_dir": run_dir,
                        }
                    )
        return Models(pd.DataFrame(rows))

    def tables_dir(self):
        """`results/<output>/tables`, created if needed."""
        if self.results_dir is None:
            raise ValueError("This experiment has no output folder: pass `output` to Experiment.")
        path = self.results_dir / "tables"
        path.mkdir(parents=True, exist_ok=True)
        return path


def _describe(config, name):
    """Algorithm, task, form and recalibration of one model of `config`."""
    if name in config.recalibrated_models:
        base = config.recalibrated_models[name].base_model
        return {**_describe(config, base), "recalibrated": True, "base_model": base}
    if name in config.composition_models:
        composition = config.composition_models[name]
        parts = [config.model(composition.frequency_model), config.model(composition.severity_model)]
        algorithm = "+".join(dict.fromkeys(part.algorithm for part in parts if part.algorithm)) or None
        return {
            "algorithm": algorithm,
            "task": "pure_premium",
            "form": "composed",
            "recalibrated": False,
            "base_model": None,
        }
    model = config.model(name)
    form = "direct" if model.task == "pure_premium" else None
    return {"algorithm": model.algorithm, "task": model.task, "form": form, "recalibrated": False, "base_model": None}
