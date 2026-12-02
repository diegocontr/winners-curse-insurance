"""Results catalog: the prepared tables of a dataset plus the predictions of saved runs."""

import copy
from datetime import datetime, timezone
from functools import cached_property
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN_COLUMNS = ["model_name", "coverage", "training_set", "run_id", "task", "path"]


class ResultsCatalog:
    """Prepared tables (`policies`, `claims`) and saved predictions of one dataset.

    `catalog_dir` holds the three files written by the prepare step. The saved runs are found under the
    `training_artifacts` of `config` (its `root_dir`, `run_layout` and `files`). `split` is one
    entry of the YAML `splits` (blocks, training_sets, holdouts), and `combinations` maps a name to the
    coverages whose losses are added. The manifest maps each role (`exposure`, `amount`, `weight`) to the
    prepared column that plays it, and each coverage to its `selected`, `claim_count` and `loss` columns in `policies`.
    `config` is the validated `Config` the catalog was built from (set by `from_config`).
    """

    def __init__(self, catalog_dir, *, split=None, combinations=None, config=None):
        self.catalog_dir = Path(catalog_dir)
        self.split = split
        self.combinations = combinations or {}
        self.config = config
        self.manifest = json.loads((self.catalog_dir / "manifest.json").read_text(encoding="utf-8"))
        self.coverages = list(self.manifest["coverages"])
        self._added = {}
        self._predictions = {}
        self.validate()

    @classmethod
    def from_config(cls, config):
        """Build the catalog of a loaded `Config` and keep it as `catalog.config`."""
        catalog = cls(
            config.project_root / config.dataset.processed_dir,
            split=config.split,
            combinations=config.raw.get("combinations", {}),
            config=config,
        )
        if unknown := (set(config.coverages) | set(config.constant_coverages)) - set(catalog.coverages):
            raise ValueError(f"The YAML lists coverages missing from the manifest: {sorted(unknown)}.")
        return catalog

    def for_config(self, config):
        """The catalog of another rotation of the same dataset, sharing the tables already read (no new validation)."""
        if config.project_root / config.dataset.processed_dir != self.catalog_dir:
            raise ValueError(f"{config.path.name} uses another dataset than {self.catalog_dir}.")
        catalog = copy.copy(self)
        catalog.split, catalog.config = config.split, config
        catalog.combinations = config.raw.get("combinations", {})
        catalog._added, catalog._predictions = {}, {}
        return catalog

    @classmethod
    def write(cls, catalog_dir, *, policies, claims, coverages, roles, split, metadata=None):
        """Write the prepared tables and `manifest.json` to `catalog_dir`, then return the validated catalog.

        `coverages` maps each coverage to its columns in `policies`: `selected` (bool), `claim_count` and `loss`.
        `roles` maps each table to `{column: role}`: `exposure` (policies), `amount` and `weight` (claims).
        `split` holds the seed and n_values of `split_number`; `metadata` is extra provenance.
        """
        catalog_dir = Path(catalog_dir)
        catalog_dir.mkdir(parents=True, exist_ok=True)
        tables = {"policies": policies, "claims": claims}
        for name, frame in tables.items():
            frame.to_parquet(catalog_dir / f"{name}.parquet", index=False)
        manifest = {
            "dataset": catalog_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "split": split,
            "roles": {
                role: {"table": table, "column": column}
                for table, columns in roles.items()
                for column, role in columns.items()
            },
            "coverages": coverages,
            "rows": len(policies),
            "claims": len(claims),
            "policy_columns": list(policies.columns),
            **(metadata or {}),
        }
        (catalog_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return cls(catalog_dir)

    @property
    def trained_coverages(self):
        """Coverages to fit: the `coverages` of the YAML, by default every coverage of the manifest."""
        return list(self.config.coverages) if self.config is not None and self.config.coverages else self.coverages

    def _column(self, role):
        """Name of the prepared column that plays `role`."""
        return self.manifest["roles"][role]["column"]

    def _coverage_column(self, coverage, role):
        """Name of the `policies` column that holds `role` (`selected`, `claim_count` or `loss`) of one coverage."""
        return self.manifest["coverages"][coverage][role]

    @cached_property
    def policies(self):
        return pd.read_parquet(self.catalog_dir / "policies.parquet").set_index("row_id")

    @cached_property
    def claims(self):
        return pd.read_parquet(self.catalog_dir / "claims.parquet").join(self.policies["split_number"], on="row_id")

    def validate(self):
        """Check the invariants of the prepared-data contract (plan 2.0)."""
        policies, claims = self.policies, self.claims
        split = self.manifest["split"]
        if self.split is not None and "assignment" in self.split:
            if (split["seed"], split["n_values"]) != (
                self.split["assignment"]["seed"],
                self.split["assignment"]["n_values"],
            ):
                raise ValueError("manifest split seed/n_values differ from the YAML splits.assignment")
        exposure_col = self._column("exposure")
        amount_col, weight_col = self._column("amount"), self._column("weight")

        per_claim = claims.assign(claim_loss=claims[amount_col] * claims[weight_col])
        by_key = per_claim.groupby(["row_id", "coverage"]).agg(
            claims_count=(weight_col, "sum"), claims_loss=("claim_loss", "sum")
        )
        matches, selected = [], []
        for coverage in self.coverages:
            columns = self.manifest["coverages"][coverage]
            index = pd.MultiIndex.from_product([policies.index, [coverage]], names=["row_id", "coverage"])
            per_policy = by_key.reindex(index, fill_value=0.0).droplevel("coverage")
            matches.append(
                np.allclose(policies[columns["claim_count"]], per_policy["claims_count"], rtol=1e-9, atol=1e-6)
                and np.allclose(policies[columns["loss"]], per_policy["claims_loss"], rtol=1e-9, atol=1e-6)
            )
            claim_rows = claims.loc[claims["coverage"] == coverage, "row_id"]
            selected.append(policies[columns["selected"]].reindex(claim_rows).fillna(False).astype(bool).all())

        checks = [
            (policies.index.is_unique, "row_id is not unique"),
            ((policies[exposure_col] > 0).all(), "exposure must be positive"),
            (
                policies.groupby("contract_id")["split_number"].nunique().max() == 1,
                "a contract has several split_number values",
            ),
            (policies["split_number"].between(0, split["n_values"] - 1).all(), "split_number outside 0..n_values-1"),
            (claims["row_id"].isin(policies.index).all(), "unknown row_id in claims"),
            (claims["claim_id"].is_unique, "claim_id is not unique"),
            (set(claims["coverage"]) <= set(self.coverages), "coverage missing from the manifest"),
            (all(selected), "a claim is on a coverage the policy did not select"),
            (all(matches), "claims do not add up to claim_count and loss of each coverage"),
        ]
        for passed, message in checks:
            if not passed:
                raise ValueError(f"Invalid catalog {self.catalog_dir}: {message}")

    def __repr__(self):
        return (
            f"ResultsCatalog({self.catalog_dir.name}: {len(self.policies):,} policies, {len(self.claims):,} claims, "
            f"coverages={self.coverages}, runs={len(self.runs)})"
        )

    @property
    def runs(self):
        """Latest completed run per (model_name, coverage, training_set), found with the `run_layout` of the config."""
        rows = []
        if self.config is not None:
            artifacts = self.config.training_artifacts
            layout = artifacts.run_layout.format(
                dataset=self.config.dataset.name, model_name="*", coverage="*", training_set="*", run_id="*"
            )
            root = self.config.project_root / artifacts.root_dir
            for path in root.glob(f"{layout}/{artifacts.files['manifest']}"):
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if manifest.get("status") == "completed":
                    rows.append({**{column: manifest.get(column) for column in RUN_COLUMNS[:5]}, "path": path.parent})
        runs = pd.DataFrame(rows, columns=RUN_COLUMNS)
        runs = runs.sort_values("run_id").drop_duplicates(["model_name", "coverage", "training_set"], keep="last")
        return runs.reset_index(drop=True)

    def partition(self, training_set):
        """Label every policy `train`, `unused` or the name of its holdout, for one training set."""
        split_number = self.policies["split_number"]

        def inside(intervals):
            return pd.concat([split_number.ge(start) & split_number.lt(end) for start, end in intervals], axis=1).any(
                axis=1
            )

        labels = pd.Series("unused", index=split_number.index)
        labels[inside([self.split["blocks"][block] for block in self.split["training_sets"][training_set]])] = "train"
        for name, intervals in self.split["holdouts"].items():
            labels[inside(intervals)] = name
        return labels

    def target_caps(self, training_set, quantile):
        """Cap of each coverage: the weighted `quantile` of the claim amounts of the training rows of `training_set`."""
        claims = self.claims[self.claims["row_id"].map(self.partition(training_set)) == "train"]
        amount_col, weight_col = self._column("amount"), self._column("weight")
        caps = {}
        for coverage, rows in claims.groupby("coverage"):
            rows = rows.sort_values(amount_col)
            share = rows[weight_col].cumsum() / rows[weight_col].sum()
            caps[coverage] = float(rows[amount_col].iloc[int(np.searchsorted(share.to_numpy(), quantile))])
        return caps

    def add_predictions(self, model_name, training_set, series, coverage=None):
        """Keep predictions (indexed by row_id) in memory only, for derived predictions."""
        self._added[(model_name, coverage, training_set)] = series

    def forget(self, model_name, coverage, training_set):
        """Drop the cached predictions of a run, so that the next read loads the latest saved run."""
        for raw in (False, True):
            self._predictions.pop((model_name, coverage, training_set, raw), None)

    def selected(self, coverage):
        """Whether each policy bought `coverage` (a single coverage)."""
        return self.policies[self._coverage_column(coverage, "selected")]

    def prediction(self, model_name, coverage, training_set, raw=False):
        """Saved prediction of a run, indexed by row_id; `raw=True` gives the unscaled one.

        A run stores unscaled predictions and the `scale_factors` of its partitions (when `match_weighted_mean` was on);
        the scaled prediction is the raw one times the factor of the partition of each row.
        """
        for key in [(model_name, coverage, training_set), (model_name, None, training_set)]:
            if key in self._added:
                return self._added[key]
        key = (model_name, coverage, training_set, raw)
        if key not in self._predictions:
            runs = self.runs
            run = runs[
                (runs["model_name"] == model_name)
                & (runs["coverage"] == coverage)
                & (runs["training_set"] == training_set)
            ]
            if run.empty:
                raise KeyError(
                    f"No completed run for {(model_name, coverage, training_set)}. Available runs:\n{runs.drop(columns='path')}"
                )
            path, files = Path(run.iloc[0]["path"]), self.config.training_artifacts.files
            frame = pd.read_parquet(path / files["predictions"])
            frame = frame.set_index("row_id") if "row_id" in frame.columns else frame
            prediction = frame["prediction"]
            if not raw:
                manifest = json.loads((path / files["manifest"]).read_text(encoding="utf-8"))
                factors = manifest.get("scale_factors")
                if factors:
                    row_factor = self.partition(training_set).reindex(frame.index).map(factors)
                    if row_factor.isna().any():
                        raise ValueError(f"{model_name}: some rows belong to a partition without a scale factor.")
                    prediction = prediction * row_factor
            self._predictions[key] = prediction.rename("prediction")
        return self._predictions[key]

    def coverages_of(self, name):
        """Coverages of a combination, or `[name]` for a single coverage."""
        if name in self.combinations:
            return list(self.combinations[name])
        if name in self.coverages:
            return [name]
        raise KeyError(f"{name!r} is neither a coverage {self.coverages} nor a combination {list(self.combinations)}")

    def _loss(self, coverage, caps):
        """Loss of one coverage per policy, from the claims clipped at `caps[coverage]` when there is a cap."""
        if caps is None or coverage not in caps:
            return self.policies[self._coverage_column(coverage, "loss")]
        rows = self.claims[self.claims["coverage"] == coverage]
        loss = rows[self._column("amount")].clip(upper=caps[coverage]) * rows[self._column("weight")]
        return loss.groupby(rows["row_id"]).sum().reindex(self.policies.index, fill_value=0.0)

    def table(self, models=(), training_set=None, partition=None, columns=(), task=None, coverage=None, caps=None):
        """Policy columns, the task outcome (`target`, `weight`) and one prediction column per model.

        `frequency` returns the policies selected for the coverage and `severity` claim rows; `pure_premium` returns
        the policies that selected at least one coverage. For `pure_premium`, `coverage` is a combination name (or a coverage name) and the target is its summed loss.
        `caps` maps a coverage to the upper bound of its claim amounts (see `target_caps`): the severity target and the
        pure premium loss are then computed from the clipped claims. `frequency` is not affected.
        """
        models = [models] if isinstance(models, str) else list(models)
        training_sets = [training_set] if isinstance(training_set, str) else list(training_set or [])
        partitions = [partition] if isinstance(partition, str) else partition
        columns = list(columns)
        if coverage is None and (task or models):
            names = list(self.combinations) if task == "pure_premium" else self.coverages
            if len(names) > 1:
                raise ValueError(f"coverage is required, choose one of {names}")
            coverage = names[0] if names else None

        policy = self.policies[columns]
        if task is None:
            df = policy.reset_index()
        elif task == "pure_premium":
            names = self.coverages_of(coverage) if coverage else self.coverages
            loss = sum(self._loss(name, caps) for name in names)
            chosen = pd.concat([self.policies[self._coverage_column(name, "selected")] for name in names], axis=1).any(
                axis=1
            )
            exposure = self.policies[self._column("exposure")]
            df = policy.assign(target=loss / exposure, weight=exposure)[chosen].reset_index()
        elif task == "frequency":
            exposure = self.policies[self._column("exposure")]
            count = self.policies[self._coverage_column(coverage, "claim_count")]
            chosen = self.policies[self._coverage_column(coverage, "selected")]
            df = policy.assign(target=count / exposure, weight=exposure)[chosen].reset_index()
        elif task == "severity":
            rows = self.claims[self.claims["coverage"] == coverage]
            amount = rows[self._column("amount")].clip(upper=(caps or {}).get(coverage))
            df = (
                rows[["claim_id", "row_id"]]
                .join(policy, on="row_id")
                .assign(target=amount, weight=rows[self._column("weight")])
            )
        else:
            raise ValueError(f"Unknown task {task!r}")

        selected = pd.Series(True, index=df.index)
        if partitions is not None:
            if not training_sets:
                raise ValueError("training_set is required to select a partition")
            masks = [df["row_id"].map(self.partition(ts)).isin(partitions) for ts in training_sets]
            if any(not masks[0].equals(mask) for mask in masks):
                raise ValueError(f"partition {partitions} differs between the training sets {training_sets}")
            selected = masks[0]
        if "weight" in df:
            selected &= df["weight"] > 0
        df = df[selected].reset_index(drop=True)

        for model in models:
            for ts in training_sets:
                name = model if len(training_sets) == 1 else f"{model}__{ts}"
                df[name] = df["row_id"].map(self.prediction(model, coverage, ts)).to_numpy()
        return df

    def load(self, features=(), outcomes=(), coverages=(), models=(), training_set=None, partition=None):
        """Policy-grain frame indexed by `row_id`: policy columns, `{outcome}_{coverage}` and `pred_{model}_{coverage}`.

        `outcomes` are `loss`, `claim_count`, `pure_premium` (loss / exposure) or `frequency` (claim_count / exposure),
        summed over the coverage or combination; policies without the coverage get 0. Predictions are in `table()` units.
        """
        features, outcomes, models = list(features), list(outcomes), list(models)
        coverages = [coverages] if isinstance(coverages, str) else list(coverages)
        # outcome -> (coverage column role summed over the coverages, divide by exposure)
        numerator = {
            "loss": ("loss", False),
            "claim_count": ("claim_count", False),
            "pure_premium": ("loss", True),
            "frequency": ("claim_count", True),
        }
        unknown = [outcome for outcome in outcomes if outcome not in numerator]
        if unknown:
            raise ValueError(f"Unknown outcomes {unknown}, choose from {list(numerator)}")
        if (models or partition is not None) and training_set is None:
            raise ValueError("training_set is required for models and partitions")

        df = self.policies[features]
        if partition is not None:
            df = df[self.partition(training_set).isin([partition] if isinstance(partition, str) else partition)]

        df = df.copy()
        exposure = self._column("exposure")
        for coverage in coverages:
            for outcome in outcomes:
                role, per_exposure = numerator[outcome]
                value = sum(
                    self.policies[self._coverage_column(name, role)] for name in self.coverages_of(coverage)
                ).reindex(df.index)
                if per_exposure:
                    value = value / self.policies.loc[df.index, exposure]
                df[f"{outcome}_{coverage}"] = value
        for model in models:
            for coverage in coverages:
                df[f"pred_{model}_{coverage}"] = (
                    self.prediction(model, coverage, training_set).reindex(df.index).to_numpy()
                )
        return df

    def predictions(self, models, training_sets):
        """Long format: row_id, model_name, coverage, training_set, partition, prediction."""
        models = [models] if isinstance(models, str) else list(models)
        training_sets = [training_sets] if isinstance(training_sets, str) else list(training_sets)
        runs = self.runs
        frames = []
        for run in runs[runs["model_name"].isin(models) & runs["training_set"].isin(training_sets)].itertuples():
            prediction = self.prediction(run.model_name, run.coverage, run.training_set)
            frames.append(
                pd.DataFrame(
                    {
                        "row_id": prediction.index,
                        "model_name": run.model_name,
                        "coverage": run.coverage,
                        "training_set": run.training_set,
                        "partition": prediction.index.map(self.partition(run.training_set)),
                        "prediction": prediction.to_numpy(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def metrics(self):
        """Saved metrics of all runs, with the run keys as columns."""
        frames = [
            pd.read_parquet(Path(run.path) / self.config.training_artifacts.files["metrics"]).assign(
                model_name=run.model_name, coverage=run.coverage, training_set=run.training_set
            )
            for run in self.runs.itertuples()
        ]
        return pd.concat(frames, ignore_index=True)
