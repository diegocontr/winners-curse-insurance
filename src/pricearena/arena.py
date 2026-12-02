"""Pairwise matches and simultaneous markets between pricing models."""

from __future__ import annotations

import copy
from fnmatch import fnmatchcase
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance

from pricearena.approximation import predicted_loss_ratios
from pricearena.kpis import market_probabilities, side_metrics, win_probability
from pricearena.results import MarketResults, MatchResults
from riskcompare.training.metrics import gini

KINDS = ("trained", "composition", "recalibrated")
PAIRINGS = ("across", "within", "all")
CHECK_NODES = 512  # quadrature nodes of the convergence check of the Gini approximation


class Arena:
    """Market in which pure premium models compete for the policies of one partition.

    A model is its name in the catalog (a saved run, or predictions added with `catalog.add_predictions`) on
    `training_set` (a name or a list); `(name, training_set)` pins a model to one training set. With several training
    sets every model is played on each of them (labelled `name@training_set`), and `pairing` says which pairs play:
    `across` (different training sets, to simulate insurers without the same data), `within` (the same training set)
    or `all`. Default: `across` when there are several training sets, else `all`. Insurer `i` quotes `loading_i * prediction_i`
    per unit of exposure and wins a policy against `j` with probability `1 / (1 + exp(logit_slope * log(quote_i / quote_j)))`.
    `play_market` makes all listed insurers compete simultaneously, with win probabilities proportional to
    `quote_i ** (-logit_slope)`; `play_all` instead runs independent pairwise matches.

    `loading` is the default loading of every model: a number, or a function of the prediction series.
    `loadings` overrides it by model: `{model: number | function | {coverage: number}}`.
    `coverage` is a coverage or combination name, or a list of them (default: the combinations of the catalog).
    `config` is only needed to select models by `kind`. `caps` clips the claims of the evaluation target
    (see `catalog.target_caps`); by default the target is not clipped.
    `scale_to_target_mean=True` first rescales every prediction so that its exposure-weighted mean on the partition is
    that of the target (the convention of the paper, with `loading=1`). `raw=True` takes the predictions as the runs
    saved them, without the scale factors of `match_weighted_mean`. `Arena.pooled` joins the partitions of several
    arenas, for example the test folds of a k-fold design.

    Metrics, per insurer and match (`play`, `play_all`):
    - `share` of exposure won and `policy_share` of policies won (unweighted), `premium_won`, `loss_won`,
      `loss_ratio_won`, `loss_ratio_lost` (the lost policies valued at the insurer's own quote), `selection_ratio_won`
      and `selection_ratio_lost` (the loss over the unloaded predictions; the loading times the loss ratio for a
      constant loading, 1 for the whole book), `profit` and `profit_per_exposure_offered` / `profit_per_exposure_won`;
    - the Ginis of the predictions (see `pricearena.approximation`): `claims_gini` (g, the claims ranked by the
      insurer), `self_gini` (s, its predictions ranked by themselves), `cross_gini` (h, the rival's predictions
      ranked by the insurer's) and `overlap` (the insurer's predictions ranked by the rival's, over s: how much of
      the insurer's ranking the rival reproduces);
    - `predicted_loss_ratio_won` / `_lost`, the Gini approximation of the selection ratios, which assumes that both
      insurers quote predictions at the target mean (`scale_to_target_mean=True`, `loading=1`); `covariance`, of the
      log-predictions of the two insurers in that approximation, and `quadrature_error`, its largest change with
      512 instead of 256 Gauss-Hermite nodes.
    The markets (`play_market`) have the first group of metrics.
    """

    def __init__(
        self,
        catalog,
        *,
        training_set,
        loading,
        partition="test",
        coverage=None,
        logit_slope=2.0,
        loadings=None,
        config=None,
        caps=None,
        scale_to_target_mean=False,
        raw=False,
    ):
        self.catalog = catalog
        self.training_sets = self._as_list(training_set)
        self.loading = loading
        self.loadings = loadings or {}
        self.partition = partition
        self.coverage = self._as_list(coverage) or list(catalog.combinations or catalog.coverages)
        self.logit_slope = logit_slope
        self.config = config
        self.caps = caps
        self.scale_to_target_mean = scale_to_target_mean
        self.raw = raw
        self.parts = []  # the arenas of a pooled arena
        self._cache = {}

    @classmethod
    def pooled(cls, arenas):
        """One arena on the policies of all `arenas`, each policy priced by the models of its own arena.

        For example the test folds of the rotations of a k-fold design: every policy is priced (and scaled, with
        `scale_to_target_mean`) by the models trained without it. Each arena must have one training set; the
        pooled arena has the training set `pooled` and the settings (loadings, logit slope, ...) of the first.
        """
        arenas = list(arenas)
        if any(len(arena.training_sets) != 1 for arena in arenas):
            raise ValueError("Every pooled arena must have a single training set.")
        pooled = copy.copy(arenas[0])
        pooled.training_sets, pooled.parts, pooled._cache = ["pooled"], arenas, {}
        return pooled

    # Model references

    @staticmethod
    def _as_list(value):
        return [] if value is None else [value] if isinstance(value, str) else list(value)

    @staticmethod
    def _references(models):
        """A list of model references: a name or a `(name, training_set)` pair is one reference."""
        return [models] if isinstance(models, (str, tuple)) else list(models)

    @staticmethod
    def _spec(model, training_set):
        """(name, training set) of a model reference: a name uses `training_set`, a pair brings its own."""
        return (model, training_set) if isinstance(model, str) else tuple(model)

    @staticmethod
    def _labelled(specs):
        """(name, training set, label): the label is `name@training_set` when the models differ in training set."""
        several = len({training_set for _, training_set in specs}) > 1
        return [(name, ts, f"{name}@{ts}" if several else name) for name, ts in specs]

    def _kind(self, name):
        if name in self.config.recalibrated_models:
            return "recalibrated"
        return "composition" if name in self.config.composition_models else "trained"

    def _discover(self, coverages, training_set):
        """Models with a saved pure premium run on `training_set` for every coverage."""
        runs = self.catalog.runs
        runs = runs[
            (runs["task"] == "pure_premium") & (runs["training_set"] == training_set) & runs["coverage"].isin(coverages)
        ]
        count = runs.groupby("model_name")["coverage"].nunique()
        partial = sorted(count[count < len(coverages)].index)
        if partial:
            warnings.warn(
                f"Models skipped for lack of a run on every coverage {coverages} ({training_set}): {partial}",
                stacklevel=4,
            )
        return sorted(count[count == len(coverages)].index)

    def _expand(self, models, training_set):
        """Every model reference on each training set (a pair `(name, training_set)` keeps its own)."""
        training_sets = self._as_list(training_set) or self.training_sets
        return list(dict.fromkeys(self._spec(model, ts) for ts in training_sets for model in models))

    def _select(self, models, training_set, kind, exclude, coverages):
        if models is None or isinstance(models, str):
            specs = [
                (name, ts)
                for ts in self._as_list(training_set) or self.training_sets
                for name in self._discover(coverages, ts)
                if models is None or fnmatchcase(name, models)
            ]
        else:
            specs = self._expand(models, training_set)
        specs = self._labelled(specs)
        if kind is not None:
            kinds = set(self._as_list(kind))
            if kinds - set(KINDS):
                raise ValueError(f"kind must be among {KINDS}, got {sorted(kinds - set(KINDS))}")
            if self.config is None:
                raise ValueError("Selecting models by kind needs Arena(config=...).")
            specs = [spec for spec in specs if self._kind(spec[0]) in kinds]
        excluded = set(self._as_list(exclude))
        specs = [spec for spec in specs if spec[0] not in excluded and spec[2] not in excluded]
        if len(specs) < 2:
            raise ValueError(f"A match needs at least two models, found {[spec[2] for spec in specs]}.")
        return specs

    @staticmethod
    def _pairs(candidates, pairing):
        """Distinct matches among `candidates` (pairs of labelled models) allowed by `pairing`."""
        candidates = list(candidates)
        if pairing is None:
            several = len({spec[1] for pair in candidates for spec in pair}) > 1
            pairing = "across" if several else "all"
        if pairing not in PAIRINGS:
            raise ValueError(f"pairing must be among {PAIRINGS}, got {pairing!r}")
        pairs = {}
        for x, y in candidates:
            if x != y and (pairing == "all" or (x[1] == y[1]) == (pairing == "within")):
                pairs.setdefault(frozenset((x, y)), (x, y))
        if not pairs:
            raise ValueError(f"No match to play with pairing={pairing!r}.")
        return list(pairs.values())

    # Policies, predictions and Ginis, read once per coverage

    def _cached(self, key, compute):
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def _policies(self, coverage, training_sets):
        """`row_id`, `target` and `weight` of the policies of the partition, which must be the same for every
        training set in `training_sets`."""
        training_sets = tuple(dict.fromkeys(training_sets))

        def read():
            if self.parts:
                frames = [part._policies(coverage, part.training_sets) for part in self.parts]
                return pd.concat(frames, ignore_index=True)
            table = self.catalog.table(
                task="pure_premium",
                coverage=coverage,
                training_set=list(training_sets),
                partition=self.partition,
                caps=self.caps,
            )
            return table[["row_id", "target", "weight"]]

        return self._cached(("policies", coverage, training_sets), read)

    def _estimate(self, coverage, name, training_set):
        """Prediction of model `name` trained on `training_set` for each policy of the partition (an array)."""

        def read():
            if self.parts:
                return np.concatenate([part._estimate(coverage, name, part.training_sets[0]) for part in self.parts])
            policies = self._policies(coverage, [training_set])
            prediction = self.catalog.prediction(name, coverage, training_set, raw=self.raw)
            estimate = policies["row_id"].map(prediction).to_numpy(dtype=float)
            if not np.isfinite(estimate).all() or (estimate <= 0).any():
                raise ValueError(
                    f"The predictions of {name!r} ({training_set}, {coverage}) must be positive and finite."
                )
            if self.scale_to_target_mean:
                weight, target = policies["weight"].to_numpy(), policies["target"].to_numpy()
                estimate = estimate * (np.sum(weight * target) / np.sum(weight * estimate))
            return estimate

        return self._cached(("estimate", coverage, name, training_set), read)

    def _gini(self, coverage, values, score):
        """Gini of `values` ranked by the predictions of `score`: models `(name, training_set)`, or "target"."""

        def compute():
            policies = self._policies(coverage, [score[1]])
            y = policies["target"].to_numpy() if values == "target" else self._estimate(coverage, *values)
            return gini(y, self._estimate(coverage, *score), policies["weight"].to_numpy())

        return self._cached(("gini", coverage, values, score), compute)

    def _ranking(self, coverage, a, b, logit_slope):
        """Ranking metrics of the two sides of the match of models `a` and `b` (see `Arena`)."""
        ginis = {
            "self_a": self._gini(coverage, a, a), "self_b": self._gini(coverage, b, b),
            "claims_a": self._gini(coverage, "target", a), "claims_b": self._gini(coverage, "target", b),
            "cross_ab": self._gini(coverage, b, a), "cross_ba": self._gini(coverage, a, b),
        }  # fmt: skip
        try:
            predicted = predicted_loss_ratios(**ginis, logit_slope=logit_slope)
            check = predicted_loss_ratios(**ginis, logit_slope=logit_slope, n_nodes=CHECK_NODES)
            error = max(abs(predicted[key] - check[key]) for key in predicted)
        except ValueError as problem:
            warnings.warn(f"No Gini approximation for {a} against {b} ({coverage}): {problem}", stacklevel=4)
            predicted, error = (
                dict.fromkeys(["won_a", "won_b", "lost_a", "lost_b", "covariance_a", "covariance_b"]),
                None,
            )

        def side(x, y):  # x is the insurer, y its rival
            return {
                "claims_gini": ginis[f"claims_{x}"],
                "self_gini": ginis[f"self_{x}"],
                "cross_gini": ginis[f"cross_{x}{y}"],
                "overlap": ginis[f"cross_{y}{x}"] / ginis[f"self_{x}"],
                "predicted_loss_ratio_won": predicted[f"won_{x}"],
                "predicted_loss_ratio_lost": predicted[f"lost_{x}"],
                "covariance": predicted[f"covariance_{x}"],
                "quadrature_error": error,
            }

        return side("a", "b"), side("b", "a")

    def _loading(self, loadings, label, coverage, estimate):
        spec = loadings.get(label, self.loading)
        if isinstance(spec, dict):
            spec = spec[coverage]
        return spec(pd.Series(estimate)).to_numpy() if callable(spec) else spec

    @staticmethod
    def _check_n_sims(n_sims):
        if n_sims is not None and (isinstance(n_sims, bool) or not isinstance(n_sims, (int, np.integer)) or n_sims < 1):
            raise ValueError("n_sims must be a positive integer or None.")

    # Matches, markets and quality

    def _run(self, pairs, coverage, loadings, logit_slope, n_sims, seed):
        self._check_n_sims(n_sims)
        specs = list(dict.fromkeys(spec for pair in pairs for spec in pair))
        loadings = {**self.loadings, **(loadings or {})}
        logit_slope = self.logit_slope if logit_slope is None else logit_slope
        rng = np.random.default_rng(seed)
        rows, probabilities = [], {}
        for name in self._as_list(coverage) or self.coverage:
            policies = self._policies(name, [spec[1] for spec in specs])
            weight, loss_rate = policies["weight"].to_numpy(dtype=float), policies["target"].to_numpy(dtype=float)
            estimates = {label: self._estimate(name, model, ts) for model, ts, label in specs}
            quotes = {
                label: self._loading(loadings, label, name, estimates[label]) * estimates[label] for label in estimates
            }
            for label, quote in quotes.items():
                if not np.isfinite(quote).all() or (quote <= 0).any():
                    raise ValueError(f"Quotes of {label!r} must be positive and finite for coverage {name!r}.")
            for (*model_a, a), (*model_b, b) in pairs:
                probability = win_probability(quotes[a], quotes[b], logit_slope)
                probabilities[(a, b, name)] = pd.Series(probability, index=policies["row_id"])
                ranking_a, ranking_b = self._ranking(name, tuple(model_a), tuple(model_b), logit_slope)
                outcomes = (
                    [probability]
                    if n_sims is None
                    else [rng.random(len(probability)) < probability for _ in range(n_sims)]
                )
                for won_a in outcomes:
                    for insurer, rival, won, ranking in ((a, b, won_a, ranking_a), (b, a, 1 - won_a, ranking_b)):
                        loading = quotes[insurer] / estimates[insurer]
                        rows.append(
                            {
                                "coverage": name,
                                "insurer": insurer,
                                "rival": rival,
                                **side_metrics(weight, loss_rate, estimates[insurer], loading, won),
                                **ranking,
                            }
                        )
        rows = pd.DataFrame(rows)
        if n_sims is None:
            return MatchResults(rows, None, probabilities, None)
        grouped = rows.groupby(["coverage", "insurer", "rival"], sort=False)
        mean, std = grouped.mean().reset_index(), grouped.std().reset_index()
        rows.insert(0, "simulation", grouped.cumcount())
        return MatchResults(mean, std, probabilities, n_sims, rows)

    def play(
        self,
        models_a,
        models_b,
        *,
        training_set=None,
        pairing=None,
        coverage=None,
        loadings=None,
        logit_slope=None,
        n_sims=None,
        seed=None,
    ):
        """The matches of every model of `models_a` against every model of `models_b` (a model reference or a list),
        on every coverage of the arena (or `coverage`).

        For example `arena.play("ebm", "glm")`, or `arena.play(direct, composed)` for every direct model against every
        composed one. With several training sets there is one match per allowed pair of training sets (see
        `pairing`), for example `a@half_ab` vs `b@half_cd` and `a@half_cd` vs `b@half_ab` for `across`. To fix the
        training set of each model use `(name, training_set)` references. `logit_slope` replaces the arena's.
        By default the outcome is the expectation under the win probabilities; with `n_sims` the winner of each
        policy is drawn `n_sims` times (Monte Carlo) and the table holds the mean over the draws.
        """
        specs_a = self._expand(self._references(models_a), training_set)
        specs_b = self._expand(self._references(models_b), training_set)
        labelled = {spec[:2]: spec for spec in self._labelled(list(dict.fromkeys(specs_a + specs_b)))}
        pairs = self._pairs(((labelled[a], labelled[b]) for a in specs_a for b in specs_b), pairing)
        return self._run(pairs, coverage, loadings, logit_slope, n_sims, seed)

    def play_all(
        self,
        models=None,
        *,
        training_set=None,
        pairing=None,
        kind=None,
        exclude=(),
        coverage=None,
        loadings=None,
        logit_slope=None,
        n_sims=None,
        seed=None,
    ):
        """Every pair of models on every coverage of the arena (or `coverage`).

        `models` is a list of model references, a glob pattern on the model names, or None for all the models
        with a saved pure premium run on every coverage. `training_set` is one name or a list that replaces the
        training sets of the arena; `pairing` is `across`, `within` or `all` (see `Arena`).
        `kind` keeps only `trained`, `composition` or `recalibrated` models (needs `config`); `exclude` drops
        model names or labels. Predictions added with `catalog.add_predictions` are only played when listed in `models`.
        The pairs are played in the order of `models`: the first against the others, then the second, ...
        """
        specs = self._select(models, training_set, kind, exclude, self._as_list(coverage) or self.coverage)
        return self._run(self._pairs(combinations(specs, 2), pairing), coverage, loadings, logit_slope, n_sims, seed)

    def play_market(
        self,
        models,
        *,
        training_set=None,
        coverage=None,
        loadings=None,
        logit_slope=None,
        n_sims=None,
        seed=None,
    ) -> MarketResults:
        """All listed models compete simultaneously for each policy on each coverage.

        `models` is an explicit list of model references, with at least two distinct resolved references.
        Names expand over `training_set` (or the arena's training sets); `(name, training_set)` pins an insurer
        to one training set. All resolved references enter one market, with labels `name@training_set` when
        training sets differ. Loading overrides use these labels, as in `play`. `logit_slope` replaces the arena's.

        Positive, finite quotes give win probabilities proportional to `quote ** (-logit_slope)`.
        Every policy is purchased from exactly one insurer: there is no outside option. By default metrics
        use these probabilities as weights. With a positive integer `n_sims`, draw one categorical winner
        per policy and simulation; return the mean and standard deviation of the simulated metrics.
        Lost-policy metrics refer to all policies purchased from any other insurer, at the insurer's own quote.
        """
        if models is None or isinstance(models, str):
            raise TypeError("play_market needs an explicit list of model references.")
        specs = self._labelled(self._expand(models, training_set))
        if len(specs) < 2:
            raise ValueError("A market needs at least two distinct model references.")
        self._check_n_sims(n_sims)

        labels = [label for _, _, label in specs]
        loadings = {**self.loadings, **(loadings or {})}
        logit_slope = self.logit_slope if logit_slope is None else logit_slope
        rng = np.random.default_rng(seed)
        rows, probabilities = [], {}
        for name in self._as_list(coverage) or self.coverage:
            policies = self._policies(name, [spec[1] for spec in specs])
            weight, loss_rate = policies["weight"].to_numpy(dtype=float), policies["target"].to_numpy(dtype=float)
            estimates = {label: self._estimate(name, model, ts) for model, ts, label in specs}
            factors = {label: self._loading(loadings, label, name, estimates[label]) for label in labels}
            quotes = np.column_stack([factors[label] * estimates[label] for label in labels])
            if not np.isfinite(quotes).all() or (quotes <= 0).any():
                raise ValueError(f"Market quotes must be positive and finite for coverage {name!r}.")
            probability = market_probabilities(quotes, logit_slope)
            probabilities[name] = pd.DataFrame(probability, index=policies["row_id"], columns=labels)
            if n_sims is not None:
                cumulative = probability.cumsum(axis=1)
                cumulative[:, -1] = 1.0
            for _ in range(1 if n_sims is None else n_sims):
                if n_sims is not None:
                    winner = (rng.random((len(policies), 1)) >= cumulative).sum(axis=1)
                for i, label in enumerate(labels):
                    won = probability[:, i] if n_sims is None else winner == i
                    rows.append(
                        {
                            "coverage": name,
                            "insurer": label,
                            **side_metrics(weight, loss_rate, estimates[label], factors[label], won),
                        }
                    )
        rows = pd.DataFrame(rows)
        if n_sims is None:
            return MarketResults(rows, None, probabilities, None)
        grouped = rows.groupby(["coverage", "insurer"], sort=False)
        return MarketResults(grouped.mean().reset_index(), grouped.std().reset_index(), probabilities, n_sims)

    def quality(self, models, *, training_set=None, coverage=None) -> pd.DataFrame:
        """One row per coverage and model (`insurer`): how its predictions price and rank the policies of the
        partition, before any competition.

        `premium_deviance` (Tweedie deviance with power 1.5), `claims_gini` and `self_gini` (see `Arena`),
        `loss_ratio` (loss over prediction on all the policies), `policies`, `policies_with_loss` and `loss`.
        """
        specs = self._labelled(self._expand(self._references(models), training_set))
        rows = []
        for name in self._as_list(coverage) or self.coverage:
            for model, ts, label in specs:
                policies = self._policies(name, [ts])
                y, w = policies["target"].to_numpy(), policies["weight"].to_numpy()
                p = self._estimate(name, model, ts)
                rows.append(
                    {
                        "coverage": name,
                        "insurer": label,
                        "premium_deviance": mean_tweedie_deviance(y, p, power=1.5, sample_weight=w),
                        "claims_gini": self._gini(name, "target", (model, ts)),
                        "self_gini": self._gini(name, (model, ts), (model, ts)),
                        "loss_ratio": np.sum(y * w) / np.sum(p * w),
                        "policies": len(y),
                        "policies_with_loss": int((y > 0).sum()),
                        "loss": float(np.sum(y * w)),
                    }
                )
        return pd.DataFrame(rows)
