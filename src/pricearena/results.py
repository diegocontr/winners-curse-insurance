"""Results of pairwise matches and simultaneous markets between pricing models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MatchResults:
    """Outcome of one or several matches.

    `table` has one row per (coverage, insurer, rival): the metrics of `insurer` in its match against `rival`.
    With Monte Carlo (`n_sims` draws) the table holds the mean over the draws and `std` their standard deviation.
    `probabilities` maps (insurer, rival, coverage) to the series, indexed by `row_id`, of the probability that
    `insurer` wins each policy.
    `draws` retains the individual simulated metrics, with a zero-based `simulation` column.
    """

    table: pd.DataFrame
    std: pd.DataFrame | None
    probabilities: dict
    n_sims: int | None
    draws: pd.DataFrame | None = None

    def get_table(self, std: bool = False) -> pd.DataFrame:
        """Return the metrics table; `std=True` returns the standard deviations over the Monte Carlo draws."""

        if std and self.std is None:
            raise ValueError("The matches were not simulated: there is no standard deviation.")
        return (self.std if std else self.table).copy()

    def by_match(self, std: bool = False) -> pd.DataFrame:
        """One row per match and coverage: `insurer_a`, `insurer_b` and every metric of each, suffixed `_a` and `_b`.

        Side A is the insurer of the first row of the match in `table` (the first model of the pair played).
        """
        table = self.get_table(std)
        matches = pd.DataFrame(
            {"coverage": table["coverage"], "match": map(frozenset, zip(table["insurer"], table["rival"]))}
        )
        first = ~matches.duplicated().to_numpy()
        sides = table[first].merge(
            table[~first],
            left_on=["coverage", "insurer", "rival"],
            right_on=["coverage", "rival", "insurer"],
            suffixes=("_a", "_b"),
        )
        return sides.drop(columns=["rival_a", "rival_b"])

    def _coverage(self, coverage: str | None) -> str:
        coverages = list(self.table["coverage"].unique())
        if coverage is None:
            if len(coverages) > 1:
                raise ValueError(f"coverage is required, choose one of {coverages}")
            return coverages[0]
        return coverage

    def matrix(self, metric: str, coverage: str | None = None) -> pd.DataFrame:
        """One `metric` of one coverage as an insurer (rows) by rival (columns) grid."""

        rows = self.table[self.table["coverage"] == self._coverage(coverage)]
        return rows.pivot(index="insurer", columns="rival", values=metric)

    def win_probability(self, insurer: str, rival: str, coverage: str | None = None) -> pd.Series:
        """Probability that `insurer` wins each policy of the match against `rival`."""

        coverage = self._coverage(coverage)
        if (insurer, rival, coverage) in self.probabilities:
            return self.probabilities[(insurer, rival, coverage)]
        return 1 - self.probabilities[(rival, insurer, coverage)]


@dataclass(frozen=True)
class MarketResults:
    """Outcome of a simultaneous market, with one metrics row per (coverage, insurer).

    `probabilities` maps each coverage to a DataFrame indexed by `row_id`, with one column per insurer.
    These are the theoretical probabilities, including when metrics are simulated. With Monte Carlo,
    `table` holds the mean of the metrics over draws and `std` their sample standard deviation.
    """

    table: pd.DataFrame
    std: pd.DataFrame | None
    probabilities: dict
    n_sims: int | None

    def get_table(self, std: bool = False) -> pd.DataFrame:
        """Return the metrics, or their standard deviations over Monte Carlo draws with `std=True`."""
        if std and self.std is None:
            raise ValueError("The market was not simulated: there is no standard deviation.")
        return (self.std if std else self.table).copy()

    def get_probabilities(self, coverage: str | None = None) -> pd.DataFrame:
        """Policy-level win probabilities of every insurer; `coverage` is needed for several coverages."""
        if coverage is None:
            if len(self.probabilities) > 1:
                raise ValueError(f"coverage is required, choose one of {list(self.probabilities)}")
            coverage = next(iter(self.probabilities))
        return self.probabilities[coverage].copy()

    def win_probability(self, insurer: str, coverage: str | None = None) -> pd.Series:
        """Probability that `insurer` wins each policy against all other insurers in the market."""
        return self.get_probabilities(coverage)[insurer]
