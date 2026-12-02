"""Steps shared by the prepare notebooks (data_preparation), which turn raw data into the catalog of a dataset.

A catalog has a `policies` table (one row per policy and period, keyed by `row_id`, with `contract_id`,
`split_number`, `exposure`, the columns of each coverage and the rating variables) and a `claims` table (`claim_id`,
`row_id`, `coverage`, `amount`, `weight`). See `ResultsCatalog` for the invariants it must satisfy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from riskcompare.catalog import ResultsCatalog

# Column of each table that plays each role, the same in every prepared dataset
ROLES = {"policies": {"exposure": "exposure"}, "claims": {"amount": "amount", "weight": "weight"}}


def coverage_columns(coverage):
    """Names of the `policies` columns of one coverage: bought (`selected`), its `claim_count` and its `loss`."""
    return {"selected": f"{coverage}_selected", "claim_count": f"claim_count_{coverage}", "loss": f"loss_{coverage}"}


def random_split_numbers(contract_id, seed, n_values):
    """One uniform draw in `0, ..., n_values - 1` per contract, shared by all its rows.

    Reproducible from the seed and independent of the row order: the contracts are sorted before drawing.
    """
    contracts = np.sort(contract_id.unique())
    draws = np.random.default_rng(seed).integers(0, n_values, size=len(contracts))
    return contract_id.map(pd.Series(draws, index=contracts)).astype(int)


def kfold_split_numbers(contract_id, n_folds, seed):
    """The fold of each contract in a shuffled `KFold(n_folds, random_state=seed)` of the sorted contracts."""
    contracts = np.sort(contract_id.unique())
    folds = pd.Series(index=contracts, dtype="int64")
    for fold, (_, positions) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(contracts)):
        folds.loc[contracts[positions]] = fold
    return contract_id.map(folds).astype(int)


def write_catalog(catalog_dir, *, policies, claims, coverages, features, split, metadata=None):
    """Write the catalog to `catalog_dir` and return it, validated.

    `policies` must have `row_id`, `contract_id`, `split_number`, `exposure`, the columns of each of `coverages`
    (see `coverage_columns`) and the rating variables `features`; they are written in that order. `split` describes
    how `split_number` was drawn and `metadata` is extra provenance for `manifest.json`.
    """
    columns = {coverage: coverage_columns(coverage) for coverage in coverages}
    coverage_policy_columns = [column for names in columns.values() for column in names.values()]
    policies = policies[["row_id", "contract_id", "split_number", "exposure", *coverage_policy_columns, *features]]
    return ResultsCatalog.write(
        catalog_dir, policies=policies, claims=claims, coverages=columns, roles=ROLES, split=split, metadata=metadata
    )
