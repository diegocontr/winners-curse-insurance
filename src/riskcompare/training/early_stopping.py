"""CatBoost with its number of trees chosen by early stopping on contracts held out from the training rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split


class EarlyStoppedCatBoost:
    """A `CatBoostRegressor` whose number of trees is chosen on a validation set drawn from the training rows.

    `fit` holds out `validation_fraction` of the contracts of the training rows (every row of a contract on the same
    side; `contract_ids` maps a row_id to its contract), fits on the rest until the weighted validation loss has not
    improved for `patience` trees, and keeps the best number of trees. With `refit_full_training`, it then refits on
    every training row with that number of trees. With `stratify_positive`, the draw is stratified by whether the
    contract has a positive target (for frequency models). The other keyword arguments go to `CatBoostRegressor`.

    The contract ids are only needed to fit: they are not saved with the model.
    """

    def __init__(
        self,
        contract_ids: pd.Series,
        *,
        validation_fraction: float = 0.2,
        patience: int = 50,
        random_state: int | None = None,
        refit_full_training: bool = True,
        stratify_positive: bool = False,
        **catboost_parameters,
    ) -> None:
        self.contract_ids = contract_ids
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.random_state = random_state
        self.refit_full_training = refit_full_training
        self.stratify_positive = stratify_positive
        self.catboost_parameters = catboost_parameters
        self.estimator = CatBoostRegressor(**catboost_parameters)

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight: pd.Series | None = None) -> EarlyStoppedCatBoost:
        if sample_weight is None:
            sample_weight = pd.Series(1.0, index=X.index)
        codes, contracts = pd.factorize(self.contract_ids.loc[X.index])
        rows_of_contract = pd.Series(codes).groupby(codes).indices
        fit_contracts, validation_contracts = train_test_split(
            np.arange(len(contracts)),
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=y.gt(0).groupby(codes).any().to_numpy() if self.stratify_positive else None,
        )
        fit_rows = np.concatenate([rows_of_contract[contract] for contract in fit_contracts])
        validation_rows = np.concatenate([rows_of_contract[contract] for contract in validation_contracts])
        validation = Pool(
            X.iloc[validation_rows],
            y.iloc[validation_rows],
            weight=sample_weight.iloc[validation_rows],
            cat_features=self.catboost_parameters.get("cat_features"),
        )
        estimator = CatBoostRegressor(**self.catboost_parameters)
        estimator.fit(
            X.iloc[fit_rows],
            y.iloc[fit_rows],
            sample_weight=sample_weight.iloc[fit_rows],
            eval_set=validation,
            early_stopping_rounds=self.patience,
            use_best_model=True,
        )
        self.iterations_ = int(estimator.get_best_iteration() + 1)
        if self.refit_full_training:
            estimator = CatBoostRegressor(**{**self.catboost_parameters, "iterations": self.iterations_})
            estimator.fit(X, y, sample_weight=sample_weight)
        self.estimator = estimator
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X)

    def __getstate__(self):
        return {**self.__dict__, "contract_ids": None}
