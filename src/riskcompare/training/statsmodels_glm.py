"""scikit-learn-style adapter for statsmodels generalized linear models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin


class StatsmodelsGLMRegressor(RegressorMixin, BaseEstimator):
    """Adapt ``statsmodels.GLM`` to the fit/predict interface used by training."""

    def __init__(
        self,
        *,
        family: str,
        power: float | None = None,
        link: str | None = None,
        fit_intercept: bool = True,
    ) -> None:
        self.family = family
        self.power = power
        self.link = link
        self.fit_intercept = fit_intercept

    def _family(self):
        link = {"log": sm.families.links.Log(), "identity": sm.families.links.Identity()}.get(self.link)
        family_parameters = {"link": link} if link is not None else {}
        if self.family == "poisson":
            return sm.families.Poisson(**family_parameters)
        if self.family == "gamma":
            return sm.families.Gamma(**family_parameters)
        if self.family == "tweedie":
            if self.power is None:
                raise ValueError("The statsmodels Tweedie GLM requires a 'power' parameter.")
            return sm.families.Tweedie(var_power=self.power, **family_parameters)
        raise ValueError(f"Unsupported statsmodels GLM family {self.family!r}.")

    def _design_matrix(self, features: pd.DataFrame) -> np.ndarray:
        design_matrix = np.asarray(features, dtype=float)
        if self.fit_intercept:
            return sm.add_constant(design_matrix, has_constant="add")
        return design_matrix

    def fit(self, features: pd.DataFrame, target: pd.Series, sample_weight: pd.Series):
        """Fit a statsmodels GLM using sample weights as frequency weights."""

        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        model = sm.GLM(
            target.to_numpy(dtype=float),
            self._design_matrix(features),
            family=self._family(),
            freq_weights=sample_weight.to_numpy(dtype=float),
        )
        self.result_ = model.fit()
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return mean predictions for feature rows."""

        return np.asarray(self.result_.predict(self._design_matrix(features)), dtype=float)
