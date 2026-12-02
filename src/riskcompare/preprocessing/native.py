"""Preprocessing for estimators that handle categorical values natively."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NativeCategoricalPreprocessor:
    """Preserve the configured feature columns without encoding them."""

    feature_names: tuple[str, ...]

    def fit(self, features: pd.DataFrame) -> "NativeCategoricalPreprocessor":
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        return features.loc[:, self.feature_names].copy()

    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        return self.fit(features).transform(features)

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)
