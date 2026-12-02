"""Skrub-backed preprocessing profile builders."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from skrub import TableVectorizer


class ConfiguredFeatureTransformer(BaseEstimator, TransformerMixin):
    """Apply configuration-defined value treatments before table vectorization."""

    def __init__(
        self,
        categorical_columns: tuple[str, ...] = (),
        transformations: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        self.categorical_columns = categorical_columns
        self.transformations = transformations

    def fit(self, features: pd.DataFrame, y=None) -> "ConfiguredFeatureTransformer":
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        transformed = features.copy()
        for column, specification in (self.transformations or {}).items():
            if column not in transformed:
                continue
            kind = specification["kind"]
            if kind == "clip_upper":
                transformed[column] = transformed[column].clip(upper=specification["upper"])
            elif kind == "digitize":
                values = transformed[column]
                if replace := specification.get("replace"):
                    values = values.replace(replace)
                transformed[column] = np.digitize(values, bins=specification["bins"])
            elif kind == "map":
                transformed[column] = transformed[column].map(specification["values"]).astype(float)
            elif kind == "log":
                transformed[column] = np.log(transformed[column].astype(float))
            else:
                raise ValueError(f"Unsupported value transformation {kind!r} for {column!r}.")
        for column in self.categorical_columns:
            if column in transformed:
                # The categorical dtype stops TableVectorizer from parsing numeric-looking
                # labels such as "0" back to floats, so it applies its configured low- or
                # high-cardinality encoding.
                transformed[column] = transformed[column].astype("string").astype("category")
        return transformed

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return unchanged feature names for the following TableVectorizer."""

        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


def build_table_vectorizer(
    profile: Mapping[str, object],
) -> TableVectorizer | Pipeline:
    """Build a configurable skrub table-vectorizer pipeline.

    The vectorizer is fitted by the materializer on training rows only.
    Profiles can optionally declare value transformations and categorical
    columns; this permits multiple dataset-specific tables to share the same
    builder without introducing new builder types.
    """

    vectorizer = TableVectorizer(cardinality_threshold=profile["cardinality_threshold"])
    if not profile.get("categorical_columns") and not profile.get("transformations"):
        return vectorizer
    return Pipeline(
        [
            (
                "value_treatments",
                ConfiguredFeatureTransformer(
                    categorical_columns=tuple(profile.get("categorical_columns", ())),
                    transformations=profile.get("transformations", {}),
                ),
            ),
            ("table_vectorizer", vectorizer),
        ]
    )
