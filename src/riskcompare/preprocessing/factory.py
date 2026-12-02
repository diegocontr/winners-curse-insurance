"""Select a fitted-feature transformer from a model preprocessing profile."""

from __future__ import annotations

from typing import Any

from riskcompare.config import Config, PreprocessingProfileConfig
from riskcompare.preprocessing.native import NativeCategoricalPreprocessor
from riskcompare.preprocessing.skrub import build_table_vectorizer


def build_preprocessor(
    config: Config,
    profile: PreprocessingProfileConfig,
    feature_columns: tuple[str, ...],
) -> Any:
    """Create the unfitted transformer named by a reusable profile."""

    builder = profile.parameters.get("builder")
    if builder == "native_categorical":
        return NativeCategoricalPreprocessor(feature_columns)

    if builder == "skrub_table_vectorizer":
        return build_table_vectorizer(profile.parameters)

    raise NotImplementedError(f"Unsupported preprocessing builder {builder!r} for profile {profile.name!r}.")
