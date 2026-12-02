"""Composable presentation tables for completed training runs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd


SummarySection = Callable[[Path, dict[str, str]], pd.DataFrame]


def metrics_table(run_directory: Path, files: dict[str, str]) -> pd.DataFrame:
    """Load the persisted metric table for one completed run."""

    metrics_path = run_directory / files["metrics"]
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Run metrics are not available: {metrics_path}")
    return pd.read_parquet(metrics_path)


SUMMARY_SECTIONS: dict[str, SummarySection] = {
    "metrics": metrics_table,
}


def build_summary_tables(
    run_directory: Path,
    files: dict[str, str],
    *,
    sections: Iterable[str],
) -> dict[str, pd.DataFrame]:
    """Build requested summary tables from independently registered sections.

    Add future presentation content by defining a focused section function and
    registering it in ``SUMMARY_SECTIONS``. The run recorder remains unaware
    of the implementation details of individual summary sections.
    """

    requested = tuple(sections)
    if not requested:
        raise ValueError("At least one summary section is required.")
    unknown = set(requested) - set(SUMMARY_SECTIONS)
    if unknown:
        available = ", ".join(sorted(SUMMARY_SECTIONS))
        raise ValueError(f"Unknown summary sections: {sorted(unknown)}. Available: {available}.")
    return {name: SUMMARY_SECTIONS[name](run_directory, files) for name in requested}
