"""Reusable model-evaluation analyses."""

from riskcompare.evaluation.calibration import CalibrationResult, compute_calibration
from riskcompare.evaluation.scores import ScoresResult, compute_scores
from riskcompare.evaluation.segmented import SegmentedAnalysisResult, segmented_analysis

__all__ = [
    "CalibrationResult",
    "ScoresResult",
    "SegmentedAnalysisResult",
    "compute_calibration",
    "compute_scores",
    "segmented_analysis",
]
