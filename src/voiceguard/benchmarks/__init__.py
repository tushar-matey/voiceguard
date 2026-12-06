"""Evaluation and benchmark runners for VoiceGuard (accuracy, 100k scale, HTTP load)."""

from voiceguard.benchmarks.http_load import HttpLoadResult, run_http_load_test
from voiceguard.benchmarks.labelled_eval import LabelledEvalResult, run_labelled_evaluation
from voiceguard.benchmarks.synthetic_scale import ScaleBenchmarkResult, run_scale_benchmark

__all__ = [
    "HttpLoadResult",
    "LabelledEvalResult",
    "ScaleBenchmarkResult",
    "run_http_load_test",
    "run_labelled_evaluation",
    "run_scale_benchmark",
]
