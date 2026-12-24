"""Offline evaluation for single-decision tool-calling traces."""
from .evaluator import InputError, build_report, evaluate, evaluate_trials, markdown, read_rows

__version__ = "0.3.0"
__all__ = ["InputError", "build_report", "evaluate", "evaluate_trials", "markdown", "read_rows"]
