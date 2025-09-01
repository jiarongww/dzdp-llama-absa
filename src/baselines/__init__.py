"""Baseline implementations."""

from .bert_crf_stub import (
    BERTCRFBaseline, compute_rouge_improvement, 
    evaluate_against_baseline
)

__all__ = [
    "BERTCRFBaseline", "compute_rouge_improvement",
    "evaluate_against_baseline"
]
