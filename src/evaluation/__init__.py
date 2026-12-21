"""Benchmark sampling, double-blind inter-annotator agreement, and synthetic error injection
evaluation utilities for paper_est_v3.
"""

from __future__ import annotations

from typing import Any

_IAM_EXPORTS = frozenset(
    {
        "cohens_kappa",
        "intraclass_correlation",
        "evaluate_double_blind_annotations",
    }
)

_BENCH_EXPORTS = frozenset(
    {
        "BENCHMARK_SEED",
        "CATEGORY_METADATA",
        "TOLERANCE_SCAN_SCALES",
        "InjectedCase",
        "build_clean_gold_records",
        "evaluate_at_tolerance_scale",
        "inject_synthetic_errors",
        "render_backing_markdown_for_records",
        "run_error_injection_benchmark",
    }
)

_SAMPLER_EXPORTS = frozenset(
    {
        "SAMPLING_SEED",
        "run_sampler",
        "stratified_split_60_682",
        "verify_hard_closure",
    }
)

_MULTIMODEL_EXPORTS = frozenset(
    {
        "ModelRunSpec",
        "default_holdout60_model_specs",
        "evaluate_holdout60_models",
    }
)

__all__ = sorted(
    _IAM_EXPORTS | _BENCH_EXPORTS | _SAMPLER_EXPORTS | _MULTIMODEL_EXPORTS
)


def __getattr__(name: str) -> Any:
    if name in _IAM_EXPORTS:
        from src.evaluation import inter_annotator_metrics as _iam

        return getattr(_iam, name)
    if name in _BENCH_EXPORTS:
        from src.evaluation import error_injection_benchmark as _bench

        return getattr(_bench, name)
    if name in _SAMPLER_EXPORTS:
        from src.evaluation import corpus_sampler as _sampler

        return getattr(_sampler, name)
    if name in _MULTIMODEL_EXPORTS:
        from src.evaluation import multimodel_benchmark as _mmb

        return getattr(_mmb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
