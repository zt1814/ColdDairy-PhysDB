"""Wave 3 Module B: Mechanistic-ML Hybrid Modeling, H1/H2 Validation, Conformal/AD & TreeSHAP Audit.

Strictly isolated from `dairy_wastewater_llm` and `src/engine_v2`.
Avoids `pandas` and `pyarrow` to maintain clean NumPy 2.x ABI compatibility.
"""

from .hybrid_modeling_pipeline import run_wave3_module_b_pipeline

__all__ = ["run_wave3_module_b_pipeline"]
