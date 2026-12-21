"""Wave 3 Module C: Cold-Region N-to-Salinity Decision Boundary, Copula-Sobol Uncertainty,
Overwinter Anaerobic Digester Thermal Interval Propagation, and IPCC AR6 GHG Budget.

Strictly isolated from `dairy_wastewater_llm` and `src/engine_v2`.
"""

from .copula_sobol_boundary_simulator import (
    CODE_COMMIT,
    DATA_VERSION,
    DERIVED_SEEDS,
    GLOBAL_SEED,
    PREREG_HASH,
    run_full_module_c_simulation,
    verify_u1_interval_alignment_with_module_b,
)

__all__ = [
    "PREREG_HASH",
    "DATA_VERSION",
    "CODE_COMMIT",
    "GLOBAL_SEED",
    "DERIVED_SEEDS",
    "run_full_module_c_simulation",
    "verify_u1_interval_alignment_with_module_b",
]
