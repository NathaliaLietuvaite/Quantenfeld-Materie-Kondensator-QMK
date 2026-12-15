"""
qmk_v12/__init__.py

QMK-RVC-V12 Package:
1. `twin_intercom_sil`: N = 1..12 Super-Decoherence & Heisenberg Metrology SIL Engine coupled
   `0-LSB` to `rtl/qmk_v12_n_twin_intercom.sv` (`100.0 MHz`, `INV-V12-01` anti-clone bus guard).
2. `renormalization_transducer`: Multi-Substrate Perspective Fiber, Bounded Renormalization
   Ladder ("Maus-to-Lean4" veto preservation `INV-V12-02`), Tomographic Nullspace Elimination,
   and THERMO-GATE-01 Intercom Energy Accounting.
3. `bom_v12`: Two-Tier Multi-Twin Intercom BOM (`Tier A2` EUR 14,800 N=2 Gradiometer &
   `Tier B12` EUR 192,000 N=12 FALCON V7.0.2 Spine Array).

OP02-AST-clean: 0 semicolons, 0 tabs.
"""

from qmk_v12.bom_v12 import evaluate_v12_intercom_bom
from qmk_v12.renormalization_transducer import (
    MAX_RENORM_DEPTH,
    RenormalizedClaimState,
    SubstratePerspectiveNode,
    TransductionReport,
    coarse_grain_renormalization_step,
    compute_pairwise_perspective_divergence,
    evaluate_intercom_transduction,
)
from qmk_v12.twin_intercom_sil import (
    HardwareTwinIntercom12Model,
    Intercom12CycleOut,
    NUM_TWINS_FALCON,
    TwinScalingPoint,
    huelga_optimal_twin_count,
    run_n_twin_heisenberg_benchmark,
)

__version__ = "12.0.0"

__all__ = [
    "HardwareTwinIntercom12Model",
    "Intercom12CycleOut",
    "MAX_RENORM_DEPTH",
    "NUM_TWINS_FALCON",
    "RenormalizedClaimState",
    "SubstratePerspectiveNode",
    "TransductionReport",
    "TwinScalingPoint",
    "coarse_grain_renormalization_step",
    "compute_pairwise_perspective_divergence",
    "evaluate_intercom_transduction",
    "evaluate_v12_intercom_bom",
    "huelga_optimal_twin_count",
    "run_n_twin_heisenberg_benchmark",
]
