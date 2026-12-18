"""
qmk_v12/__init__.py

QMK-RVC-V12 (`REV-1.2`) Package:
1. `twin_intercom_sil`: N = 1..12 Super-Decoherence, Wiseman-Milburn `C0/C1/C2` & Heisenberg
   Metrology SIL Engine coupled `0-LSB` to `rtl/qmk_v12_n_twin_intercom.sv` (`100.0 MHz`).
2. `renormalization_transducer`: Multi-Substrate Perspective Fiber, Bounded Renormalization
   Ladder ("Maus-to-Lean4" veto preservation `INV-V12-02`), Tomographic Nullspace Elimination,
   and THERMO-GATE-01 Intercom Energy Accounting.
3. `bom_v12`: Two-Tier Multi-Twin Pre-Experiment Intercom BOM (`Tier A2` EUR 14,800 N=2 MZI
   Gradiometer Demo & `Tier B12` EUR 192,000 N=12 FALCON V7.0.2 Cavity-QED Array).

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
    MultiTwinWisemanPoint,
    NUM_TWINS_FALCON,
    TwinScalingPoint,
    check_f_v12_7_multi_twin_agreement,
    huelga_optimal_twin_count,
    run_n_twin_c0_c1_c2_wiseman_benchmark,
    run_n_twin_heisenberg_benchmark,
)

__version__ = "12.2.0"

__all__ = [
    "HardwareTwinIntercom12Model",
    "Intercom12CycleOut",
    "MAX_RENORM_DEPTH",
    "MultiTwinWisemanPoint",
    "NUM_TWINS_FALCON",
    "RenormalizedClaimState",
    "SubstratePerspectiveNode",
    "TransductionReport",
    "TwinScalingPoint",
    "check_f_v12_7_multi_twin_agreement",
    "coarse_grain_renormalization_step",
    "compute_pairwise_perspective_divergence",
    "evaluate_intercom_transduction",
    "evaluate_v12_intercom_bom",
    "huelga_optimal_twin_count",
    "run_n_twin_c0_c1_c2_wiseman_benchmark",
    "run_n_twin_heisenberg_benchmark",
]
