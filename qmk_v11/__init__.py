"""
qmk_v11/__init__.py

QMK-RVC-V11 Package:
1. `THERMO-GATE-01`: SI-2019 Exergy, Landauer, Szilard & Relativistic Pair-Threshold Engine
   with Hard Overclaim Vetoes (`INV-TH-01..04`).
2. `qnd_lindblad_sil`: Silicon-in-the-Loop CPTP Lindblad Microcavity Co-Simulation coupled
   `0-LSB` to `rtl/qmk_v11_qnd_cavity_controller.sv` (`100.0 MHz`, `0`-cycle ODOS cutoff).
3. `bom_v11`: Two-Tier Laboratory Blueprint BOM (`Minimal Benchtop` vs. `Serious Institutional`).

OP02-AST-clean: 0 semicolons, 0 tabs.
"""

from qmk_v11.qnd_lindblad_sil import (
    ArmSimulationSummary,
    HardwareQndControllerModel,
    RtlQndCycleOut,
    cptp_lindblad_step,
    run_four_arm_qnd_benchmark,
    sweep_critical_control_latency,
)
from qmk_v11.thermo_gate_01 import (
    ANCHOR_ENERGY_NJ,
    ANCHOR_POWER_MW,
    PAIR_E_PLUS_E_MINUS_J,
    ThermoGateParams,
    ThermoGateVerdict,
    canonical_operating_points,
    energy_scale_comparison_table,
    evaluate_thermo_gate,
    landauer_bit_energy_j,
)
from qmk_v11.wiseman_milburn_sme import (
    SmeStageResult,
    check_f_v11_6_physical_agreement,
    evaluate_sme_stage,
    run_c0_c1_c2_hierarchy_benchmark,
    sweep_gamma_m_tradeoff_hump,
)

__version__ = "11.3.0"

__all__ = [
    "ANCHOR_ENERGY_NJ",
    "ANCHOR_POWER_MW",
    "ArmSimulationSummary",
    "HardwareQndControllerModel",
    "PAIR_E_PLUS_E_MINUS_J",
    "RtlQndCycleOut",
    "SmeStageResult",
    "ThermoGateParams",
    "ThermoGateVerdict",
    "canonical_operating_points",
    "check_f_v11_6_physical_agreement",
    "cptp_lindblad_step",
    "energy_scale_comparison_table",
    "evaluate_sme_stage",
    "evaluate_thermo_gate",
    "landauer_bit_energy_j",
    "run_c0_c1_c2_hierarchy_benchmark",
    "run_four_arm_qnd_benchmark",
    "sweep_critical_control_latency",
    "sweep_gamma_m_tradeoff_hump",
]
