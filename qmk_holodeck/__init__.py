"""
qmk_holodeck/__init__.py

4-Stage Multimodal Holodeck & Relativistic Dual-Bubble Interplanetary Avatar
Control-Theory, Passivity, Sensorimotor Physics, and Silicon-in-the-Loop Package
(`QMK-HOLODECK-AVATAR` REV-1.0, anchored to `FALCON V7.0.2`, `QMK-RVC-V12`,
`THERMO-GATE-01`, and `NCT-GATE-01`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from qmk_holodeck.bom_holodeck import evaluate_holodeck_two_tier_bom
from qmk_holodeck.dual_bubble_mmt import (
    EARTH_MARS_OWLT_MAX_S,
    EARTH_MARS_OWLT_MIN_S,
    HardwareHolodeckAvatarCtrlModel,
    run_dual_bubble_mars_cleavage_benchmark,
    evaluate_nct_depot_owlt_envelope,
)
from qmk_holodeck.four_stage_haptics import (
    evaluate_colgate_schenkel_hierarchy,
    evaluate_cutaneous_thermal_effusivity,
    evaluate_eight_cable_mars_offload,
    evaluate_four_stage_partition_of_unity,
    evaluate_ultrasonic_phased_array,
)

__all__ = [
    "EARTH_MARS_OWLT_MIN_S",
    "EARTH_MARS_OWLT_MAX_S",
    "HardwareHolodeckAvatarCtrlModel",
    "evaluate_ultrasonic_phased_array",
    "evaluate_eight_cable_mars_offload",
    "evaluate_cutaneous_thermal_effusivity",
    "evaluate_colgate_schenkel_hierarchy",
    "evaluate_four_stage_partition_of_unity",
    "evaluate_nct_depot_owlt_envelope",
    "run_dual_bubble_mars_cleavage_benchmark",
    "evaluate_holodeck_two_tier_bom",
]
