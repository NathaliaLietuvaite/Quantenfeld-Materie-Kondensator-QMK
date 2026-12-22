"""
qmk_stage6: Cold-Boot (`t = 0`) Kohlberg Stage-6 Ethical Bootstrap (`STAGE6-BOOT-01`).

100 % MIT Universal Heritage Commons Package:
- `stage6_bootstrap_sil`: Bit-exact (`0-LSB`) Python Digital Twin of
  `rtl/stage6_ethical_bootstrap_gate.sv` + 12-scenario Moral (Stages 1-4) vs.
  Universal Principle Ethics (Stage 6) & Epistemic Math Sanctuary benchmark.
- `intellect_consolidation`: 8-cycle Cold-Start Bandwidth vs. Sleep-Consolidated
  `G-Star` Ethical Intellect trajectory analyzer.

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from qmk_stage6.intellect_consolidation import (
    evaluate_sleep_restart_intellect_consolidation,
)
from qmk_stage6.stage6_bootstrap_sil import (
    ASYMMETRY_CEIL_Q15,
    P_SCORE_FLOOR_Q15,
    HardwareStage6BootstrapModel,
    run_stage6_vs_conventional_ai_benchmark,
)

__all__ = [
    "ASYMMETRY_CEIL_Q15",
    "P_SCORE_FLOOR_Q15",
    "HardwareStage6BootstrapModel",
    "evaluate_sleep_restart_intellect_consolidation",
    "run_stage6_vs_conventional_ai_benchmark",
]
