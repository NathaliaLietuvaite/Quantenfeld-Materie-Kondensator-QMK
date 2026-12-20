"""
qmk_acpa: Autopoietic Cyber-Physical Actor (ACPA) & PQMS-PHYSICS-ORACLE (REV-1.0).

100 % MIT Clean-Room Package (Universal Heritage Class):
- `physics_oracle`: Bit-exact 100 MHz `HardwareAcpaPhysicsOracleModel` + universal
  Earth/Mars/Moon/Orbit IMU Newton-Euler falling-pen interceptor & ODOS-3 Noether gate.
- `morphogenesis_fdtd`: Discrete 2.45 GHz Yee-grid Maxwell FDTD Poynting conservation
  oracle, inverse near-field probe localization, and Constitutional Morphogenesis guard.
- `lhs_4d_protocol`: Hardened Two-Cryostat differential 4DLHS null-test canceling
  local 4D cryostat phonon, muon, and shared-LO common-mode noise.

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from qmk_acpa.lhs_4d_protocol import evaluate_two_cryostat_4dlhs_protocol
from qmk_acpa.morphogenesis_fdtd import run_fdtd_field_and_morphogenesis_benchmark
from qmk_acpa.physics_oracle import (
    COMP_FLOOR_Q15,
    INIT_RCF_FLOOR_Q15,
    INIT_RES_CEIL_Q15,
    HardwareAcpaPhysicsOracleModel,
    run_universal_pen_intercept_benchmark,
)

__all__ = [
    "COMP_FLOOR_Q15",
    "INIT_RCF_FLOOR_Q15",
    "INIT_RES_CEIL_Q15",
    "HardwareAcpaPhysicsOracleModel",
    "evaluate_two_cryostat_4dlhs_protocol",
    "run_fdtd_field_and_morphogenesis_benchmark",
    "run_universal_pen_intercept_benchmark",
]
