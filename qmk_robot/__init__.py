"""
qmk_robot/__init__.py

100 % MIT-licensed `System -1` Hardware Supervisor (`ROBOT-GATE-01`), Open ZeroMQ
`29-DoF` Policy Adapter (`Day-1` `GEAR-SONIC v1.1` & `Day-N` `SuperSONIC` / `GR00T 2`
drop-in boundary with `0` copied external weights), Local `1-10 kHz` Tactile & 4-Point
Sole ZMP Reflexes, and 3-Scenario Humanoid Dynamics SIL Benchmark for
`PQMS-ODOS-MTSC-V-MAX-12-ROBOT` (`REV-1.0`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5),
torch_imported = False.
"""

from qmk_robot.bom_robot import evaluate_robot_two_tier_bom
from qmk_robot.robot_odos_sil import (
    HardwareRobotOdosSupervisorModel,
    evaluate_tactile_gripper_passivity,
    run_three_scenario_humanoid_sil_benchmark,
)
from qmk_robot.robot_policy_bridge import (
    COPIED_EXTERNAL_WEIGHTS_COUNT,
    MIT_LICENSE_FIREWALL_ID,
    UnitreeG1CommandFrame29DoF,
    audit_mit_license_firewall,
    run_live_zmq_day1_and_dayn_loopback,
)

__all__ = [
    "MIT_LICENSE_FIREWALL_ID",
    "COPIED_EXTERNAL_WEIGHTS_COUNT",
    "UnitreeG1CommandFrame29DoF",
    "HardwareRobotOdosSupervisorModel",
    "evaluate_tactile_gripper_passivity",
    "run_three_scenario_humanoid_sil_benchmark",
    "audit_mit_license_firewall",
    "run_live_zmq_day1_and_dayn_loopback",
    "evaluate_robot_two_tier_bom",
]
