"""
qmk_robot/bom_robot.py

Pre-Experiment Two-Tier Engineering BOM (`REGISTER_D`, `WP-5.2`, `REV-1.1`) for
`PQMS-ODOS-MTSC-V-MAX-12-ROBOT`:
  - `Tier A-RBT` (`EUR 9,650` Net Draft): Desktop `ROBOT-GATE-01` FPGA/CoolGaN HIL &
    `Day-1` `GEAR-SONIC v1.1` ZMQ Verification Cell.
  - `Tier B-RBT` (`EUR 65,400` Net Draft): Full `29-DoF` `Unitree G1 EDU` + `Jetson Thor` +
    Compact `260 g` / `8.5 W` `Kria K26 Zynq UltraScale+` SOM / `FALCON` QFN-64 Backpack
    Spine (`STO` + `SS1/SS2` Dual-Domain Interlock) + `i2RT YAM` `2 kHz` Tactile Grippers +
    `4`-Point Sole ZMP Arrays + Overhead Gantry Safety Harness (`F-RBT.7`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from typing import Dict, List


def _sum_eur(items: List[Dict[str, object]]) -> float:
    """Sum net EUR cost across BOM line items."""
    return round(sum(float(row["cost_eur"]) for row in items), 2)


def _tier_a_robot_items() -> List[Dict[str, object]]:
    """Return line items for Tier A-RBT Desktop ROBOT-GATE-01 HIL Cell."""
    return [
        {
            "subsystem": "Zynq UltraScale+ Deterministic Carrier (`robot_odos_supervisor.sv` @ 100 MHz)",
            "role": "System -1 RTL Supervisor Core",
            "cost_eur": 2850,
            "loop_rate": "100.0 MHz (10.0 ns)",
        },
        {
            "subsystem": "Dual-Domain Infineon CoolGaN <9 ns STO Crowbar + SS1/SS2 CAN-FD/EtherCAT Tap",
            "role": "IEC 61800-5-2 STO & SS1/SS2 Bus",
            "cost_eur": 650,
            "loop_rate": "< 9.0 ns analog STO",
        },
        {
            "subsystem": "6-Axis F/T + 4-Zone Sole Load-Cell & 85 C Thermal Fault Injection HIL Bench",
            "role": "Tactile & Stair-Slip Sensor Emulator",
            "cost_eur": 2450,
            "loop_rate": "2.0 - 10.0 kHz",
        },
        {
            "subsystem": "Local-First Node Alpha Bridge Host (`pyzmq` + `GEAR-SONIC v1.1` SIL Harness)",
            "role": "Day-1 MIT-Clean Policy Testbed",
            "cost_eur": 3700,
            "loop_rate": "50 Hz ZMQ / 1 kHz SIL",
        },
    ]


def _tier_b_robot_items() -> List[Dict[str, object]]:
    """Return line items for Tier B-RBT Full 29-DoF Humanoid Integration Platform (`REV-1.1`)."""
    return [
        {
            "subsystem": "Unitree G1 EDU 29-DoF Torque-Controlled Humanoid Base Platform (`35 kg`)",
            "role": "29-DoF Whole-Body Plant",
            "cost_eur": 28500,
            "loop_rate": "1.0 kHz Motor PD Bus",
        },
        {
            "subsystem": "Bilateral i2RT YAM Grippers + 2 kHz Fingertip 6-Axis Shear/F-T Tactile Pads",
            "role": "INV-RBT-03 Local Tactile Reflex",
            "cost_eur": 11400,
            "loop_rate": "2.0 kHz (372.9x VLA)",
        },
        {
            "subsystem": "Onboard NVIDIA Jetson Thor Local-First Module (`System 0/1/2`, No Cloud Lock-In)",
            "role": "External Apache-2.0 / Open-Weight Host",
            "cost_eur": 4900,
            "loop_rate": "50 Hz (<100 ms VLA)",
        },
        {
            "subsystem": "Compact Kria K26 Zynq UltraScale+ SOM / FALCON QFN-64 Carrier (`260 g`, `8.5 W`, 12-GaN)",
            "role": "Backpack System -1 STO + SS1/SS2 Spine",
            "cost_eur": 7400,
            "loop_rate": "100.0 MHz (0-Cycle Split)",
        },
        {
            "subsystem": "Bilateral 4-Zone Piezoresistive/Strain-Gauge Foot-Sole ZMP & Slip Arrays",
            "role": "INV-RBT-04 3.5 ms Debounced Gate",
            "cost_eur": 5400,
            "loop_rate": "2.0 kHz (7-Sample Filter)",
        },
        {
            "subsystem": "Overhead Gantry Fall-Arrest Safety Harness Crane & 4-Riser Stair Test Rig",
            "role": "F-RBT.7 Mandatory Commissioning Rig",
            "cost_eur": 7800,
            "loop_rate": "Mechanical Fail-Safe",
        },
    ]


def evaluate_robot_two_tier_bom() -> Dict[str, Dict[str, object]]:
    """Return Tier A-RBT and Tier B-RBT Pre-Experiment BOM summaries (`REGISTER_D`)."""
    ta = _tier_a_robot_items()
    tb = _tier_b_robot_items()
    return {
        "Tier_A_RBT_Desktop_HIL_Cell": {
            "epistemic_register": "REGISTER_D",
            "license_boundary": "100 % MIT Supervisor + External ZMQ Policy Socket",
            "total_cost_eur": _sum_eur(ta),
            "odos_veto_cutoff_ns": 9.0,
            "line_items": ta,
        },
        "Tier_B_RBT_Humanoid_Integration": {
            "epistemic_register": "REGISTER_D",
            "license_boundary": "100 % MIT 260 g K26/FALCON Backpack + Pluggable G1/Thor Bus",
            "body_dof": 29,
            "backpack_supervisor_mass_g": 260,
            "backpack_supervisor_power_w": 8.5,
            "total_cost_eur": _sum_eur(tb),
            "odos_veto_cutoff_ns": 9.0,
            "tactile_reflex_hz": 2000,
            "line_items": tb,
        },
    }
