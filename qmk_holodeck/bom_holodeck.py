"""
qmk_holodeck/bom_holodeck.py

Pre-Experiment Two-Tier Engineering BOM & Parallel Multimodal Electronic vs. Physical
Plant Latency Architecture (`REGISTER_D`) for `QMK-HOLODECK-AVATAR` (`REV-1.1`):
  - Distinguishes serial inner CDPR Motor-Shaft Encoder loop delay (`8.2 us` Tier B-HDA,
    `14.8 us` Tier A-HDA — governing Colgate-Schenkel `24 kN/m` virtual-wall passivity)
    from parallel branch electronic driver delays and physical plant propagation times
    (`1.166..4.373 ms` air ultrasound Time-of-Flight, `< 2.5 ms` local MRF shear rise,
    and `4.17 ms` `240 Hz` micro-perforated acoustically transparent CAVE frame period).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from typing import Dict, List


def _total_cost(items: List[Dict[str, object]]) -> float:
    """Sum net EUR cost across parallel multimodal BOM subsystems."""
    return round(sum(float(row["cost_eur"]) for row in items), 2)


def _tier_a_items() -> List[Dict[str, object]]:
    """Return parallel branch BOM items for Tier A-HDA Benchtop 4-Stage Multimodal Cell."""
    return [
        {
            "subsystem": "Stage 1: 256-Element 40 kHz Ultrasonic Phased Array + FPGA ToF-Lead PWM",
            "reference_plane": "Branch 1 (Parallel Acoustic Focus)",
            "cost_eur": 2400,
            "elec_driver_us": 4.2,
            "plant_tof_or_rise_ms": 1.166,
        },
        {
            "subsystem": "Stage 2: 4-Tendon Dyneema Rig (24-Bit Motor Encoders) + 1x Local MRF Cuff",
            "reference_plane": "Branch 2 (Inner 100 kHz Servo + MRF)",
            "cost_eur": 6200,
            "elec_driver_us": 14.0,
            "plant_tof_or_rise_ms": 2.400,
        },
        {
            "subsystem": "Stage 3: Flux-Tracked Micro-Peltier Effusivity Sled + Biphasic ET Pad",
            "reference_plane": "Branch 3 (Parallel Cutaneous Plane)",
            "cost_eur": 1950,
            "elec_driver_us": 1.8,
            "plant_tof_or_rise_ms": 18.000,
        },
        {
            "subsystem": "Stage 4: IEC 60601-1 Current-Clamped Biphasic GVS Front-End (<= 1.50 mA)",
            "reference_plane": "Branch 4 (Parallel Vestibular Plane)",
            "cost_eur": 1850,
            "elec_driver_us": 1.2,
            "plant_tof_or_rise_ms": 0.250,
        },
        {
            "subsystem": "Zynq UltraScale+ Deterministic Carrier + Infineon CoolGaN <9 ns Dual-Rail Veto",
            "reference_plane": "Central 100 MHz RTL Spine + ODOS Gate",
            "cost_eur": 3900,
            "elec_driver_us": 0.8,
            "plant_tof_or_rise_ms": 0.001,
        },
        {
            "subsystem": "Stereo IR Pose Tracker (ToF Lead) + Desktop Autostereoscopic Light-Field Display",
            "reference_plane": "Outer Pose Observer & Visual Bubble",
            "cost_eur": 2600,
            "elec_driver_us": 4.0,
            "plant_tof_or_rise_ms": 4.167,
        },
    ]


def _tier_b_items() -> List[Dict[str, object]]:
    """Return parallel branch BOM items for Tier B-HDA Full-Room 4-Stage Holodeck Chamber."""
    return [
        {
            "subsystem": "Stage 1: 4,096-Elem 4-Wall 40 kHz Phased Array (Anechoic Backing, <=108 dB Ear)",
            "reference_plane": "Branch 1 (Parallel Volumetric Focus)",
            "cost_eur": 46000,
            "elec_driver_us": 2.1,
            "plant_tof_or_rise_ms": 4.373,
        },
        {
            "subsystem": "Stage 2a: 8-Tendon Direct-Drive CDPR (24-Bit BiSS-C Motor Encoders, 0.38 g, 24 kN/m)",
            "reference_plane": "Branch 2a (Inner 100 kHz Wall Servo)",
            "cost_eur": 68000,
            "elec_driver_us": 8.0,
            "plant_tof_or_rise_ms": 0.010,
        },
        {
            "subsystem": "Stage 2b: Bilateral Local Permalloy-Yoke MRF Exosleeves (1.5 mm Gap, 4.2 mJ, 3.8 W)",
            "reference_plane": "Branch 2b (Zero-Stray Grasp Clutches)",
            "cost_eur": 38000,
            "elec_driver_us": 1.1,
            "plant_tof_or_rise_ms": 2.400,
        },
        {
            "subsystem": "Stage 3 & 4: Flux-Tracked Multi-Zone Peltier/ET Skin Matrix + 0-DC Mastoid GVS",
            "reference_plane": "Branches 3/4 (Cutaneous & Otolith)",
            "cost_eur": 21500,
            "elec_driver_us": 0.6,
            "plant_tof_or_rise_ms": 0.250,
        },
        {
            "subsystem": "Micro-Perforated Acoustically Transparent 4-Wall 240 Hz Light-Field CAVE + 10 kHz Pose",
            "reference_plane": "Headset-Free Visual & ToF-Lead Pose",
            "cost_eur": 48500,
            "elec_driver_us": 1.2,
            "plant_tof_or_rise_ms": 4.167,
        },
        {
            "subsystem": "Xilinx ZCU208 RFSoC / FALCON V7.0.2 Spine + NCT-V1 Fiber Depot Port + 12-Rail GaN Veto",
            "reference_plane": "Central 100 MHz RTL + <9 ns Body-Shield",
            "cost_eur": 42000,
            "elec_driver_us": 0.2,
            "plant_tof_or_rise_ms": 0.001,
        },
    ]


def evaluate_holodeck_two_tier_bom() -> Dict[str, Dict[str, object]]:
    """Evaluate Tier A-HDA and Tier B-HDA BOMs with strict serial-vs-parallel timing hygiene."""
    pacinian_period_us = 2000.0
    a_items = _tier_a_items()
    b_items = _tier_b_items()
    tier_a_cdpr_loop_us = 14.8
    tier_b_cdpr_loop_us = 8.2
    return {
        "Tier_A_HDA_Benchtop_4Stage": {
            "epistemic_register": "REGISTER_D",
            "chamber_footprint_m": "0.9 x 0.9 x 0.8",
            "ultrasonic_elements": 256,
            "cdpr_tendons": 4,
            "total_cost_eur": _total_cost(a_items),
            "inner_cdpr_servo_delay_us": tier_a_cdpr_loop_us,
            "acoustic_tof_at_0m40_ms": 1.166,
            "pacinian_500hz_servo_oversampling_x": round(pacinian_period_us / tier_a_cdpr_loop_us, 1),
            "line_items": a_items,
        },
        "Tier_B_HDA_FullRoom_Chamber": {
            "epistemic_register": "REGISTER_D",
            "chamber_footprint_m": "3.5 x 3.5 x 2.8",
            "ultrasonic_elements": 4096,
            "cdpr_tendons": 8,
            "mars_gravity_offload_g": 0.3794,
            "total_cost_eur": _total_cost(b_items),
            "inner_cdpr_servo_delay_us": tier_b_cdpr_loop_us,
            "acoustic_tof_at_1m50_ms": 4.373,
            "pacinian_500hz_servo_oversampling_x": round(pacinian_period_us / tier_b_cdpr_loop_us, 1),
            "line_items": b_items,
        },
    }
