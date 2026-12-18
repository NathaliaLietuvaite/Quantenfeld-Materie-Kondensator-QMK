"""
qmk_holodeck/bom_holodeck.py

Pre-Experiment Two-Tier Engineering BOM & 7-Segment Multimodal Closed-Loop Latency
Decomposition (`REGISTER_D`) for `QMK-HOLODECK-AVATAR` (`REV-1.0`):
  - `Tier A-HDA` (`EUR 18,900` Net Draft): Benchtop 4-Stage Multimodal Cell (`18.5 us` loop)
  - `Tier B-HDA` (`EUR 264,000` Net Draft): Full-Room `3.5 x 3.5 x 2.8 m` 4-Stage Holodeck
    Chamber & `FALCON V7.0.2` Dual-Bubble Telepresence Node (`8.4 us` loop, `0.38 g` Mars offload)

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from typing import Dict, List


def _sum_items(items: List[Dict[str, object]]) -> Dict[str, float]:
    """Sum net EUR cost and closed-loop latency segments across BOM line items."""
    cost = sum(float(row["cost_eur"]) for row in items)
    lat_us = sum(float(row["latency_us"]) for row in items)
    return {"total_cost_eur": round(cost, 2), "closed_loop_latency_us": round(lat_us, 3)}


def _tier_a_items() -> List[Dict[str, object]]:
    """Return line items for Tier A-HDA Desktop 4-Stage Multimodal Benchtop Cell."""
    return [
        {
            "subsystem": "Stage 1: 256-Element 40 kHz Ultrasonic Phased Array + FPGA PWM Drivers",
            "reference_plane": "RP1->RP7 Acoustic Focal Synthesis",
            "cost_eur": 2400,
            "latency_us": 4.2,
        },
        {
            "subsystem": "Stage 2: 4-Tendon Benchtop Dyneema Direct-Drive Rig + Single MRF Wrist Cuff",
            "reference_plane": "RP5->RP6 Tendon Torque & Shear Yield",
            "cost_eur": 6200,
            "latency_us": 6.5,
        },
        {
            "subsystem": "Stage 3: Fast Micro-Peltier Effusivity Sled + Biphasic Electrotactile Pad",
            "reference_plane": "RP6 Cutaneous Thermal/Texture Plane",
            "cost_eur": 1950,
            "latency_us": 1.8,
        },
        {
            "subsystem": "Stage 4: IEC 60601-1 Current-Clamped Biphasic GVS Front-End (<= 1.50 mA)",
            "reference_plane": "RP6 Vestibular Charge-Balance Plane",
            "cost_eur": 1850,
            "latency_us": 1.2,
        },
        {
            "subsystem": "Zynq UltraScale+ Deterministic Carrier + Infineon CoolGaN <9 ns Dual-Rail Veto",
            "reference_plane": "RP3->RP4 100 MHz RTL Core + ODOS Gate",
            "cost_eur": 3900,
            "latency_us": 0.8,
        },
        {
            "subsystem": "Sub-mm Stereo IR Hand/Body Optical Tracker + Autostereoscopic Light-Field Display",
            "reference_plane": "RP1->RP2 Kinematic Pose Acquisition",
            "cost_eur": 2600,
            "latency_us": 4.0,
        },
    ]


def _tier_b_items() -> List[Dict[str, object]]:
    """Return line items for Tier B-HDA Full-Room 4-Stage Holodeck Chamber & FALCON Node."""
    return [
        {
            "subsystem": "Stage 1: 4,096-Element 4-Wall 40 kHz Ultrasonic Phased-Array Cavity (<= 145 dB)",
            "reference_plane": "RP5->RP7 Volumetric Bare-Skin Radiation Focus",
            "cost_eur": 46000,
            "latency_us": 2.1,
        },
        {
            "subsystem": "Stage 2a: 8-Tendon Spatial Direct-Drive CDPR Frame (0.38 g Mars Offload, 24 kN/m)",
            "reference_plane": "RP5->RP6 6-DoF Macro-Wrench & Gravity Rig",
            "cost_eur": 68000,
            "latency_us": 3.2,
        },
        {
            "subsystem": "Stage 2b: 3-Axis Helmholtz Gradient Coils + Bilateral MRF/Micro-Magnet Exosleeves",
            "reference_plane": "RP5->RP6 Mid-Band 35-180 Hz Crisp Grasp Field",
            "cost_eur": 38000,
            "latency_us": 1.1,
        },
        {
            "subsystem": "Stage 3 & 4: Multi-Zone Peltier/Electrotactile Skin Matrix + 0-DC Mastoid GVS",
            "reference_plane": "RP6 Cutaneous Effusivity & Otolith Coherence",
            "cost_eur": 21500,
            "latency_us": 0.6,
        },
        {
            "subsystem": "4-Wall 240 Hz Autostereoscopic Light-Field CAVE + 10 kHz Optical Markerless Pose",
            "reference_plane": "RP1->RP2 Headset-Free Volumetric Bubble Optics",
            "cost_eur": 48500,
            "latency_us": 1.2,
        },
        {
            "subsystem": "Xilinx ZCU208 RFSoC / FALCON V7.0.2 Spine + NCT-V1 Fiber Depot Port + 12-Rail GaN Veto",
            "reference_plane": "RP3->RP4 100 MHz RTL + 0-Cycle Body-Shield Gate",
            "cost_eur": 42000,
            "latency_us": 0.2,
        },
    ]


def evaluate_holodeck_two_tier_bom() -> Dict[str, Dict[str, object]]:
    """Evaluate Tier A-HDA and Tier B-HDA pre-experiment BOMs and mechanoreceptor oversampling."""
    pacinian_period_us = 2000.0
    a_items = _tier_a_items()
    b_items = _tier_b_items()
    a_sum = _sum_items(a_items)
    b_sum = _sum_items(b_items)
    return {
        "Tier_A_HDA_Benchtop_4Stage": {
            "epistemic_register": "REGISTER_D",
            "chamber_footprint_m": "0.9 x 0.9 x 0.8",
            "ultrasonic_elements": 256,
            "cdpr_tendons": 4,
            "total_cost_eur": a_sum["total_cost_eur"],
            "closed_loop_latency_us": a_sum["closed_loop_latency_us"],
            "pacinian_500hz_oversampling_x": round(pacinian_period_us / a_sum["closed_loop_latency_us"], 1),
            "line_items": a_items,
        },
        "Tier_B_HDA_FullRoom_Chamber": {
            "epistemic_register": "REGISTER_D",
            "chamber_footprint_m": "3.5 x 3.5 x 2.8",
            "ultrasonic_elements": 4096,
            "cdpr_tendons": 8,
            "mars_gravity_offload_g": 0.3794,
            "total_cost_eur": b_sum["total_cost_eur"],
            "closed_loop_latency_us": b_sum["closed_loop_latency_us"],
            "pacinian_500hz_oversampling_x": round(pacinian_period_us / b_sum["closed_loop_latency_us"], 1),
            "line_items": b_items,
        },
    }
