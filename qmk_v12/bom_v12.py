"""
qmk_v12/bom_v12.py

Two-Tier Multi-Twin Pre-Experiment Intercom Bill of Materials (`REGISTER_D`, Net Retail Draft)
for QMK-RVC-V12 (`REV-1.2`):
  - Tier A2 (`DUAL_TWIN_MZI_GRADIOMETER`, `N = 2` Twin Intercom): Uses BOTH synchronous
    125 MS/s 14-bit ADC/DAC channels already integrated on a single Red Pitaya STEMlab 125-14
    plus a second 1550 nm PM-MZI + Thorlabs LN53S-FC EOM + Thorlabs PDB450C arm
    (EUR 14,800 net draft = EUR 8,450 Tier-A base + EUR 6,350 Twin-2 optical expansion,
    220.0 ns 2-channel Intercom latency). Explicit Scope: Classical-coherent dual-MZI
    gradiometer, parallax_span, and loop-latency demonstrator (Level A & Level B only — NOT
    an entangled Level-C GHZ proof).
  - Tier B12 (`FALCON_12_TWIN_CAVITY_INTERCOM`, `N = 12` Full FALCON V7.0.2 Spine Rig):
    2x synchronized AMD/Xilinx ZCU208 RFSoC boards (16 RF-ADC/DAC channels, <8.0 ns direct
    parallel FMC-LVDS inter-board bus) + FALCON V7.0.2 QFN-64 Spine Carrier + 12-channel
    microcavity/EOM/homodyne sensor array (EUR 192,000 net draft, 95.0 ns 12-channel loop).

Procurement Reservation: Pre-Experiment engineering draft requiring vendor datasheet,
connector-interface, and lead-time verification prior to purchase-order release.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from typing import Dict, Tuple

from qmk_v11.bom_v11 import BomItem, summarize_bom_tier

TIER_A2_DUAL_TWIN_ITEMS: Tuple[BomItem, ...] = (
    BomItem(
        subsystem="Dual-Channel FPGA + 2-Ch 125 MS/s Sync ADC/DAC Spine (1 Board Shared by Twins 1 & 2)",
        reference_part="1x Red Pitaya STEMlab 125-14 Starter Kit (Gen 2, 2-Ch Sync, flashes qmk_v12 N=2 RTL)",
        qty=1,
        unit_cost_eur=760,
        latency_contribution_ns=195.0,
    ),
    BomItem(
        subsystem="1550 nm Master DFB Source + Dual-Baseline PM Fiber Gradiometer Arms",
        reference_part="1550 nm Butterfly DFB Laser + LD/TEC Driver + 2x Separated PM Fiber MZI Twins",
        qty=1,
        unit_cost_eur=2600,
        latency_contribution_ns=0.0,
    ),
    BomItem(
        subsystem="2x 1550 nm LiNbO3 Electro-Optic Phase Modulators + RF Drivers",
        reference_part="2x Thorlabs LN53S-FC (10 GHz 1550 nm LiNbO3 Phase Modulator) + Dual RF Driver",
        qty=2,
        unit_cost_eur=3550,
        latency_contribution_ns=10.0,
    ),
    BomItem(
        subsystem="2x 1550 nm Balanced Homodyne Photoreceivers",
        reference_part="2x Thorlabs PDB450C (150 MHz Switchable-Gain Balanced InGaAs Receiver)",
        qty=2,
        unit_cost_eur=1850,
        latency_contribution_ns=12.0,
    ),
    BomItem(
        subsystem="Parallel Asynchronous Dual-Rail ODOS Cutoff",
        reference_part="Infineon CoolGaN Half-Bridge Fast Laser/Drive Rail Interlock Eval Stage",
        qty=1,
        unit_cost_eur=240,
        latency_contribution_ns=0.0,
        parallel_cutoff_ns=9.0,
    ),
    BomItem(
        subsystem="Separated Twin Baseplates, RF Shielding & Phase-Matched SMA Loom",
        reference_part="Dual Damped Breadboards (0.5-2.0 m Parallax Baseline), Shielding & Matched SMA",
        qty=1,
        unit_cost_eur=400,
        latency_contribution_ns=3.0,
    ),
)

TIER_B12_FALCON_ARRAY_ITEMS: Tuple[BomItem, ...] = (
    BomItem(
        subsystem="16-Ch Sync RFSoC Pair (Direct Parallel FMC-LVDS <8 ns Link) + FALCON QFN-64 Carrier",
        reference_part="2x AMD/Xilinx ZCU208 RFSoC (16x Sync ADC/DAC, FMC-LVDS Bus) + QFN-64 Spine PCB",
        qty=1,
        unit_cost_eur=35500,
        latency_contribution_ns=83.0,
    ),
    BomItem(
        subsystem="12-Node High-Q Microcavity / 12C NV-Diamond Twin Sensor Manifold",
        reference_part="12-Channel DBR Microcavity Array (RT CsPbBr3 / 99.999% 12C NV, or GaAs [cryo])",
        qty=1,
        unit_cost_eur=48000,
        latency_contribution_ns=0.0,
    ),
    BomItem(
        subsystem="Master Pump/Probe Laser Distribution & 12-Channel LiNbO3 EOM Bank",
        reference_part="Narrow-Linewidth (<10 kHz) Master Laser + 1:12 PM Splitter + Integrated EOM Array",
        qty=1,
        unit_cost_eur=48000,
        latency_contribution_ns=5.5,
    ),
    BomItem(
        subsystem="12-Channel Balanced Homodyne Receiver Array & Multi-Channel Time Tagger",
        reference_part="12x >1 GHz Balanced Homodyne Receivers + Swabian Time Tagger Ultra",
        qty=1,
        unit_cost_eur=28000,
        latency_contribution_ns=4.5,
    ),
    BomItem(
        subsystem="Optical Table, Mu-Metal Chamber, 10 MHz Rb GPSDO & 12-Rail GaN Veto",
        reference_part="Pneumatic Optical Table, Mu-Metal Enclosure, Rb Clock (<1 ps), 12-Rail GaN Cutoff",
        qty=1,
        unit_cost_eur=24500,
        latency_contribution_ns=2.0,
        parallel_cutoff_ns=3.5,
    ),
    BomItem(
        subsystem="Sovereign Node Alpha Supervisor Host (FALCON-SIL + THERMO-GATE-01)",
        reference_part="Linux/CUDA Workstation (Pinned 2 MiB L2-SRAM, 12-Tile SIL, ML-DSA-65 Ledger)",
        qty=1,
        unit_cost_eur=8000,
        latency_contribution_ns=0.0,
    ),
)

TIER_V12_LOOP_PLANE_BREAKDOWN_NS: Dict[str, Dict[str, object]] = {
    "TIER_A2_DUAL_TWIN_GRADIOMETER": {
        "start_reference_plane": "Co-timed optical input apertures at Twin-1 & Twin-2 Thorlabs PDB450C balanced InGaAs heads",
        "end_reference_plane": "Dual optical phase-modulated fiber output planes downstream of Twin-1 & Twin-2 LN53S-FC EOMs",
        "tau_detector_ns": 12.0,
        "tau_adc_ns": 72.0,
        "tau_cdc_and_interboard_ns": 30.0,
        "tau_logic_intercom_ns": 28.0,
        "tau_dac_ns": 65.0,
        "tau_plant_and_coax_ns": 13.0,
        "total_tau_loop_ns": 220.0,
        "tier_scope": "CLASSICAL_COHERENT_DUAL_MZI_GRADIOMETER_PARALLAX_AND_LATENCY_DEMO_ONLY",
        "procurement_status": "PRE_EXPERIMENT_DRAFT_VERIFY_VENDOR_DATASHEETS_BEFORE_PO",
    },
    "TIER_B12_FALCON_12_TWIN_ARRAY": {
        "start_reference_plane": "12 synchronized optical input apertures at >1 GHz balanced homodyne receiver array",
        "end_reference_plane": "12 intracavity / probe optical modulation planes downstream of 10 GHz LiNbO3 EOM bank",
        "tau_detector_ns": 4.5,
        "tau_adc_ns": 26.0,
        "tau_cdc_and_interboard_ns": 21.0,
        "tau_logic_intercom_ns": 12.0,
        "tau_dac_ns": 24.0,
        "tau_plant_and_coax_ns": 7.5,
        "total_tau_loop_ns": 95.0,
        "tier_scope": "CAVITY_QED_12_TWIN_SPECTATOR_QUASI_QND_RESEARCH_ARRAY",
        "procurement_status": "PRE_EXPERIMENT_DRAFT_VERIFY_VENDOR_DATASHEETS_BEFORE_PO",
    },
}


def evaluate_v12_intercom_bom() -> Dict[str, Dict[str, object]]:
    """Evaluate Tier A2 (N=2 Twin Gradiometer) and Tier B12 (N=12 FALCON Spine Array) BOMs."""
    tier_a2 = summarize_bom_tier("TIER_A2_DUAL_TWIN_GRADIOMETER", TIER_A2_DUAL_TWIN_ITEMS, 25.0)
    tier_a2["n_twins"] = 2
    tier_a2["loop_reference_planes"] = TIER_V12_LOOP_PLANE_BREAKDOWN_NS["TIER_A2_DUAL_TWIN_GRADIOMETER"]
    tier_b12 = summarize_bom_tier("TIER_B12_FALCON_12_TWIN_ARRAY", TIER_B12_FALCON_ARRAY_ITEMS, 50.0 / 12.0)
    tier_b12["n_twins"] = 12
    tier_b12["loop_reference_planes"] = TIER_V12_LOOP_PLANE_BREAKDOWN_NS["TIER_B12_FALCON_12_TWIN_ARRAY"]
    return {
        "TIER_A2_DUAL_TWIN_GRADIOMETER": tier_a2,
        "TIER_B12_FALCON_12_TWIN_ARRAY": tier_b12,
    }
