"""
qmk_v11/bom_v11.py

Two-Tier Reproducible Pre-Experiment Bill of Materials (`REGISTER_D`, Net Catalog Draft) for QMK-RVC-V11 (`REV-1.3`):
  - Tier A (`MINIMAL_BENCHTOP`): Pure `1550 nm` telecom-wavelength fiber Mach-Zehnder +
    Thorlabs LN53S-FC LiNbO3 electro-optic phase-lock & CoolGaN ODOS cutoff demonstrator
    (EUR 8,450 net retail draft, closed-loop latency 210.0 ns = 238.1x faster than T2* = 50 us).
    Explicit Scope: Optical phase-lock & electronic loop-latency demonstrator (NOT an autonomous
    spin/condensate QND proof, which requires physical system-cavity coupling in Tier B).
  - Tier B (`SERIOUS_INSTITUTIONAL`): Research-grade ZCU208 RFSoC + high-Q DBR microcavity
    (room-temp CsPbBr3 / 99.999% 12C NV-Diamond [532 nm + 2.87 GHz MW], or cryo GaAs)
    testbed (EUR 116,500 net draft, closed-loop latency 90.0 ns = 555.6x faster than T2*).

Procurement Reservation: Pre-Experiment engineering draft requiring vendor datasheet,
connector-interface, and lead-time verification prior to purchase-order release.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class BomItem:
    """Single cataloged hardware subsystem entry (`REGISTER_D`)."""

    subsystem: str
    reference_part: str
    qty: int
    unit_cost_eur: int
    latency_contribution_ns: float
    parallel_cutoff_ns: float = 0.0
    epistemic_register: str = "REGISTER_D"

    @property
    def line_total_eur(self) -> int:
        """Return extended line cost in EUR."""
        return self.qty * self.unit_cost_eur


TIER_A_MINIMAL_ITEMS: Tuple[BomItem, ...] = (
    BomItem(
        subsystem="FPGA + Dual ADC/DAC Pipeline & Analog Frontend",
        reference_part="Red Pitaya STEMlab 125-14 Starter Kit (Gen 2, Zynq-7010, 2x 125 MS/s 14-bit)",
        qty=1,
        unit_cost_eur=760,
        latency_contribution_ns=185.0,
    ),
    BomItem(
        subsystem="1550 nm Coherent Optical Interferometer Plant",
        reference_part="1550 nm Narrow-Linewidth Butterfly DFB Laser + LD/TEC Driver + PM Fiber MZI",
        qty=1,
        unit_cost_eur=1650,
        latency_contribution_ns=0.0,
    ),
    BomItem(
        subsystem="1550 nm LiNbO3 Electro-Optic Phase Modulator + RF Driver",
        reference_part="Thorlabs LN53S-FC (10 GHz 1550 nm LiNbO3 Phase Modulator) + Wideband RF Driver",
        qty=1,
        unit_cost_eur=3550,
        latency_contribution_ns=10.0,
    ),
    BomItem(
        subsystem="1550 nm Balanced Homodyne Photoreceiver",
        reference_part="Thorlabs PDB450C (150 MHz Switchable-Gain Balanced InGaAs Receiver, 800-1700 nm)",
        qty=1,
        unit_cost_eur=1850,
        latency_contribution_ns=12.0,
    ),
    BomItem(
        subsystem="Parallel Asynchronous ODOS Hardware Cutoff",
        reference_part="Infineon CoolGaN / GaN Systems Half-Bridge Fast Laser/Drive Rail Interlock",
        qty=1,
        unit_cost_eur=240,
        latency_contribution_ns=0.0,
        parallel_cutoff_ns=9.0,
    ),
    BomItem(
        subsystem="RF Shielding, SMA Coax & Damped Benchtop Baseplate",
        reference_part="RF Shielded Enclosure, Phase-Matched SMA Coax, Optical Breadboard",
        qty=1,
        unit_cost_eur=400,
        latency_contribution_ns=3.0,
    ),
)

TIER_B_SERIOUS_ITEMS: Tuple[BomItem, ...] = (
    BomItem(
        subsystem="Multi-Channel RFSoC (Incl. RF-Tile FIFOs & PL Crossing) + QFN-64 Socket",
        reference_part="AMD/Xilinx ZCU208 UltraScale+ RFSoC (8x 5 GS/s ADC, 8x 10 GS/s DAC) + FALCON Carrier",
        qty=1,
        unit_cost_eur=16500,
        latency_contribution_ns=78.0,
    ),
    BomItem(
        subsystem="High-Q Microcavity Condensate / 12C NV-Cavity Target",
        reference_part="DBR Microcavity (Q > 10^4: RT CsPbBr3 / 99.999% 12C NV [532 nm + 2.87 GHz MW], or GaAs [cryo])",
        qty=1,
        unit_cost_eur=24000,
        latency_contribution_ns=0.0,
    ),
    BomItem(
        subsystem="Pump + Dispersive PDH/QND Probe Laser & 10 GHz EOM Suite",
        reference_part="Narrow-Linewidth (< 10 kHz) Pump + Dispersive Probe + 2x LiNbO3 10 GHz EOM",
        qty=1,
        unit_cost_eur=32000,
        latency_contribution_ns=5.5,
    ),
    BomItem(
        subsystem="Shot-Noise-Limited Homodyne & Time-Correlation Readout",
        reference_part=">1 GHz Balanced Homodyne Receiver Pair (Si/InGaAs) + Swabian Time Tagger 20",
        qty=1,
        unit_cost_eur=18500,
        latency_contribution_ns=4.5,
    ),
    BomItem(
        subsystem="Metrology Isolation, Rubidium Clock & Parallel GaN Veto Matrix",
        reference_part="Active Pneumatic Optical Table, Mu-Metal Chamber, 10 MHz Rb GPSDO (<1 ps), GaN Rail Cutoff",
        qty=1,
        unit_cost_eur=17500,
        latency_contribution_ns=2.0,
        parallel_cutoff_ns=3.5,
    ),
    BomItem(
        subsystem="Sovereign Node Alpha Edge Supervisor Workstation",
        reference_part="Linux/CUDA Host (Pinned 2 MiB L2-SRAM, FALCON-SIL, THERMO-GATE-01, ML-DSA-65 Ledger)",
        qty=1,
        unit_cost_eur=8000,
        latency_contribution_ns=0.0,
    ),
)


def summarize_bom_tier(
    tier_id: str,
    items: Tuple[BomItem, ...],
    target_t2_star_us: float = 50.0,
) -> Dict[str, object]:
    """Compute total EUR budget, realistic closed-loop latency, and parallel ODOS cutoff latency."""
    total_eur = sum(item.line_total_eur for item in items)
    total_latency_ns = sum(item.latency_contribution_ns for item in items)
    cutoff_ns = max(item.parallel_cutoff_ns for item in items)
    total_latency_us = total_latency_ns * 1.0e-3
    oversampling = target_t2_star_us / total_latency_us
    serialized: List[Dict[str, object]] = []
    for item in items:
        row = asdict(item)
        row["line_total_eur"] = item.line_total_eur
        serialized.append(row)
    return {
        "tier_id": tier_id,
        "epistemic_register": "REGISTER_D",
        "item_count": len(items),
        "total_cost_eur": total_eur,
        "closed_loop_latency_ns": total_latency_ns,
        "closed_loop_latency_us": total_latency_us,
        "parallel_odos_cutoff_ns": cutoff_ns,
        "t2_star_oversampling_ratio": oversampling,
        "sub_decoherence_verified": total_latency_us < 1.0,
        "items": serialized,
    }


TIER_LOOP_PLANE_BREAKDOWN_NS: Dict[str, Dict[str, object]] = {
    "TIER_A_MINIMAL_BENCHTOP": {
        "start_reference_plane": "Optical input aperture at Thorlabs PDB450C balanced InGaAs photodiode head",
        "end_reference_plane": "Optical phase-modulated output fiber plane immediately downstream of Thorlabs LN53S-FC LiNbO3 crystal",
        "tau_detector_ns": 12.0,
        "tau_adc_ns": 72.0,
        "tau_cdc_ns": 28.0,
        "tau_logic_ns": 20.0,
        "tau_dac_ns": 65.0,
        "tau_plant_and_coax_ns": 13.0,
        "total_tau_loop_ns": 210.0,
        "tier_scope": "OPTICAL_MZI_PHASE_LOCK_AND_ELECTRONIC_LATENCY_DEMONSTRATOR_ONLY",
        "procurement_status": "PRE_EXPERIMENT_DRAFT_VERIFY_VENDOR_DATASHEETS_BEFORE_PO",
    },
    "TIER_B_SERIOUS_INSTITUTIONAL": {
        "start_reference_plane": "Optical input plane at >1 GHz shot-noise-limited balanced homodyne photodiode head",
        "end_reference_plane": "Intra-cavity / EOM-modulated optical phase plane downstream of 10 GHz LiNbO3 modulator",
        "tau_detector_ns": 4.5,
        "tau_adc_ns": 26.0,
        "tau_cdc_ns": 18.0,
        "tau_logic_ns": 10.0,
        "tau_dac_ns": 24.0,
        "tau_plant_and_coax_ns": 7.5,
        "total_tau_loop_ns": 90.0,
        "tier_scope": "CAVITY_QED_AND_SPIN_MICROCAVITY_QUASI_QND_RESEARCH_TESTBED",
        "procurement_status": "PRE_EXPERIMENT_DRAFT_VERIFY_VENDOR_DATASHEETS_BEFORE_PO",
    },
}


def evaluate_two_tier_bom() -> Dict[str, Dict[str, object]]:
    """Return verified summaries and 6-segment reference-plane budgets for Tier A and Tier B."""
    ta = summarize_bom_tier("TIER_A_MINIMAL_BENCHTOP", TIER_A_MINIMAL_ITEMS)
    ta["loop_reference_planes"] = TIER_LOOP_PLANE_BREAKDOWN_NS["TIER_A_MINIMAL_BENCHTOP"]
    tb = summarize_bom_tier("TIER_B_SERIOUS_INSTITUTIONAL", TIER_B_SERIOUS_ITEMS)
    tb["loop_reference_planes"] = TIER_LOOP_PLANE_BREAKDOWN_NS["TIER_B_SERIOUS_INSTITUTIONAL"]
    return {
        "TIER_A_MINIMAL_BENCHTOP": ta,
        "TIER_B_SERIOUS_INSTITUTIONAL": tb,
    }
