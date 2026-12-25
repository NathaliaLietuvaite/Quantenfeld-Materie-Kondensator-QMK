"""
qmk_guardian/mpw_padring_budget.py

QMK-GUARDIAN-SOC-V1 (Gate 39, PQMS-ODOS-MTSC-SECURITY-ROBOT) — Monolithic
`QFN-80` (`10x10 mm`, `0.40 mm` lead pitch) / `IHP SG13G2 130 nm MPW`
Padring & Sealring Physical Feasibility Budget.

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 4).
"""

from __future__ import annotations

from typing import Dict

SIGNAL_PAD_GROUPS: Dict[str, int] = {
    "clock_reset_pll_orbital_derate": 4,
    "hw_trng_3b_and_ext_dma": 4,
    "orbital_cme_faults_and_ext_veto": 5,
    "monolithic_falcon_dbg_spi_master_and_kelvin": 8,
    "plant_sensor_spi_strobes_and_uart0": 8,
    "unmultiplexed_cat3_dual_sto_domain_and_cme_pwr": 11,
    "direct_lifeguard_failopen_ballistic_witness_pins": 12,
    "diagnostic_motor_and_irq_mux_bus": 4,
}

POWER_PAD_GROUPS: Dict[str, int] = {
    "vdd_core_1p2v": 8,
    "vss_core_gnd": 8,
    "iovdd_ring_3p3v": 4,
    "iovss_ring_gnd": 4,
}


def compute_guardian_mpw_padring_budget() -> Dict[str, object]:
    """Compute physical QFN-80 / IHP SG13G2 MPW padring & sealring feasibility for QMK-GUARDIAN-SOC-V1."""
    sig_pads = sum(SIGNAL_PAD_GROUPS.values())
    pwr_pads = sum(POWER_PAD_GROUPS.values())
    total_pads = sig_pads + pwr_pads
    pads_per_side = total_pads // 4

    core_w_um = 2016.0
    core_h_um = 1512.0
    io_cell_depth_um = 180.0
    sealring_keepout_um = 70.0
    routing_ring_halo_um = 60.0
    pad_pitch_um = 90.0

    mpw_die_w_um = 2800.0
    mpw_die_h_um = 2400.0

    req_w_um = core_w_um + 2.0 * (io_cell_depth_um + sealring_keepout_um + routing_ring_halo_um)
    req_h_um = core_h_um + 2.0 * (io_cell_depth_um + sealring_keepout_um + routing_ring_halo_um)
    pad_span_per_side_um = pads_per_side * pad_pitch_um
    avail_pad_edge_min_um = min(mpw_die_w_um, mpw_die_h_um) - 2.0 * (io_cell_depth_um + sealring_keepout_um)

    ok = all([
        total_pads == 80,
        req_w_um <= mpw_die_w_um,
        req_h_um <= mpw_die_h_um,
        pad_span_per_side_um <= avail_pad_edge_min_um,
    ])

    return {
        "target_package": "QFN-80 (10x10 mm, 0.40 mm lead pitch) / IHP SG13G2 MPW",
        "board_topology": "2-Chip Direct Monolithic Mating (QMK-GUARDIAN-SOC-V1 QFN-80 <-> FALCON V7.0.2 QFN-64, 0 CPLD)",
        "padframe_rtl_module": "rtl/soc_guardian/qmk_guardian_soc_v1_mpw_padframe.sv",
        "io_library": "ihp-sg13g2/libs.ref/sg13g2_io (1.2V Core / 3.3V CMOS I/O)",
        "signal_pads_total": sig_pads,
        "signal_pad_breakdown": dict(SIGNAL_PAD_GROUPS),
        "power_ground_pads_total": pwr_pads,
        "power_pad_breakdown": dict(POWER_PAD_GROUPS),
        "total_package_pins": total_pads,
        "pads_per_side": pads_per_side,
        "bondpad_pitch_um": pad_pitch_um,
        "active_pad_span_per_side_um": round(pad_span_per_side_um, 2),
        "available_short_edge_pad_span_um": round(avail_pad_edge_min_um, 2),
        "core_macro_um": [core_w_um, core_h_um],
        "io_padring_depth_um": io_cell_depth_um,
        "edgeseal_keepout_um": sealring_keepout_um,
        "power_routing_collar_um": routing_ring_halo_um,
        "required_fullchip_min_um": [round(req_w_um, 2), round(req_h_um, 2)],
        "allocated_mpw_slot_um": [mpw_die_w_um, mpw_die_h_um],
        "allocated_mpw_slot_area_mm2": round((mpw_die_w_um * mpw_die_h_um) / 1e6, 4),
        "margin_x_um": round(mpw_die_w_um - req_w_um, 2),
        "margin_y_um": round(mpw_die_h_um - req_h_um, 2),
        "unmultiplexed_direct_safety_and_witness_pins": 23,
        "external_bridge_cpld_eliminated": True,
        "feasible_for_ihp_mpw_tapeout": ok,
    }
