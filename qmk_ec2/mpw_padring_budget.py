"""
qmk_ec2/mpw_padring_budget.py

QMK-EVOL-SOC-V2 (Chip EC2, WP-B4) — `QFN-64` / `IHP SG13G2 130 nm MPW`
Padring & Sealring Physical Feasibility Budget (`REGISTER_D` / `REGISTER_M`).

Verifies that `qmk_evol_soc_v2_mpw_padframe.sv` (`44` signal I/O pads + `20`
core/IO power-ground pads = `64` total bondpads) fits cleanly around the
`1,728.0 x 1,280.0 um` (`2.21184 mm^2`) 5-SRAM EC2 core macro inside an
official `IHP SG13G2` MPW slot (`2,500.0 x 2,100.0 um` = `5.250 mm^2`) with
`180.0 um` `sg13g2_io` pad cells, `70.0 um` `EdgeSeal` ring, and `95.0 um`
inline bondpad pitch (`16` pads per side = `1,520.0 um` active pad span).

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 4).
"""

from __future__ import annotations

from typing import Dict

SIGNAL_PAD_GROUPS: Dict[str, int] = {
    "clock_reset_pll": 3,
    "hw_trng_3b_and_ext_dma": 4,
    "orbital_cme_direct_faults": 8,
    "sensor_falcon_spi": 4,
    "servo_sole_strobes_and_uart0": 4,
    "unmultiplexed_0cycle_safety_actuators": 13,
    "diagnostic_motor_mux_bus": 8,
}

POWER_PAD_GROUPS: Dict[str, int] = {
    "vdd_core_1p2v": 6,
    "vss_core_gnd": 6,
    "iovdd_ring_3p3v": 4,
    "iovss_ring_gnd": 4,
}


def compute_ec2_mpw_padring_budget() -> Dict[str, object]:
    """Compute physical QFN-64 / IHP SG13G2 MPW padring & sealring feasibility."""
    sig_pads = sum(SIGNAL_PAD_GROUPS.values())
    pwr_pads = sum(POWER_PAD_GROUPS.values())
    total_pads = sig_pads + pwr_pads
    pads_per_side = total_pads // 4

    core_w_um = 1728.0
    core_h_um = 1280.0
    io_cell_depth_um = 180.0
    sealring_keepout_um = 70.0
    routing_ring_halo_um = 60.0
    pad_pitch_um = 95.0

    mpw_die_w_um = 2500.0
    mpw_die_h_um = 2100.0

    req_w_um = core_w_um + 2.0 * (io_cell_depth_um + sealring_keepout_um + routing_ring_halo_um)
    req_h_um = core_h_um + 2.0 * (io_cell_depth_um + sealring_keepout_um + routing_ring_halo_um)
    pad_span_per_side_um = pads_per_side * pad_pitch_um
    avail_pad_edge_min_um = min(mpw_die_w_um, mpw_die_h_um) - 2.0 * (io_cell_depth_um + sealring_keepout_um)

    fits_package = total_pads == 64
    fits_die_xy = (req_w_um <= mpw_die_w_um) and (req_h_um <= mpw_die_h_um)
    fits_bond_pitch = pad_span_per_side_um <= avail_pad_edge_min_um

    return {
        "target_package": "QFN-64 (9x9 mm, 0.50 mm lead pitch) / IHP SG13G2 MPW",
        "padframe_rtl_module": "rtl/soc_ec2/qmk_evol_soc_v2_mpw_padframe.sv",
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
        "unmultiplexed_direct_safety_pins": 13,
        "feasible_for_ihp_mpw_tapeout": bool(fits_package and fits_die_xy and fits_bond_pitch),
    }
