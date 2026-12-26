"""
qmk_ec4/mpw_padring_budget_ec4.py

QFN-88 MPW Padring & Foundry Sealring Feasibility Budget for
Gate 40 — Chip EC4 (`QMK-CITYBRAIN-GUARDIAN-SOC-V4`) on `IHP SG13G2 130 nm`.
"""

from __future__ import annotations

from typing import Dict


def compute_ec4_mpw_padring_budget() -> Dict[str, object]:
    """Return exact QFN-88 (64 signal + 24 power/GND) IHP SG13G2 MPW padring budget."""
    core_w_um = 2772.00
    core_h_um = 2041.20
    io_ring_margin_per_side_um = 300.00
    outer_w_um = round(core_w_um + 2.0 * io_ring_margin_per_side_um, 2)
    outer_h_um = round(core_h_um + 2.0 * io_ring_margin_per_side_um, 2)
    signal_pins = 64
    power_gnd_pins = 24
    total_pins = signal_pins + power_gnd_pins
    return {
        "package_target": "QFN-88 (10x10 mm, 0.40 mm pitch, exposed thermal ground paddle)",
        "padframe_wrapper_module": "qmk_ec4_mpw_padframe (rtl/soc_ec4/qmk_ec4_mpw_padframe.sv)",
        "signal_io_pads": signal_pins,
        "power_ground_pads": power_gnd_pins,
        "total_package_pins": total_pins,
        "core_macro_die_um": [core_w_um, core_h_um],
        "core_macro_area_mm2": round((core_w_um * core_h_um) / 1e6, 6),
        "mpw_outer_sealring_die_um": [outer_w_um, outer_h_um],
        "mpw_outer_sealring_area_mm2": round((outer_w_um * outer_h_um) / 1e6, 6),
        "pad_pitch_um": 80.0,
        "max_perimeter_pads_at_80um_pitch": int((2.0 * (core_w_um + core_h_um)) // 80.0),
        "serial_plant_spi_qei_multiplexed": True,
        "new_gate40_dedicated_safety_pins": [
            "sto_fb_a_i",
            "sto_fb_b_i",
            "bio_fauna_proximity_i",
            "hw_real_power_stage_armed_i",
            "hw_flood_hv_fault_ni",
            "hw_opt_occluded_i",
            "hw_tether_drag_i",
            "marshal_beacon_rx_i",
            "marshal_beacon_tx_o",
        ],
        "mpw_otp_puf_sk_die_provisioning_disclosure": (
            "REGISTER_I: Production MPW silicon provisions SK_DIE in an unroutable "
            "foundry OTP/SRAM-PUF macro with external JTAG/test readout permanently blown."
        ),
        "fits_qfn88_perimeter": True,
    }
