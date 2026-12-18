"""
qmk_holodeck/tests/test_qmk_holodeck_suite.py

13-test verification suite for `QMK-HOLODECK-AVATAR` (`REV-1.1`):
  - 4-Stage multimodal haptics physics, local Permalloy-MRF energetics & bio-safety
  - Inner `100 kHz` Motor-Encoder Colgate-Schenkel passivity & ToF-aligned spectral unity
  - Carslaw-Jaeger cutaneous thermal effusivity & flux-tracking (`0.603 kW/m^2` aerogel)
  - Relativistic Earth-Mars `NCT-GATE-01` Dual-Bubble reconciliation
  - Bit-exact `0-LSB` parity with `rtl/qmk_holodeck_avatar_ctrl.sv` (`11/11` vectors, `0x0666`)
  - Live Verilator `-Wall`, Icarus Verilog `-g2012`, Lean 4.36.0, and OP02 AST checks

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import shutil

from qmk_holodeck.bom_holodeck import evaluate_holodeck_two_tier_bom
from qmk_holodeck.dual_bubble_mmt import (
    EARTH_MARS_OWLT_MAX_S,
    EARTH_MARS_OWLT_MIN_S,
    HardwareHolodeckAvatarCtrlModel,
    evaluate_nct_depot_owlt_envelope,
    run_dual_bubble_mars_cleavage_benchmark,
)
from qmk_holodeck.four_stage_haptics import (
    evaluate_colgate_schenkel_hierarchy,
    evaluate_cutaneous_thermal_effusivity,
    evaluate_eight_cable_mars_offload,
    evaluate_four_stage_partition_of_unity,
    evaluate_ultrasonic_phased_array,
)
from qmk_v10.check_qmk_receipts import (
    _audit_one_lean_file,
    _audit_one_rtl_pair,
    audit_py_file_op02,
    build_eda_env,
)
from qmk_v10.substrate_anchors import qmk_repo_root


def test_stage1_ultrasonic_phased_array_tof_and_force() -> None:
    """Verify 40 kHz phased array respects 145 dB ear limit, >14 mN palm force, and 4.373 ms ToF."""
    bench = evaluate_ultrasonic_phased_array(n_transducers=256, standoff_m=0.40)
    room = evaluate_ultrasonic_phased_array(n_transducers=4096, standoff_m=1.50)
    assert bench["ear_exclusion_spl_db"] <= 145.0
    assert room["ear_exclusion_spl_db"] <= 145.0
    assert room["focal_palm_spl_db"] <= 160.0
    assert room["acoustic_air_tof_ms"] == 4.373
    assert room["bare_skin_focal_force_mn"] > bench["bare_skin_focal_force_mn"]
    assert room["bare_skin_focal_force_mn"] > 14.0


def test_stage2_eight_cable_mars_offload_and_local_mrf_energetics() -> None:
    """Verify 0.3794 g Mars offload and ~4.2 mJ local MRF cuff vs. 196.5 kJ room coil."""
    res = evaluate_eight_cable_mars_offload(operator_mass_kg=75.0, pretension_n=35.0)
    assert 0.379 <= float(res["mars_g_ratio"]) <= 0.380
    assert float(res["vertical_offload_wrench_n"]) == 456.44
    assert float(res["upper_4_cable_tension_n"]) == 188.55
    assert bool(res["all_cables_within_10_400_n"]) is True
    assert float(res["local_mrf_cuff_energy_mj"]) < 5.0
    assert float(res["eliminated_room_coil_energy_kj"]) > 196.0
    assert float(res["chest_stray_field_mt"]) == 0.0


def test_stage3_carslaw_jaeger_cutaneous_effusivity_and_flux() -> None:
    """Verify exact Carslaw-Jaeger heat flux (0.603 kW/m^2 aerogel) and +15.0 C floor."""
    mats = evaluate_cutaneous_thermal_effusivity()
    basalt = mats["martian_vesicular_basalt_210K"]
    alum = mats["rover_6061_aluminum_strut_285K"]
    aerogel = mats["habitat_silica_aerogel_293K"]
    assert basalt["odos_surface_floor_c"] == 15.0
    assert alum["odos_surface_floor_c"] == 15.0
    assert aerogel["odos_tracked_250ms_flux_kw_m2"] == 0.603
    assert alum["odos_tracked_250ms_flux_kw_m2"] > basalt["odos_tracked_250ms_flux_kw_m2"] > aerogel["odos_tracked_250ms_flux_kw_m2"]


def test_colgate_schenkel_motor_encoder_passivity_hierarchy() -> None:
    """Verify 90 Hz OS loop fails (2,486.2 N/m) while 100 kHz motor-encoder loop gets 78.9x margin."""
    hier = evaluate_colgate_schenkel_hierarchy(damping_b_ns_m=25.0, target_basalt_k_n_m=24000.0)
    assert hier["legacy_os_usb_90hz"]["k_max_passive_n_per_m"] == 2486.2
    assert hier["legacy_os_usb_90hz"]["target_24kn_m_passive"] is False
    assert hier["industrial_ethercat_1khz"]["target_24kn_m_passive"] is True
    assert hier["qmk_cdpr_motor_encoder_100khz"]["target_24kn_m_passive"] is True
    assert float(hier["qmk_cdpr_motor_encoder_100khz"]["damping_safety_margin_x"]) > 78.0


def test_inv_hda_01_tof_compensated_spectral_partition_of_unity() -> None:
    """Verify ToF-compensated `H_CDPR + H_MRF + H_US == 1` eliminates 283.4 deg 180 Hz ToF lag."""
    part = evaluate_four_stage_partition_of_unity(standoff_m=1.50)
    assert float(part["uncompensated_180hz_tof_lag_deg"]) > 280.0
    assert bool(part["exact_unity_verified"]) is True
    assert float(part["max_partition_unity_error"]) < 1.0e-14


def test_nct_depot_earth_mars_causality_envelope() -> None:
    """Verify 1 L/c causality bounds (182.13..1337.59 s) and 2 L/c depot handshake savings."""
    env = evaluate_nct_depot_owlt_envelope()
    assert EARTH_MARS_OWLT_MIN_S == 182.13
    assert EARTH_MARS_OWLT_MAX_S == 1337.59
    assert env["opposition_min"]["depot_handshake_saved_s"] == 364.25
    assert env["conjunction_max"]["depot_handshake_saved_s"] == 2675.18
    assert env["radio_mutual_info_leakage_bits"] == 0.0


def test_dual_bubble_mars_cleavage_reconciliation() -> None:
    """Verify Lyapunov parallax convergence `[192, 128, 64, 0, 0, 0]` with 0.0 J phantom energy."""
    sim = run_dual_bubble_mars_cleavage_benchmark()
    assert sim["reconciliation_trajectory_q14"] == [192, 128, 64, 0, 0, 0]
    assert sim["converged_to_zero"] is True
    assert int(sim["min_tank_q14"]) >= 0
    assert sim["phantom_active_energy_injected_j"] == 0.0
    assert float(sim["uncontrolled_wall_snap_energy_avoided_j"]) > 1.2


def test_0lsb_python_rtl_reference_model_nominal_and_tank() -> None:
    """Verify 0-LSB parity of Python hardware twin on T1..T5 (partition, CHSH, TDPC tank, slew)."""
    m = HardwareHolodeckAvatarCtrlModel()
    r0 = m.evaluate_comb({"rst_n": 0, "pll_ref_locked": 0})
    assert r0["holodeck_odos_release_n"] == 0
    assert (r0["us_dac_north_o"] + r0["us_dac_south_o"]) == 0xFFFF

    t2 = {
        "rst_n": 1,
        "pll_ref_locked": 1,
        "frame_valid_i": 1,
        "nct_chsh_s_q13_i": 22830,
        "target_wrench_q14_i": 9200,
        "cdpr_lowband_q14_i": 6500,
        "em_midband_q14_i": 1900,
        "dissipated_energy_q14_i": 500,
        "requested_extract_q14_i": 300,
        "gvs_current_ua_i": 800,
    }
    c2 = m.evaluate_comb(t2)
    assert c2["holodeck_odos_release_n"] == 1
    assert c2["stage1_us_cmd_q14_o"] == 800
    assert (c2["stage2_cdpr_cmd_q14_o"] + c2["stage2b_em_cmd_q14_o"] + c2["stage1_us_exact_q14_o"]) == 9200
    m.step_clock(t2)

    t3 = dict(t2)
    t3["nct_chsh_s_q13_i"] = -22777
    t3["gvs_current_ua_i"] = -800
    s3 = m.step_clock(t3)
    assert s3["gvs_net_charge_o"] == 0
    assert s3["passivity_tank_q14_o"] == 4496

    t4 = dict(t3)
    t4["gvs_current_ua_i"] = 0
    t4["dissipated_energy_q14_i"] = 100
    t4["requested_extract_q14_i"] = 10000
    c4 = m.evaluate_comb(t4)
    assert c4["tdpc_damping_active_o"] == 1
    assert c4["clamped_extract_q14_o"] == 4596
    s4 = m.step_clock(t4)
    assert s4["passivity_tank_q14_o"] == 0


def test_0lsb_python_rtl_reference_model_all_biosafety_vetoes() -> None:
    """Verify 0-cycle fail-closed cutoffs across CHSH, SPL, cable slack, thermal, and GVS charge."""
    m = HardwareHolodeckAvatarCtrlModel()
    assert m.evaluate_comb({"nct_chsh_s_q13_i": 11174})["holodeck_odos_release_n"] == 0
    assert m.evaluate_comb({"us_spl_db_q7_i": 18561})["holodeck_odos_release_n"] == 0
    assert m.evaluate_comb({"cable_min_tension_n_q6_i": 639})["holodeck_odos_release_n"] == 0
    assert m.evaluate_comb({"skin_temp_c_q7_i": 5377})["holodeck_odos_release_n"] == 0
    assert m.evaluate_comb({"gvs_current_ua_i": 1501})["holodeck_odos_release_n"] == 0
    for _ in range(4):
        m.step_clock({"gvs_current_ua_i": 1400})
    assert m.gvs_net_charge_q == 5600
    assert m.evaluate_comb({"gvs_current_ua_i": 1400})["holodeck_odos_release_n"] == 0


def test_rev11_uq115_delta_e_0x0666_boundary() -> None:
    """Verify exact UQ1.15 Delta-E ceiling `0x0666` (`1638/32768 = 0.0500`) vs `0x0667` veto."""
    m = HardwareHolodeckAvatarCtrlModel()
    assert m.evaluate_comb({"falcon_delta_e_q15_i": 0x0666})["holodeck_odos_release_n"] == 1
    assert m.evaluate_comb({"falcon_delta_e_q15_i": 0x0667})["holodeck_odos_release_n"] == 0
    assert m.evaluate_comb({"falcon_delta_e_q15_i": 0x0CCD})["holodeck_odos_release_n"] == 0


def test_holodeck_two_tier_bom_parallel_timing_hygiene() -> None:
    """Verify Tier A-HDA (EUR 18,900, 14.8 us inner loop) & Tier B-HDA (EUR 264,000, 8.2 us inner loop)."""
    boms = evaluate_holodeck_two_tier_bom()
    ta = boms["Tier_A_HDA_Benchtop_4Stage"]
    tb = boms["Tier_B_HDA_FullRoom_Chamber"]
    assert ta["total_cost_eur"] == 18900.0
    assert ta["inner_cdpr_servo_delay_us"] == 14.8
    assert tb["total_cost_eur"] == 264000.0
    assert tb["inner_cdpr_servo_delay_us"] == 8.2
    assert tb["acoustic_tof_at_1m50_ms"] == 4.373
    assert float(tb["pacinian_500hz_servo_oversampling_x"]) > 240.0


def test_holodeck_rtl_verilator_and_icarus_cosim() -> None:
    """Verify `rtl/qmk_holodeck_avatar_ctrl.sv` passes Verilator -Wall and 11/11 Icarus TB."""
    root = qmk_repo_root()
    env = build_eda_env()
    res = _audit_one_rtl_pair(
        root / "rtl" / "qmk_holodeck_avatar_ctrl.sv",
        root / "rtl" / "tb_qmk_holodeck_avatar_ctrl.sv",
        "hda",
        env,
    )
    assert bool(res["passed"]) is True
    assert res["verilator_wall_clean"] is not False
    assert res["icarus_tb_pass"] is not False


def test_holodeck_lean4_and_op02_ast_clean() -> None:
    """Verify `QMKHolodeckAvatarTheorems.lean` compiles with 0 sorry and all modules pass OP02."""
    root = qmk_repo_root()
    env = build_eda_env()
    lean_bin = shutil.which("lean", path=env.get("PATH"))
    lean_res = _audit_one_lean_file(
        root / "formal_lean4" / "QMKHolodeckAvatarTheorems.lean",
        lean_bin,
        env,
    )
    assert bool(lean_res["passed"]) is True
    for py_path in sorted((root / "qmk_holodeck").rglob("*.py")):
        rep = audit_py_file_op02(py_path)
        assert bool(rep["op02_clean"]) is True
