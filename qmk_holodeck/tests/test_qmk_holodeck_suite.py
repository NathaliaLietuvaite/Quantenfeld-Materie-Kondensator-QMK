"""
qmk_holodeck/tests/test_qmk_holodeck_suite.py

12-test verification suite for `QMK-HOLODECK-AVATAR` (`REV-1.0`):
  - 4-Stage multimodal haptics physics & bio-safety envelopes
  - Multi-rate Colgate-Schenkel sampled-data passivity & spectral partition of unity
  - Relativistic Earth-Mars `NCT-GATE-01` Dual-Bubble reconciliation
  - Bit-exact `0-LSB` parity with `rtl/qmk_holodeck_avatar_ctrl.sv` (`10/10` vectors)
  - Live Verilator `-Wall`, Icarus Verilog `-g2012`, Lean 4.36.0, and OP02 AST checks

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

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
import shutil


def test_stage1_ultrasonic_phased_array_safety_and_force() -> None:
    """Verify 40 kHz phased array respects 145 dB ear-exclusion limit and delivers >14 mN palm force."""
    bench = evaluate_ultrasonic_phased_array(n_transducers=256, standoff_m=0.45)
    room = evaluate_ultrasonic_phased_array(n_transducers=4096, standoff_m=0.55)
    assert bench["ear_exclusion_spl_db"] <= 145.0
    assert room["ear_exclusion_spl_db"] <= 145.0
    assert room["focal_palm_spl_db"] <= 160.0
    assert room["bare_skin_focal_force_mn"] > bench["bare_skin_focal_force_mn"]
    assert room["bare_skin_focal_force_mn"] > 14.0


def test_stage2_eight_cable_mars_gravity_offload() -> None:
    """Verify 0.3794 g Mars offload maintains positive [10 N, 400 N] tendon tensions."""
    res = evaluate_eight_cable_mars_offload(operator_mass_kg=75.0, pretension_n=35.0)
    assert 0.379 <= float(res["mars_g_ratio"]) <= 0.380
    assert 455.0 <= float(res["vertical_offload_wrench_n"]) <= 458.0
    assert bool(res["all_cables_within_10_400_n"]) is True
    assert float(res["mrf_cuff_grasp_resistance_n"]) > 35.0


def test_stage3_cutaneous_effusivity_iec_window() -> None:
    """Verify 210 K Martian basalt contact clamps safely to +15.0 C while preserving flux contrast."""
    mats = evaluate_cutaneous_thermal_effusivity()
    basalt = mats["martian_vesicular_basalt_210K"]
    alum = mats["rover_6061_aluminum_strut_285K"]
    aerogel = mats["habitat_silica_aerogel_293K"]
    assert basalt["odos_clamped_peltier_c"] == 15.0
    assert 15.0 <= alum["odos_clamped_peltier_c"] <= 42.0
    assert alum["initial_250ms_heat_flux_kw_m2"] > basalt["initial_250ms_heat_flux_kw_m2"] > aerogel["initial_250ms_heat_flux_kw_m2"]


def test_colgate_schenkel_passivity_hierarchy() -> None:
    """Verify 90 Hz OS loop fails 24 kN/m passivity while 100 kHz QMK RTL achieves >190x margin."""
    hier = evaluate_colgate_schenkel_hierarchy(damping_b_ns_m=25.0, target_basalt_k_n_m=24000.0)
    assert hier["legacy_os_usb_90hz"]["target_24kn_m_passive"] is False
    assert hier["industrial_ethercat_1khz"]["target_24kn_m_passive"] is True
    assert hier["qmk_falcon_100khz_rtl"]["target_24kn_m_passive"] is True
    assert float(hier["qmk_falcon_100khz_rtl"]["damping_safety_margin_x"]) > 190.0


def test_inv_hda_01_four_stage_spectral_partition_of_unity() -> None:
    """Verify algebraic unity `H_CDPR(jw) + H_EM(jw) + H_US(jw) == 1` across 0.1..5000 Hz."""
    part = evaluate_four_stage_partition_of_unity()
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


def test_holodeck_two_tier_bom_and_latency() -> None:
    """Verify Tier A-HDA (EUR 18,900 @ 18.5 us) and Tier B-HDA (EUR 264,000 @ 8.4 us)."""
    boms = evaluate_holodeck_two_tier_bom()
    ta = boms["Tier_A_HDA_Benchtop_4Stage"]
    tb = boms["Tier_B_HDA_FullRoom_Chamber"]
    assert ta["total_cost_eur"] == 18900.0
    assert ta["closed_loop_latency_us"] == 18.5
    assert tb["total_cost_eur"] == 264000.0
    assert tb["closed_loop_latency_us"] == 8.4
    assert float(tb["pacinian_500hz_oversampling_x"]) > 230.0


def test_holodeck_rtl_verilator_and_icarus_cosim() -> None:
    """Verify `rtl/qmk_holodeck_avatar_ctrl.sv` passes Verilator -Wall and 10/10 Icarus TB."""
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
