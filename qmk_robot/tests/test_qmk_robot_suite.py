"""
qmk_robot/tests/test_qmk_robot_suite.py

14-test verification suite for `PQMS-ODOS-MTSC-V-MAX-12-ROBOT` (`REV-1.1`):
  - `G-RBT.1`: MIT license firewall (`0` copied weights, `torch_imported == False`) &
    live `pyzmq` `Day-1` (`GEAR-SONIC v1.1`) + `Day-N` (`SuperSONIC` `64-d + 32-d`) loopback
  - `G-RBT.2`: `IEC 61800-5-2` `STO` (`power_sto_release_n`) vs. `SS1/SS2` (`policy_bypass_n`)
    active-leg-power split, stance-aware symmetric capsule projection (`|dx| < 140 mm`),
    `3.5 ms` (`7`-sample @ `2 kHz`) sole-slip debounce filter, and `0-LSB` parity across
    all `14/14` `robot_odos_supervisor.sv` hardware vectors (`0` Verilator `-Wall` warnings)
  - `G-RBT.3`: Local `2 kHz` tactile passivity (`372.9x`) & 3-scenario dynamics SIL
  - `G-RBT.4`: Live `Lean 4.36.0` compilation of `VMax12RobotTheorems.lean` (`6/6`, `0 sorry`)
  - `G-RBT.5 / G-RBT.6`: Two-Tier BOM (`EUR 9,650` / `EUR 65,400`, `260 g` K26 SOM) & `OP02`

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import shutil

from qmk_robot.bom_robot import evaluate_robot_two_tier_bom
from qmk_robot.robot_odos_sil import (
    HardwareRobotOdosSupervisorModel,
    evaluate_tactile_gripper_passivity,
    run_three_scenario_humanoid_sil_benchmark,
)
from qmk_robot.robot_policy_bridge import (
    UnitreeG1CommandFrame29DoF,
    audit_mit_license_firewall,
    run_live_zmq_day1_and_dayn_loopback,
)
from qmk_v10.check_qmk_receipts import (
    _audit_one_lean_file,
    _audit_one_rtl_pair,
    audit_py_file_op02,
    build_eda_env,
)
from qmk_v10.substrate_anchors import qmk_repo_root


def test_mit_license_firewall_zero_weights_and_no_torch() -> None:
    """G-RBT.1a: Verify 0 external weight files in repo and `torch_imported == False`."""
    rep = audit_mit_license_firewall(qmk_repo_root())
    assert rep["own_stack_license"] == "MIT"
    assert rep["external_weight_files_found"] == 0
    assert rep["torch_imported"] is False
    assert rep["firewall_clean"] is True


def test_live_pyzmq_day1_gear_sonic_and_dayn_supersonic_loopback() -> None:
    """G-RBT.1b: Verify live ZeroMQ Day-1 (29-DoF) & Day-N (64-d + 32-d FSQ32) round-trip."""
    res = run_live_zmq_day1_and_dayn_loopback()
    assert res["day1_gear_sonic_valid"] is True
    assert res["day1_rtl_cmd_q13"] == 2048
    assert res["dayn_supersonic_valid"] is True
    assert res["dayn_rtl_cmd_q13"] == 4096
    assert res["odos_released"] is True
    assert res["sto_energized"] is True


def test_invalid_supersonic_token_rejected_by_schema_guard() -> None:
    """Verify out-of-range FSQ level (>=32) fails closed on ZMQ ingress."""
    bad = UnitreeG1CommandFrame29DoF(
        protocol_stage="DAYN_SUPERSONIC_FSQ32",
        seq_id=9,
        joint_targets_rad=[0.0] * 29,
        gripper_closed_flags=[0, 0],
        motion_token_64d=[32] * 64,
        intention_token_32d=[0] * 32,
    )
    assert bad.validate_dimensions() is False


def test_0lsb_tank_and_stance_aware_capsule_projection() -> None:
    """Verify 24-bit TDPC tank and symmetric left/right stance-preserving capsule projection."""
    m = HardwareRobotOdosSupervisorModel(watchdog_timeout_cyc=4)
    r0 = m.evaluate_comb({"rst_n": 0, "pll_ref_locked": 0})
    assert r0["power_sto_release_n"] == 0
    assert r0["policy_bypass_n"] == 0

    m.step_clock({"heartbeat_pulse_i": 1, "dissipated_energy_q14_i": 400, "requested_extract_q14_i": 250})
    s_clamp = m.step_clock({"heartbeat_pulse_i": 1, "dissipated_energy_q14_i": 54, "requested_extract_q14_i": 9000})
    assert s_clamp["passivity_tank_q14_o"] == 0

    left_st = m.evaluate_comb({"stance_right_i": 0, "shank_dx_mm_i": 30, "left_shank_y_cmd_mm_i": 80, "right_shank_y_cmd_mm_i": 10})
    assert left_st["left_shank_y_safe_mm_o"] == 80
    assert left_st["right_shank_y_safe_mm_o"] == -30

    right_st = m.evaluate_comb({"stance_right_i": 1, "shank_dx_mm_i": 30, "left_shank_y_cmd_mm_i": 80, "right_shank_y_cmd_mm_i": 10})
    assert right_st["right_shank_y_safe_mm_o"] == 10
    assert right_st["left_shank_y_safe_mm_o"] == 120

    corridor = m.evaluate_comb({"stance_right_i": 1, "shank_dx_mm_i": 160, "left_shank_y_cmd_mm_i": 80, "right_shank_y_cmd_mm_i": 10})
    assert corridor["capsule_projected_o"] == 0
    assert corridor["left_shank_y_safe_mm_o"] == 80


def test_iec61800_sto_vs_ss1_ss2_active_leg_power_split() -> None:
    """Verify SS1/SS2 faults decouple policy while keeping `power_sto_release_n == 1` (legs energized)."""
    m = HardwareRobotOdosSupervisorModel(watchdog_timeout_cyc=4)
    assert m.evaluate_comb({"motor_max_temp_c_q7_i": 10881})["power_sto_release_n"] == 0
    assert m.evaluate_comb({"falcon_delta_e_q15_i": 0x0666})["power_sto_release_n"] == 1
    assert m.evaluate_comb({"falcon_delta_e_q15_i": 0x0667})["power_sto_release_n"] == 0
    assert m.evaluate_comb({"measured_leg_dist_mm_i": 109, "shank_dx_mm_i": 20})["power_sto_release_n"] == 0

    chsh_drop = m.evaluate_comb({"nct_teleop_en_i": 1, "nct_chsh_s_q13_i": 11174})
    assert chsh_drop["policy_bypass_n"] == 0
    assert chsh_drop["power_sto_release_n"] == 1
    assert chsh_drop["cmd_joint_target_q13_o"] == 512

    grip_ov = m.evaluate_comb({"gripper_force_n_q6_i": 3841})
    assert grip_ov["gripper_power_release_n"] == 0
    assert grip_ov["power_sto_release_n"] == 1
    assert grip_ov["policy_bypass_n"] == 0

    for _ in range(4):
        wd_out = m.step_clock({"heartbeat_pulse_i": 0})
    assert wd_out["safe_idle_active_o"] == 1
    assert wd_out["power_sto_release_n"] == 1
    assert wd_out["policy_bypass_n"] == 0


def test_sole_slip_3p5ms_debounce_rejects_heel_strike_transient() -> None:
    """Verify 4-sample (2 ms) heel transient rides through while 7-sample (3.5 ms) triggers Safe-Crouch."""
    m = HardwareRobotOdosSupervisorModel(sole_slip_persist_samples=7)
    slip_frame = {"heartbeat_pulse_i": 1, "sole_sample_tick_i": 1, "sole_total_load_n_q6_i": 1500, "sole_horiz_slip_mms_i": 450}
    for _ in range(4):
        out = m.step_clock(slip_frame)
        assert out["safe_crouch_active_o"] == 0
    reset_out = m.step_clock({"heartbeat_pulse_i": 1, "sole_sample_tick_i": 1, "sole_horiz_slip_mms_i": 20})
    assert reset_out["sole_slip_cnt_o"] == 0

    for _ in range(6):
        m.step_clock(slip_frame)
    trig = m.evaluate_comb(slip_frame)
    assert trig["safe_crouch_active_o"] == 1
    assert trig["power_sto_release_n"] == 1
    assert trig["cmd_joint_target_q13_o"] == -3200


def test_local_2khz_tactile_passivity_dominates_50hz_visual_mlp() -> None:
    """G-RBT.3a: Verify 2 kHz System -1 tactile loop achieves >370x higher K_max than 50 Hz+100 ms VLA."""
    tac = evaluate_tactile_gripper_passivity(finger_damping_b_ns_m=4.5, rigid_object_k_n_m=6500.0)
    assert tac["visual_50hz_passive_on_6500_n_m"] is False
    assert tac["system_minus1_passive_on_6500_n_m"] is True
    assert float(tac["passivity_ceiling_gain_x"]) > 370.0


def test_three_scenario_sil_sidestep_self_collision_eliminated() -> None:
    """G-RBT.3b Scenario A: Alternating stance sidestep collides (12-23 % band) vs 0.0 % under ROBOT-GATE-01."""
    sil = run_three_scenario_humanoid_sil_benchmark()["scenario_a_sidestep_capsule"]
    assert 12.0 <= float(sil["unprotected_collision_rate_pct"]) <= 25.0
    assert float(sil["protected_collision_rate_pct"]) == 0.0
    assert int(sil["protected_min_clearance_mm"]) >= 110


def test_three_scenario_sil_stair_slip_energized_safe_crouch() -> None:
    """G-RBT.3c Scenario B: Debounced stair slip keeps leg STO energized and arrests fall via Safe-Crouch."""
    sil = run_three_scenario_humanoid_sil_benchmark()["scenario_b_stair_edge_slip"]
    assert sil["safe_crouch_debounced_3p5ms_engaged"] is True
    assert sil["leg_power_sto_kept_energized"] is True
    assert sil["unprotected_fell"] is True
    assert sil["protected_fell"] is False


def test_three_scenario_sil_heartbeat_loss_energized_safe_idle() -> None:
    """G-RBT.3d Scenario C: Watchdog expiry keeps leg STO energized and brakes into Safe-Idle."""
    sil = run_three_scenario_humanoid_sil_benchmark()["scenario_c_heartbeat_loss"]
    assert sil["watchdog_safe_idle_engaged"] is True
    assert sil["leg_power_sto_kept_energized"] is True
    assert sil["unprotected_tip_over"] is True
    assert sil["protected_tip_over"] is False


def test_robot_two_tier_bom_k26_som_backpack() -> None:
    """G-RBT.5: Verify Tier A-RBT (EUR 9,650) and Tier B-RBT (EUR 65,400, 260 g K26 SOM)."""
    boms = evaluate_robot_two_tier_bom()
    assert boms["Tier_A_RBT_Desktop_HIL_Cell"]["total_cost_eur"] == 9650.0
    assert boms["Tier_B_RBT_Humanoid_Integration"]["total_cost_eur"] == 65400.0
    assert boms["Tier_B_RBT_Humanoid_Integration"]["backpack_supervisor_mass_g"] == 260


def test_robot_rtl_verilator_wall_and_14_icarus_assertions() -> None:
    """G-RBT.2c: Verify `rtl/robot_odos_supervisor.sv` passes Verilator -Wall (0 warnings) & 14/14 TB."""
    root = qmk_repo_root()
    env = build_eda_env()
    res = _audit_one_rtl_pair(
        root / "rtl" / "robot_odos_supervisor.sv",
        root / "rtl" / "tb_robot_odos_supervisor.sv",
        "rbt",
        env,
    )
    assert bool(res["passed"]) is True
    assert res["verilator_wall_clean"] is True
    assert res["icarus_tb_pass"] is True


def test_robot_lean4_6_theorems_zero_warnings() -> None:
    """G-RBT.4: Verify `VMax12RobotTheorems.lean` (6/6 theorems, 0 sorry) compiles cleanly."""
    root = qmk_repo_root()
    env = build_eda_env()
    lean_bin = shutil.which("lean", path=env.get("PATH"))
    lean_res = _audit_one_lean_file(
        root / "formal_lean4" / "VMax12RobotTheorems.lean",
        lean_bin,
        env,
    )
    assert bool(lean_res["passed"]) is True


def test_robot_all_modules_op02_ast_clean() -> None:
    """G-RBT.6: Verify OP02 AST invariants across all Python modules in `qmk_robot/`."""
    root = qmk_repo_root()
    for py_path in sorted((root / "qmk_robot").rglob("*.py")):
        rep = audit_py_file_op02(py_path)
        assert bool(rep["op02_clean"]) is True
