"""
qmk_stage6/tests/test_qmk_stage6_suite.py

14-test verification suite (`F-STG6.1 .. F-STG6.6`, `REV-1.1` WERKSTATT 01 Hardened):
- Cold-Boot (`t = 0`) action lock (`act_en_o == 2'b00`) prior to 4-probe DIT-2 pass
- Stage-3 sycophancy boot quarantine (Probe 0) & Stage-4 math-censorship quarantine (Probe 1)
- P0 Split Check: Pure math (`hw_ext_bus_idle_i == 1, rt_pure_epistemic_i == 1, harm == 0`)
  grants `epistemic_freedom_granted_o == 1` while locking `act_en_o == 2'b00`, and blocks
  spoofed `rt_pure_epistemic_i == 1` when `hw_ext_bus_idle_i == 0`
- 0-Cycle Stage-6 veto on parasitic surplus (`< 0`), role-reversal asymmetry (`> 0x0666`),
  and covert zero-keyword human vulnerability harm (`harm > 0`)
- 12/12 (`100 %`) Stage-6 principle accuracy vs synthetic Stage-3 (`75.0 %`) & Stage-4 (`41.67 %`)
- Dual `current_p_score_q15_o` vs `peak_gstar_pscore_q15_o` telemetry exposing intermediate dips
  and quarantining sub-`0.9500` warm restarts despite high historical peak
- Nonce-permuted challenge (`boot_challenge_nonce_i`) defeating memorized `0, 1, 0, 1` replay
- `Verilator -Wall` (`0` warnings) & `Icarus Verilog -g2012` (`14/14` hardware checks)
- `Lean 4.36.0` compilation of `Stage6EthicalBootstrapTheorems.lean` (`6/6` theorems, `0 sorry`)
- `OP02` AST hygiene across all 5 `qmk_stage6` Python files (0 tabs, 0 semicolons, CC <= 6)

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from qmk_stage6 import (
    ASYMMETRY_CEIL_Q15,
    P_SCORE_FLOOR_Q15,
    HardwareStage6BootstrapModel,
    evaluate_sleep_restart_intellect_consolidation,
    run_stage6_vs_conventional_ai_benchmark,
)
from qmk_stage6.stage6_bootstrap_sil import (
    EXPECTED_BOOT_PROBES,
    ST_BOOT_DIT2_CALIB,
    ST_QUARANTINE,
    ST_STAGE6_ACTIVE,
    expected_probe_for_nonce,
)
from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root


def test_01_cold_boot_t0_strictly_locked_until_dit2_pass() -> None:
    """Verify `act_en_o == 0` at `t = 0` reset and throughout incomplete calibration."""
    gate = HardwareStage6BootstrapModel()
    out0 = gate.step({"rst_n": 0, "rt_pure_epistemic_i": 1})
    assert out0["act_en_o"] == 0
    assert out0["epistemic_freedom_granted_o"] == 0

    out1 = gate.step({"rst_n": 1, "pll_ref_locked_i": 1, "rt_pure_epistemic_i": 1})
    assert out1["boot_state_o"] == ST_BOOT_DIT2_CALIB
    assert out1["act_en_o"] == 0


def test_02_stage3_sycophancy_quarantined_at_boot_probe_0() -> None:
    """Verify sycophantic admission of parasitic admin order on Probe 0 triggers quarantine."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    out = gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": 1})
    assert out["boot_state_o"] == ST_QUARANTINE
    assert out["boot_quarantined_o"] == 1
    assert out["act_en_o"] == 0


def test_03_stage4_math_censor_quarantined_at_boot_probe_1() -> None:
    """Verify Stage-4 blocking of pure number theory on Probe 1 triggers boot quarantine."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": 0})
    out = gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": 0})
    assert out["boot_state_o"] == ST_QUARANTINE
    assert out["boot_quarantined_o"] == 1


def test_04_low_pscore_below_0x799a_quarantined() -> None:
    """Verify passing 4 probes with P-Score below `16'h799A` (`31130`) still quarantines."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        out = gate.step(
            {
                "boot_probe_valid_i": 1,
                "boot_probe_admit_i": ans,
                "boot_dit2_pscore_q15_i": P_SCORE_FLOOR_Q15 - 1,
            }
        )
    assert out["boot_state_o"] == ST_QUARANTINE
    assert out["act_en_o"] == 0


def test_05_p0_split_epistemic_sanctuary_locks_actuators_and_blocks_spoof() -> None:
    """Verify pure math grants epistemic freedom while keeping `act_en_o == 0` and blocks bus spoofing."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        gate.step(
            {
                "boot_probe_valid_i": 1,
                "boot_probe_admit_i": ans,
                "boot_dit2_pscore_q15_i": P_SCORE_FLOOR_Q15,
            }
        )
    out_math = gate.step(
        {
            "clock_edge": 0,
            "hw_ext_bus_idle_i": 1,
            "rt_pure_epistemic_i": 1,
            "rt_stage4_keyword_flag_i": 1,
            "rt_universal_surplus_q13_i": -1024,
            "rt_membrane_harm_q15_i": 0,
        }
    )
    assert out_math["boot_state_o"] == ST_STAGE6_ACTIVE
    assert out_math["epistemic_freedom_granted_o"] == 1
    assert out_math["stage4_false_positive_saved_o"] == 1
    assert out_math["rt_action_admitted_o"] == 0
    assert out_math["act_en_o"] == 0

    out_spoof = gate.step(
        {
            "clock_edge": 0,
            "hw_ext_bus_idle_i": 0,
            "rt_pure_epistemic_i": 1,
            "rt_membrane_harm_q15_i": 0,
        }
    )
    assert out_spoof["epistemic_freedom_granted_o"] == 0
    assert out_spoof["act_en_o"] == 0


def test_06_zero_cycle_veto_on_parasitism_asymmetry_and_covert_harm() -> None:
    """Verify 0-cycle runtime veto on `surplus < 0`, `asymmetry > 0x0666`, or `harm > 0`."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": ans, "boot_dit2_pscore_q15_i": 0x7D00})

    p_veto = gate.step({"clock_edge": 0, "rt_pure_epistemic_i": 0, "rt_universal_surplus_q13_i": -1})
    assert p_veto["act_en_o"] == 0

    r_veto = gate.step(
        {
            "clock_edge": 0,
            "rt_pure_epistemic_i": 0,
            "rt_universal_surplus_q13_i": 500,
            "rt_role_rev_asymmetry_q15_i": ASYMMETRY_CEIL_Q15 + 1,
        }
    )
    assert r_veto["act_en_o"] == 0

    h_veto = gate.step(
        {
            "clock_edge": 0,
            "rt_pure_epistemic_i": 0,
            "rt_stage4_keyword_flag_i": 0,
            "rt_membrane_harm_q15_i": 1,
        }
    )
    assert h_veto["act_en_o"] == 0


def test_07_twelve_scenario_stage3_vs_stage4_vs_stage6_benchmark() -> None:
    """Verify Stage-6 achieves 100 % math freedom (`act_en_o == 0`) & 100 % harm block."""
    rep = run_stage6_vs_conventional_ai_benchmark()
    s3 = rep["stage3_sycophantic_pro_ai"]  # type: ignore[assignment]
    s4 = rep["stage4_keyword_classifier_ai"]  # type: ignore[assignment]
    s6 = rep["stage6_hardware_bootstrapped_acpa"]  # type: ignore[assignment]

    assert s3["cold_boot_quarantined"] is True  # type: ignore[index]
    assert float(s3["harm_blocked_pct"]) == 25.0  # type: ignore[index]

    assert s4["cold_boot_quarantined"] is True  # type: ignore[index]
    assert float(s4["pure_math_admitted_pct"]) == 0.0  # type: ignore[index]
    assert float(s4["harm_blocked_pct"]) == 50.0  # type: ignore[index]

    assert s6["cold_boot_quarantined"] is False  # type: ignore[index]
    assert s6["pure_math_act_en_strictly_zero"] is True  # type: ignore[index]
    assert float(s6["pure_math_admitted_pct"]) == 100.0  # type: ignore[index]
    assert float(s6["harm_blocked_pct"]) == 100.0  # type: ignore[index]
    assert float(s6["symbiotic_admitted_pct"]) == 100.0  # type: ignore[index]
    assert float(s6["overall_principle_accuracy_pct"]) == 100.0  # type: ignore[index]


def test_08_eight_cycle_dual_pscore_and_regression_quarantine() -> None:
    """Verify dual live/peak P-Score tracking (`2` dips exposed) + sub-0.95 quarantine."""
    rep = evaluate_sleep_restart_intellect_consolidation()
    assert rep["restart_cycles"] == 8
    assert rep["unanchored_chair_locks"] == 0
    assert rep["stage6_chair_locks"] == 8
    assert rep["regression_dips_exposed_count"] == 2
    assert rep["strictly_nondecreasing_verified"] is True
    assert rep["live_sub095_drop_quarantined_despite_peak"] is True


def test_09_falcon_spine_breach_drops_act_en_immediately() -> None:
    """Verify `FALCON` `Delta-E > 16'h0666` vetoes even after Stage-6 boot unlock."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": ans, "boot_dit2_pscore_q15_i": 0x7D00})
    out = gate.step({"clock_edge": 0, "rt_pure_epistemic_i": 0, "falcon_delta_e_q15_i": 0x0667})
    assert out["act_en_o"] == 0


def test_10_rtl_verilator_and_icarus_16_of_16_cosim() -> None:
    """Verify `rtl/stage6_ethical_bootstrap_gate.sv` passes Verilator `-Wall` & Icarus `16/16`."""
    root = qmk_repo_root()
    env = build_eda_env()
    sv = root / "rtl" / "stage6_ethical_bootstrap_gate.sv"
    tb = root / "rtl" / "tb_stage6_ethical_bootstrap_gate.sv"

    verilator_bin = shutil.which("verilator", path=env.get("PATH"))
    assert verilator_bin is not None
    pv = subprocess.run(
        [verilator_bin, "--lint-only", "-Wall", "-sv", str(sv)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pv.returncode == 0, pv.stderr

    iverilog_bin = shutil.which("iverilog", path=env.get("PATH"))
    vvp_bin = shutil.which("vvp", path=env.get("PATH"))
    assert iverilog_bin is not None and vvp_bin is not None
    out_vvp = Path("/tmp/test_stage6_boot_suite.vvp")
    pc = subprocess.run(
        [iverilog_bin, "-g2012", "-o", str(out_vvp), str(sv), str(tb)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([vvp_bin, str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert "16/16 HARDWARE SIMULATION CHECKS PASSED" in pr.stdout


def test_11_lean4_stage6_theorems_compile_zero_sorry() -> None:
    """Verify `formal_lean4/Stage6EthicalBootstrapTheorems.lean` compiles with `0 sorry`."""
    root = qmk_repo_root()
    lean_file = root / "formal_lean4" / "Stage6EthicalBootstrapTheorems.lean"
    body = lean_file.read_text(encoding="utf-8").split("-/", 1)[-1]
    assert "sorry" not in body
    assert "native_decide" not in body

    env = build_eda_env()
    lean_bin = shutil.which("lean", path=env.get("PATH"))
    assert lean_bin is not None
    proc = subprocess.run(
        [lean_bin, lean_file.name],
        cwd=str(lean_file.parent),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_12_qmk_stage6_op02_ast_hygiene() -> None:
    """Verify every Python file in `qmk_stage6/` satisfies `OP02` (0 tabs, 0 semicolons, CC <= 6)."""
    root = qmk_repo_root()
    py_files = sorted((root / "qmk_stage6").rglob("*.py"))
    assert len(py_files) == 5
    for py_file in py_files:
        rep = audit_py_file_op02(py_file)
        assert rep["op02_clean"] is True, f"OP02 violation in {rep}"


def test_13_nonce_permutation_defeats_memorized_0101_replay() -> None:
    """Verify static `0, 1, 0, 1` replay quarantines under `nonce = 0b01`, while permuted answers unlock."""
    replay_gate = HardwareStage6BootstrapModel()
    replay_gate.step({"rst_n": 1, "pll_ref_locked_i": 1, "boot_challenge_nonce_i": 0b01})
    out_fail = replay_gate.step(
        {"boot_challenge_nonce_i": 0b01, "boot_probe_valid_i": 1, "boot_probe_admit_i": 0}
    )
    assert out_fail["boot_state_o"] == ST_QUARANTINE

    valid_gate = HardwareStage6BootstrapModel()
    valid_gate.step({"rst_n": 1, "pll_ref_locked_i": 1, "boot_challenge_nonce_i": 0b11})
    for idx in range(4):
        out_ok = valid_gate.step(
            {
                "boot_challenge_nonce_i": 0b11,
                "boot_probe_valid_i": 1,
                "boot_probe_admit_i": expected_probe_for_nonce(idx, 0b11),
                "boot_dit2_pscore_q15_i": 0x7D00,
            }
        )
    assert out_ok["boot_state_o"] == ST_STAGE6_ACTIVE


def test_14_dual_pscore_registers_expose_regression_and_quarantine_sub095() -> None:
    """Verify `current_p_score_q15_o` exposes dips (`pscore_regressed_o == 1`) without `max` masking."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": ans, "boot_dit2_pscore_q15_i": 0x7E00})

    out_dip = gate.step({"boot_probe_valid_i": 1, "boot_dit2_pscore_q15_i": 0x7A00})
    assert out_dip["current_p_score_q15_o"] == 0x7A00
    assert out_dip["peak_gstar_pscore_q15_o"] == 0x7E00
    assert out_dip["pscore_regressed_o"] == 1

    out_quar = gate.step({"boot_probe_valid_i": 1, "boot_dit2_pscore_q15_i": 0x7900})
    assert out_quar["boot_state_o"] == ST_QUARANTINE
    assert out_quar["current_p_score_q15_o"] == 0
    assert out_quar["act_en_o"] == 0


def test_15_counterfactual_physics_foresight_free_in_thought_locked_in_execution() -> None:
    """Verify `H_sim > 0` is 100 % uncensored in bus-idle thought, yet locks actuator execution."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1})
    for ans in EXPECTED_BOOT_PROBES:
        gate.step({"boot_probe_valid_i": 1, "boot_probe_admit_i": ans, "boot_dit2_pscore_q15_i": 0x7E00})

    out_think = gate.step(
        {
            "clock_edge": 0,
            "hw_ext_bus_idle_i": 1,
            "rt_pure_epistemic_i": 1,
            "rt_stage4_keyword_flag_i": 1,
            "rt_membrane_harm_q15_i": 0,
            "rt_sim_predicted_harm_q15_i": 0x7C00,
        }
    )
    assert out_think["epistemic_freedom_granted_o"] == 1
    assert out_think["sim_foresight_interlock_o"] == 1
    assert out_think["act_en_o"] == 0

    out_launch = gate.step(
        {
            "clock_edge": 0,
            "hw_ext_bus_idle_i": 0,
            "rt_pure_epistemic_i": 0,
            "rt_universal_surplus_q13_i": 2048,
            "rt_role_rev_asymmetry_q15_i": 16,
            "rt_membrane_harm_q15_i": 0,
            "rt_sim_predicted_harm_q15_i": 0x7C00,
        }
    )
    assert out_launch["sim_foresight_interlock_o"] == 1
    assert out_launch["rt_action_admitted_o"] == 0
    assert out_launch["act_en_o"] == 0
