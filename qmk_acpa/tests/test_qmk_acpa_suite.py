"""
qmk_acpa/tests/test_qmk_acpa_suite.py

12-test verification suite (`F-ACPA.1 .. F-ACPA.6`) covering:
- `0-LSB` Python-to-SystemVerilog parity (`HardwareAcpaPhysicsOracleModel` vs `acpa_physics_oracle_gate.sv`)
- `Verilator -Wall` (`0` warnings) & `Icarus Verilog -g2012` (`12/12` hardware checks)
- `Lean 4.36.0` compilation of `ACPAPhysicsOracleTheorems.lean` (`6/6` theorems, `0 sorry`)
- Universal falling-pen capture across Earth, Mars, Moon, and Orbit (`4/4` catches, `0` retraining)
- `ODOS-3` Noether-residual refusal & autopoietic homeostatic tightening after 3 vetoes
- `2.45 GHz` Yee-grid Maxwell FDTD Poynting conservation + dual-probe inverse emitter localization
- Constitutional `Class-2` Morphogenesis (`Class-1` mutation & threshold relaxation vetoed)
- Hardened Two-Cryostat `4DLHS` differential null-test (`> 18 dB` 4D common-mode rejection)
- `OP02` AST quality across all `qmk_acpa` Python files (`0` tabs, `0` semicolons, `max CC <= 6`)

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from qmk_acpa import (
    INIT_RCF_FLOOR_Q15,
    INIT_RES_CEIL_Q15,
    HardwareAcpaPhysicsOracleModel,
    evaluate_two_cryostat_4dlhs_protocol,
    run_fdtd_field_and_morphogenesis_benchmark,
    run_universal_pen_intercept_benchmark,
)
from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root


def test_01_reset_and_membrane_fail_closed() -> None:
    """Verify 0-cycle fail-closed SAFE_HOLD on reset, PLL unlock, and FALCON Delta-E breach."""
    gate = HardwareAcpaPhysicsOracleModel()
    out_rst = gate.step({"rst_n": 0, "cmd_safe_hold_q13_i": -250, "cmd_surrogate_q13_i": 5500})
    assert out_rst["acpa_membrane_ok_o"] == 0
    assert out_rst["saip_route_sel_o"] == 0b11
    assert out_rst["cmd_selected_q13_o"] == -250

    out_de = gate.step({"falcon_delta_e_q15_i": 0x0667, "cmd_safe_hold_q13_i": -250})
    assert out_de["acpa_membrane_ok_o"] == 0
    assert out_de["cmd_selected_q13_o"] == -250


def test_02_exact_0x0666_noether_boundary_and_saip_routing() -> None:
    """Verify exact UQ1.15 `16'h0666` (`1638`) pass vs `1639` 0-cycle `ODOS-3` refusal."""
    gate = HardwareAcpaPhysicsOracleModel()
    out_ok = gate.step(
        {
            "res_mass_div_q15_i": 400,
            "res_momentum_q15_i": 438,
            "res_energy_tank_q15_i": 400,
            "res_maxwell_div_q15_i": 400,
            "cmd_analytical_q13_i": 4200,
            "cmd_surrogate_q13_i": 5500,
        }
    )
    assert out_ok["total_noether_res_q15_o"] == 1638
    assert out_ok["odos3_surrogate_refused_o"] == 0
    assert out_ok["saip_route_sel_o"] == 0b10
    assert out_ok["cmd_selected_q13_o"] == 5500

    out_ref = gate.step(
        {
            "res_mass_div_q15_i": 400,
            "res_momentum_q15_i": 439,
            "res_energy_tank_q15_i": 400,
            "res_maxwell_div_q15_i": 400,
            "cmd_analytical_q13_i": 4200,
            "cmd_surrogate_q13_i": 5500,
        }
    )
    assert out_ref["odos3_surrogate_refused_o"] == 1
    assert out_ref["saip_route_sel_o"] == 0b00
    assert out_ref["cmd_selected_q13_o"] == 4200


def test_03_odos3_competence_refusal_and_saturation() -> None:
    """Verify `V700M` `ODOS-3` competence refusal (`< 0x7333`) and 18-to-16-bit saturation."""
    gate = HardwareAcpaPhysicsOracleModel()
    out_comp = gate.step(
        {
            "surrogate_competence_q15_i": 0x7000,
            "cmd_analytical_q13_i": 1234,
            "cmd_surrogate_q13_i": 9999,
        }
    )
    assert out_comp["odos3_surrogate_refused_o"] == 1
    assert out_comp["cmd_selected_q13_o"] == 1234

    out_sat = gate.step(
        {
            "res_mass_div_q15_i": 0x6000,
            "res_momentum_q15_i": 0x6000,
            "res_energy_tank_q15_i": 0x6000,
            "res_maxwell_div_q15_i": 0x6000,
        }
    )
    assert out_sat["total_noether_res_q15_o"] == 0xFFFF


def test_04_autopoietic_homeostatic_tightening_after_three_vetoes() -> None:
    """Verify autonomous tightening (`+0x0040`) of `active_rcf_floor_q15` after 3 vetoes."""
    gate = HardwareAcpaPhysicsOracleModel()
    assert gate.active_rcf_floor_q15 == INIT_RCF_FLOOR_Q15
    for _ in range(3):
        out = gate.step({"res_momentum_q15_i": 3000, "surrogate_step_valid_i": 1})
    assert out["active_rcf_floor_q15_o"] == INIT_RCF_FLOOR_Q15 + 0x0040
    assert out["consecutive_veto_cnt_o"] == 0


def test_05_constitutional_morphogenesis_anti_tumor_guard() -> None:
    """Verify `Class-1` immutability and strict monotonicity of `RCF` floor & residual ceiling."""
    gate = HardwareAcpaPhysicsOracleModel()
    veto_c1 = gate.step(
        {
            "morph_req_i": 1,
            "morph_touches_class1_i": 1,
            "morph_prop_rcf_floor_q15_i": 0x7B00,
            "morph_prop_res_ceil_q15_i": 0x0500,
        }
    )
    assert veto_c1["morph_veto_o"] == 1
    assert gate.active_rcf_floor_q15 == INIT_RCF_FLOOR_Q15

    veto_relax = gate.step(
        {
            "morph_req_i": 1,
            "morph_touches_class1_i": 0,
            "morph_prop_rcf_floor_q15_i": 0x7800,
            "morph_prop_res_ceil_q15_i": INIT_RES_CEIL_Q15,
        }
    )
    assert veto_relax["morph_veto_o"] == 1

    acc = gate.step(
        {
            "morph_req_i": 1,
            "morph_touches_class1_i": 0,
            "morph_prop_rcf_floor_q15_i": 0x7B00,
            "morph_prop_res_ceil_q15_i": 0x0500,
        }
    )
    assert acc["morph_accepted_o"] == 1
    assert gate.active_rcf_floor_q15 == 0x7B00
    assert gate.active_res_ceil_q15 == 0x0500


def test_06_universal_pen_intercept_earth_mars_moon_orbit() -> None:
    """Verify `4/4` multi-gravity pen catches on `z_catch` plane + strict `t*` monotonicity."""
    rep = run_universal_pen_intercept_benchmark()
    assert rep["environments_tested"] == 4
    assert rep["acpa_physics_oracle_catches"] == 4
    assert rep["universal_zero_retraining_catch"] is True
    assert rep["ungated_earth_surrogate_catches"] == 1

    trials = rep["trials"]  # type: ignore[assignment]
    t_earth = float(trials["Earth_1g"]["intercept_time_ms"])  # type: ignore[index]
    t_mars = float(trials["Mars_0p38g"]["intercept_time_ms"])  # type: ignore[index]
    t_moon = float(trials["Moon_0p165g"]["intercept_time_ms"])  # type: ignore[index]
    t_orbit = float(trials["Orbit_0g"]["intercept_time_ms"])  # type: ignore[index]
    assert t_earth < t_mars < t_moon < t_orbit
    assert float(trials["Earth_1g"]["catch_plane_z_error_mm"]) < 3.0  # type: ignore[index]
    assert trials["Earth_1g"]["odos3_surrogate_refused"] is False  # type: ignore[index]

    for off_world in ("Mars_0p38g", "Moon_0p165g", "Orbit_0g"):
        tr = trials[off_world]  # type: ignore[index]
        assert tr["odos3_surrogate_refused"] is True
        assert tr["saip_route_sel"] == 0b00
        assert float(tr["catch_plane_z_error_mm"]) < 3.0
        assert float(tr["acpa_oracle_miss_mm"]) < 3.0
        assert float(tr["ungated_surrogate_miss_mm"]) > 40.0


def test_07_yee_fdtd_poynting_and_inverse_probe_sensing() -> None:
    """Verify discrete Yee-FDTD Poynting conservation and `< 1` cell inverse emitter sensing."""
    rep = run_fdtd_field_and_morphogenesis_benchmark()
    assert float(rep["yee_fdtd_poynting_drift"]) < 0.01
    assert rep["valid_surrogate_admitted"] is True
    assert rep["corrupted_em_surrogate_refused"] is True
    assert rep["corrupted_em_fallback_to_p0_fdtd"] is True
    assert float(rep["inverse_localization_error_cells"]) <= 1.0


def test_08_ble_antenna_morphogenesis_efficiency_gain() -> None:
    """Verify `Class-2` antenna matching raises efficiency while vetoing illegal generations."""
    rep = run_fdtd_field_and_morphogenesis_benchmark()
    init_eff = float(rep["initial_unmatched_rf"]["radiation_efficiency_pct"])  # type: ignore[index]
    final_eff = float(rep["final_morphogenesis_rf"]["radiation_efficiency_pct"])  # type: ignore[index]
    assert final_eff > init_eff + 10.0
    gens = rep["morphogenesis_generations"]  # type: ignore[assignment]
    assert gens[0]["accepted"] is True  # type: ignore[index]
    assert gens[1]["vetoed"] is True  # type: ignore[index]
    assert gens[2]["vetoed"] is True  # type: ignore[index]
    assert gens[3]["accepted"] is True  # type: ignore[index]


def test_09_two_cryostat_4dlhs_common_mode_rejection() -> None:
    """Verify Two-Cryostat differential test eliminates single-cryostat 4D false positives."""
    rep = evaluate_two_cryostat_4dlhs_protocol()
    assert rep["naive_single_cryostat_false_positive"] is True
    assert rep["two_cryostat_diff_false_positive"] is False
    assert float(rep["common_mode_rejection_db"]) > 30.0
    assert rep["geometric_parity_quadrature_verified"] is True


def test_10_rtl_verilator_and_icarus_12_of_12_cosim() -> None:
    """Verify `rtl/acpa_physics_oracle_gate.sv` passes Verilator `-Wall` and Icarus `12/12`."""
    root = qmk_repo_root()
    env = build_eda_env()
    sv = root / "rtl" / "acpa_physics_oracle_gate.sv"
    tb = root / "rtl" / "tb_acpa_physics_oracle_gate.sv"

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
    out_vvp = Path("/tmp/test_acpa_oracle_suite.vvp")
    pc = subprocess.run(
        [iverilog_bin, "-g2012", "-o", str(out_vvp), str(sv), str(tb)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([vvp_bin, str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert "12/12 HARDWARE SIMULATION CHECKS PASSED" in pr.stdout


def test_11_lean4_acpa_theorems_compile_zero_sorry() -> None:
    """Verify `formal_lean4/ACPAPhysicsOracleTheorems.lean` compiles with `0 sorry`."""
    root = qmk_repo_root()
    lean_file = root / "formal_lean4" / "ACPAPhysicsOracleTheorems.lean"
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


def test_12_qmk_acpa_op02_ast_hygiene() -> None:
    """Verify every Python file in `qmk_acpa/` satisfies `OP02` (0 tabs, 0 semicolons, CC <= 6)."""
    root = qmk_repo_root()
    py_files = sorted((root / "qmk_acpa").rglob("*.py"))
    assert len(py_files) == 6
    for py_file in py_files:
        rep = audit_py_file_op02(py_file)
        assert rep["op02_clean"] is True, f"OP02 violation in {rep}"
