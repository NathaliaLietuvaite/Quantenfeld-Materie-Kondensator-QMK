"""
qmk_v11/tests/test_qmk_v11_suite.py

Comprehensive verification suite for QMK-RVC-V11 (`REV-1.3`, `F-V11.1` .. `F-V11.6`):
  - Pillar 1: `THERMO-GATE-01` (`OP-1..OP-4`, `gamma_energy_landauer_equiv`, `INV-TH-01..04`,
              8-tier 34-order-of-magnitude SI energy ladder)
  - Pillar 2: `qnd_lindblad_sil` 4-arm CPTP benchmark (Arm A, Arm B1, Arm B2, Arm C `C0`),
              `wiseman_milburn_sme` stochastic master equation (`C0 / Direct-SigmaY / C1 / C2`,
              7-point `Gamma_m` Optimum-Buckel across `eta_det in {0.50, 0.75, 0.90}`),
              `0-LSB` parity with `rtl/qmk_v11_qnd_cavity_controller.sv`, and `Lean 4.36.0`
  - Pillar 3: Two-Tier Laboratory BOM (`Tier A` EUR 8,450 / 210.0 ns MZI demonstrator &
              `Tier B` EUR 116,500 / 90.0 ns Cavity-QED rig) + 6-segment optical planes
  - Validation & Hygiene: `F-V11.6` Physical Measurement Agreement, `0` GPU (`torch`), `OP02` AST

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root
from qmk_v11.bom_v11 import evaluate_two_tier_bom
from qmk_v11.qnd_lindblad_sil import (
    HardwareQndControllerModel,
    run_four_arm_qnd_benchmark,
    sweep_critical_control_latency,
)
from qmk_v11.thermo_gate_01 import (
    ThermoGateParams,
    canonical_operating_points,
    energy_scale_comparison_table,
    evaluate_thermo_gate,
    landauer_bit_energy_j,
)
from qmk_v11.wiseman_milburn_sme import (
    check_f_v11_6_physical_agreement,
    run_c0_c1_c2_hierarchy_benchmark,
    sweep_gamma_m_tradeoff_hump,
)


class TestQmkV11Suite(unittest.TestCase):
    """End-to-end verification tests for all three pillars of QMK-RVC-V11 (`REV-1.3`)."""

    def test_01_thermo_gate_operating_points_and_landauer_energy_equiv(self) -> None:
        ops = canonical_operating_points()
        op1 = ops["OP-1_REGISTER_M_25C"]
        self.assertEqual(op1.epistemic_register, "REGISTER_M")
        self.assertFalse(op1.hard_veto)
        self.assertAlmostEqual(op1.e_gate_total_j * 1e9, 37.6409, places=4)
        self.assertGreater(op1.r_combustion_to_valve, 5.30e7)
        self.assertGreater(op1.gamma_energy_landauer_equiv, 5.27e7)
        self.assertAlmostEqual(op1.w_szilard_net_max_j, 0.0, places=30)

        op2 = ops["OP-2_SLOW_CORNER_125C"]
        self.assertEqual(op2.epistemic_register, "REGISTER_T")
        self.assertAlmostEqual(op2.latency_us, 3.216, places=3)

        op4 = ops["OP-4_CRYO_SINK_77K"]
        self.assertEqual(op4.epistemic_register, "REGISTER_T")
        self.assertAlmostEqual(op4.carnot_efficiency_max, 1.0 - (77.0 / 298.15), places=5)
        self.assertGreater(op4.w_szilard_net_max_j, 2.10e-21)

    def test_02_thermo_gate_hard_overclaim_vetoes_f_v11_1(self) -> None:
        e_l = landauer_bit_energy_j(298.15)
        v_landauer = evaluate_thermo_gate(ThermoGateParams(claimed_bit_erase_j=0.5 * e_l))
        self.assertTrue(v_landauer.hard_veto)
        self.assertIn("INV-TH-01_LANDAUER_FLOOR_VIOLATION", v_landauer.triggered_vetoes)

        v_szilard = evaluate_thermo_gate(
            ThermoGateParams(claimed_closed_cycle_work_per_bit_j=0.1 * e_l)
        )
        self.assertTrue(v_szilard.hard_veto)
        self.assertIn("INV-TH-02_SECOND_LAW_SZILARD_LOOP_VIOLATION", v_szilard.triggered_vetoes)

        v_pair = evaluate_thermo_gate(
            ThermoGateParams(claim_pair_creation_from_thermal_bath=True)
        )
        self.assertTrue(v_pair.hard_veto)
        self.assertIn("INV-TH-03_SPECTRAL_EXERGY_GAP_PAIR_OVERCLAIM", v_pair.triggered_vetoes)

    def test_03_energy_scale_ladder_monotonicity(self) -> None:
        rows = energy_scale_comparison_table(298.15)
        self.assertEqual(len(rows), 8)
        self.assertIn("landauer_energy_equivalents", rows[0])
        energies = [float(r["energy_j"]) for r in rows]
        for idx in range(len(energies) - 1):
            self.assertLess(energies[idx], energies[idx + 1])

    def test_04_four_arm_cptp_lindblad_qnd_benchmark_f_v11_2_and_3(self) -> None:
        arms = run_four_arm_qnd_benchmark()
        arm_a = arms["ARM_A_OPEN_LOOP_ZUENDELN"]
        arm_b1 = arms["ARM_B1_OS_JITTER_LOOP"]
        arm_b2 = arms["ARM_B2_NAIVE_SITE_BACKACTION"]
        arm_c = arms["ARM_C_FALCON_QND_VALVE"]

        for summary in arms.values():
            self.assertAlmostEqual(summary.min_trace, 1.0, places=12)
            self.assertAlmostEqual(summary.max_trace, 1.0, places=12)
            self.assertGreaterEqual(summary.min_eigenvalue, -1e-14)

        self.assertLess(arm_a.final_fidelity, 0.56)
        self.assertLess(arm_b1.final_fidelity, arm_a.final_fidelity)
        self.assertAlmostEqual(arm_b2.final_fidelity, 0.50, places=3)
        self.assertGreater(arm_c.final_fidelity, 0.95)
        self.assertGreater(arm_c.mean_fidelity, 0.97)

    def test_05_critical_control_latency_phase_transition_knee(self) -> None:
        curve = sweep_critical_control_latency()
        self.assertGreater(curve[0]["final_fidelity"], 0.95)
        self.assertLess(curve[-1]["final_fidelity"], 0.55)
        self.assertGreater(curve[0]["final_fidelity"], curve[4]["final_fidelity"] + 0.25)

    def test_06_zero_lsb_hardware_rtl_model_parity_and_odos_cutoff_f_v11_4_5(self) -> None:
        rtl = HardwareQndControllerModel()
        out_rst = rtl.reset()
        self.assertFalse(out_rst.gan_fet_odos_veto_n)
        self.assertEqual(out_rst.eom_dac_north_q16 + out_rst.eom_dac_south_q16, 0xFFFF)

        c2 = rtl.step(True, True, True, 4000, 0x7E14, 0x0189)
        self.assertEqual(c2.corr_drive_q14, -4000)
        self.assertTrue(c2.gan_fet_odos_veto_n)
        self.assertEqual(c2.eom_dac_north_q16 + c2.eom_dac_south_q16, 0xFFFF)

        c3 = rtl.step(True, True, True, 4000, 0x7E14, 0x0189)
        self.assertEqual(c3.corr_drive_q14, -5000)

        c4 = c3
        for _ in range(5):
            c4 = rtl.step(True, True, True, -16384, 0x7E14, 0x0189)
        self.assertEqual(c4.corr_drive_q14, 16383)
        self.assertEqual(c4.eom_dac_north_q16 + c4.eom_dac_south_q16, 0xFFFF)

        c5 = rtl.step(True, True, True, 100, 0x7E14, 0x0CCE)
        self.assertFalse(c5.gan_fet_odos_veto_n)
        self.assertFalse(c5.loop_locked)
        self.assertEqual(c5.corr_drive_q14, 0)

    def test_07_systemverilog_v11_verilator_and_icarus_tb(self) -> None:
        root = qmk_repo_root()
        env = build_eda_env()
        sv = root / "rtl" / "qmk_v11_qnd_cavity_controller.sv"
        tb = root / "rtl" / "tb_qmk_v11_qnd_cavity_controller.sv"
        verilator = shutil.which("verilator", path=env.get("PATH"))
        iverilog = shutil.which("iverilog", path=env.get("PATH"))
        vvp = shutil.which("vvp", path=env.get("PATH"))
        if verilator is not None:
            pv = subprocess.run(
                [verilator, "--lint-only", "-Wall", "-sv", str(sv)],
                env=env,
                capture_output=True,
            )
            self.assertEqual(pv.returncode, 0, msg=pv.stderr.decode("utf-8", errors="ignore"))
        if iverilog is not None and vvp is not None:
            out_vvp = Path("/tmp/test_qmk_v11_tb.vvp")
            pc = subprocess.run(
                [iverilog, "-g2012", "-o", str(out_vvp), str(sv), str(tb)],
                env=env,
                capture_output=True,
            )
            self.assertEqual(pc.returncode, 0)
            pr = subprocess.run([vvp, str(out_vvp)], env=env, capture_output=True, text=True)
            self.assertEqual(pr.returncode, 0)
            self.assertIn("6/6 HARDWARE SIMULATION CHECKS PASSED", pr.stdout)

    def test_08_lean4_formal_theorems_zero_sorry(self) -> None:
        root = qmk_repo_root()
        lean_file = root / "formal_lean4" / "QMKV11Theorems.lean"
        src = lean_file.read_text(encoding="utf-8")
        self.assertNotIn("sorry", src.split("-/")[1])
        self.assertNotIn("native_decide", src.split("-/")[1])
        lean_bin = Path.home() / ".elan" / "bin" / "lean"
        if lean_bin.is_file() and os.access(lean_bin, os.X_OK):
            proc = subprocess.run(
                [str(lean_bin), str(lean_file.name)],
                cwd=str(lean_file.parent),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_09_two_tier_bom_and_optical_reference_planes(self) -> None:
        boms = evaluate_two_tier_bom()
        tier_a = boms["TIER_A_MINIMAL_BENCHTOP"]
        tier_b = boms["TIER_B_SERIOUS_INSTITUTIONAL"]
        self.assertEqual(tier_a["total_cost_eur"], 8450)
        self.assertLess(int(tier_a["total_cost_eur"]), 10000)
        self.assertAlmostEqual(float(tier_a["closed_loop_latency_ns"]), 210.0, places=1)
        self.assertGreater(float(tier_a["t2_star_oversampling_ratio"]), 225.0)
        self.assertTrue(bool(tier_a["sub_decoherence_verified"]))

        pa = tier_a["loop_reference_planes"]
        sum_a = (
            float(pa["tau_detector_ns"])
            + float(pa["tau_adc_ns"])
            + float(pa["tau_cdc_ns"])
            + float(pa["tau_logic_ns"])
            + float(pa["tau_dac_ns"])
            + float(pa["tau_plant_and_coax_ns"])
        )
        self.assertAlmostEqual(sum_a, 210.0, places=1)
        self.assertEqual(
            pa["tier_scope"],
            "OPTICAL_MZI_PHASE_LOCK_AND_ELECTRONIC_LATENCY_DEMONSTRATOR_ONLY",
        )

        self.assertEqual(tier_b["total_cost_eur"], 116500)
        self.assertAlmostEqual(float(tier_b["closed_loop_latency_ns"]), 90.0, places=1)
        pb = tier_b["loop_reference_planes"]
        sum_b = (
            float(pb["tau_detector_ns"])
            + float(pb["tau_adc_ns"])
            + float(pb["tau_cdc_ns"])
            + float(pb["tau_logic_ns"])
            + float(pb["tau_dac_ns"])
            + float(pb["tau_plant_and_coax_ns"])
        )
        self.assertAlmostEqual(sum_b, 90.0, places=1)

    def test_10_wiseman_milburn_c0_c1_c2_hierarchy(self) -> None:
        h = run_c0_c1_c2_hierarchy_benchmark(n_trajectories=48)
        f_c0 = float(h["C0_IDEAL_MARKOV_MODEL_CEILING"]["final_fidelity_mean"])
        f_dir = float(h["DIRECT_DIMER_SIGMA_Y_NON_QND"]["final_fidelity_mean"])
        f_c1 = float(h["C1_SHOT_NOISE_SME_ETA75"]["final_fidelity_mean"])
        f_c2b = float(h["C2_REALISTIC_TIER_B_90NS_ETA75"]["final_fidelity_mean"])
        f_c2a = float(h["C2_REALISTIC_TIER_A_210NS_ETA75"]["final_fidelity_mean"])

        self.assertGreater(f_c0, f_c1)
        self.assertGreater(f_c1, f_c2b)
        self.assertGreaterEqual(f_c2b, f_c2a)
        self.assertGreater(f_c2a, f_dir + 0.15)
        c1_lo = float(h["C1_SHOT_NOISE_SME_ETA75"]["ci95_boot_low"])
        c1_hi = float(h["C1_SHOT_NOISE_SME_ETA75"]["ci95_boot_high"])
        self.assertLessEqual(c1_lo, f_c1)
        self.assertGreaterEqual(c1_hi, f_c1)
        self.assertLessEqual(c1_hi, f_c0)
        self.assertGreaterEqual(float(h["C2_REALISTIC_TIER_B_90NS_ETA75"]["min_eigenvalue"]), 0.0)

    def test_11_wiseman_milburn_gamma_m_optimum_hump(self) -> None:
        sw = sweep_gamma_m_tradeoff_hump(n_trajectories=24)
        for key in ("eta_50", "eta_75", "eta_90"):
            fids = [float(r["final_fidelity_mean"]) for r in sw[key]]
            peak_val = max(fids)
            self.assertGreater(peak_val, fids[0] + 0.10)
            self.assertGreater(peak_val, fids[-1] + 0.10)

    def test_12_f_v11_6_physical_measurement_agreement_and_zero_gpu(self) -> None:
        ok_res = check_f_v11_6_physical_agreement(0.865, 0.875, 0.022, 0.02)
        self.assertTrue(bool(ok_res["model_validated"]))
        fail_res = check_f_v11_6_physical_agreement(0.710, 0.875, 0.022, 0.02)
        self.assertFalse(bool(fail_res["model_validated"]))
        self.assertEqual(fail_res["status"], "FALSIFIED_REVISE_PHYSICAL_MODEL")
        self.assertNotIn("torch", sys.modules)

    def test_13_qmk_v11_op02_ast_hygiene(self) -> None:
        root = qmk_repo_root()
        for py_path in sorted((root / "qmk_v11").rglob("*.py")):
            rep = audit_py_file_op02(py_path)
            self.assertTrue(bool(rep["op02_clean"]), msg=str(rep))


if __name__ == "__main__":
    unittest.main()
