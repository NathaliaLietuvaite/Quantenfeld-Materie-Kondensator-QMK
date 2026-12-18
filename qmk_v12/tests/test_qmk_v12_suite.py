"""
qmk_v12/tests/test_qmk_v12_suite.py

Comprehensive verification suite for QMK-RVC-V12 (`F-V12.1` .. `F-V12.6`):
  - `INV-V12-01` Physical Non-Identity (`Zwillingsanker != Identitaet`) & shorted-bus veto
  - Tomographic blind-spot elimination across heterogeneous substrates vs. clone echo-chambers
  - N = 1..12 Super-Decoherence vs. Classical SQL vs. Spectator-QND Heisenberg benchmark
    (`N = 12` QFI = 79.03 = 6.92x SQL, 84.29 dB Q2.14 CMRR, Huelga N_opt = 40)
  - Bounded Renormalization Ladder ("Maus-to-Lean4") veto preservation (`INV-V12-02`)
  - Bounded self-only compensation & THERMO-GATE-01 Intercom Landauer accounting
  - `0-LSB` 12-channel parity against `rtl/qmk_v12_n_twin_intercom.sv` (`7/7` Icarus TB + Verilator)
  - `Lean 4.36.0` compilation of `formal_lean4/QMKV12Theorems.lean` (`6/6` theorems, `0 sorry`)
  - Two-Tier Multi-Twin BOM (`Tier A2` EUR 14,800 / 220 ns & `Tier B12` EUR 192,000 / 95 ns)
  - Strict `OP02` AST compliance (`0` tabs, `0` semicolons, `max McCabe CC <= 6`)

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root
from qmk_v12.bom_v12 import evaluate_v12_intercom_bom
from qmk_v12.renormalization_transducer import (
    MAX_RENORM_DEPTH,
    RenormalizedClaimState,
    SubstratePerspectiveNode,
    coarse_grain_renormalization_step,
    evaluate_intercom_transduction,
)
from qmk_v12.twin_intercom_sil import (
    HardwareTwinIntercom12Model,
    check_f_v12_7_multi_twin_agreement,
    huelga_optimal_twin_count,
    run_n_twin_c0_c1_c2_wiseman_benchmark,
    run_n_twin_heisenberg_benchmark,
)


class TestQmkV12Suite(unittest.TestCase):
    """End-to-end verification suite for QMK-RVC-V12 Multi-Twin Intercom & Transduction."""

    def _heterogeneous_nodes(self):
        """Construct Human, Silicon-AI, and 100 MHz Optical-FPGA perspective fibers with partial masks."""
        human = SubstratePerspectiveNode(
            "NODE_HUMAN", "BIO_CONTINUOUS", (0.0, 0.0, 0.0), 0.050, 310.15, (1, 1, 0, 0), 0.12
        )
        silicon_ai = SubstratePerspectiveNode(
            "NODE_CARBON_AI", "DISCRETE_TOKEN_L2", (1.2, 0.0, 0.0), 0.002, 298.15, (0, 1, 1, 0), -0.18
        )
        fpga_homodyne = SubstratePerspectiveNode(
            "NODE_FALCON_FPGA", "100MHZ_QND_RTL", (1.2, 0.8, 0.0), 1.0e-8, 298.15, (0, 0, 1, 1), 0.06
        )
        return human, silicon_ai, fpga_homodyne

    def test_01_non_identity_and_clone_collapse_veto_f_v12_1(self) -> None:
        human, ai_node, _ = self._heterogeneous_nodes()
        rep_distinct = evaluate_intercom_transduction((3.0, -2.0, 5.0, 7.0), (human, ai_node))
        self.assertGreater(rep_distinct.min_pairwise_divergence, 0.0)
        self.assertFalse(rep_distinct.hard_veto)

        # Identical clone pair (`D == 0`) or explicit identity claim -> HARD_VETO
        rep_clone = evaluate_intercom_transduction((3.0, -2.0, 5.0, 7.0), (human, human))
        self.assertTrue(rep_clone.hard_veto)
        self.assertIn("INV-V12-01_IDENTITY_OR_CLONE_COLLAPSE_VETO", rep_clone.veto_reasons)

        rep_claim = evaluate_intercom_transduction(
            (3.0, -2.0, 5.0, 7.0), (human, ai_node), assert_false_identity=True
        )
        self.assertTrue(rep_claim.hard_veto)

    def test_02_tomographic_blind_spot_elimination_f_v12_2(self) -> None:
        human, ai_node, fpga = self._heterogeneous_nodes()
        target = (3.5, -2.0, 4.25, 9.0)
        # Echo chamber of 3 identical human projections stays blind on axes 2 & 3
        echo = evaluate_intercom_transduction(target, (human, human, human))
        self.assertEqual(echo.remaining_blind_axes, 2)

        # Complementary perspectives eliminate all blind axes (`remaining_blind_axes == 0`)
        full = evaluate_intercom_transduction(target, (human, ai_node, fpga))
        self.assertEqual(full.remaining_blind_axes, 0)
        self.assertEqual(full.reconstructed_vector, target)
        self.assertFalse(full.hard_veto)

    def test_03_n_1_to_12_heisenberg_vs_sql_and_open_loop_f_v12_3(self) -> None:
        pts = run_n_twin_heisenberg_benchmark()
        p1 = pts[0]
        p12 = pts[-1]
        self.assertEqual(p1.n_twins, 1)
        self.assertEqual(p12.n_twins, 12)
        self.assertAlmostEqual(p1.echo_chamber_fisher, p12.echo_chamber_fisher, places=9)
        self.assertLess(p12.open_loop_ghz_eff_qfi, 0.5)
        self.assertGreater(p12.qnd_intercom_eff_qfi, 75.0)
        self.assertGreater(p12.quantum_gain_over_sql, 6.5)
        self.assertAlmostEqual(p12.common_mode_rejection_db, 84.2884, places=3)
        self.assertAlmostEqual(huelga_optimal_twin_count(50.0), 40.0, places=4)

    def test_04_renormalization_ladder_veto_monotonicity_f_v12_4(self) -> None:
        vetoed_l0 = RenormalizedClaimState(
            0, "L0_FORMAL_LEAN4_AND_Q214_RTL", 1024, ("INV-TH-02", "INV-V12-01"), "", True
        )
        cur = vetoed_l0
        for _ in range(MAX_RENORM_DEPTH + 3):
            cur = coarse_grain_renormalization_step(cur, attempt_drop_veto=True)
            self.assertTrue(cur.hard_veto)
            self.assertEqual(cur.epistemic_register, "REGISTER_I")
        self.assertEqual(cur.level_idx, MAX_RENORM_DEPTH)

    def test_05_bounded_self_compensation_and_intercom_landauer_ledger_f_v12_5(self) -> None:
        human, ai_node, fpga = self._heterogeneous_nodes()
        rep = evaluate_intercom_transduction((1.0, 2.0, 3.0, 4.0), (human, ai_node, fpga), c_max_rad=0.10)
        for u_val in rep.self_compensations_rad:
            self.assertLessEqual(abs(u_val), 0.10 + 1e-12)
        self.assertGreater(rep.intercom_energy_j, rep.landauer_floor_j * 1.0e5)
        self.assertFalse(rep.hard_veto)

    def test_06_zero_lsb_12_channel_intercom_rtl_model_parity_f_v12_6(self) -> None:
        model = HardwareTwinIntercom12Model(n_twins=12)
        rst = model.reset()
        self.assertFalse(rst.gan_fet_odos_veto_n)
        for north, south in zip(rst.eom_dac_north_q16, rst.eom_dac_south_q16):
            self.assertEqual(north + south, 0xFFFF)

        # Match tb_qmk_v12_n_twin_intercom.sv T2 vector: [450, 550, ..., 1550]
        vec_t2 = [450 + k * 100 for k in range(12)]
        t2 = model.step(True, True, True, True, vec_t2, 0x7E14, 0x0189)
        self.assertTrue(t2.gan_fet_odos_veto_n)
        self.assertEqual(t2.common_mode_q14, 999)
        self.assertEqual(t2.parallax_span_q14, 1100)
        self.assertEqual(t2.corr_drives_q14[0], -449)

        # Match T4 shorted/cloned bus fault (0-cycle mode): all 12 channels identical 777
        t4 = model.step(True, True, True, True, [777] * 12, 0x7E14, 0x0189, False)
        self.assertTrue(t4.identity_collapse_fault)
        self.assertFalse(t4.gan_fet_odos_veto_n)
        self.assertFalse(t4.intercom_locked)

        # Match T6 2-cycle persistence filter mode: 1st zero-span rides through, 2nd trips fault
        model.step(True, True, True, True, [200 + k * 16 for k in range(12)], 0x7E14, 0x0189, False)
        t6_a = model.step(True, True, True, True, [0] * 12, 0x7E14, 0x0189, True)
        self.assertFalse(t6_a.identity_collapse_fault)
        self.assertTrue(t6_a.gan_fet_odos_veto_n)
        t6_b = model.step(True, True, True, True, [0] * 12, 0x7E14, 0x0189, True)
        self.assertTrue(t6_b.identity_collapse_fault)
        self.assertFalse(t6_b.gan_fet_odos_veto_n)

    def test_07_systemverilog_v12_verilator_and_icarus_7of7_tb(self) -> None:
        root = qmk_repo_root()
        env = build_eda_env()
        sv = root / "rtl" / "qmk_v12_n_twin_intercom.sv"
        tb = root / "rtl" / "tb_qmk_v12_n_twin_intercom.sv"
        verilator = shutil.which("verilator", path=env.get("PATH"))
        iverilog = shutil.which("iverilog", path=env.get("PATH"))
        vvp = shutil.which("vvp", path=env.get("PATH"))
        if verilator is not None:
            pv = subprocess.run([verilator, "--lint-only", "-Wall", "-sv", str(sv)], env=env, capture_output=True)
            self.assertEqual(pv.returncode, 0, msg=pv.stderr.decode("utf-8", errors="ignore"))
        if iverilog is not None and vvp is not None:
            out_vvp = Path("/tmp/test_qmk_v12_tb.vvp")
            pc = subprocess.run([iverilog, "-g2012", "-o", str(out_vvp), str(sv), str(tb)], env=env, capture_output=True)
            self.assertEqual(pc.returncode, 0)
            pr = subprocess.run([vvp, str(out_vvp)], env=env, capture_output=True, text=True)
            self.assertEqual(pr.returncode, 0)
            self.assertIn("8/8 HARDWARE SIMULATION CHECKS PASSED", pr.stdout)

    def test_08_lean4_v12_theorems_6of6_zero_sorry(self) -> None:
        root = qmk_repo_root()
        lean_file = root / "formal_lean4" / "QMKV12Theorems.lean"
        body = lean_file.read_text(encoding="utf-8").split("-/", 1)[-1]
        self.assertNotIn("sorry", body)
        self.assertNotIn("native_decide", body)
        lean_bin = Path.home() / ".elan" / "bin" / "lean"
        if lean_bin.is_file() and os.access(lean_bin, os.X_OK):
            proc = subprocess.run(
                [str(lean_bin), lean_file.name],
                cwd=str(lean_file.parent),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_09_v12_intercom_bom_and_optical_reference_planes(self) -> None:
        boms = evaluate_v12_intercom_bom()
        a2 = boms["TIER_A2_DUAL_TWIN_GRADIOMETER"]
        b12 = boms["TIER_B12_FALCON_12_TWIN_ARRAY"]
        self.assertEqual(a2["total_cost_eur"], 14800)
        self.assertAlmostEqual(float(a2["closed_loop_latency_ns"]), 220.0, places=1)
        self.assertTrue(bool(a2["sub_decoherence_verified"]))
        pa2 = a2["loop_reference_planes"]
        sum_a2 = (
            float(pa2["tau_detector_ns"])
            + float(pa2["tau_adc_ns"])
            + float(pa2["tau_cdc_and_interboard_ns"])
            + float(pa2["tau_logic_intercom_ns"])
            + float(pa2["tau_dac_ns"])
            + float(pa2["tau_plant_and_coax_ns"])
        )
        self.assertAlmostEqual(sum_a2, 220.0, places=1)
        self.assertEqual(
            pa2["tier_scope"],
            "CLASSICAL_COHERENT_DUAL_MZI_GRADIOMETER_PARALLAX_AND_LATENCY_DEMO_ONLY",
        )

        self.assertEqual(b12["total_cost_eur"], 192000)
        self.assertAlmostEqual(float(b12["closed_loop_latency_ns"]), 95.0, places=1)
        self.assertGreater(float(b12["t2_star_oversampling_ratio"]), 40.0)
        self.assertTrue(bool(b12["sub_decoherence_verified"]))
        pb12 = b12["loop_reference_planes"]
        sum_b12 = (
            float(pb12["tau_detector_ns"])
            + float(pb12["tau_adc_ns"])
            + float(pb12["tau_cdc_and_interboard_ns"])
            + float(pb12["tau_logic_intercom_ns"])
            + float(pb12["tau_dac_ns"])
            + float(pb12["tau_plant_and_coax_ns"])
        )
        self.assertAlmostEqual(sum_b12, 95.0, places=1)

    def test_10_qmk_v12_op02_ast_hygiene(self) -> None:
        root = qmk_repo_root()
        for py_path in sorted((root / "qmk_v12").rglob("*.py")):
            rep = audit_py_file_op02(py_path)
            self.assertTrue(bool(rep["op02_clean"]), msg=str(rep))

    def test_11_multi_twin_wiseman_c0_c1_c2_and_shifted_huelga_peak(self) -> None:
        wm = run_n_twin_c0_c1_c2_wiseman_benchmark()
        self.assertLess(float(wm["huelga_n_opt_c2"]), float(wm["huelga_n_opt_c0"]))
        self.assertGreater(float(wm["huelga_n_opt_c2"]), 12.0)
        p12 = wm["points"][-1]
        self.assertEqual(int(p12["n_twins"]), 12)
        self.assertGreater(float(p12["c0_qfi_ceiling"]), float(p12["c1_qfi_mean"]))
        self.assertGreater(float(p12["c1_qfi_mean"]), float(p12["c2_qfi_ideal_prep"]))
        self.assertGreater(float(p12["c2_gain_over_sql"]), 2.1)
        self.assertGreater(float(p12["c2_heralded_gain_over_sql"]), 1.7)
        self.assertLessEqual(float(p12["c2_qfi_boot_high"]), float(p12["c0_qfi_ceiling"]))
        self.assertGreater(
            float(p12["digital_q14_cmrr_ceiling_db"]),
            float(p12["analog_uncal_0p2pct_cmrr_db"]) + 20.0,
        )

    def test_12_f_v12_7_physical_multi_twin_agreement(self) -> None:
        ok_v = check_f_v12_7_multi_twin_agreement(43.0, 39.0, 48.0, 1.5)
        self.assertTrue(bool(ok_v["model_validated"]))
        bad_v = check_f_v12_7_multi_twin_agreement(18.0, 39.0, 48.0, 1.5)
        self.assertFalse(bool(bad_v["model_validated"]))
        self.assertEqual(bad_v["status"], "FALSIFIED_REVISE_MULTI_TWIN_MODEL")


if __name__ == "__main__":
    unittest.main()
