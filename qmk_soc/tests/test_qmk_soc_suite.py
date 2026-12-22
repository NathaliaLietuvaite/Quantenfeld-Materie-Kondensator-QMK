"""
qmk_soc/tests/test_qmk_soc_suite.py

Verification suite for `QMK-SOVEREIGN-SOC-V1` Stage-1 Foundation:
1. Pre-BIST cold-boot actuator quorum lock (`safe_core_quorum_o == 0`)
2. SECDED single-bit SEU scrubbing immunity vs 0-cycle SEL/DED power isolation
3. Zero-hole logical-to-physical RAM bank compaction (`2/4` Linux quorum & `1/4` SAIP survival)
4. Post-CME thermal anneal + isolated March-C- re-BIST recovery & `4/4` fail-closed lock
5. `Verilator -Wall` (`0` warnings) & `Icarus Verilog -g2012` (`10/10` checks) on `qmk_rad_bank_guard.sv`
6. `Verilator -Wall` (`0` warnings) & `Icarus Verilog -g2012` (`12/12` checks) on `qmk_system_minus1_mmio.sv`
7. `OP02` AST hygiene across all `qmk_soc/` Python modules (`0` tabs, `0` semicolons, `CC <= 6`)

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

from qmk_soc import (
    HardwareRadBankGuardModel,
    build_sovereign_boot_rom_words,
    render_boot_rom_sv,
    run_orbital_cme_bank_survival_benchmark,
)
from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root


def test_01_cold_boot_pre_bist_locks_quorum() -> None:
    """Verify cold boot holds `safe_core_quorum_o == 0` until March-C- BIST seals."""
    guard = HardwareRadBankGuardModel()
    out_rst = guard.step({"rst_n": 0})
    assert out_rst["bank_pwr_en_o"] == 0
    assert out_rst["safe_core_quorum_o"] == 0

    out_pre = guard.step({"rst_n": 1, "clock_edge": 0})
    assert out_pre["bist_sealed_o"] == 0
    assert out_pre["safe_core_quorum_o"] == 0
    assert out_pre["bank_pwr_en_o"] == 0b1111


def test_02_orbital_cme_zero_cycle_latchup_quench_and_zero_hole_remap() -> None:
    """Verify CME strike on Banks 1 & 2 cuts power in 0 cycles and remaps Slot 1 -> Bank 3."""
    rep = run_orbital_cme_bank_survival_benchmark()
    assert rep["pre_bist_locked"] is True
    assert rep["boot_healthy_banks"] == 4
    assert rep["seu_scrubbed_without_drop"] is True
    assert rep["zero_cycle_cme_power_mask"] == 0b1001
    assert rep["post_cme_linux_quorum_preserved"] is True
    assert rep["post_cme_slot1_mapped_phys_bank"] == 3


def test_03_extreme_flare_single_bank_saip_survival_and_total_loss_fail_closed() -> None:
    """Verify `1/4` surviving bank preserves `safe_core_quorum_o`, while `0/4` fail-closes."""
    guard = HardwareRadBankGuardModel()
    guard.step({"bist_done_i": 1, "bist_bank_pass_i": 0b1111})
    guard.step({"cme_uncorr_ecc_err_i": 0b0111})
    out_one = guard.step({"cpu_mem_req_i": 1, "cpu_log_bank_i": 0})
    assert out_one["healthy_bank_cnt_o"] == 1
    assert out_one["linux_full_quorum_o"] == 0
    assert out_one["safe_core_quorum_o"] == 1
    assert out_one["mapped_phys_bank_o"] == 3
    assert out_one["phys_bank_cs_o"] == 0b1000

    out_oob = guard.step({"clock_edge": 0, "cpu_mem_req_i": 1, "cpu_log_bank_i": 1})
    assert out_oob["mem_access_fault_o"] == 1
    assert out_oob["phys_bank_cs_o"] == 0

    out_zero = guard.step({"clock_edge": 0, "cme_sel_overcurrent_i": 0b1000})
    assert out_zero["healthy_bank_cnt_o"] == 0
    assert out_zero["safe_core_quorum_o"] == 0
    assert out_zero["bank_pwr_en_o"] == 0


def test_04_post_cme_anneal_rebist_recovery() -> None:
    """Verify damaged bank rejoins quorum only if post-CME March-C- re-BIST passes."""
    guard = HardwareRadBankGuardModel()
    guard.step({"bist_done_i": 1, "bist_bank_pass_i": 0b1111})
    guard.step({"cme_sel_overcurrent_i": 0b0110})

    fail_rebist = guard.step(
        {"anneal_rebist_valid_i": 1, "anneal_bank_id_i": 1, "anneal_bist_pass_i": 0}
    )
    assert fail_rebist["healthy_bank_cnt_o"] == 2

    pass_rebist = guard.step(
        {"anneal_rebist_valid_i": 1, "anneal_bank_id_i": 1, "anneal_bist_pass_i": 1}
    )
    assert pass_rebist["healthy_bank_cnt_o"] == 3
    assert pass_rebist["bank_pwr_en_o"] == 0b1011


def test_05_rad_bank_guard_rtl_verilator_and_icarus_10_of_10() -> None:
    """Verify `rtl/soc/qmk_rad_bank_guard.sv` passes Verilator `-Wall` and Icarus `10/10`."""
    root = qmk_repo_root()
    env = build_eda_env()
    sv = root / "rtl" / "soc" / "qmk_rad_bank_guard.sv"
    tb = root / "rtl" / "soc" / "tb_qmk_rad_bank_guard.sv"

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
    assert (iverilog_bin is not None) & (vvp_bin is not None)
    out_vvp = Path("/tmp/test_qmk_rad_bank_guard.vvp")
    pc = subprocess.run(
        [str(iverilog_bin), "-g2012", "-o", str(out_vvp), str(sv), str(tb)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([str(vvp_bin), str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert "10/10 HARDWARE SIMULATION CHECKS PASSED" in pr.stdout


def test_06_system_minus1_mmio_spine_verilator_and_icarus_12_of_12() -> None:
    """Verify unified `qmk_system_minus1_mmio.sv` passes Verilator `-Wall` and Icarus `12/12`."""
    root = qmk_repo_root()
    env = build_eda_env()
    rtl_files = [
        str(root / "rtl" / "stage6_ethical_bootstrap_gate.sv"),
        str(root / "rtl" / "acpa_physics_oracle_gate.sv"),
        str(root / "rtl" / "robot_odos_supervisor.sv"),
        str(root / "rtl" / "soc" / "qmk_rad_bank_guard.sv"),
        str(root / "rtl" / "soc" / "qmk_system_minus1_mmio.sv"),
    ]
    tb = str(root / "rtl" / "soc" / "tb_qmk_system_minus1_mmio.sv")

    verilator_bin = shutil.which("verilator", path=env.get("PATH"))
    assert verilator_bin is not None
    pv = subprocess.run(
        [
            verilator_bin,
            "--lint-only",
            "-Wall",
            "-sv",
            "--top-module",
            "qmk_system_minus1_mmio",
            *rtl_files,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pv.returncode == 0, pv.stderr

    iverilog_bin = shutil.which("iverilog", path=env.get("PATH"))
    vvp_bin = shutil.which("vvp", path=env.get("PATH"))
    assert (iverilog_bin is not None) & (vvp_bin is not None)
    out_vvp = Path("/tmp/test_qmk_soc_mmio_spine.vvp")
    pc = subprocess.run(
        [str(iverilog_bin), "-g2012", "-o", str(out_vvp), *rtl_files, tb],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([str(vvp_bin), str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert "12/12 HARDWARE SIMULATION CHECKS PASSED" in pr.stdout


def test_07_qmk_soc_op02_ast_hygiene() -> None:
    """Verify every Python file in `qmk_soc/` satisfies OP02 (`0` tabs, `0` semicolons, `CC <= 6`)."""
    root = qmk_repo_root()
    py_files = sorted((root / "qmk_soc").rglob("*.py"))
    assert len(py_files) == 7
    for py_file in py_files:
        rep = audit_py_file_op02(py_file)
        assert rep["op02_clean"] is True, f"OP02 violation in {rep}"


def test_08_lean4_soc_cme_bank_guard_theorems_compile_zero_sorry() -> None:
    """Verify `formal_lean4/QMKSoCCmeBankGuardTheorems.lean` compiles under Lean 4.36.0 (`4/4`)."""
    root = qmk_repo_root()
    lean_file = root / "formal_lean4" / "QMKSoCCmeBankGuardTheorems.lean"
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


def test_09_boot_rom_assembler_exact_sv_parity() -> None:
    """Verify `rtl/soc/qmk_boot_rom.sv` matches deterministic pure-Python `RV32IMA` assembler."""
    root = qmk_repo_root()
    words = build_sovereign_boot_rom_words()
    assert len(words) == 397
    expected_sv = render_boot_rom_sv(words)
    actual_sv = (root / "rtl" / "soc" / "qmk_boot_rom.sv").read_text(encoding="utf-8")
    assert actual_sv == expected_sv


def test_10_sovereign_soc_top_end_to_end_14_of_14() -> None:
    """Verify unified `qmk_sovereign_soc_top.sv` passes Verilator `-Wall` and Icarus `14/14`."""
    root = qmk_repo_root()
    env = build_eda_env()
    rtl_files = [
        str(root / "rtl" / "stage6_ethical_bootstrap_gate.sv"),
        str(root / "rtl" / "acpa_physics_oracle_gate.sv"),
        str(root / "rtl" / "robot_odos_supervisor.sv"),
        str(root / "rtl" / "soc" / "qmk_rad_bank_guard.sv"),
        str(root / "rtl" / "soc" / "qmk_system_minus1_mmio.sv"),
        str(root / "rtl" / "soc" / "qmk_rv32ima_core.sv"),
        str(root / "rtl" / "soc" / "qmk_boot_rom.sv"),
        str(root / "rtl" / "soc" / "qmk_soc_peripherals.sv"),
        str(root / "rtl" / "soc" / "qmk_sovereign_soc_top.sv"),
    ]
    tb = str(root / "rtl" / "soc" / "tb_qmk_sovereign_soc_top.sv")

    verilator_bin = shutil.which("verilator", path=env.get("PATH"))
    assert verilator_bin is not None
    pv = subprocess.run(
        [
            verilator_bin,
            "--lint-only",
            "-Wall",
            "-sv",
            "--top-module",
            "qmk_sovereign_soc_top",
            *rtl_files,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pv.returncode == 0, pv.stderr

    iverilog_bin = shutil.which("iverilog", path=env.get("PATH"))
    vvp_bin = shutil.which("vvp", path=env.get("PATH"))
    assert (iverilog_bin is not None) & (vvp_bin is not None)
    out_vvp = Path("/tmp/test_qmk_sovereign_soc_top.vvp")
    pc = subprocess.run(
        [str(iverilog_bin), "-g2012", "-o", str(out_vvp), *rtl_files, tb],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([str(vvp_bin), str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert "14/14 END-TO-END SOC HARDWARE CHECKS PASSED" in pr.stdout


def test_11_mainline_linux_6_6_lts_verilator_boot_receipt_and_mit_sources() -> None:
    """Verify sealed Mainline Linux 6.6.68 LTS Verilator boot receipt and `100 % MIT` `soc_linux/` sources."""
    root = qmk_repo_root()
    receipt_path = root / "telemetry" / "QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json"
    raw = receipt_path.read_bytes()
    assert len(raw) < 20480
    data = json.loads(raw.decode("utf-8"))
    assert data["passed"] is True
    assert data["clean_sbi_poweroff"] is True
    assert data["all_5_userland_suites_passed"] is True
    assert data["atomknopf_glitch_violations"] == 0
    assert data["foresight_sanctuary_cycles"] > 0
    assert data["legitimate_unlock_cycles"] > 0
    assert data["cme_injected"] is True
    assert data["post_cme_ram_bank_pwr_mask"] == 0x9
    assert data["simulated_clock_cycles"] > 10_000_000

    for rel in (
        "soc_linux/qmk_sovereign_soc.dts",
        "soc_linux/init_sovereign_redteam.c",
        "soc_linux/sim_qmk_linux_soc.cpp",
        "soc_linux/build_and_boot_linux.sh",
    ):
        src_text = (root / rel).read_text(encoding="utf-8")
        assert "MIT" in src_text
        assert "SPDX-License-Identifier: GPL" not in src_text


def test_12_ihp_sg13g2_130nm_asic_5sram_rtl_and_signoff_receipt() -> None:
    """Verify synthesizable 5-SRAM `IHP SG13G2 130 nm` ASIC top (`0` warnings) & `0`-DRC GDSII receipt."""
    root = qmk_repo_root()
    env = build_eda_env()
    rtl_files = [
        str(root / "rtl" / "stage6_ethical_bootstrap_gate.sv"),
        str(root / "rtl" / "acpa_physics_oracle_gate.sv"),
        str(root / "rtl" / "robot_odos_supervisor.sv"),
        str(root / "rtl" / "soc" / "qmk_rad_bank_guard.sv"),
        str(root / "rtl" / "soc" / "qmk_system_minus1_mmio.sv"),
        str(root / "rtl" / "soc" / "qmk_rv32ima_core.sv"),
        str(root / "rtl" / "soc" / "qmk_boot_rom.sv"),
        str(root / "rtl" / "soc" / "qmk_soc_peripherals.sv"),
        str(root / "rtl" / "soc" / "qmk_sovereign_soc_sg13g2_asic.sv"),
    ]
    verilator_bin = shutil.which("verilator", path=env.get("PATH"))
    assert verilator_bin is not None
    pv = subprocess.run(
        [
            verilator_bin,
            "--lint-only",
            "-Wall",
            "-sv",
            "--top-module",
            "qmk_sovereign_soc_sg13g2_asic",
            *rtl_files,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pv.returncode == 0, pv.stderr

    gds_rep = audit_py_file_op02(root / "asic_sg13g2" / "gdsii_streamout_sg13g2.py")
    assert gds_rep["op02_clean"] is True

    rec_raw = (root / "telemetry" / "QMK_SOVEREIGN_SOC_SG13G2_ASIC_RECEIPT.json").read_bytes()
    assert len(rec_raw) < 20480
    rec = json.loads(rec_raw.decode("utf-8"))
    assert rec["passed"] is True
    assert "chip_ctl.sh" in rec["managed_via"]
    st2 = rec["stages"]["02_yosys_sg13g2_synth"]["stats"]
    assert st2["inferred_latches"] == 0
    assert st2["total_sram_macros"] == 5
    st4 = rec["stages"]["04_openroad_route_spef"]
    assert st4["drt_drc_violations"] == 0
    st5 = rec["stages"]["05_postroute_gate_sim_and_3corner_sta"]
    assert st5["postroute_gate_checks_passed"] == 12
    assert st5["postroute_gate_x_errors"] == 0
    assert st5["corners"]["typ_1p20V_25C_83p3mhz_signoff"]["setup_slack_ns"] > 0.0
    assert st5["corners"]["fast_1p32V_m40C_hold"]["hold_slack_ns"] > 0.0
    assert st5["corners"]["slow_1p08V_125C_50mhz"]["setup_slack_ns"] > 0.0
    assert rec["gdsii_streamout"]["sram_macro_instances_embedded"] == 5
    assert rec["klayout_sg13g2_drc"]["feol_beol_antenna_drc_violations"] == 0
