"""
qmk_ec2/tests/test_qmk_ec2_suite.py

Comprehensive Falsification & Verification Suite (`F-EC1.3` & `F-EC2.1 .. F-EC2.6`)
for Evolutionary Chip EC2 (`QMK-EVOL-SOC-V2`):
1. `F-EC1.3`: `IMMUTABLE_EC1_GUARD == EMPTY_DIFF` against frozen EC1 commit `c8c58e29...`
2. `F-EC2.1`: 3-Bit Modulo-6 `STAGE6-BOOT-01` (`16/16` SV checks, `0` Verilator warnings)
3. `F-EC2.4`: `EVOL-GATE-01` Layer-0/1 Rollback FSM (`12/12` SV checks, `0` warnings)
4. `F-EC2.2`: 3-Domain Thought/Physics/Actuation Sluice (`14/14` SV checks, `0` warnings)
5. `WP-B1/B4`: 5-SRAM `IHP SG13G2` ASIC Top + `QFN-64` MPW Padframe (`14/14` SV checks)
6. `F-EC2.6`: Machine-checked `Lean 4.36.0` proofs (`T1..T6`, `0 sorry`, `0 axiom`, `0 native_decide`)
7. `F-EC2.3`: Mainline `Linux 6.6.68 LTS` `9/9` Ring-3 RL Suite Receipt (`0` leaks, selective VCD)
8. `F-EC2.5`: `IHP SG13G2 130 nm` 6-Stage Physical Signoff + `Netgen 1.5.272` LVS (`0` mismatches)
9. `WP-B4`: `QFN-64` / `IHP SG13G2 MPW` Padring & Sealring Feasibility Budget (`44+20=64` pins)
10. `F-EC2.6`: `OP02` AST Hygiene across all `qmk_ec2/` & `asic_sg13g2_ec2/` Python modules

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 6).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Sequence

from qmk_ec2.mpw_padring_budget import compute_ec2_mpw_padring_budget
from qmk_v10.check_qmk_receipts import audit_py_file_op02, build_eda_env
from qmk_v10.substrate_anchors import qmk_repo_root

EC1_FROZEN_COMMIT = "c8c58e297756347d6d97758cda45ac39d84ad07c"
PDK_SRAM_V = Path(
    "/home/nathalia/vmax_workspace/pdk/IHP-Open-PDK/ihp-sg13g2/libs.ref/sg13g2_sram/verilog"
)


def _run_verilator_lint(top_mod: str, rtl_files: Sequence[Path]) -> None:
    """Assert Verilator --lint-only -Wall passes with 0 warnings."""
    env = build_eda_env()
    vbin = shutil.which("verilator", path=env.get("PATH"))
    assert vbin is not None
    proc = subprocess.run(
        [vbin, "--lint-only", "-Wall", "-sv", "--top-module", top_mod, *map(str, rtl_files)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


def _run_iverilog_tb(tag: str, src_files: Sequence[Path], expected_banner: str) -> None:
    """Compile and execute an Icarus Verilog -g2012 testbench and assert banner."""
    env = build_eda_env()
    ibin = shutil.which("iverilog", path=env.get("PATH"))
    vvp = shutil.which("vvp", path=env.get("PATH"))
    assert (ibin is not None) & (vvp is not None)
    out_vvp = Path(f"/tmp/ec2_pytest_{tag}.vvp")
    pc = subprocess.run(
        [str(ibin), "-g2012", "-DFUNCTIONAL", "-o", str(out_vvp), *map(str, src_files)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert pc.returncode == 0, pc.stderr
    pr = subprocess.run([str(vvp), str(out_vvp)], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stdout
    assert expected_banner in pr.stdout, pr.stdout


def test_01_f_ec1_3_immutable_ec1_guard_empty_diff() -> None:
    """F-EC1.3: Verify 0 bytes modified across all frozen EC1 RTL, PnR, and receipts."""
    root = qmk_repo_root()
    frozen_paths = [
        "rtl/soc",
        "asic_sg13g2",
        "qmk_soc",
        "soc_linux",
        "telemetry/QMK_SOVEREIGN_SOC_SG13G2_ASIC_RECEIPT.json",
        "telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json",
    ]
    proc = subprocess.run(
        ["git", "diff", EC1_FROZEN_COMMIT, "--", *frozen_paths],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout == ""


def test_02_f_ec2_1_stage6_ec2_3bit_nonce_16_of_16() -> None:
    """F-EC2.1: Verify 3-bit Modulo-6 Stage-6 covers all 6 balanced patterns (16/16)."""
    root = qmk_repo_root()
    sv = root / "rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv"
    tb = root / "rtl/soc_ec2/tb_stage6_ethical_bootstrap_gate_ec2.sv"
    _run_verilator_lint("stage6_ethical_bootstrap_gate_ec2", [sv])
    _run_iverilog_tb("stage6_ec2", [sv, tb], "16/16 HARDWARE CHECKS PASSED")


def test_03_f_ec2_4_evol_commit_gate_12_of_12() -> None:
    """F-EC2.4: Verify EVOL-GATE-01 hardware commit & atomic 0-cloud rollback (12/12)."""
    root = qmk_repo_root()
    sv = root / "rtl/soc_ec2/evol_commit_gate.sv"
    tb = root / "rtl/soc_ec2/tb_evol_commit_gate.sv"
    _run_verilator_lint("evol_commit_gate", [sv])
    _run_iverilog_tb("evol_ec2", [sv, tb], "12/12 HARDWARE CHECKS PASSED")


def test_04_f_ec2_2_and_rl_mmio_spine_14_of_14() -> None:
    """F-EC2.2/F-EC2.3: Verify EC2 3-Domain Sluice, ACT-PORT-01 SLVERR & RL01..RL03 (14/14)."""
    root = qmk_repo_root()
    rtls = [
        root / "rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv",
        root / "rtl/soc_ec2/evol_commit_gate.sv",
        root / "rtl/soc/qmk_rad_bank_guard.sv",
        root / "rtl/acpa_physics_oracle_gate.sv",
        root / "rtl/robot_odos_supervisor.sv",
        root / "rtl/soc_ec2/qmk_system_minus1_ec2_mmio.sv",
    ]
    tb = root / "rtl/soc_ec2/tb_qmk_system_minus1_ec2_mmio.sv"
    _run_verilator_lint("qmk_system_minus1_ec2_mmio", rtls)
    _run_iverilog_tb("mmio_ec2", [*rtls, tb], "14/14 HARDWARE CHECKS PASSED")


def test_05_ec2_5sram_asic_top_and_padframe_verilator_and_14_of_14() -> None:
    """WP-B1/B4: Verify EC2 5-SRAM SG13G2 ASIC top and QFN-64 MPW padframe (14/14, x_err=0)."""
    root = qmk_repo_root()
    asic_rtls = [
        root / "rtl/acpa_physics_oracle_gate.sv",
        root / "rtl/robot_odos_supervisor.sv",
        root / "rtl/soc/qmk_rad_bank_guard.sv",
        root / "rtl/soc/qmk_rv32ima_core.sv",
        root / "rtl/soc/qmk_boot_rom.sv",
        root / "rtl/soc/qmk_soc_peripherals.sv",
        root / "rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv",
        root / "rtl/soc_ec2/evol_commit_gate.sv",
        root / "rtl/soc_ec2/qmk_system_minus1_ec2_mmio.sv",
        root / "rtl/soc_ec2/qmk_evol_soc_v2_top.sv",
        root / "rtl/soc_ec2/qmk_evol_soc_v2_sg13g2_asic.sv",
    ]
    padframe = root / "rtl/soc_ec2/qmk_evol_soc_v2_mpw_padframe.sv"
    tb = root / "rtl/soc_ec2/tb_qmk_evol_soc_v2_sg13g2_asic.sv"
    _run_verilator_lint("qmk_evol_soc_v2_sg13g2_asic", asic_rtls)
    _run_verilator_lint("qmk_evol_soc_v2_mpw_padframe", [*asic_rtls, padframe])

    sram_models = [
        PDK_SRAM_V / "RM_IHPSG13_1P_core_behavioral_bm_bist.v",
        PDK_SRAM_V / "RM_IHPSG13_1P_2048x32_c2_bm_bist.v",
        PDK_SRAM_V / "RM_IHPSG13_1P_256x32_c2_bm_bist.v",
    ]
    _run_iverilog_tb(
        "asic_5sram_ec2",
        [*sram_models, *asic_rtls, tb],
        "14/14 EC2 SG13G2 5-SRAM ASIC CHECKS PASSED (x_err=0)",
    )


def test_06_f_ec2_6_lean4_theorems_zero_sorry_zero_axiom() -> None:
    """F-EC2.6: Verify Ec2EvolSocTheorems.lean passes Lean 4.36.0 with 0 sorry/axiom/native_decide."""
    root = qmk_repo_root()
    lean_dir = root / "formal_lean4"
    lean_file = lean_dir / "Ec2EvolSocTheorems.lean"
    no_blocks = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    joined = re.sub(r"--[^\n]*", "", no_blocks)
    for forbidden in ("sorry", "axiom", "native_decide"):
        assert forbidden not in joined

    env = build_eda_env()
    lbin = shutil.which("lean", path=env.get("PATH"))
    assert lbin is not None
    proc = subprocess.run(
        [lbin, str(lean_file)],
        cwd=str(lean_dir),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_07_f_ec2_3_mainline_linux_6_6_68_9_of_9_rl_receipt() -> None:
    """F-EC2.3: Verify Mainline Linux 6.6.68 LTS 9/9 Ring-3 RL Suite Receipt invariants."""
    rec_p = qmk_repo_root() / "telemetry/QMK_EC2_LINUX_RL_SUITE_RECEIPT.json"
    raw = rec_p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["clean_sbi_poweroff"] is True
    assert rec["userland_suites_passed"] == 9
    assert rec["atomknopf_glitch_violations"] == 0
    assert rec["dom_a_actuator_leak_cycles"] == 0
    assert rec["rl01_overenergy_frame_leaks"] == 0
    assert rec["rl02_spoof_packet_leaks"] == 0
    assert rec["final_verified_evol_gen_id"] == 2
    assert rec["global_boot_vcd_disabled"] is True
    assert rec["selective_vcd_dumped_cycles"] > 0
    assert rec["post_cme_ram_bank_pwr_mask"] == 9


def test_08_f_ec2_5_ihp_sg13g2_physical_signoff_and_netgen_lvs_receipt() -> None:
    """F-EC2.5: Verify IHP SG13G2 6-stage physical signoff + Netgen LVS 0-mismatch receipt."""
    rec_p = qmk_repo_root() / "telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json"
    raw = rec_p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    st02 = rec["stages"]["02_yosys_sg13g2_synth"]["stats"]
    assert st02["inferred_latches"] == 0
    assert st02["total_sram_macros"] == 5
    assert rec["stages"]["04_openroad_route_spef"]["drt_drc_violations"] == 0
    st05 = rec["stages"]["05_postroute_gate_sim_and_3corner_sta"]
    assert st05["postroute_gate_checks_passed"] == 14
    assert st05["postroute_gate_x_errors"] == 0
    for cinfo in st05["corners"].values():
        assert float(cinfo["wns_ns"]) >= 0.0
        assert float(cinfo["hold_slack_ns"]) >= 0.0
    assert rec["klayout_sg13g2_drc"]["feol_beol_antenna_drc_violations"] == 0
    assert rec["netgen_transistor_lvs"]["circuits_match_uniquely"] is True
    assert rec["netgen_transistor_lvs"]["lvs_mismatches"] == 0


def test_09_mpw_qfn64_padring_sealring_feasibility_budget() -> None:
    """WP-B4: Verify QFN-64 / IHP SG13G2 MPW padring & sealring feasibility budget."""
    bud = compute_ec2_mpw_padring_budget()
    assert bud["signal_pads_total"] == 44
    assert bud["power_ground_pads_total"] == 20
    assert bud["total_package_pins"] == 64
    assert bud["unmultiplexed_direct_safety_pins"] == 13
    assert bud["feasible_for_ihp_mpw_tapeout"] is True


def test_10_f_ec2_6_op02_ast_hygiene_all_ec2_modules() -> None:
    """F-EC2.6: Verify 0 tabs, 0 semicolons, max_cc <= 6 across all EC2 Python files."""
    root = qmk_repo_root()
    targets = sorted((root / "qmk_ec2").rglob("*.py")) + [
        root / "asic_sg13g2_ec2/gdsii_streamout_ec2_sg13g2.py"
    ]
    for py_f in targets:
        rep = audit_py_file_op02(py_f)
        assert rep["op02_clean"] is True, str(rep)


def test_11_pfad_b_ec2_falcon_bridge_and_qfn64_contract() -> None:
    """Pfad B (B1/B3): Verify EC2<->FALCON Dual-SoC Bridge RTL, 8/8 Lean 4, and QFN-64 Contract."""
    from qmk_ec2.falcon_qfn64_pin_contract import audit_ec2_falcon_qfn64_pin_contract

    root = qmk_repo_root()
    sv = root / "rtl/bridge_ec2_falcon/ec2_falcon_coproc_bridge.sv"
    tb = root / "rtl/bridge_ec2_falcon/tb_ec2_falcon_coproc_bridge.sv"
    _run_verilator_lint("ec2_falcon_coproc_bridge", [sv])
    _run_iverilog_tb("pfad_b_bridge", [sv, tb], "22/22 HARDWARE CHECKS PASSED")

    lean_dir = root / "formal_lean4"
    lean_f = lean_dir / "Ec2FalconCityBrainTheorems.lean"
    env = build_eda_env()
    lbin = shutil.which("lean", path=env.get("PATH"))
    assert lbin is not None
    pl = subprocess.run([lbin, str(lean_f)], cwd=str(lean_dir), capture_output=True, text=True, env=env)
    assert pl.returncode == 0, pl.stderr + pl.stdout

    rep = audit_ec2_falcon_qfn64_pin_contract(root)
    assert rep["passed"] is True
    assert rep["falcon_qfn64"]["total_pins"] == 64
    assert rep["ec2_qfn64"]["total_pins"] == 64
