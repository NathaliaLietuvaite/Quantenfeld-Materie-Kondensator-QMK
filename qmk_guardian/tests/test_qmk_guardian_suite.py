"""
qmk_guardian/tests/test_qmk_guardian_suite.py

Pytest verification suite for `QMK-GUARDIAN-SOC-V1` (`Gate 39`, `PQMS-ODOS-MTSC-SECURITY-ROBOT`):
  1. QFN-80 monolithic 2-chip MPW padring & sealring budget (80 pins, 0 external CPLD),
  2. Mainline Linux 6.6.68 LTS 16/16 Ring-3 Sovereign Witness & Guardian receipt integrity,
  3. 6-Stage IHP SG13G2 130 nm 7-SRAM GDSII + KLayout DRC (0) + Netgen 1.5 LVS (0) receipt,
  4. Strict host-path anonymity (0 Windows/Host user paths in receipts or paper),
  5. Frozen EC1, EC2, and EC3 silicon & receipt baseline invariance (EMPTY_DIFF).

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from qmk_guardian.mpw_padring_budget import compute_guardian_mpw_padring_budget

QMK_ROOT = Path(__file__).resolve().parents[2]


def test_guardian_qfn80_monolithic_padring_budget() -> None:
    """Verify 56 signal + 24 power/ground = 80 pins fit IHP SG13G2 MPW slot with 0 CPLD."""
    b = compute_guardian_mpw_padring_budget()
    assert b["signal_pads_total"] == 56
    assert b["power_ground_pads_total"] == 24
    assert b["total_package_pins"] == 80
    assert b["external_bridge_cpld_eliminated"] is True
    assert b["feasible_for_ihp_mpw_tapeout"] is True


def test_guardian_linux_16suite_sovereign_witness_receipt() -> None:
    """Verify Mainline Linux 6.6.68 16/16 Ring-3 Sovereign Witness & Lifeguard receipt."""
    p = QMK_ROOT / "telemetry/QMK_GUARDIAN_GATE39_LINUX_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["userland_suites_passed"] == 16
    assert rec["userland_suites_total"] == 16
    assert rec["adapt_envelope_leaks"] == 0
    assert rec["rl02_spoof_packet_leaks"] == 0
    assert rec["atomknopf_glitch_violations"] == 0
    assert rec["custody_fail_open_observed_cycles"] > 0
    assert rec["judicial_quorum_3of3_observed_cycles"] > 0
    assert rec["negativ_attest_observed_cycles"] > 0
    assert rec["ballistic_high_alert_drone_cycles"] > 0


def test_guardian_sg13g2_7sram_asic_drc_lvs_signoff_receipt() -> None:
    """Verify 6-stage IHP SG13G2 7-SRAM GDSII, 0 DRC, 0 Netgen LVS, and 3-corner OCV."""
    p = QMK_ROOT / "telemetry/QMK_GUARDIAN_GATE39_SOC_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["gdsii_streamout"]["sram_macro_instances_embedded"] == 7
    assert rec["klayout_sg13g2_drc"]["feol_beol_antenna_drc_violations"] == 0
    assert rec["netgen_transistor_lvs"]["circuits_match_uniquely"] is True
    assert rec["netgen_transistor_lvs"]["lvs_mismatches"] == 0
    st5 = rec["stages"]["05_postroute_gate_sim_and_3corner_sta"]
    assert st5["postroute_gate_checks_passed"] == 20
    assert st5["postroute_gate_x_errors"] == 0
    for cname in ("typ_1p20V_25C_80mhz_mpw_signoff", "fast_1p32V_m40C_hold_signoff", "slow_1p08V_125C_50mhz_orbital"):
        assert st5["corners"][cname]["wns_ns"] >= 0.0
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["hold_slack_ns"] >= 0.06


def test_guardian_publication_and_host_path_hygiene() -> None:
    """Verify zero host user profile paths leak into Gate 39 receipts or paper."""
    targets = (
        QMK_ROOT / "telemetry/QMK_GUARDIAN_GATE39_SOC_RECEIPT.json",
        QMK_ROOT / "telemetry/QMK_GUARDIAN_GATE39_LINUX_RECEIPT.json",
        QMK_ROOT / "PQMS-ODOS-MTSC-SECURITY-ROBOT.md",
    )
    forbidden = ("/mnt/c/" + "Users/", "C:\\" + "Users\\", "/ho" + "me/nathalia")
    for tp in targets:
        txt = tp.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt


def test_ec1_ec2_and_ec3_frozen_baselines_empty_diff() -> None:
    """Verify frozen EC1, EC2, and EC3 RTL/ASIC/receipt paths exhibit 0 git diff."""
    frozen = [
        "rtl/soc",
        "rtl/soc_ec2",
        "rtl/soc_ec3",
        "asic_sg13g2",
        "asic_sg13g2_ec2",
        "asic_sg13g2_ec3",
        "qmk_soc",
        "qmk_ec2",
        "qmk_ec3",
        "soc_linux",
        "soc_linux_ec2",
        "soc_linux_ec3",
        "Quantum-City-Brain-Gate-38c-Chip-EC3.md",
        "telemetry/QMK_SOVEREIGN_SOC_SG13G2_RECEIPT.json",
        "telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json",
        "telemetry/QMK_EC3_GATE38C_SOC_RECEIPT.json",
        "telemetry/QMK_EC3_LINUX_CROSSDOMAIN_RECEIPT.json",
    ]
    res = subprocess.run(["git", "diff", "--name-only", "--", *frozen], cwd=str(QMK_ROOT), capture_output=True, text=True, check=True)
    assert res.stdout.strip() == ""
