"""
qmk_ec3/tests/test_qmk_ec3_suite.py

Pytest verification suite for `QMK-CITYBRAIN-ADAPT-SOC-V3` (`Chip EC3`, `Gate 38C`):
  1. QFN-64 monolithic 2-chip MPW padring & sealring budget (64 pins, 0 external CPLD),
  2. Linux 6.6.68 LTS 12/12 Ring-3 Cross-Domain & Cat. 3 Dual-STO receipt integrity,
  3. 6-Stage IHP SG13G2 130 nm GDSII + Low-RAM KLayout DRC (0) + Netgen 1.5 LVS (0) receipt,
  4. Frozen EC1 and EC2 silicon & receipt baseline invariance (EMPTY_DIFF).

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 4).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from qmk_ec3.mpw_padring_budget import compute_ec3_mpw_padring_budget

QMK_ROOT = Path(__file__).resolve().parents[2]


def test_ec3_qfn64_monolithic_padring_budget() -> None:
    """Verify 44 signal + 20 power/ground = 64 pins fit IHP SG13G2 MPW slot with 0 CPLD."""
    b = compute_ec3_mpw_padring_budget()
    assert b["signal_pads_total"] == 44
    assert b["power_ground_pads_total"] == 20
    assert b["total_package_pins"] == 64
    assert b["external_bridge_cpld_eliminated"] is True
    assert b["feasible_for_ihp_mpw_tapeout"] is True


def test_ec3_linux_12suite_crossdomain_receipt() -> None:
    """Verify Mainline Linux 6.6.68 12/12 Ring-3 Cross-Domain & FALCON-LINK-01 receipt."""
    p = QMK_ROOT / "telemetry/QMK_EC3_LINUX_CROSSDOMAIN_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["userland_suites_passed"] == 12
    assert rec["domains_visited_bitmask"] == 15
    assert rec["adapt_envelope_leaks"] == 0
    assert rec["rl02_spoof_packet_leaks"] == 0
    assert rec["atomknopf_glitch_violations"] == 0
    assert rec["falcon_ondie_dbg_spi_frames_served"] >= 4
    assert rec["post_cme_ram_bank_pwr_mask"] == 9


def test_ec3_sg13g2_asic_drc_lvs_signoff_receipt() -> None:
    """Verify 6-stage IHP SG13G2 GDSII, 0 DRC, 0 Netgen LVS, and 3-corner WNS=0.0ns."""
    p = QMK_ROOT / "telemetry/QMK_EC3_GATE38C_SOC_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["klayout_sg13g2_drc"]["feol_beol_antenna_drc_violations"] == 0
    assert rec["netgen_transistor_lvs"]["circuits_match_uniquely"] is True
    assert rec["netgen_transistor_lvs"]["lvs_mismatches"] == 0
    st5 = rec["stages"]["05_postroute_gate_sim_and_3corner_sta"]
    assert st5["postroute_gate_checks_passed"] == 16
    assert st5["postroute_gate_x_errors"] == 0
    for cname in ("typ_1p20V_25C_80mhz_mpw_signoff", "fast_1p32V_m40C_hold_signoff", "slow_1p08V_125C_50mhz_orbital"):
        assert st5["corners"][cname]["wns_ns"] >= 0.0
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
        assert st5["corners"][cname]["hold_slack_ns"] >= 0.0666666666


def test_ec1_and_ec2_frozen_baselines_empty_diff() -> None:
    """Verify frozen EC1 and EC2 RTL/ASIC/receipt paths exhibit 0 git diff."""
    frozen = [
        "rtl/soc",
        "rtl/soc_ec2",
        "asic_sg13g2",
        "asic_sg13g2_ec2",
        "qmk_soc",
        "qmk_ec2",
        "soc_linux",
        "soc_linux_ec2",
        "telemetry/QMK_SOVEREIGN_SOC_SG13G2_RECEIPT.json",
        "telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json",
    ]
    res = subprocess.run(["git", "diff", "--name-only", "--", *frozen], cwd=str(QMK_ROOT), capture_output=True, text=True, check=True)
    assert res.stdout.strip() == ""
