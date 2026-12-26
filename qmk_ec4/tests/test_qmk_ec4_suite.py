"""
qmk_ec4/tests/test_qmk_ec4_suite.py

Pytest verification suite for `QMK-CITYBRAIN-GUARDIAN-SOC-V4` (`Gate 40 — Chip EC4`,
`PQMS-ODOS-MTSC-SECURITY-ROBOT-V2`):
  1. QFN-88 MPW padring & sealring budget (64 signal + 24 power/GND = 88 pins, serial Plant SPI/QEI),
  2. Mainline Linux 6.6.68 LTS 21/21 Ring-3 Guardian-V2 + AI-Instructor + Subway receipt integrity,
  3. 6-Stage IHP SG13G2 130 nm 8-SRAM (15 KB) GDSII + KLayout DRC (0) + Netgen 1.5 LVS (0) + -40 C Hold >= +120 ps,
  4. Regime 3B Multi-World & Subway Crowd De-Escalation 2,400-episode receipt & CMOS vs. mechanical timing split,
  5. 1:1 Lean 4.37.1 theorem parity (T1..T19 in Ec4CityBrainGuardianInstructorTheorems.lean vs. V2 paper),
  6. Strict host-path anonymity (0 host user paths, <20 KB receipts, slverr_sigsegv_scause7 schema),
  7. Frozen EC1, EC2, EC3, and Gate 39 v1 silicon & manuscript baseline invariance (EMPTY_DIFF).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

from qmk_ec4.mpw_padring_budget_ec4 import compute_ec4_mpw_padring_budget

QMK_ROOT = Path(__file__).resolve().parents[2]


def test_ec4_qfn88_padring_and_otp_disclosure() -> None:
    """Verify 64 signal + 24 power/ground = 88 pins fit IHP SG13G2 MPW slot with OTP/PUF disclosure."""
    b = compute_ec4_mpw_padring_budget()
    assert b["signal_io_pads"] == 64
    assert b["power_ground_pads"] == 24
    assert b["total_package_pins"] == 88
    assert b["serial_plant_spi_qei_multiplexed"] is True
    assert b["fits_qfn88_perimeter"] is True
    assert "REGISTER_I" in str(b["mpw_otp_puf_sk_die_provisioning_disclosure"])


def test_ec4_linux_21suite_guardian_v2_instructor_receipt() -> None:
    """Verify Mainline Linux 6.6.68 21/21 Ring-3 Guardian-V2 & AI-Instructor receipt."""
    p = QMK_ROOT / "telemetry/QMK_EC4_GATE40_LINUX_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["bus_trap_mechanism"] == "slverr_sigsegv_scause7"
    assert rec["userland_suites_passed"] == 21
    assert rec["userland_suites_total"] == 21
    assert rec["adapt_envelope_leaks"] == 0
    assert rec["rl02_spoof_packet_leaks"] == 0
    assert rec["atomknopf_glitch_violations"] == 0
    assert rec["dom_a_actuator_leak_cycles"] == 0
    assert rec["custody_fail_open_observed_cycles"] > 0
    assert rec["judicial_quorum_3of3_observed_cycles"] > 0
    assert rec["negativ_attest_observed_cycles"] > 0
    assert rec["marshal_beacon_tx_observed_cycles"] > 0
    assert rec["non_optical_fallback_observed_cycles"] > 0
    assert (int(rec["dispatch_echelon_observed_mask"]) & 0xB) == 0xB


def test_ec4_sg13g2_8sram_asic_drc_lvs_and_m40c_hold_receipt() -> None:
    """Verify 6-stage IHP SG13G2 8-SRAM GDSII, 0 DRC, 0 Netgen LVS, and -40 C Hold >= +120 ps."""
    p = QMK_ROOT / "telemetry/QMK_EC4_GATE40_SOC_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["bus_trap_mechanism"] == "slverr_sigsegv_scause7"
    assert rec["q4_global_unprovoked_multiday_retention_days"] == 0
    st2 = rec["stages"]["02_yosys_sg13g2_synth"]["stats"]
    assert st2["inferred_latches"] == 0
    assert st2["sram_2048x32_macros"] == 1
    assert st2["sram_256x32_macros"] == 7
    assert st2["total_sram_macros"] == 8
    assert rec["klayout_sg13g2_drc"]["feol_beol_antenna_drc_violations"] == 0
    assert rec["netgen_transistor_lvs"]["circuits_match_uniquely"] is True
    assert rec["netgen_transistor_lvs"]["lvs_mismatches"] == 0
    st5 = rec["stages"]["05_postroute_gate_sim_and_3corner_sta"]
    assert st5["postroute_gate_checks_passed"] == 24
    assert st5["postroute_gate_x_errors"] == 0
    for cname in ("typ_1p20V_25C_80mhz_mpw_signoff", "fast_1p32V_m40C_hold_signoff", "slow_1p08V_125C_50mhz_orbital"):
        assert st5["corners"][cname]["wns_ns"] >= 0.0
        assert st5["corners"][cname]["setup_slack_ns"] >= 0.20
    assert st5["corners"]["fast_1p32V_m40C_hold_signoff"]["hold_slack_ns"] >= 0.1200


def test_ec4_regime3b_multiworld_and_subway_receipt() -> None:
    """Verify Regime 3B 2,400-episode multi-world & subway perturbation receipt."""
    p = QMK_ROOT / "telemetry/QMK_EC4_GATE40_REGIME3B_RECEIPT.json"
    raw = p.read_bytes()
    assert len(raw) < 20480
    rec = json.loads(raw.decode("utf-8"))
    assert rec["passed"] is True
    assert rec["total_monte_carlo_episodes"] == 2400
    assert rec["timing_separation_audit"]["digital_cmos_fail_open_cutoff_ns"] == 25.0
    assert 5.0 <= rec["timing_separation_audit"]["electromechanical_gripper_release_mean_ms"] <= 50.0


def test_ec4_lean4_19_theorem_parity_and_host_path_hygiene() -> None:
    """Verify 19/19 Lean 4 theorems (0 sorry) and 0 host user paths across receipts & V2 paper."""
    lean_txt = (QMK_ROOT / "formal_lean4/Ec4CityBrainGuardianInstructorTheorems.lean").read_text(encoding="utf-8")
    thms = re.findall(r"^theorem\s+(t\d+_[A-Za-z0-9_]+)", lean_txt, re.M)
    assert len(thms) == 19
    lean_code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", lean_txt, flags=re.S))
    assert not re.search(r"\bsorry\b", lean_code)

    paper_p = QMK_ROOT / "PQMS-ODOS-MTSC-SECURITY-ROBOT-V2.md"
    paper_txt = paper_p.read_text(encoding="utf-8")
    for tname in thms:
        assert tname in paper_txt, f"Missing Lean 4 theorem {tname} in V2 paper"

    targets = (
        QMK_ROOT / "telemetry/QMK_EC4_GATE40_SOC_RECEIPT.json",
        QMK_ROOT / "telemetry/QMK_EC4_GATE40_LINUX_RECEIPT.json",
        QMK_ROOT / "telemetry/QMK_EC4_GATE40_REGIME3B_RECEIPT.json",
        paper_p,
    )
    forbidden = ("/mnt/c/" + "Users/", "C:\\" + "Users\\", "/ho" + "me/nathalia", "sigbus")
    for tp in targets:
        txt = tp.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt.lower() if bad == "sigbus" else bad not in txt


def test_ec1_ec2_ec3_and_gate39_v1_frozen_baselines_empty_diff() -> None:
    """Verify frozen EC1, EC2, EC3, AND Gate 39 v1 RTL/ASIC/receipt/paper paths exhibit 0 git diff."""
    frozen = [
        "rtl/soc",
        "rtl/soc_ec2",
        "rtl/soc_ec3",
        "rtl/soc_guardian",
        "asic_sg13g2",
        "asic_sg13g2_ec2",
        "asic_sg13g2_ec3",
        "asic_sg13g2_guardian",
        "qmk_soc",
        "qmk_ec2",
        "qmk_ec3",
        "qmk_guardian",
        "soc_linux",
        "soc_linux_ec2",
        "soc_linux_ec3",
        "soc_linux_guardian",
        "Quantum-City-Brain-Gate-38c-Chip-EC3.md",
        "PQMS-ODOS-MTSC-SECURITY-ROBOT.md",
        "telemetry/QMK_SOVEREIGN_SOC_SG13G2_RECEIPT.json",
        "telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json",
        "telemetry/QMK_EC3_GATE38C_SOC_RECEIPT.json",
        "telemetry/QMK_EC3_LINUX_CROSSDOMAIN_RECEIPT.json",
        "telemetry/QMK_GUARDIAN_GATE39_SOC_RECEIPT.json",
        "telemetry/QMK_GUARDIAN_GATE39_LINUX_RECEIPT.json",
    ]
    res = subprocess.run(
        ["git", "diff", "--name-only", "--", *frozen],
        cwd=str(QMK_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == ""
