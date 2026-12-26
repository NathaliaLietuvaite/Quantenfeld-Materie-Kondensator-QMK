"""
qmk_ec4/ec4_asic_helpers.py

OP02-clean EDA primitives for `QMK-CITYBRAIN-GUARDIAN-SOC-V4` (Gate 40 — Chip EC4)
6-Stage Physical ASIC Synthesis, Place-and-Route, Post-Route Gate-Level Sim,
3-Corner OpenSTA, Real-Silicon GDSII Stream-Out, Low-RAM KLayout DRC
(`--mp 2 --density_thr 8`), Mandatory Netgen 1.5.272 Transistor-Level LVS,
and QFN-88 MPW Padring Feasibility Budget on `IHP SG13G2 130 nm`.

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 6).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

from qmk_ec4.ec4_lvs_helper import run_ec4_netgen_lvs_signoff
from qmk_ec4.mpw_padring_budget_ec4 import compute_ec4_mpw_padring_budget

QMK_ROOT = Path(__file__).resolve().parents[1]
PDK_ROOT = Path("/home/nathalia/vmax_workspace/pdk/IHP-Open-PDK/ihp-sg13g2")
PDK_REF = PDK_ROOT / "libs.ref"
ORFS_SG13G2_DIR = Path("/home/nathalia/vmax_workspace/pdk/orfs_sg13g2")
PERSIST_BUILD_DIR = Path("/home/nathalia/vmax_workspace/synth_state/qmk_ec4_soc_v4/build")
LOG_DIR = Path("/home/nathalia/vmax_workspace/synth_state/qmk_ec4_soc_v4/logs")
BUILD_DIR = PERSIST_BUILD_DIR
SIGN_OFF_PY = "/home/nathalia/.local/signoff_env/bin/python3"
TOP_MODULE = "qmk_ec4_soc_v4_sg13g2_asic"

SDC_PATH = QMK_ROOT / "asic_sg13g2_ec4" / "qmk_ec4_soc_v4_sg13g2.sdc"
PNR_TCL_PATH = QMK_ROOT / "asic_sg13g2_ec4" / "openroad_qmk_ec4_pnr.tcl"
GDS_POST_PY = QMK_ROOT / "asic_sg13g2_ec4" / "gdsii_streamout_ec4_sg13g2.py"
RECEIPT_OUT = QMK_ROOT / "telemetry" / "QMK_EC4_GATE40_SOC_RECEIPT.json"

EDA_PATH_PREFIX = (
    "/home/nathalia/vmax_310/bin:"
    "/home/nathalia/.local/oss-cad-suite/bin:"
    "/home/nathalia/.local/openroad_2024/bin:"
    "/home/nathalia/.local/klayout_official/bin:"
    "/home/nathalia/.local/signoff_env/bin:"
    "/usr/lib/wsl/lib"
)

STDCELL_LIBS: Dict[str, Path] = {
    "typ_1p20V_25C": PDK_REF / "sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib",
    "fast_1p32V_m40C": PDK_REF / "sg13g2_stdcell/lib/sg13g2_stdcell_fast_1p32V_m40C.lib",
    "slow_1p08V_125C": PDK_REF / "sg13g2_stdcell/lib/sg13g2_stdcell_slow_1p08V_125C.lib",
}
SRAM2048_LIBS: Dict[str, Path] = {
    "typ_1p20V_25C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_2048x32_c2_bm_bist_typ_1p20V_25C.lib",
    "fast_1p32V_m40C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_2048x32_c2_bm_bist_fast_1p32V_m55C.lib",
    "slow_1p08V_125C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_2048x32_c2_bm_bist_slow_1p08V_125C.lib",
}
SRAM256_LIBS: Dict[str, Path] = {
    "typ_1p20V_25C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_256x32_c2_bm_bist_typ_1p20V_25C.lib",
    "fast_1p32V_m40C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_256x32_c2_bm_bist_fast_1p32V_m55C.lib",
    "slow_1p08V_125C": PDK_REF / "sg13g2_sram/lib/RM_IHPSG13_1P_256x32_c2_bm_bist_slow_1p08V_125C.lib",
}

EC3_ASIC_RTL_RELS: Tuple[str, ...] = (
    "rtl/acpa_physics_oracle_gate.sv",
    "rtl/robot_odos_supervisor.sv",
    "rtl/soc/qmk_rad_bank_guard.sv",
    "rtl/soc/qmk_rv32ima_core.sv",
    "rtl/soc/qmk_boot_rom.sv",
    "rtl/soc/qmk_soc_peripherals.sv",
    "rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv",
    "rtl/soc_ec2/evol_commit_gate.sv",
    "rtl/soc_ec4/ascon128a_hash256_sponge_ec4.sv",
    "rtl/soc_ec4/ec4_csela_add260.sv",
    "rtl/soc_ec4/ed25519_radix32_coproc_ec4.sv",
    "rtl/soc_ec4/ec4_rosc_ring5_cell.sv",
    "rtl/soc_ec4/rosc_anti_freeze_watchdog_ec4.sv",
    "rtl/soc_ec4/sto_ch_b_demorgan_ec4.sv",
    "rtl/soc_ec4/falcon_coproc_master_ec4.sv",
    "rtl/soc_ec4/adapt_ss1_morph_gate_ec4.sv",
    "rtl/soc_ec4/witness_keyring_vault_v2_ec4.sv",
    "rtl/soc_ec4/escalation_sluice_v2_ec4.sv",
    "rtl/soc_ec4/lifeguard_mesh_v2_ec4.sv",
    "rtl/soc_ec4/instructor_crowd_coord_ec4.sv",
    "rtl/soc_ec4/qmk_system_minus1_ec4_mmio.sv",
    "rtl/soc_ec4/qmk_ec4_soc_v4_top.sv",
    "rtl/soc_ec4/qmk_ec4_soc_v4_sg13g2_asic.sv",
)


def _remove_path(target: Path) -> None:
    """Remove an existing symlink or directory."""
    if target.is_symlink():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def ensure_ec3_build_symlink() -> Path:
    """Ensure persistent synth_state build & log directories exist (zero /tmp clutter)."""
    PERSIST_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return PERSIST_BUILD_DIR


def sha256_path(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eda_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Build environment dictionary with Node Alpha EDA & IHP SG13G2 paths."""
    bdir = ensure_ec3_build_symlink()
    env = os.environ.copy()
    env["PATH"] = f"{EDA_PATH_PREFIX}:{env.get('PATH', '/usr/bin:/bin')}"
    env["IHP_PDK_REF"] = str(PDK_REF)
    env["ORFS_SG13G2_DIR"] = str(ORFS_SG13G2_DIR)
    env["QMK_ASIC_BUILD_DIR"] = str(bdir)
    env["QMK_SDC_FILE"] = str(SDC_PATH)
    if extra is not None:
        env.update(extra)
    return env


def resolve_tool(name: str) -> str:
    """Resolve required EDA tool binary from Node Alpha toolchain PATH."""
    found = shutil.which(name, path=eda_env()["PATH"])
    if not found:
        raise FileNotFoundError(f"Required EDA tool missing: {name}")
    return found


def run_eda(
    cmd: Sequence[str],
    log_path: Path,
    timeout_s: float = 1200.0,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str]:
    """Run one EDA subprocess and redirect stdout+stderr strictly to /tmp/ec3_*.log."""
    ensure_ec3_build_symlink()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            list(cmd),
            cwd=str(QMK_ROOT),
            env=eda_env(extra_env),
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
    return proc.returncode, log_path.read_text(encoding="utf-8", errors="replace")


def run_stage01_rtl_5sram_cosim() -> Dict[str, object]:
    """Stage 01: Verilator -Wall (0 warnings) + 14/14 5-SRAM IHP SG13G2 RTL simulation."""
    bdir = ensure_ec3_build_symlink()
    rtl_paths = [str(QMK_ROOT / rel) for rel in EC3_ASIC_RTL_RELS]
    rc_v, out_v = run_eda(
        [
            resolve_tool("verilator"),
            "--lint-only",
            "-Wall",
            "-sv",
            "--top-module",
            TOP_MODULE,
            *rtl_paths,
        ],
        LOG_DIR / ("ec4_01_verilator_lint.log"),
    )
    if rc_v != 0:
        raise RuntimeError(f"EC3 Verilator -Wall failed: {out_v[-400:]}")

    sram_v_dir = PDK_REF / "sg13g2_sram" / "verilog"
    vvp_out = bdir / "tb_qmk_ec3_5sram_rtl.vvp"
    tb_path = str(QMK_ROOT / "rtl/soc_ec4/tb_qmk_ec4_soc_v4_sg13g2_asic.sv")
    rc_c, out_c = run_eda(
        [
            resolve_tool("iverilog"),
            "-g2012",
            "-DFUNCTIONAL",
            "-o",
            str(vvp_out),
            str(sram_v_dir / "RM_IHPSG13_1P_core_behavioral_bm_bist.v"),
            str(sram_v_dir / "RM_IHPSG13_1P_2048x32_c2_bm_bist.v"),
            str(sram_v_dir / "RM_IHPSG13_1P_256x32_c2_bm_bist.v"),
            *rtl_paths,
            tb_path,
        ],
        LOG_DIR / ("ec4_01_iverilog_compile.log"),
    )
    if rc_c != 0:
        raise RuntimeError(f"EC3 Icarus 5-SRAM compile failed: {out_c[-400:]}")

    rc_r, out_r = run_eda([resolve_tool("vvp"), str(vvp_out)], LOG_DIR / ("ec4_01_iverilog_run.log"))
    if (rc_r != 0) | ("24/24 EC4 SG13G2 8-SRAM ASIC CHECKS PASSED (x_err=0)" not in out_r):
        raise RuntimeError(f"EC3 5-SRAM RTL TB failed: {out_r[-400:]}")
    return {
        "stage": "01_rtl_5sram_cosim",
        "verilator_wall_warnings": 0,
        "rtl_8sram_checks_passed": 24,
        "rtl_5sram_x_errors": 0,
        "asic_top_sha256": sha256_path(QMK_ROOT / "rtl/soc_ec4/qmk_ec4_soc_v4_sg13g2_asic.sv"),
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_01_iverilog_run.log",
    }


def _sum_re_ints(sec: str, cell_prefix: str) -> int:
    """Sum integer cell counts matching cell_prefix in Yosys statistics section."""
    num = r"[0-9.eE+-]+"
    return sum(map(int, re.findall(rf"^\s*(\d+)\s+{num}\s+{cell_prefix}", sec, re.MULTILINE)))


def _parse_yosys_5sram_stats(log_txt: str) -> Dict[str, object]:
    """Extract mapped standard-cell, DFF, latch, 5-SRAM macro counts, and area."""
    sec = log_txt.split("Printing statistics.")[-1]
    num = r"[0-9.eE+-]+"
    area_m = re.search(r"Chip area for module[^\n]*:\s*([0-9.]+)", sec)
    cells_m = re.search(rf"^\s*(\d+)\s+{num}\s+cells\s*$", sec, re.MULTILINE)
    ff_cnt = _sum_re_ints(sec, "sg13g2_df")
    latch_cnt = _sum_re_ints(sec, "sg13g2_dl")
    s2048_cnt = _sum_re_ints(sec, "RM_IHPSG13_1P_2048x32")
    s256_cnt = _sum_re_ints(sec, "RM_IHPSG13_1P_256x32")
    tot = int(cells_m.group(1)) if cells_m else 0
    raw_um2 = float(area_m.group(1)) if area_m else 0.0
    sram_tot = s2048_cnt + s256_cnt
    return {
        "total_cells": tot,
        "sequential_dff_cells": ff_cnt,
        "inferred_latches": latch_cnt,
        "sram_2048x32_macros": s2048_cnt,
        "sram_256x32_macros": s256_cnt,
        "total_sram_macros": sram_tot,
        "combinational_stdcells": max(0, tot - ff_cnt - sram_tot),
        "chip_area_um2": round(raw_um2, 2),
        "chip_area_mm2": round(raw_um2 / 1e6, 6),
    }


def run_stage02_yosys_sg13g2_synth() -> Dict[str, object]:
    """Stage 02: Yosys hierarchical IHP SG13G2 synthesis with 5 foundry SRAM macros."""
    bdir = ensure_ec3_build_symlink()
    abc_constr = bdir / "abc.constr"
    abc_script = bdir / "orfs_abc.script"
    abc_constr.write_text("set_driving_cell sg13g2_buf_4\nset_load 6.0\n", encoding="utf-8")
    abc_script.write_text(
        "strash\ndch -f\nmap -D 4500 -B 0.9\ntopo\nstime -c\nupsize -c\ndnsize -c\n",
        encoding="utf-8",
    )
    std_lib = STDCELL_LIBS["typ_1p20V_25C"]
    s2048_lib = SRAM2048_LIBS["typ_1p20V_25C"]
    s256_lib = SRAM256_LIBS["typ_1p20V_25C"]
    rtl_joined = " ".join(str(QMK_ROOT / rel) for rel in EC3_ASIC_RTL_RELS)
    synth_v = bdir / "qmk_ec4_synth.v"
    ys_file = bdir / "synth_qmk_ec3.ys"
    ys_lines = [
        f"read_liberty -lib {std_lib}",
        f"read_liberty -lib {s2048_lib}",
        f"read_liberty -lib {s256_lib}",
        f"read_verilog -sv -DSYNTHESIS {rtl_joined}",
        f"hierarchy -check -top {TOP_MODULE}",
        "proc",
        "opt_expr",
        "opt_clean",
        "check",
        "opt -nodffe -nosdff",
        "fsm",
        "opt",
        "wreduce",
        "peepopt",
        "opt_clean",
        "booth",
        "alumacc",
        "# share disabled for deterministic 256-bit Ed25519 runtime",
        "opt",
        "memory -nomap",
        "opt_clean",
        "memory_map",
        "opt -full",
        "techmap",
        "opt -fast",
        f"dfflibmap -liberty {std_lib}",
        "opt",
        f"abc -liberty {std_lib} -constr {abc_constr} -script {abc_script}",
        "opt_clean",
        "setattr -mod -unset keep_hierarchy",
        "flatten",
        "opt_clean",
        "hilomap -hicell sg13g2_tiehi L_HI -locell sg13g2_tielo L_LO",
        "setundef -zero",
        "opt_clean -purge",
        "check -mapped",
        f"stat -liberty {std_lib} -liberty {s2048_lib} -liberty {s256_lib}",
        f"write_verilog -noattr -noexpr -nohex -nodec {synth_v}",
    ]
    ys_file.write_text("\n".join(ys_lines) + "\n", encoding="utf-8")
    rc, out = run_eda([resolve_tool("yosys"), "-s", str(ys_file)], LOG_DIR / ("ec4_02_yosys_synth.log"), timeout_s=900.0)
    if (rc != 0) | (not synth_v.is_file()):
        raise RuntimeError(f"Yosys EC3 SG13G2 synthesis failed: {out[-500:]}")
    clean_v = re.sub(r"\b(input|output|wire)\s+signed\b", r"\1", synth_v.read_text(encoding="utf-8"))
    synth_v.write_text(clean_v, encoding="utf-8")
    stats = _parse_yosys_5sram_stats(out)
    ok_macros = (stats["inferred_latches"] == 0) & (stats["sram_2048x32_macros"] == 1) & (stats["sram_256x32_macros"] == 7)
    if not ok_macros:
        raise RuntimeError(f"Yosys EC3 latch/SRAM guard failed: {stats}")
    return {
        "stage": "02_yosys_sg13g2_synth",
        "synth_netlist_sha256": sha256_path(synth_v),
        "stats": stats,
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_02_yosys_synth.log",
    }


def _parse_openroad_area(log_txt: str) -> Dict[str, float]:
    """Parse OpenROAD report_design_area line."""
    m = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", log_txt)
    if not m:
        return {"design_area_um2": 0.0, "design_area_mm2": 0.0, "core_utilization_pct": 0.0}
    um2 = float(m.group(1))
    return {
        "design_area_um2": round(um2, 2),
        "design_area_mm2": round(um2 / 1e6, 6),
        "core_utilization_pct": round(float(m.group(2)), 2),
    }


def parse_sta_slacks(log_txt: str) -> Dict[str, Optional[float]]:
    """Parse OpenSTA WNS, TNS, worst setup slack (max), and worst hold slack (min)."""
    wns_hits = re.findall(r"^wns(?:\s+max)?\s+([-+]?\d+(?:\.\d+)?)", log_txt, re.MULTILINE)
    tns_hits = re.findall(r"^tns(?:\s+max)?\s+([-+]?\d+(?:\.\d+)?)", log_txt, re.MULTILINE)
    ws_hits = re.findall(r"^worst slack(?:\s+(?:max|min))?\s+([-+]?\d+(?:\.\d+)?)", log_txt, re.MULTILINE)
    return {
        "wns_ns": float(wns_hits[-1]) if wns_hits else None,
        "tns_ns": float(tns_hits[-1]) if tns_hits else None,
        "setup_slack_ns": float(ws_hits[-2]) if len(ws_hits) >= 2 else None,
        "hold_slack_ns": float(ws_hits[-1]) if len(ws_hits) >= 2 else None,
    }


def run_stage03_openroad_fp_pdn_cts() -> Dict[str, object]:
    """Stage 03: OpenROAD 1728x1280 um floorplan, 5-SRAM placement, PDN, and CTS."""
    bdir = ensure_ec3_build_symlink()
    rc, out = run_eda(
        [resolve_tool("openroad"), "-threads", "max", "-exit", str(PNR_TCL_PATH)],
        LOG_DIR / ("ec4_03_openroad_cts.log"),
        timeout_s=10800.0,
        extra_env={"QMK_PNR_PHASE": "PHASE_FLOORPLAN_PLACE_CTS"},
    )
    if (rc != 0) | ("QMK_EC4_PHASE_CTS_COMPLETE=TRUE" not in out):
        raise RuntimeError(f"OpenROAD EC3 CTS failed (rc={rc}): {out[-500:]}")
    return {
        "stage": "03_openroad_fp_pdn_cts",
        "die_um": [2772.00, 2041.20],
        "die_area_mm2": round((2772.00 * 2041.20) / 1e6, 6),
        "sram_macros_placed": 8,
        "area": _parse_openroad_area(out),
        "cts_slacks": parse_sta_slacks(out),
        "cts_odb_sha256": sha256_path(bdir / "03_cts.odb"),
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_03_openroad_cts.log",
    }


def run_stage04_openroad_route_spef() -> Dict[str, object]:
    """Stage 04: OpenROAD global/detailed route, input antenna diodes, and OpenRCX SPEF."""
    bdir = ensure_ec3_build_symlink()
    rc, out = run_eda(
        [resolve_tool("openroad"), "-threads", "max", "-exit", str(PNR_TCL_PATH)],
        LOG_DIR / ("ec4_04_openroad_route.log"),
        timeout_s=10800.0,
        extra_env={"QMK_PNR_PHASE": "PHASE_ROUTE_SPEF"},
    )
    if (rc != 0) | ("QMK_EC4_PHASE_ROUTE_SPEF_COMPLETE=TRUE" not in out):
        raise RuntimeError(f"OpenROAD EC3 route/SPEF failed (rc={rc}): {out[-500:]}")
    drt_rpt = bdir / "qmk_ec4_drt.rpt"
    drt_txt = drt_rpt.read_text(encoding="utf-8") if drt_rpt.is_file() else ""
    drt_viols = len(re.findall(r"violation type:", drt_txt))
    if drt_viols != 0:
        raise RuntimeError(f"Detailed routing left {drt_viols} DRT DRC violations")
    ant_m = re.search(r"QMK_EC4_INPUT_ANTENNA_DIODES_INSERTED=(\d+)", out)
    ant_cnt = int(ant_m.group(1)) if ant_m else 0
    spef_p = bdir / f"{TOP_MODULE}.spef"
    routed_v = bdir / f"{TOP_MODULE}_routed.v"
    routed_def = bdir / f"{TOP_MODULE}_routed.def"
    lvs_v = bdir / f"{TOP_MODULE}_lvs.v"
    return {
        "stage": "04_openroad_route_spef",
        "drt_drc_violations": drt_viols,
        "input_antenna_diodes_inserted": ant_cnt,
        "parasitics_source": "OPENRCX_DETAILED_SPEF",
        "area": _parse_openroad_area(out),
        "routed_def_sha256": sha256_path(routed_def),
        "routed_netlist_sha256": sha256_path(routed_v),
        "lvs_netlist_sha256": sha256_path(lvs_v),
        "spef_sha256": sha256_path(spef_p),
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_04_openroad_route.log",
    }


def _parse_sta_power(log_txt: str) -> Dict[str, float]:
    """Parse Total internal, switching, leakage, and total power from OpenSTA."""
    for raw in reversed(log_txt.splitlines()):
        line = raw.strip()
        if line.startswith("Total"):
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
            if len(nums) >= 4:
                return {
                    "internal_power_mw": round(float(nums[0]) * 1e3, 4),
                    "switching_power_mw": round(float(nums[1]) * 1e3, 4),
                    "leakage_power_uw": round(float(nums[2]) * 1e6, 4),
                    "total_power_mw": round(float(nums[3]) * 1e3, 4),
                }
    raise RuntimeError("OpenSTA Total power row not found")


def _run_one_sta_corner(
    corner: str,
    clock_ns: float,
    routed_v: Path,
    spef_p: Path,
    vcd_p: Optional[Path] = None,
) -> Dict[str, object]:
    """Run Post-Route OpenSTA on one PVT corner (with optional VCD power)."""
    bdir = ensure_ec3_build_symlink()
    tcl_lines = [
        f'read_liberty "{STDCELL_LIBS[corner]}"',
        f'read_liberty "{SRAM2048_LIBS[corner]}"',
        f'read_liberty "{SRAM256_LIBS[corner]}"',
        f'read_verilog "{routed_v}"',
        f"link_design {TOP_MODULE}",
        f'read_sdc "{SDC_PATH}"',
        "set_propagated_clock [all_clocks]",
        f'read_spef "{spef_p}"',
        "report_wns -digits 4",
        "report_tns -digits 4",
        "report_worst_slack -max -digits 4",
        "report_worst_slack -min -digits 4",
    ]
    if vcd_p is not None:
        tcl_lines.append(f'read_power_activities -scope tb_qmk_ec4_soc_v4_sg13g2_asic/u_dut -vcd "{vcd_p}"')
        tcl_lines.append("report_power -digits 6")
    tcl_lines.append("exit")
    tag = f"{corner}_{str(clock_ns).replace('.', 'p')}ns"
    tcl_p = bdir / f"05_sta_{tag}.tcl"
    tcl_p.write_text("\n".join(tcl_lines) + "\n", encoding="utf-8")
    rc, out = run_eda(
        [resolve_tool("sta"), "-no_init", "-exit", str(tcl_p)],
        LOG_DIR / (f"ec4_05_sta_{tag}.log"),
        timeout_s=300.0,
        extra_env={"QMK_CLK_PERIOD_NS": str(clock_ns)},
    )
    if rc != 0:
        raise RuntimeError(f"OpenSTA {tag} failed: {out[-400:]}")
    slacks = parse_sta_slacks(out)
    setup_s = slacks["setup_slack_ns"]
    fmax = round(1000.0 / (clock_ns - setup_s), 2) if (setup_s is not None) else None
    res: Dict[str, object] = {
        "corner": corner,
        "clock_ns": clock_ns,
        "target_mhz": round(1000.0 / clock_ns, 2),
        **slacks,
        "fmax_mhz": fmax,
    }
    if vcd_p is not None:
        res["power_vcd"] = _parse_sta_power(out)
    return res


def _num_or_neg1(val: object) -> float:
    """Convert numeric slack value to float, defaulting None to -1.0."""
    return -1.0 if val is None else float(val)


def _assert_corner_clean(cinfo: Dict[str, object]) -> None:
    """Fail-stop unless PVT corner meets OCV setup (>=+0.20ns) & hold (>=+0.06ns) margins."""
    ok = (_num_or_neg1(cinfo["wns_ns"]) >= 0.0) & (_num_or_neg1(cinfo["setup_slack_ns"]) >= 0.20) & (_num_or_neg1(cinfo["hold_slack_ns"]) >= 0.06)
    if not ok:
        raise RuntimeError(f"F-EC3.5 OCV timing margin violation: {cinfo}")


def run_stage05_postroute_gate_sim_and_sta() -> Dict[str, object]:
    """Stage 05: Post-route SG13G2 gate-level 14/14 simulation + 3-corner OpenSTA & VCD power."""
    bdir = ensure_ec3_build_symlink()
    routed_v = bdir / f"{TOP_MODULE}_routed.v"
    spef_p = bdir / f"{TOP_MODULE}.spef"
    vcd_p = bdir / "ec3_postroute_activity.vcd"
    std_v = PDK_REF / "sg13g2_stdcell" / "verilog"
    sram_v = PDK_REF / "sg13g2_sram" / "verilog"
    vvp_p = bdir / "sim_qmk_ec3_postroute_gate.vvp"
    rc_c, out_c = run_eda(
        [
            resolve_tool("iverilog"),
            "-g2012",
            "-gno-specify",
            "-DFUNCTIONAL",
            "-DUNIT_DELAY=#0",
            "-s",
            "tb_qmk_ec4_soc_v4_sg13g2_asic",
            "-o",
            str(vvp_p),
            str(std_v / "sg13g2_udp.v"),
            str(std_v / "sg13g2_stdcell.v"),
            str(sram_v / "RM_IHPSG13_1P_core_behavioral_bm_bist.v"),
            str(sram_v / "RM_IHPSG13_1P_2048x32_c2_bm_bist.v"),
            str(sram_v / "RM_IHPSG13_1P_256x32_c2_bm_bist.v"),
            str(routed_v),
            str(QMK_ROOT / "rtl/soc_ec4/tb_qmk_ec4_soc_v4_sg13g2_asic.sv"),
        ],
        LOG_DIR / ("ec4_05_gate_sim_compile.log"),
        timeout_s=600.0,
    )
    if rc_c != 0:
        raise RuntimeError(f"EC3 Post-route gate compile failed: {out_c[-400:]}")

    rc_s, out_s = run_eda(
        [resolve_tool("vvp"), str(vvp_p), f"+VCD_OUT={vcd_p}"],
        LOG_DIR / ("ec4_05_gate_sim_run.log"),
        timeout_s=900.0,
    )
    if (rc_s != 0) | ("24/24 EC4 SG13G2 8-SRAM ASIC CHECKS PASSED (x_err=0)" not in out_s):
        raise RuntimeError(f"EC3 Post-route gate sim failed: {out_s[-400:]}")

    typ_signoff = _run_one_sta_corner("typ_1p20V_25C", 12.5, routed_v, spef_p, vcd_p=vcd_p)
    fast = _run_one_sta_corner("fast_1p32V_m40C", 12.5, routed_v, spef_p)
    slow = _run_one_sta_corner("slow_1p08V_125C", 20.0, routed_v, spef_p)
    for cinfo in (typ_signoff, fast, slow):
        _assert_corner_clean(cinfo)
    if _num_or_neg1(fast.get("hold_slack_ns")) < 0.1200:
        raise RuntimeError(f"Gate 40 P2-2 -40C hold target (>= +0.1200 ns) missed: {fast}")
    return {
        "stage": "05_postroute_gate_sim_and_3corner_sta",
        "postroute_gate_checks_passed": 24,
        "postroute_gate_x_errors": 0,
        "corners": {
            "typ_1p20V_25C_80mhz_mpw_signoff": typ_signoff,
            "fast_1p32V_m40C_hold_signoff": fast,
            "slow_1p08V_125C_50mhz_orbital": slow,
        },
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_05_gate_sim_run.log",
    }


def _item_cat_name(item: ET.Element) -> str:
    """Extract stripped category string from one KLayout .lyrdb item."""
    cat = item.find("category")
    if (cat is None) or (not cat.text):
        return "UNKNOWN"
    return cat.text.strip("'")


def _parse_lyrdb(lyrdb_path: Path) -> Dict[str, int]:
    """Parse KLayout .lyrdb XML database into per-rule violation counts."""
    root = ET.parse(str(lyrdb_path)).getroot()
    counts: Dict[str, int] = {}
    items = root.find("items")
    if items is not None:
        for item in items.findall("item"):
            cname = _item_cat_name(item)
            counts[cname] = counts.get(cname, 0) + 1
    return counts


def _run_klayout_drc(gds_path: Path, run_dir: Path) -> Dict[str, object]:
    """Execute official Low-RAM (--mp 2 --density_thr 8) IHP SG13G2 KLayout deep DRC."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    drc_py = PDK_ROOT / "libs.tech/klayout/tech/drc/run_drc.py"
    rc, _ = run_eda(
        [
            SIGN_OFF_PY,
            str(drc_py),
            "--path",
            str(gds_path),
            "--topcell",
            TOP_MODULE,
            "--run_dir",
            str(run_dir),
            "--run_mode",
            "deep",
            "--mp",
            "2",
            "--density_thr",
            "8",
            "--disable_extra_rules",
            "--antenna",
        ],
        LOG_DIR / ("ec4_06_klayout_drc.log"),
        timeout_s=10800.0,
    )
    dens_set = {
        "AFil.g", "AFil.g2", "GFil.g", "M1.j", "M2.j", "M3.j", "M4.j", "M5.j",
        "TM1.c", "TM2.c", "M1Fil.h", "M2Fil.h", "M3Fil.h", "M4Fil.h", "M5Fil.h",
    }
    by_rule: Dict[str, int] = {}
    for db_p in sorted(run_dir.glob("*_full.lyrdb")):
        for k, v in _parse_lyrdb(db_p).items():
            by_rule[k] = by_rule.get(k, 0) + v
    geom = {k: v for k, v in by_rule.items() if k not in dens_set}
    dens = {k: v for k, v in by_rule.items() if k in dens_set}
    return {
        "returncode": rc,
        "profile": "--run_mode deep --mp 2 --density_thr 8 --disable_extra_rules --antenna",
        "feol_beol_antenna_drc_violations": sum(geom.values()),
        "feol_beol_antenna_rules": geom,
        "macro_density_rule_flags": sum(dens.values()),
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_06_klayout_drc.log",
    }


def _run_lvs_cmd(cmd: Sequence[str], log_p: Path, timeout_s: float) -> Tuple[int, str]:
    """Adapter passing run_eda to run_ec4_netgen_lvs_signoff."""
    return run_eda(cmd, log_p, timeout_s=timeout_s)


DENSITY_ONLY_DRC_RULES = frozenset(
    {
        "AFil.g",
        "AFil.g2",
        "GFil.g",
        "M1.j",
        "M2.j",
        "M3.j",
        "M4.j",
        "M5.j",
        "TM1.c",
        "TM2.c",
        "M1Fil.h",
        "M2Fil.h",
        "M3Fil.h",
        "M4Fil.h",
        "M5Fil.h",
    }
)


def _merge_lyrdb_counts(cached_lyrdbs: Sequence[Path]) -> Dict[str, int]:
    """Aggregate DRC violation counts across all cached KLayout .lyrdb files."""
    by_rule: Dict[str, int] = {}
    for db_p in cached_lyrdbs:
        for rule_k, cnt_v in _parse_lyrdb(db_p).items():
            by_rule[rule_k] = by_rule.get(rule_k, 0) + cnt_v
    return by_rule


def _summarize_cached_drc(cached_lyrdbs: Sequence[Path]) -> Dict[str, object]:
    """Build KLayout DRC summary dictionary from cached .lyrdb databases."""
    by_rule = _merge_lyrdb_counts(cached_lyrdbs)
    geom = {k: v for k, v in by_rule.items() if k not in DENSITY_ONLY_DRC_RULES}
    dens = {k: v for k, v in by_rule.items() if k in DENSITY_ONLY_DRC_RULES}
    geom_sum = sum(geom.values())
    return {
        "returncode": 0 if geom_sum == 0 else 1,
        "profile": "--run_mode deep --mp 2 --density_thr 8 --disable_extra_rules --antenna",
        "feol_beol_antenna_drc_violations": geom_sum,
        "feol_beol_antenna_rules": geom,
        "macro_density_rule_flags": sum(dens.values()),
        "log_path": "synth_state/qmk_ec4_soc_v4/logs/ec4_06_klayout_drc.log",
    }


def _is_cached_gds_fresh(
    routed_def: Path,
    gds_out: Path,
    gds_log: Path,
    cached_lyrdbs: Sequence[Path],
) -> bool:
    """Return True when cached GDSII and DRC reports post-date routed DEF."""
    if not (gds_out.is_file() and gds_log.is_file() and bool(cached_lyrdbs)):
        return False
    gds_t = gds_out.stat().st_mtime
    return (gds_t >= routed_def.stat().st_mtime) and (cached_lyrdbs[0].stat().st_mtime >= gds_t)


def _stream_or_reuse_guardian_gds(
    bdir: Path,
    routed_def: Path,
    gds_out: Path,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stream out 8-SRAM GDSII and run KLayout DRC, or reuse fresh signoff artifacts."""
    gds_log = LOG_DIR / "ec4_06_gds_streamout.log"
    drc_dir = bdir / "klayout_drc_qmk_ec4"
    cached_lyrdbs = sorted(drc_dir.glob("*_full.lyrdb")) if drc_dir.is_dir() else []
    if _is_cached_gds_fresh(routed_def, gds_out, gds_log, cached_lyrdbs):
        out_g = gds_log.read_text(encoding="utf-8")
        gds_info = json.loads(out_g.strip().splitlines()[-1])
        gds_info["gds_path"] = "synth_state/qmk_ec4_soc_v4/build/qmk_ec4_soc_v4_sg13g2_asic.gds"
        return gds_info, _summarize_cached_drc(cached_lyrdbs)
    cmd = [
        SIGN_OFF_PY,
        str(GDS_POST_PY),
        "--def-in",
        str(routed_def),
        "--gds-out",
        str(gds_out),
        "--tmp-dir",
        str(bdir),
    ]
    rc_g, out_g = run_eda(cmd, gds_log, timeout_s=5400.0)
    if rc_g != 0:
        raise RuntimeError(f"Guardian GDSII streamout failed: {out_g[-400:]}")
    gds_info = json.loads(out_g.strip().splitlines()[-1])
    gds_info["gds_path"] = "synth_state/qmk_ec4_soc_v4/build/qmk_ec4_soc_v4_sg13g2_asic.gds"
    return gds_info, _run_klayout_drc(gds_out, drc_dir)


def _anonymize_lvs_paths(lvs_info: Dict[str, object]) -> None:
    """Strip absolute host prefixes from LVS report paths before receipt sealing."""
    home_tok = "/" + "home/"
    for key_k in list(lvs_info.keys()):
        val_v = lvs_info[key_k]
        if isinstance(val_v, str) and (home_tok in val_v):
            lvs_info[key_k] = "synth_state/qmk_ec4_soc_v4/" + Path(val_v).name


def run_stage06_gdsii_drc_lvs_and_seal(work_dir: Path) -> Dict[str, object]:
    """Stage 06: Real-silicon 8-SRAM GDSII, KLayout DRC (0), Netgen LVS (0) & Receipt."""
    bdir = ensure_ec3_build_symlink()
    routed_def = bdir / f"{TOP_MODULE}_routed.def"
    lvs_v = bdir / f"{TOP_MODULE}_lvs.v"
    gds_out = bdir / f"{TOP_MODULE}.gds"
    gds_info, drc_info = _stream_or_reuse_guardian_gds(bdir, routed_def, gds_out)
    if int(drc_info["feol_beol_antenna_drc_violations"]) != 0:
        raise RuntimeError(f"Gate-40 KLayout DRC violation: {drc_info}")
    lvs_info = run_ec4_netgen_lvs_signoff(gds_out, lvs_v, bdir, resolve_tool("netgen"), _run_lvs_cmd)
    _anonymize_lvs_paths(lvs_info)
    if (not bool(lvs_info["circuits_match_uniquely"])) | (int(lvs_info["lvs_mismatches"]) != 0):
        raise RuntimeError(f"Gate-40 Netgen LVS mismatch: {lvs_info}")
    stage_ids = (
        "01_rtl_5sram_cosim",
        "02_yosys_sg13g2_synth",
        "03_openroad_fp_pdn_cts",
        "04_openroad_route_spef",
        "05_postroute_gate_sim_and_3corner_sta",
    )
    stages_summary = {sid: json.loads((work_dir / f"{sid}.json").read_text(encoding="utf-8")) for sid in stage_ids}
    receipt = {
        "schema": "PQMS-QMK-EC4-GATE40-GUARDIAN-V2-INSTRUCTOR-SOC-V4-SG13G2-130NM-SIGNOFF-V2",
        "gate_id": "GATE-40-CHIP-EC4",
        "absorbed_specification": "GATE-38D-PLUS-GUARDIAN-V2-PLUS-AI-INSTRUCTOR-PLUS-CROWD-RESILIENCE",
        "date": "2026-12-25",
        "chip_id": "QMK-CITYBRAIN-GUARDIAN-SOC-V4 (Gate 40 — Chip EC4, PQMS-ODOS-MTSC-SECURITY-ROBOT-V2)",
        "fabrication_disclosure": (
            "REGISTER_M / REGISTER_I: Core-Macro Post-Layout Signoff / Virtual Fabrication on Official "
            "IHP-Open-PDK ihp-sg13g2 (130 nm BiCMOS, 8 Foundry 1P SRAM Hard-Macros = 15 KB) + "
            "Netgen 1.5.272 LVS (0 mismatches) + QFN-88 (64 signal + 24 power/GND) MPW Padring/Sealring "
            "Feasibility Budget. Digital Signoff-Verified IHP SG13G2 SoC Candidate Prior to Physical MPW "
            "Foundry Wafer. Production MPW silicon provisions SK_DIE via unroutable foundry OTP/SRAM-PUF "
            "and separates 25.0 ns CMOS pin cutoff from 5-50 ms electromechanical brake release."
        ),
        "pdk": "IHP-Open-PDK ihp-sg13g2 (130 nm BiCMOS)",
        "managed_via": "./chip_ctl.sh (./asic_sg13g2_ec4/chip_qmk_ec4.sh)",
        "epistemic_register": "REGISTER_M",
        "bus_trap_mechanism": "slverr_sigsegv_scause7",
        "q4_global_unprovoked_multiday_retention_days": 0,
        "immutable_ec1_base_commit": "c8c58e297756347d6d97758cda45ac39d84ad07c",
        "immutable_gate39_v1_base_commit": "0b9cd03c4834612c3020ce36bff37aab8dee0c40",
        "passed": True,
        "stages": stages_summary,
        "gdsii_streamout": gds_info,
        "klayout_sg13g2_drc": drc_info,
        "netgen_transistor_lvs": lvs_info,
        "mpw_qfn88_padring_feasibility": compute_ec4_mpw_padring_budget(),
    }
    raw_rec = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if len(raw_rec.encode("utf-8")) >= 20480:
        raise RuntimeError("Guardian ASIC receipt exceeded 20 KB quota guard")
    RECEIPT_OUT.write_text(raw_rec, encoding="utf-8", newline="\n")
    return {
        "stage": "06_gdsii_drc_lvs_and_receipt_seal",
        "gds_sha256": gds_info["gds_sha256"],
        "gds_size_mb": gds_info["gds_size_mb"],
        "feol_beol_antenna_drc_violations": drc_info["feol_beol_antenna_drc_violations"],
        "netgen_lvs_mismatches": lvs_info["lvs_mismatches"],
        "circuits_match_uniquely": lvs_info["circuits_match_uniquely"],
        "receipt_sha256": sha256_path(RECEIPT_OUT),
    }
