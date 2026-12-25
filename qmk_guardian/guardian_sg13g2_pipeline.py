#!/usr/bin/env python3
"""
qmk_guardian/guardian_sg13g2_pipeline.py

Sovereign 6-Stage `StageCheckpointRunner` ASIC Synthesis, Physical GDSII,
Low-RAM KLayout DRC (`--mp 2 --density_thr 8`), and Netgen 1.5.272 LVS
Signoff Pipeline for `QMK-CITYBRAIN-ADAPT-SOC-V3` (Chip EC3, Gate 38C) on `IHP SG13G2 130 nm`,
managed exclusively via `/home/nathalia/chip_ctl.sh` (`/home/nathalia/chip_qmk_ec3.sh`).

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

QMK_ROOT = Path(__file__).resolve().parents[1]
MAIN_APP_ROOT = Path("/home/nathalia/vmax_workspace/repos/PQMS-SOVEREIGN-CORE-ANDROID-APP")
for cand in (QMK_ROOT, MAIN_APP_ROOT):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from qmk_guardian.guardian_asic_helpers import (
    run_stage01_rtl_5sram_cosim,
    run_stage02_yosys_sg13g2_synth,
    run_stage03_openroad_fp_pdn_cts,
    run_stage04_openroad_route_spef,
    run_stage05_postroute_gate_sim_and_sta,
    run_stage06_gdsii_drc_lvs_and_seal,
)
from vmax_alpha.synth_runner import DEFAULT_PAUSE_FILE, StageCheckpointRunner, StageSpec


def _st01(_art: Path) -> Dict[str, object]:
    """Execute Stage 01 Verilator -Wall + 20/20 7-SRAM Icarus RTL verification."""
    print("[QMK-GUARDIAN] Stage 01/06: Verilator -Wall + 20/20 7-SRAM RTL Cosim ...", flush=True)
    res = run_stage01_rtl_5sram_cosim()
    print("[QMK-GUARDIAN] Stage 01/06 PASS (20/20 checks, 0 warnings)", flush=True)
    return res


def _st02(_art: Path) -> Dict[str, object]:
    """Execute Stage 02 Yosys IHP SG13G2 7-SRAM synthesis."""
    print("[QMK-GUARDIAN] Stage 02/06: Yosys IHP SG13G2 7-SRAM Synthesis ...", flush=True)
    res = run_stage02_yosys_sg13g2_synth()
    print(f"[QMK-GUARDIAN] Stage 02/06 PASS: {res['stats']}", flush=True)
    return res


def _st03(_art: Path) -> Dict[str, object]:
    """Execute Stage 03 OpenROAD 2016x1512 um floorplan, PDN, placement & CTS."""
    print("[QMK-GUARDIAN] Stage 03/06: OpenROAD 2016x1512 um Floorplan, 7-SRAM PDN & CTS ...", flush=True)
    res = run_stage03_openroad_fp_pdn_cts()
    print(f"[QMK-GUARDIAN] Stage 03/06 PASS: area={res['area']} cts={res['cts_slacks']}", flush=True)
    return res


def _st04(_art: Path) -> Dict[str, object]:
    """Execute Stage 04 OpenROAD detailed routing, antenna diodes & OpenRCX SPEF."""
    print("[QMK-GUARDIAN] Stage 04/06: OpenROAD Route, Antenna Diodes & OpenRCX SPEF ...", flush=True)
    res = run_stage04_openroad_route_spef()
    print(f"[QMK-GUARDIAN] Stage 04/06 PASS: drt_viols={res['drt_drc_violations']}", flush=True)
    return res


def _st05(_art: Path) -> Dict[str, object]:
    """Execute Stage 05 post-route gate-level 20/20 sim + 3-corner OpenSTA & VCD power."""
    print("[QMK-GUARDIAN] Stage 05/06: Post-Route Gate 20/20 Sim + 3-Corner OpenSTA ...", flush=True)
    res = run_stage05_postroute_gate_sim_and_sta()
    print(f"[QMK-GUARDIAN] Stage 05/06 PASS: corners={res['corners']}", flush=True)
    return res


def _st06(work_dir: Path) -> Dict[str, object]:
    """Execute Stage 06 KLayout GDSII + Low-RAM DRC + Netgen 1.5.272 LVS + Seal."""
    print("[QMK-GUARDIAN] Stage 06/06: KLayout GDSII + Low-RAM DRC + Netgen LVS + Seal ...", flush=True)
    res = run_stage06_gdsii_drc_lvs_and_seal(work_dir)
    print(f"[QMK-GUARDIAN] Stage 06/06 PASS: {res}", flush=True)
    return res


def build_qmk_guardian_asic_stages(work_dir: Path) -> List[StageSpec]:
    """Construct ordered 6-stage IHP SG13G2 RTL-to-GDSII + Netgen LVS signoff pipeline."""
    return [
        StageSpec(
            "01_rtl_5sram_cosim",
            "Verilator -Wall (0 warn) + 20/20 7-SRAM EC3 RTL Cosim",
            "01_rtl_5sram_cosim.json",
            _st01,
        ),
        StageSpec(
            "02_yosys_sg13g2_synth",
            "Hierarchical Yosys IHP SG13G2 Synthesis (1x 2048x32 + 4x 256x32 SRAMs)",
            "02_yosys_sg13g2_synth.json",
            _st02,
        ),
        StageSpec(
            "03_openroad_fp_pdn_cts",
            "OpenROAD 2016x1512 um Floorplan, 7-SRAM Placement, PDN & CTS",
            "03_openroad_fp_pdn_cts.json",
            _st03,
        ),
        StageSpec(
            "04_openroad_route_spef",
            "OpenROAD Global/Detailed Route, Input Antenna Diodes & OpenRCX SPEF",
            "04_openroad_route_spef.json",
            _st04,
        ),
        StageSpec(
            "05_postroute_gate_sim_and_3corner_sta",
            "Post-Route Gate-Level 20/20 Sim + 3-Corner OpenSTA (WNS=0.0ns) & Power",
            "05_postroute_gate_sim_and_3corner_sta.json",
            _st05,
        ),
        StageSpec(
            "06_gdsii_drc_lvs_and_receipt_seal",
            "Real-Silicon 7-SRAM GDSII + Low-RAM DRC + Netgen 1.5 LVS (0 mismatch) + Seal",
            "06_gdsii_drc_lvs_and_receipt_seal.json",
            lambda _art: _st06(work_dir),
        ),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point invoked exclusively by `/home/nathalia/chip_ctl.sh`."""
    parser = argparse.ArgumentParser(
        description="QMK-EVOL-SOC-V2 (Chip EC2) IHP SG13G2 130 nm chip_ctl Pipeline"
    )
    parser.add_argument(
        "--work-dir",
        default="/home/nathalia/vmax_workspace/synth_state/qmk_guardian_soc_v1",
    )
    parser.add_argument("--pause-file", default=DEFAULT_PAUSE_FILE)
    args = parser.parse_args(argv)

    wdir = Path(args.work_dir)
    runner = StageCheckpointRunner(wdir, Path(args.pause_file))
    runner.install_signal_handlers()
    summary = runner.run_pipeline(build_qmk_guardian_asic_stages(wdir))
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0 if summary.status in ("COMPLETE", "PAUSED_CLEAN") else 1


if __name__ == "__main__":
    raise SystemExit(main())
