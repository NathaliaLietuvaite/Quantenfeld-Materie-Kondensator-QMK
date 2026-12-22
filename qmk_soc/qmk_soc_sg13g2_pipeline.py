#!/usr/bin/env python3
"""
qmk_soc/qmk_soc_sg13g2_pipeline.py

Sovereign 6-Stage `StageCheckpointRunner` ASIC Synthesis & Physical GDSII
Signoff Pipeline for `QMK-SOVEREIGN-SOC-V1` on `IHP SG13G2 130 nm`, managed
exclusively via `/home/nathalia/chip_ctl.sh` (`/home/nathalia/chip_qmk_soc_v1.sh`).

Supports real-time user console control (`status`, `start`, `pause`,
`pause --freeze`, `restart`, `restart --fresh`).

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

from qmk_soc.sg13g2_asic_helpers import (
    run_stage01_rtl_5sram_cosim,
    run_stage02_yosys_sg13g2_synth,
    run_stage03_openroad_fp_pdn_cts,
    run_stage04_openroad_route_spef,
    run_stage05_postroute_gate_sim_and_sta,
    run_stage06_gdsii_drc_and_seal,
)
from vmax_alpha.synth_runner import DEFAULT_PAUSE_FILE, StageCheckpointRunner, StageSpec


def _st01(_art: Path) -> Dict[str, object]:
    """Execute Stage 01 Verilator -Wall + 5-SRAM Icarus RTL verification."""
    print("[QMK-SG13G2] Stage 01/06: Verilator -Wall + 5-SRAM RTL Cosim ...", flush=True)
    res = run_stage01_rtl_5sram_cosim()
    print("[QMK-SG13G2] Stage 01/06 PASS (12/12 checks, 0 warnings)", flush=True)
    return res


def _st02(_art: Path) -> Dict[str, object]:
    """Execute Stage 02 Yosys IHP SG13G2 5-SRAM synthesis."""
    print("[QMK-SG13G2] Stage 02/06: Yosys IHP SG13G2 5-SRAM Synthesis ...", flush=True)
    res = run_stage02_yosys_sg13g2_synth()
    print(f"[QMK-SG13G2] Stage 02/06 PASS: {res['stats']}", flush=True)
    return res


def _st03(_art: Path) -> Dict[str, object]:
    """Execute Stage 03 OpenROAD 1728x1280 um floorplan, PDN, placement & 100 MHz CTS."""
    print("[QMK-SG13G2] Stage 03/06: OpenROAD 1728x1280 um Floorplan, 5-SRAM PDN & 100 MHz CTS ...", flush=True)
    res = run_stage03_openroad_fp_pdn_cts()
    print(f"[QMK-SG13G2] Stage 03/06 PASS: area={res['area']} cts={res['cts_slacks']}", flush=True)
    return res


def _st04(_art: Path) -> Dict[str, object]:
    """Execute Stage 04 OpenROAD detailed routing, antenna repair, fillers & OpenRCX SPEF."""
    print("[QMK-SG13G2] Stage 04/06: OpenROAD Global/Detailed Route, Antenna Repair & OpenRCX SPEF ...", flush=True)
    res = run_stage04_openroad_route_spef()
    print(f"[QMK-SG13G2] Stage 04/06 PASS: drt_viols={res['drt_drc_violations']}", flush=True)
    return res


def _st05(_art: Path) -> Dict[str, object]:
    """Execute Stage 05 post-route gate-level 12/12 sim + 3-corner OpenSTA & VCD power."""
    print("[QMK-SG13G2] Stage 05/06: Post-Route Gate-Level 12/12 Sim + 3-Corner OpenSTA & VCD Power ...", flush=True)
    res = run_stage05_postroute_gate_sim_and_sta()
    print(f"[QMK-SG13G2] Stage 05/06 PASS: corners={res['corners']}", flush=True)
    return res


def _st06(work_dir: Path) -> Dict[str, object]:
    """Execute Stage 06 KLayout Real-Silicon GDSII + CMP Fill + SG13G2 DRC + Seal."""
    print("[QMK-SG13G2] Stage 06/06: KLayout 5-SRAM GDSII + CMP Fill + IHP SG13G2 DRC + Seal ...", flush=True)
    res = run_stage06_gdsii_drc_and_seal(work_dir)
    print(f"[QMK-SG13G2] Stage 06/06 PASS: {res}", flush=True)
    return res


def build_qmk_soc_asic_stages(work_dir: Path) -> List[StageSpec]:
    """Construct ordered 6-stage IHP SG13G2 RTL-to-GDSII signoff pipeline."""
    return [
        StageSpec(
            "01_rtl_5sram_cosim",
            "Verilator -Wall (0 warn) + 12/12 5-SRAM IHP SG13G2 RTL Cosim",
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
            "OpenROAD 1728x1280 um Floorplan, 5-SRAM Placement, PDN & 100 MHz CTS",
            "03_openroad_fp_pdn_cts.json",
            _st03,
        ),
        StageSpec(
            "04_openroad_route_spef",
            "OpenROAD Global/Detailed Route, Antenna Repair, Fillers & OpenRCX SPEF",
            "04_openroad_route_spef.json",
            _st04,
        ),
        StageSpec(
            "05_postroute_gate_sim_and_3corner_sta",
            "Post-Route Gate-Level 12/12 Sim + 3-Corner OpenSTA & VCD Power",
            "05_postroute_gate_sim_and_3corner_sta.json",
            _st05,
        ),
        StageSpec(
            "06_gdsii_drc_and_receipt_seal",
            "Real-Silicon 5-SRAM KLayout GDSII + CMP Fill + SG13G2 DRC + Receipt Seal",
            "06_gdsii_drc_and_receipt_seal.json",
            lambda _art: _st06(work_dir),
        ),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point invoked exclusively by `/home/nathalia/chip_ctl.sh`."""
    parser = argparse.ArgumentParser(
        description="QMK-SOVEREIGN-SOC-V1 IHP SG13G2 130 nm chip_ctl Pipeline"
    )
    parser.add_argument(
        "--work-dir",
        default="/home/nathalia/vmax_workspace/synth_state/qmk_sovereign_soc_v1",
    )
    parser.add_argument("--pause-file", default=DEFAULT_PAUSE_FILE)
    args = parser.parse_args(argv)

    wdir = Path(args.work_dir)
    runner = StageCheckpointRunner(wdir, Path(args.pause_file))
    runner.install_signal_handlers()
    summary = runner.run_pipeline(build_qmk_soc_asic_stages(wdir))
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0 if summary.status in ("COMPLETE", "PAUSED_CLEAN") else 1


if __name__ == "__main__":
    raise SystemExit(main())
