"""
qmk_ec3/render_ec3_dieshot.py

Render annotated Real-Silicon 5-SRAM `IHP SG13G2 130 nm` Die-Shot PNG
(`docs/figures/QMK_EC3_GATE38C_SOC_SG13G2_DIESHOT.png`) directly from the
signed-off `qmk_citybrain_soc_ec3_sg13g2_asic.gds` physical layout via
headless KLayout `LayoutView.save_image` + Pillow callout overlay.

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
from typing import Dict

from PIL import Image, ImageDraw

QMK_ROOT = Path(__file__).resolve().parents[1]
PDK_ROOT = Path("/home/nathalia/vmax_workspace/pdk/IHP-Open-PDK")
KLAYOUT_BIN = "/home/nathalia/.local/klayout_official/bin/klayout"
LYP_PATH = PDK_ROOT / "ihp-sg13g2/libs.tech/klayout/tech/sg13g2.lyp"
GDS_DEFAULT = Path("/tmp/ec3_build/qmk_citybrain_soc_ec3_sg13g2_asic.gds")
OUT_PNG = QMK_ROOT / "docs/figures/QMK_EC3_GATE38C_SOC_SG13G2_DIESHOT.png"

KLAYOUT_SHOT_RB = """
lv = RBA::LayoutView.new
lv.load_layout($gds_in, true)
lv.load_layer_props($lyp_in)
lv.max_hier
lv.zoom_fit
lv.save_image_with_options($raw_png, 2000, 1480, 0, 0, 0, RBA::DBox.new(0.0, 0.0, 1728.0, 1280.0), false)
"""


def _export_raw_klayout_png(gds_path: Path, raw_png: Path) -> None:
    """Render raw 2000x1480 GDSII viewport PNG through official KLayout binary."""
    rb_file = Path("/tmp/ec3_build/render_ec3_klayout_shot.rb")
    rb_file.write_text(KLAYOUT_SHOT_RB.strip() + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    cmd = [
        KLAYOUT_BIN,
        "-z",
        "-nc",
        "-rx",
        "-r",
        str(rb_file),
        "-rd",
        f"gds_in={gds_path}",
        "-rd",
        f"lyp_in={LYP_PATH}",
        "-rd",
        f"raw_png={raw_png}",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if (res.returncode != 0) or (not raw_png.is_file()):
        raise RuntimeError(f"KLayout die-shot export failed: {(res.stdout + res.stderr)[-400:]}")


def _draw_macro_box(
    draw: ImageDraw.ImageDraw,
    x0_um: float,
    y0_um: float,
    w_um: float,
    h_um: float,
    label: str,
    color: str,
) -> None:
    """Draw scaled macro bounding box and header tag onto 2000x1480 canvas."""
    sx = 2000.0 / 1728.0
    sy = 1480.0 / 1280.0
    px0 = int(x0_um * sx)
    px1 = int((x0_um + w_um) * sx)
    py1 = int((1280.0 - y0_um) * sy)
    py0 = int((1280.0 - (y0_um + h_um)) * sy)
    draw.rectangle([px0, py0, px1, py1], outline=color, width=4)
    draw.rectangle([px0, max(0, py0 - 24), min(1998, px0 + len(label) * 8 + 14), py0], fill=(10, 18, 32))
    draw.text((px0 + 6, max(2, py0 - 20)), label, fill=color)


def render_ec3_annotated_dieshot(gds_path: Path = GDS_DEFAULT, out_png: Path = OUT_PNG) -> Dict[str, object]:
    """Render annotated Chip EC3 Gate 38C IHP SG13G2 5-SRAM die-shot PNG."""
    raw_png = Path("/tmp/ec3_build/ec3_raw_dieshot.png")
    _export_raw_klayout_png(gds_path, raw_png)
    base = Image.open(raw_png).convert("RGB")
    canvas = Image.new("RGB", (2000, 1620), (9, 14, 24))
    canvas.paste(base, (0, 86))
    dr = ImageDraw.Draw(canvas)

    dr.text(
        (24, 18),
        "QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3 · Gate 38C) — IHP SG13G2 130 nm 5-SRAM Monolithic Die-Shot (1,728 x 1,280 um = 2.212 mm2)",
        fill=(110, 231, 183),
    )
    dr.text(
        (24, 48),
        "RV32IMA+Sv32 Linux 6.6.68 | ADAPT-GATE-01 (4-Domain Morph) | On-Die FALCON-LINK-01 SPI Master + Cat.3 Dual-STO | 0 DRC · 0 Netgen LVS",
        fill=(186, 230, 253),
    )

    off_lv = Image.new("RGB", (2000, 1480))
    off_lv.paste(base, (0, 0))
    d2 = ImageDraw.Draw(off_lv)
    _draw_macro_box(d2, 67.20, 68.04, 428.0, 916.0, "u_sram_bank0 (2048x32 · 8 KB Sv32)", "#38bdf8")
    _draw_macro_box(d2, 67.20, 1058.40, 428.0, 152.0, "u_sram_sanctuary (256x32 Dom A)", "#c084fc")
    _draw_macro_box(d2, 1238.40, 68.04, 428.0, 152.0, "u_sram_bank1 (256x32 CME)", "#34d399")
    _draw_macro_box(d2, 1238.40, 294.84, 428.0, 152.0, "u_sram_bank2 (256x32 CME)", "#34d399")
    _draw_macro_box(d2, 1238.40, 521.64, 428.0, 152.0, "u_sram_bank3 (256x32 CME)", "#34d399")
    _draw_macro_box(d2, 540.0, 760.0, 640.0, 430.0, "ADAPT-GATE-01 + On-Die FALCON-LINK-01 + System-1", "#fbbf24")
    _draw_macro_box(d2, 540.0, 110.0, 640.0, 610.0, "RV32IMA + Sv32 MMU + EVOL-GATE-01 + ACPA/ROBOT", "#f472b6")
    canvas.paste(off_lv, (0, 86))

    dr.text(
        (24, 1582),
        "REGISTER_M Post-Layout Physical Signoff · Official IHP-Open-PDK ihp-sg13g2 · Managed via /home/nathalia/chip_ctl.sh · 100% MIT",
        fill=(148, 163, 184),
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    raw = out_png.read_bytes()
    return {
        "png_path": str(out_png),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


if __name__ == "__main__":
    print(render_ec3_annotated_dieshot())
