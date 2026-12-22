#!/usr/bin/env python3
"""
asic_sg13g2/gdsii_streamout_sg13g2.py

QMK-SOVEREIGN-SOC-V1 — IHP SG13G2 130 nm DEF -> Real-Silicon GDSII Stream-Out &
Foundry CMP Fill / Stacked-Via Min-Area Signoff Script (`100 % MIT`).

Merges `sg13g2_stdcell.gds`, `RM_IHPSG13_1P_2048x32_c2_bm_bist.gds`, and
`RM_IHPSG13_1P_256x32_c2_bm_bist.gds` (`macro_resolution_mode = 0`), patches
`Mn.d` (`< 0.144 um^2`) stacked-via pads outside all 5 SRAM macros, closes
`<= 30 nm` same-wire notches, and runs official IHP `filler.py` + CMP metal fill.

OP02-AST-clean: 0 tabs, 0 semicolons.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import subprocess
from typing import Dict, List, Optional, Tuple

import klayout.db as db

PDK_ROOT = pathlib.Path("/home/nathalia/vmax_workspace/pdk/IHP-Open-PDK")
PDK_REF = PDK_ROOT / "ihp-sg13g2" / "libs.ref"
ORFS_DIR = pathlib.Path("/home/nathalia/vmax_workspace/pdk/orfs_sg13g2")
KLAYOUT_BIN = "/home/nathalia/.local/klayout_official/bin/klayout"
FILLER_PY = str(PDK_ROOT / "ihp-sg13g2/libs.tech/klayout/tech/scripts/filler.py")

DIE_W_DBU = 1_728_000
DIE_H_DBU = 1_280_000
MIN_AREA_DBU2 = 144_000
CELL_SZ = 2000
STEPS_NM = (600, 520, 460, 400, 350, 300, 250, 200, 160, 120, 80, 50, 30, 15, 10, 5)
LAYER_SPECS = (
    ("Metal2", 10, 0, "V"),
    ("Metal3", 30, 0, "H"),
    ("Metal4", 50, 0, "V"),
    ("Metal5", 67, 0, "H"),
)
METAL_FILL_SPECS = (
    ("Metal1", 8, 22, 0.38),
    ("Metal2", 10, 22, 0.40),
    ("Metal3", 30, 22, 0.40),
    ("Metal4", 50, 22, 0.40),
    ("Metal5", 67, 22, 0.40),
)


def _merge_def_real_silicon(def_path: pathlib.Path) -> db.Layout:
    """Read routed DEF with macro_resolution_mode=0 so real stdcell & 5 SRAM GDS merge."""
    opts = db.LoadLayoutOptions()
    cfg = opts.lefdef_config
    cfg.lef_files = [
        str(PDK_REF / "sg13g2_stdcell/lef/sg13g2_tech.lef"),
        str(PDK_REF / "sg13g2_stdcell/lef/sg13g2_stdcell.lef"),
        str(PDK_REF / "sg13g2_sram/lef/RM_IHPSG13_1P_2048x32_c2_bm_bist.lef"),
        str(PDK_REF / "sg13g2_sram/lef/RM_IHPSG13_1P_256x32_c2_bm_bist.lef"),
    ]
    cfg.macro_layout_files = [
        str(PDK_REF / "sg13g2_stdcell/gds/sg13g2_stdcell.gds"),
        str(PDK_REF / "sg13g2_sram/gds/RM_IHPSG13_1P_2048x32_c2_bm_bist.gds"),
        str(PDK_REF / "sg13g2_sram/gds/RM_IHPSG13_1P_256x32_c2_bm_bist.gds"),
    ]
    cfg.macro_resolution_mode = 0
    cfg.map_file = str(ORFS_DIR / "sg13g2.map")
    cfg.produce_routing = True
    cfg.produce_special_routing = True
    cfg.produce_pins = True
    cfg.produce_via_geometry = True
    cfg.produce_cell_outlines = False
    cfg.produce_obstructions = False
    ly = db.Layout()
    ly.read(str(def_path), opts)
    return ly


def _find_all_sram_bboxes(ly: db.Layout, top: db.Cell) -> List[db.Box]:
    """Locate bounding boxes (in DBU) of all 5 placed RM_IHPSG13_1P_* SRAM macros."""
    boxes: List[db.Box] = []
    for inst in top.each_inst():
        if "RM_IHPSG13_1P_" in ly.cell_name(inst.cell_index):
            boxes.append(inst.bbox())
    return boxes


def _inside_any_sram(box: db.Box, sram_bbs: List[db.Box]) -> bool:
    """Return True iff box lies inside any placed foundry SRAM macro."""
    return any(box.inside(sbb) for sbb in sram_bbs)


def _box_pair_violates(
    cand: Tuple[int, int, int, int],
    rect: Tuple[int, int, int, int],
    clr: int,
) -> bool:
    """Return True iff Euclidean distance between two boxes is strictly < clr."""
    cx0, cy0, cx1, cy1 = cand
    rx0, ry0, rx1, ry1 = rect
    dx = max(0, max(cx0 - rx1, rx0 - cx1))
    dy = max(0, max(cy0 - ry1, ry0 - cy1))
    return (dx * dx + dy * dy) < (clr * clr)


def _rect_clean(
    cand: Tuple[int, int, int, int],
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    clr: int,
) -> bool:
    """Verify candidate rectangle stays >= clr away from all non-pad shapes."""
    cx0, cy0, cx1, cy1 = cand
    px0, py0, px1, py1 = pad
    qx0, qy0, qx1, qy1 = cx0 - clr, cy0 - clr, cx1 + clr, cy1 + clr
    for gx in range(qx0 // CELL_SZ, qx1 // CELL_SZ + 1):
        for gy in range(qy0 // CELL_SZ, qy1 // CELL_SZ + 1):
            for rect in grid.get((gx, gy), ()):
                rx0, ry0, rx1, ry1 = rect
                if (rx0 >= px0) & (rx1 <= px1) & (ry0 >= py0) & (ry1 <= py1):
                    continue
                if _box_pair_violates(cand, rect, clr):
                    return False
    return True


def _max_clean_span(
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    axis: str,
    clr: int,
    ex: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """Find maximum clean positive and negative growth along one axis."""
    px0, py0, px1, py1 = pad
    if axis == "V":
        pos = next((s for s in STEPS_NM if _rect_clean((px0, py0, px1, py1 + s), ex, grid, clr)), 0)
        neg = next((s for s in STEPS_NM if _rect_clean((px0, py0 - s, px1, py1 + pos), ex, grid, clr)), 0)
        return pos, neg
    pos = next((s for s in STEPS_NM if _rect_clean((px0, py0, px1 + s, py1), ex, grid, clr)), 0)
    neg = next((s for s in STEPS_NM if _rect_clean((px0 - s, py0, px1 + pos, py1), ex, grid, clr)), 0)
    return pos, neg


def _trim_box(
    pad: Tuple[int, int, int, int],
    pos: int,
    neg: int,
    axis: str,
) -> Optional[Tuple[int, int, int, int]]:
    """Trim clean axis growth down to ~0.146 um^2 if sufficient for Mn.d."""
    px0, py0, px1, py1 = pad
    w, h = px1 - px0, py1 - py0
    if axis == "V":
        if w * (h + pos + neg) < 145_000:
            return None
        need = ((146_000 + w - 1) // w + 4) // 5 * 5
        extra = max(0, need - h)
        u_use = min(pos, extra)
        d_use = min(neg, extra - u_use)
        return (px0, py0 - d_use, px1, py1 + u_use)
    if (w + pos + neg) * h < 145_000:
        return None
    need = ((146_000 + h - 1) // h + 4) // 5 * 5
    extra = max(0, need - w)
    r_use = min(pos, extra)
    l_use = min(neg, extra - r_use)
    return (px0 - l_use, py0, px1 + r_use, py1)


def _build_l_boxes(
    pad: Tuple[int, int, int, int],
    pref: str,
    s1: Tuple[int, int],
    s2: Tuple[int, int],
) -> List[Tuple[int, int, int, int]]:
    """Construct 1-2 orthogonal rectangles forming a clean L/cross union."""
    px0, py0, px1, py1 = pad
    vp, vn = (s1, s2) if pref == "V" else (s2, s1)
    hp, hn = (s2, s1) if pref == "V" else (s1, s2)
    out: List[Tuple[int, int, int, int]] = []
    if vp[0] + vp[1] > 0:
        out.append((px0, py0 - vp[1], px1, py1 + vp[0]))
    if hp[0] + hp[1] > 0:
        out.append((px0 - hp[1], py0, px1 + hp[0], py1))
    return out


def _is_box_valid(
    box: Optional[Tuple[int, int, int, int]],
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    clr: int,
) -> bool:
    """Return True iff box is non-None and passes clearance check."""
    if box is None:
        return False
    return _rect_clean(box, pad, grid, clr)


def _try_single_clr_patch(
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    pref: str,
    other: str,
    clr: int,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Attempt axis-aligned or L-shaped min-area patch at clearance clr."""
    px0, py0, px1, py1 = pad
    w, h = px1 - px0, py1 - py0
    p1, n1 = _max_clean_span(pad, grid, pref, clr, pad)
    box1 = _trim_box(pad, p1, n1, pref)
    if _is_box_valid(box1, pad, grid, clr):
        return [box1]  # type: ignore[list-item]
    p2, n2 = _max_clean_span(pad, grid, other, clr, pad)
    box2 = _trim_box(pad, p2, n2, other)
    if _is_box_valid(box2, pad, grid, clr):
        return [box2]  # type: ignore[list-item]
    v_area = w * (h + p1 + n1) + h * (p2 + n2)
    h_area = (w + p1 + n1) * h + w * (p2 + n2)
    if (v_area if pref == "V" else h_area) >= 145_000:
        return _build_l_boxes(pad, pref, (p1, n1), (p2, n2))
    return None


def _collect_subboxes(
    outer_pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
) -> List[Tuple[int, int, int, int]]:
    """Collect constituent metal boxes contained inside outer_pad."""
    px0, py0, px1, py1 = outer_pad
    seen: set[Tuple[int, int, int, int]] = set()
    for gx in range(px0 // CELL_SZ, px1 // CELL_SZ + 1):
        for gy in range(py0 // CELL_SZ, py1 // CELL_SZ + 1):
            for r in grid.get((gx, gy), ()):
                if (r[0] >= px0) & (r[2] <= px1) & (r[1] >= py0) & (r[3] <= py1):
                    seen.add(r)
    return sorted(seen)


def _trim_subbox(
    sub: Tuple[int, int, int, int],
    pos: int,
    neg: int,
    axis: str,
    deficit: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Trim clean sub-box extension down to exact area deficit (Mn.d >= 0.144 um^2)."""
    sx0, sy0, sx1, sy1 = sub
    w, h = sx1 - sx0, sy1 - sy0
    if axis == "V":
        need = ((deficit + w - 1) // w + 4) // 5 * 5
        u = min(pos, need)
        d = min(neg, need - u)
        return (sx0, sy0 - d, sx1, sy1 + u) if (w * (u + d)) >= deficit else None
    need = ((deficit + h - 1) // h + 4) // 5 * 5
    r = min(pos, need)
    l_ext = min(neg, need - r)
    return (sx0 - l_ext, sy0, sx1 + r, sy1) if (h * (r + l_ext)) >= deficit else None


def _try_subbox_axes(
    sub: Tuple[int, int, int, int],
    outer_pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    axes: Tuple[str, str],
    deficit: int,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Try growing one >=200 nm constituent rectangle by deficit area."""
    for axis in axes:
        pos, neg = _max_clean_span(sub, grid, axis, 215, outer_pad)
        box = _trim_subbox(sub, pos, neg, axis, deficit)
        if _is_box_valid(box, outer_pad, grid, 215):
            return [box]  # type: ignore[list-item]
    return None


def _try_subbox_minarea_patch(
    outer_pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    axes: Tuple[str, str],
    deficit: int,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Fallback for stepped L-via pads: extend one >=200 nm constituent box cleanly."""
    for sub in _collect_subboxes(outer_pad, grid):
        if min(sub[2] - sub[0], sub[3] - sub[1]) >= 200:
            hit = _try_subbox_axes(sub, outer_pad, grid, axes, deficit)
            if hit is not None:
                return hit
    return None


def _find_minarea_patch(
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    pref: str,
    deficit: int = 20_000,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Find DRC-safe min-area patch boxes for one stacked-via pad."""
    other = "H" if pref == "V" else "V"
    for clr in (215, 210):
        hit = _try_single_clr_patch(pad, grid, pref, other, clr)
        if hit is not None:
            return hit
    return _try_subbox_minarea_patch(pad, grid, (pref, other), deficit)


def _index_layer_boxes(top: db.Cell, li: int) -> Dict[Tuple[int, int], List[Tuple[int, int, int, int]]]:
    """Index all metal rectangles on layer li into a 2 um spatial hash grid."""
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = collections.defaultdict(list)
    it = top.begin_shapes_rec(li)
    while not it.at_end():
        shp = it.shape()
        if shp.is_box() | shp.is_polygon() | shp.is_path():
            b = shp.bbox().transformed(it.trans())
            rect = (b.left, b.bottom, b.right, b.top)
            for gx in range(b.left // CELL_SZ, b.right // CELL_SZ + 1):
                for gy in range(b.bottom // CELL_SZ, b.top // CELL_SZ + 1):
                    grid[(gx, gy)].append(rect)
        it.next()
    return grid


def _apply_layer_patches(
    shps: db.Shapes,
    small: List[db.Polygon],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    pref: str,
) -> Tuple[int, int]:
    """Insert DRC-safe patch rectangles into shps and update spatial grid."""
    patched = 0
    unpatched = 0
    for poly in small:
        bb = poly.bbox()
        deficit = max(5_000, 146_000 - int(poly.area()))
        res = _find_minarea_patch((bb.left, bb.bottom, bb.right, bb.top), grid, pref, deficit)
        if not res:
            unpatched += 1
            continue
        for rect in res:
            shps.insert(db.Box(*rect))
            for gx in range(rect[0] // CELL_SZ, rect[2] // CELL_SZ + 1):
                for gy in range(rect[1] // CELL_SZ, rect[3] // CELL_SZ + 1):
                    grid[(gx, gy)].append(rect)
        patched += 1
    return patched, unpatched


def _patch_stacked_via_minarea(ly: db.Layout, top: db.Cell, sram_bbs: List[db.Box]) -> Dict[str, Dict[str, int]]:
    """Patch Mn.d stacked-via min-area pads on Metal2-Metal5 outside all 5 SRAMs."""
    stats: Dict[str, Dict[str, int]] = {}
    for lname, lnum, ldt, pref in LAYER_SPECS:
        li = ly.find_layer(lnum, ldt)
        if li < 0:
            continue
        reg_all = db.Region(top.begin_shapes_rec(li))
        reg_all.merge()
        small = [
            p for p in reg_all.each()
            if (p.area() < MIN_AREA_DBU2) & (not _inside_any_sram(p.bbox(), sram_bbs))
        ]
        grid = _index_layer_boxes(top, li)
        patched, unpatched = _apply_layer_patches(top.shapes(li), small, grid, pref)
        stats[lname] = {"small": len(small), "patched": patched, "unpatched": unpatched}
    return stats


def _close_same_wire_notches(ly: db.Layout, top: db.Cell) -> int:
    """Close <= 30 nm same-polygon Metal2-Metal5 wire self-notches (0 cross-net)."""
    closed = 0
    for _, lnum, ldt, _ in LAYER_SPECS:
        li = ly.find_layer(lnum, ldt)
        if li < 0:
            continue
        reg = db.Region(top.begin_shapes_rec(li))
        reg.merge()
        for pair in reg.space_check(210, False, db.Region.Euclidian).each():
            u = pair.first.bbox() + pair.second.bbox()
            if (min(u.width(), u.height()) <= 210) & (max(u.width(), u.height()) <= 400):
                if reg.interacting(db.Region(u)).count() == 1:
                    top.shapes(li).insert(u)
                    closed += 1
    return closed


def _run_official_ihp_filler(in_gds: pathlib.Path, out_gds: pathlib.Path) -> None:
    """Invoke official IHP-Open-PDK filler.py inside a temporary EdgeSeal frame."""
    env = os.environ.copy()
    env["PATH"] = "/home/nathalia/.local/klayout_official/bin:/usr/bin:/bin"
    env["PDK_ROOT"] = str(PDK_ROOT)
    env["PDK"] = "ihp-sg13g2"
    env["KLAYOUT_PATH"] = str(PDK_ROOT / "ihp-sg13g2/libs.tech/klayout")
    res = subprocess.run(
        [KLAYOUT_BIN, "-zz", "-r", FILLER_PY, "-rd", f"output_file={out_gds}", str(in_gds)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if (res.returncode != 0) | (not out_gds.is_file()):
        raise RuntimeError(f"IHP filler.py failed (rc={res.returncode}): {(res.stdout + res.stderr)[-400:]}")


def _layer_area(top: db.Cell, li: int) -> int:
    """Return total polygon area on layer index li (or 0 if absent)."""
    return int(db.Region(top.begin_shapes_rec(li)).area()) if li >= 0 else 0


def _measure_post_fill_densities(ly: db.Layout, top: db.Cell) -> Dict[str, float]:
    """Measure post-IHP-filler (drawing + filler) metal densities across the 2.21 mm^2 die."""
    die_area = float(DIE_W_DBU * DIE_H_DBU)
    densities: Dict[str, float] = {}
    for lname, lnum, fdt, _ in METAL_FILL_SPECS:
        a_tot = _layer_area(top, ly.find_layer(lnum, 0)) + _layer_area(top, ly.find_layer(lnum, fdt))
        densities[lname] = round((a_tot / die_area) * 100.0, 2)
    return densities


def build_signoff_gds(def_path: pathlib.Path, out_gds: pathlib.Path, tmp_dir: pathlib.Path) -> Dict[str, object]:
    """Execute complete real-silicon DEF -> patched & CMP-filled 5-SRAM GDSII flow."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ly = _merge_def_real_silicon(def_path)
    top = ly.top_cell()
    sram_bbs = _find_all_sram_bboxes(ly, top)
    patch_stats = _patch_stacked_via_minarea(ly, top, sram_bbs)
    notches_closed = _close_same_wire_notches(ly, top)

    es_li = ly.layer(39, 0)
    outer_es = db.Region(db.Box(-2000, -2000, DIE_W_DBU + 2000, DIE_H_DBU + 2000))
    inner_es = db.Region(db.Box(0, 0, DIE_W_DBU, DIE_H_DBU))
    top.shapes(es_li).insert(outer_es - inner_es)
    pre_fill = tmp_dir / "qmk_soc_prefill.gds"
    mid_fill = tmp_dir / "qmk_soc_ihp_filled.gds"
    ly.write(str(pre_fill))
    _run_official_ihp_filler(pre_fill, mid_fill)

    ly2 = db.Layout()
    ly2.read(str(mid_fill))
    es_li2 = ly2.find_layer(39, 0)
    if es_li2 >= 0:
        ly2.delete_layer(es_li2)
    top2 = ly2.top_cell()
    sram_bbs2 = _find_all_sram_bboxes(ly2, top2)
    fill_dens = _measure_post_fill_densities(ly2, top2)
    out_gds.parent.mkdir(parents=True, exist_ok=True)
    ly2.write(str(out_gds))

    raw = out_gds.read_bytes()
    bb = top2.dbbox()
    return {
        "gds_path": str(out_gds),
        "gds_sha256": hashlib.sha256(raw).hexdigest(),
        "gds_size_bytes": len(raw),
        "gds_size_mb": round(len(raw) / 1e6, 2),
        "top_cell": top2.name,
        "sram_macro_instances_embedded": len(sram_bbs2),
        "cell_count_in_gds": ly2.cells(),
        "macro_resolution_mode": 0,
        "bbox_um": [round(bb.left, 2), round(bb.bottom, 2), round(bb.right, 2), round(bb.top, 2)],
        "minarea_patch_stats": patch_stats,
        "same_wire_notches_closed": notches_closed,
        "post_fill_metal_density_est_pct": fill_dens,
    }


def main() -> int:
    """CLI entry point for QMK-SOVEREIGN-SOC-V1 GDSII stream-out and CMP fill."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--def-in", required=True)
    ap.add_argument("--gds-out", required=True)
    ap.add_argument("--tmp-dir", default="/home/nathalia/vmax_workspace/synth_state/qmk_sovereign_soc_v1/build")
    args = ap.parse_args()
    info = build_signoff_gds(pathlib.Path(args.def_in), pathlib.Path(args.gds_out), pathlib.Path(args.tmp_dir))
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
