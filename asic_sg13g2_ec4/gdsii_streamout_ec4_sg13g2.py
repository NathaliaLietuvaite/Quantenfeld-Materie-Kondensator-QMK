#!/usr/bin/env python3
"""
asic_sg13g2_ec4/gdsii_streamout_ec4_sg13g2.py

QMK-CITYBRAIN-GUARDIAN-SOC-V4 (Gate 40 — Chip EC4) — IHP SG13G2 130 nm DEF -> Real-Silicon GDSII
Stream-Out & Foundry CMP Fill / Stacked-Via Min-Area Signoff Script (100 % MIT).

OP02-AST-clean: 0 tabs, 0 semicolons, flat functions (max McCabe CC <= 6).
"""

from __future__ import annotations

import argparse
import collections
import gc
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

DIE_W_DBU = 2_772_000
DIE_H_DBU = 2_041_200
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
    ("Metal1", 8, 22),
    ("Metal2", 10, 22),
    ("Metal3", 30, 22),
    ("Metal4", 50, 22),
    ("Metal5", 67, 22),
    ("TopMetal1", 126, 22),
    ("TopMetal2", 134, 22),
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
    return [
        inst.bbox()
        for inst in top.each_inst()
        if "RM_IHPSG13_1P_" in ly.cell_name(inst.cell_index)
    ]


def _inside_any_sram(box: db.Box, sram_bbs: List[db.Box]) -> bool:
    """Return True iff box lies inside any placed foundry SRAM macro."""
    return any(box.inside(sbb) for sbb in sram_bbs)


def _box_pair_violates(
    cand: Tuple[int, int, int, int],
    rect: Tuple[int, int, int, int],
    clr: int,
) -> bool:
    """Return True iff Euclidean distance between two boxes is strictly < clr."""
    dx = max(0, max(cand[0] - rect[2], rect[0] - cand[2]))
    dy = max(0, max(cand[1] - rect[3], rect[1] - cand[3]))
    return (dx * dx + dy * dy) < (clr * clr)


def _rect_inside_pad(rect: Tuple[int, int, int, int], pad: Tuple[int, int, int, int]) -> bool:
    """Return True iff rect lies completely inside pad."""
    return bool((rect[0] >= pad[0]) & (rect[2] <= pad[2]) & (rect[1] >= pad[1]) & (rect[3] <= pad[3]))


def _cell_violates(
    cand: Tuple[int, int, int, int],
    pad: Tuple[int, int, int, int],
    rects: Sequence_rects,
    clr: int,
) -> bool:
    """Check one spatial-grid bucket for clearance violations outside pad."""
    for rect in rects:
        if (not _rect_inside_pad(rect, pad)) and _box_pair_violates(cand, rect, clr):
            return True
    return False


Sequence_rects = Tuple[Tuple[int, int, int, int], ...]


def _rect_clean(
    cand: Tuple[int, int, int, int],
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    clr: int,
) -> bool:
    """Verify candidate rectangle stays >= clr away from all non-pad shapes."""
    qx0, qy0, qx1, qy1 = cand[0] - clr, cand[1] - clr, cand[2] + clr, cand[3] + clr
    for gx in range(qx0 // CELL_SZ, qx1 // CELL_SZ + 1):
        for gy in range(qy0 // CELL_SZ, qy1 // CELL_SZ + 1):
            if _cell_violates(cand, pad, tuple(grid.get((gx, gy), ())), clr):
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
        extra = max(0, ((146_000 + w - 1) // w + 4) // 5 * 5 - h)
        u_use = min(pos, extra)
        return (px0, py0 - min(neg, extra - u_use), px1, py1 + u_use)
    if (w + pos + neg) * h < 145_000:
        return None
    extra = max(0, ((146_000 + h - 1) // h + 4) // 5 * 5 - w)
    r_use = min(pos, extra)
    return (px0 - min(neg, extra - r_use), py0, px1 + r_use, py1)


def _build_l_boxes(
    pad: Tuple[int, int, int, int],
    pref: str,
    s1: Tuple[int, int],
    s2: Tuple[int, int],
) -> List[Tuple[int, int, int, int]]:
    """Construct 1-2 orthogonal rectangles forming a clean L/cross union."""
    px0, py0, px1, py1 = pad
    vp = s1 if pref == "V" else s2
    hp = s2 if pref == "V" else s1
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
    return (box is not None) and _rect_clean(box, pad, grid, clr)


def _try_single_clr_patch(
    pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    pref: str,
    other: str,
    clr: int,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Attempt axis-aligned or L-shaped min-area patch at clearance clr."""
    w, h = pad[2] - pad[0], pad[3] - pad[1]
    p1, n1 = _max_clean_span(pad, grid, pref, clr, pad)
    box1 = _trim_box(pad, p1, n1, pref)
    if _is_box_valid(box1, pad, grid, clr):
        return [box1]  # type: ignore[list-item]
    p2, n2 = _max_clean_span(pad, grid, other, clr, pad)
    box2 = _trim_box(pad, p2, n2, other)
    if _is_box_valid(box2, pad, grid, clr):
        return [box2]  # type: ignore[list-item]
    l_area = (w * (h + p1 + n1) + h * (p2 + n2)) if pref == "V" else ((w + p1 + n1) * h + w * (p2 + n2))
    return _build_l_boxes(pad, pref, (p1, n1), (p2, n2)) if l_area >= 145_000 else None


def _collect_subboxes(
    outer_pad: Tuple[int, int, int, int],
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
) -> List[Tuple[int, int, int, int]]:
    """Collect constituent metal boxes contained inside outer_pad."""
    seen: set[Tuple[int, int, int, int]] = set()
    for gx in range(outer_pad[0] // CELL_SZ, outer_pad[2] // CELL_SZ + 1):
        for gy in range(outer_pad[1] // CELL_SZ, outer_pad[3] // CELL_SZ + 1):
            seen.update(r for r in grid.get((gx, gy), ()) if _rect_inside_pad(r, outer_pad))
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


def _insert_rect_into_grid(
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    rect: Tuple[int, int, int, int],
) -> None:
    """Register one rectangle across every intersected 2 um spatial grid bucket."""
    for gx in range(rect[0] // CELL_SZ, rect[2] // CELL_SZ + 1):
        for gy in range(rect[1] // CELL_SZ, rect[3] // CELL_SZ + 1):
            grid[(gx, gy)].append(rect)


def _index_layer_boxes(top: db.Cell, li: int) -> Dict[Tuple[int, int], List[Tuple[int, int, int, int]]]:
    """Index all metal rectangles on layer li into a 2 um spatial hash grid."""
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = collections.defaultdict(list)
    it = top.begin_shapes_rec(li)
    while not it.at_end():
        shp = it.shape()
        if shp.is_box() | shp.is_polygon() | shp.is_path():
            b = shp.bbox().transformed(it.trans())
            _insert_rect_into_grid(grid, (b.left, b.bottom, b.right, b.top))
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
            _insert_rect_into_grid(grid, rect)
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
        small = [p for p in reg_all.each() if (p.area() < MIN_AREA_DBU2) & (not _inside_any_sram(p.bbox(), sram_bbs))]
        patched, unpatched = _apply_layer_patches(top.shapes(li), small, _index_layer_boxes(top, li), pref)
        stats[lname] = {"small": len(small), "patched": patched, "unpatched": unpatched}
    return stats


ADJ_VIA_METAL: Dict[int, Tuple[Tuple[int, int], ...]] = {
    10: ((19, 8), (29, 30)),
    30: ((29, 10), (49, 50)),
    50: ((49, 30), (66, 67)),
    67: ((66, 50),),
}


def _snap_box_5nm(b: db.Box) -> db.Box:
    """Snap bounding box outward to IHP SG13G2 5 nm (5 DBU) manufacturing grid."""
    return db.Box((b.left // 5) * 5, (b.bottom // 5) * 5, ((b.right + 4) // 5) * 5, ((b.top + 4) // 5) * 5)


def _merged_region(ly: db.Layout, top: db.Cell, lnum: int) -> db.Region:
    """Return merged region for GDS layer (lnum, 0), or empty region if absent."""
    li = ly.find_layer(lnum, 0)
    if li < 0:
        return db.Region()
    reg = db.Region(top.begin_shapes_rec(li))
    reg.merge()
    return reg


def _is_same_net_via_pair(hits: db.Region, adj_regs: List[Tuple[db.Region, db.Region]]) -> bool:
    """Return True iff two metal islands share a single adjacent-metal net via cuts."""
    for reg_v, reg_m in adj_regs:
        v_in = reg_v & hits
        for mp in reg_m.interacting(v_in).each():
            if hits.interacting(v_in & db.Region(mp)).count() == 2:
                return True
    return False


def _can_bridge_gap(u: db.Box, reg: db.Region, adj_regs: List[Tuple[db.Region, db.Region]]) -> bool:
    """Verify gap box u stays >=210 nm from neighbors and bridges only 1 net."""
    if (min(u.width(), u.height()) > 210) | (max(u.width(), u.height()) > 400):
        return False
    hits = reg.interacting(db.Region(u))
    hcnt = hits.count()
    if reg.interacting(db.Region(u.enlarged(209, 209))).count() != hcnt:
        return False
    return (hcnt == 1) or ((hcnt == 2) and _is_same_net_via_pair(hits, adj_regs))


def _close_layer_notches(ly: db.Layout, top: db.Cell, lnum: int, li: int) -> int:
    """Close 5 nm-snapped self-notches and proven same-net stacked-via gaps."""
    closed = 0
    reg = db.Region(top.begin_shapes_rec(li))
    reg.merge()
    adj_regs = [(_merged_region(ly, top, vn), _merged_region(ly, top, mn)) for vn, mn in ADJ_VIA_METAL.get(lnum, ())]
    for pair in reg.space_check(210, False, db.Region.Euclidian).each():
        u = _snap_box_5nm(pair.first.bbox() + pair.second.bbox())
        if _can_bridge_gap(u, reg, adj_regs):
            top.shapes(li).insert(u)
            closed += 1
    return closed


def _neck_core(ep: db.EdgePair) -> Tuple[int, int]:
    """Return 5 nm-snapped lower-left corner of a 100x100 nm L-bend diagonal neck."""
    b1, b2 = ep.first.bbox(), ep.second.bbox()
    x0 = (min(max(b1.left, b2.left), min(b1.right, b2.right)) // 5) * 5
    y0 = (min(max(b1.bottom, b2.bottom), min(b1.top, b2.top)) // 5) * 5
    return x0, y0


def _try_l_corner_cap(x0: int, y0: int, loc: db.Region) -> Optional[db.Box]:
    """Find a 200x200 nm same-wire L-corner square eliminating local <200 nm width."""
    for dx in (-100, 0, -50):
        for dy in (-100, 0, -50):
            cand = db.Box(x0 + dx, y0 + dy, x0 + dx + 200, y0 + dy + 200)
            ok_1 = loc.interacting(db.Region(cand)).count() == 1
            ok_c = loc.interacting(db.Region(cand.enlarged(210, 210))).count() == 1
            if ok_1 and ok_c:
                merged = (loc + db.Region(cand)).merged()
                rem = merged.width_check(200, False, db.Region.Euclidian).interacting(db.Region(cand.enlarged(80, 80)))
                if rem.is_empty():
                    return cand
    return None


def _try_insert_l_corner_ep(
    top: db.Cell,
    li: int,
    ep: db.EdgePair,
    sram_bbs: List[db.Box],
) -> int:
    """Heal one <200 nm L-bend corner neck if outside SRAMs and locally genuine."""
    if _inside_any_sram(ep.bbox(), sram_bbs):
        return 0
    loc = db.Region(top.begin_shapes_rec_touching(li, ep.bbox().enlarged(1500, 1500)))
    loc.merge()
    if loc.width_check(200, False, db.Region.Euclidian).interacting(db.Region(ep.bbox())).is_empty():
        return 0
    x0, y0 = _neck_core(ep)
    cap = _try_l_corner_cap(x0, y0, loc)
    if cap is None:
        return 0
    top.shapes(li).insert(cap)
    return 1


def _heal_same_wire_l_corners(ly: db.Layout, top: db.Cell, sram_bbs: List[db.Box]) -> int:
    """Close 100 nm DEF L-bend corner necks (<200 nm Mn.a) on Metal2-Metal5 outside SRAMs."""
    healed = 0
    for _, lnum, ldt, _ in LAYER_SPECS:
        li = ly.find_layer(lnum, ldt)
        if li < 0:
            continue
        reg = db.Region(top.begin_shapes_rec(li))
        reg.merge()
        for ep in reg.width_check(200, False, db.Region.Euclidian).each():
            healed += _try_insert_l_corner_ep(top, li, ep, sram_bbs)
    return healed


def _m1_notch_candidates(b1: db.Box, b2: db.Box) -> Tuple[db.Box, db.Box]:
    """Build tight overlap-span and full union 5 nm-snapped boxes for a Metal1 notch."""
    xl = max(b1.left, b2.left)
    xr = min(b1.right, b2.right)
    yb = max(b1.bottom, b2.bottom)
    yt = min(b1.top, b2.top)
    full_u = _snap_box_5nm(b1 + b2)
    if xl < xr:
        return _snap_box_5nm(db.Box(xl, min(b1.bottom, b2.bottom), xr, max(b1.top, b2.top))), full_u
    if yb < yt:
        return _snap_box_5nm(db.Box(min(b1.left, b2.left), yb, max(b1.right, b2.right), yt)), full_u
    return full_u, full_u


def _valid_m1_notch_patch(cand: db.Box, loc: db.Region) -> bool:
    """Verify cand bridges 1 Metal1 polygon with >=220 nm clearance and 0 local M1.a/b."""
    if (cand.area() <= 0) | (max(cand.width(), cand.height()) > 300):
        return False
    if loc.interacting(db.Region(cand.enlarged(220, 220))).count() != 1:
        return False
    merged = (loc + db.Region(cand)).merged()
    probe = db.Region(cand.enlarged(100, 100))
    no_w = merged.width_check(160, False, db.Region.Euclidian).interacting(probe).is_empty()
    no_s = merged.space_check(180, False, db.Region.Euclidian).interacting(probe).is_empty()
    return bool(no_w and no_s)


def _heal_local_m1_window(top: db.Cell, li: int, wbox: db.Box) -> int:
    """Heal <180 nm same-net Metal1 DEF jog notches inside local window wbox."""
    loc = db.Region(top.begin_shapes_rec_overlapping(li, wbox))
    loc.merge()
    added = 0
    for ep in loc.space_check(180, False, db.Region.Euclidian).each():
        c1, c2 = _m1_notch_candidates(ep.first.bbox(), ep.second.bbox())
        for cand in (c1, c2):
            if _valid_m1_notch_patch(cand, loc):
                top.shapes(li).insert(cand)
                loc = (loc + db.Region(cand)).merged()
                added += 1
                break
    return added


def _heal_metal1_def_jog_notches(ly: db.Layout, top: db.Cell, sram_bbs: List[db.Box]) -> int:
    """Scan routed top-level Metal1 wires (<0.1s) for DEF short-segment jog notches."""
    li = ly.find_layer(8, 0)
    if li is None:
        return 0
    routed_m1 = db.Region(top.shapes(li))
    routed_m1.merge()
    healed = 0
    for wp in routed_m1.width_check(160, False, db.Region.Euclidian).each():
        if not _inside_any_sram(wp.bbox(), sram_bbs):
            healed += _heal_local_m1_window(top, li, wp.bbox().enlarged(1200, 1200))
    for sp in routed_m1.space_check(180, False, db.Region.Euclidian).each():
        if not _inside_any_sram(sp.bbox(), sram_bbs):
            healed += _heal_local_m1_window(top, li, sp.bbox().enlarged(1200, 1200))
    return healed


def _close_same_wire_notches(ly: db.Layout, top: db.Cell) -> int:
    """Close 5 nm-snapped same-net notches across Metal2-Metal5 (0 cross-net)."""
    total = 0
    for _, lnum, ldt, _ in LAYER_SPECS:
        li = ly.find_layer(lnum, ldt)
        if li >= 0:
            total += _close_layer_notches(ly, top, lnum, li)
    return total


ALL_FILL_LAYERS = (
    (1, 22),
    (5, 22),
    (8, 22),
    (10, 22),
    (30, 22),
    (50, 22),
    (67, 22),
    (126, 22),
    (134, 22),
)
N_FILL_BANDS = 9
BAND_CLIP_HALO_DBU = 10_000
BAND_SEAM_INSET_DBU = 1_600


def _filler_env() -> Dict[str, str]:
    """Build clean KLayout batch environment for official IHP-Open-PDK filler.py."""
    env = os.environ.copy()
    env["PATH"] = "/home/nathalia/.local/klayout_official/bin:/usr/bin:/bin"
    env["PDK_ROOT"] = str(PDK_ROOT)
    env["PDK"] = "ihp-sg13g2"
    env["KLAYOUT_PATH"] = str(PDK_ROOT / "ihp-sg13g2/libs.tech/klayout")
    return env


def _band_y_bounds(band_idx: int) -> Tuple[int, int, int, int]:
    """Compute (y_lo, y_hi, yf_lo, yf_hi) in DBU for horizontal fill band_idx."""
    band_h = DIE_H_DBU // N_FILL_BANDS
    y_lo = band_idx * band_h
    is_last = band_idx == (N_FILL_BANDS - 1)
    y_hi = DIE_H_DBU if is_last else ((band_idx + 1) * band_h)
    yf_lo = 0 if (band_idx == 0) else (y_lo + BAND_SEAM_INSET_DBU)
    yf_hi = DIE_H_DBU if is_last else (y_hi - BAND_SEAM_INSET_DBU)
    return y_lo, y_hi, yf_lo, yf_hi


def _write_clipped_band_gds(base_gds: pathlib.Path, band_idx: int, band_in: pathlib.Path) -> None:
    """Clip one 226.8 um horizontal band with 10 um halo and EdgeSeal fill frame."""
    y_lo, y_hi, yf_lo, yf_hi = _band_y_bounds(band_idx)
    cbox = db.Box(-2000, max(0, y_lo - BAND_CLIP_HALO_DBU), DIE_W_DBU + 2000, min(DIE_H_DBU, y_hi + BAND_CLIP_HALO_DBU))
    src_ly = db.Layout()
    src_ly.read(str(base_gds))
    cidx = src_ly.clip(src_ly.top_cell().cell_index(), cbox)
    out_ly = db.Layout()
    out_ly.dbu = src_ly.dbu
    otop = out_ly.create_cell("band_top")
    otop.copy_tree(src_ly.cell(cidx))
    es_old = out_ly.find_layer(39, 0)
    if es_old is not None:
        out_ly.delete_layer(es_old)
    frame = db.Region(db.Box(-2000, yf_lo - 2000, DIE_W_DBU + 2000, yf_hi + 2000))
    hole = db.Region(db.Box(0, yf_lo, DIE_W_DBU, yf_hi))
    otop.shapes(out_ly.layer(39, 0)).insert(frame - hole)
    out_ly.write(str(band_in))
    out_ly._destroy()
    src_ly._destroy()
    del otop, out_ly, src_ly
    gc.collect()


def _run_band_ihp_filler(band_in: pathlib.Path, band_out: pathlib.Path, env: Dict[str, str]) -> None:
    """Run official IHP filler.py on one 0.63 mm^2 clipped band (< 2.5 GiB RSS)."""
    cmd = [KLAYOUT_BIN, "-rx", "-zz", "-r", FILLER_PY, "-rd", f"output_file={band_out}", str(band_in)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if (res.returncode != 0) | (not band_out.is_file()):
        raise RuntimeError(f"IHP banded filler.py failed (rc={res.returncode}): {(res.stdout + res.stderr)[-400:]}")


def _copy_band_fill_layers(band_out: pathlib.Path, dst_ly: db.Layout, fill_cell: db.Cell) -> None:
    """Copy generated datatype-22 CMP filler shapes from one band into fill_cell."""
    bly = db.Layout()
    bly.read(str(band_out))
    btop = bly.top_cell()
    for lnum, ldt in ALL_FILL_LAYERS:
        bli = bly.find_layer(lnum, ldt)
        if bli is not None:
            fill_cell.shapes(dst_ly.layer(lnum, ldt)).insert(db.Region(btop.begin_shapes_rec(bli)))
    bly._destroy()
    del btop, bly


def _run_official_ihp_filler_banded(base_gds: pathlib.Path, out_gds: pathlib.Path) -> None:
    """Execute official IHP filler.py across 9 horizontal bands and merge datatype 22."""
    env = _filler_env()
    for old_b in base_gds.parent.glob("qmk_ec4_band_*.gds"):
        old_b.unlink(missing_ok=True)
    band_outs: List[pathlib.Path] = []
    for bidx in range(N_FILL_BANDS):
        b_in = base_gds.parent / f"qmk_ec4_band_{bidx}_in.gds"
        b_out = base_gds.parent / f"qmk_ec4_band_{bidx}_out.gds"
        if not b_out.is_file():
            _write_clipped_band_gds(base_gds, bidx, b_in)
            _run_band_ihp_filler(b_in, b_out, env)
            b_in.unlink(missing_ok=True)
        band_outs.append(b_out)
    dst_ly = db.Layout()
    dst_ly.read(str(base_gds))
    dtop = dst_ly.top_cell()
    fcell = dst_ly.create_cell("QMK_EC4_CMP_FILL")
    for b_out in band_outs:
        _copy_band_fill_layers(b_out, dst_ly, fcell)
        b_out.unlink(missing_ok=True)
    dtop.insert(db.CellInstArray(fcell.cell_index(), db.Trans(0, 0)))
    out_gds.parent.mkdir(parents=True, exist_ok=True)
    dst_ly.write(str(out_gds))
    dst_ly._destroy()
    del fcell, dtop, dst_ly
    gc.collect()


def _layer_area(top: db.Cell, li: Optional[int]) -> int:
    """Return total polygon area on layer index li (or 0 if absent)."""
    return int(db.Region(top.begin_shapes_rec(li)).area()) if (li is not None) else 0


def _measure_post_fill_densities(ly: db.Layout, top: db.Cell) -> Dict[str, float]:
    """Measure post-IHP-filler (drawing + filler) metal densities across the 5.66 mm^2 die."""
    die_area = float(DIE_W_DBU * DIE_H_DBU)
    return {
        lname: round(((_layer_area(top, ly.find_layer(lnum, 0)) + _layer_area(top, ly.find_layer(lnum, fdt))) / die_area) * 100.0, 2)
        for lname, lnum, fdt in METAL_FILL_SPECS
    }


def build_signoff_gds(def_path: pathlib.Path, out_gds: pathlib.Path, tmp_dir: pathlib.Path) -> Dict[str, object]:
    """Execute complete real-silicon DEF -> patched & CMP-filled 8-SRAM GDSII flow."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ly = _merge_def_real_silicon(def_path)
    top = ly.top_cell()
    notches_pre = _close_same_wire_notches(ly, top)
    patch_stats = _patch_stacked_via_minarea(ly, top, _find_all_sram_bboxes(ly, top))
    sram_bbs0 = _find_all_sram_bboxes(ly, top)
    notches_closed = notches_pre + _close_same_wire_notches(ly, top) + _heal_same_wire_l_corners(ly, top, sram_bbs0) + _heal_metal1_def_jog_notches(ly, top, sram_bbs0)

    es_pre = ly.find_layer(39, 0)
    if es_pre is not None:
        ly.delete_layer(es_pre)
    pre_fill = tmp_dir / "qmk_ec4_prefill.gds"
    ly.write(str(pre_fill))
    ly._destroy()
    del top, ly
    gc.collect()

    _run_official_ihp_filler_banded(pre_fill, out_gds)
    pre_fill.unlink(missing_ok=True)

    ly2 = db.Layout()
    ly2.read(str(out_gds))
    top2 = ly2.top_cell()
    sram_cnt = len(_find_all_sram_bboxes(ly2, top2))
    fill_dens = _measure_post_fill_densities(ly2, top2)
    top_name = top2.name
    cell_cnt = ly2.cells()
    bb = top2.dbbox()
    bbox_um = [round(bb.left, 2), round(bb.bottom, 2), round(bb.right, 2), round(bb.top, 2)]
    ly2._destroy()
    del top2, ly2
    gc.collect()
    raw = out_gds.read_bytes()
    return {
        "gds_path": str(out_gds),
        "gds_sha256": hashlib.sha256(raw).hexdigest(),
        "gds_size_bytes": len(raw),
        "gds_size_mb": round(len(raw) / 1e6, 2),
        "top_cell": top_name,
        "sram_macro_instances_embedded": sram_cnt,
        "cell_count_in_gds": cell_cnt,
        "macro_resolution_mode": 0,
        "bbox_um": bbox_um,
        "minarea_patch_stats": patch_stats,
        "same_wire_notches_closed": notches_closed,
        "post_fill_metal_density_est_pct": fill_dens,
    }


def main() -> int:
    """CLI entry point for QMK-CITYBRAIN-GUARDIAN-SOC-V4 GDSII stream-out and CMP fill."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--def-in", required=True)
    ap.add_argument("--gds-out", required=True)
    ap.add_argument("--tmp-dir", default="/tmp/ec4_build")
    args = ap.parse_args()
    info = build_signoff_gds(pathlib.Path(args.def_in), pathlib.Path(args.gds_out), pathlib.Path(args.tmp_dir))
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
