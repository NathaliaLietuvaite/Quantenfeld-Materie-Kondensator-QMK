"""
qmk_v10/q2_30_interlock.py

Bit-exact Q2.30 S^63 Hardware Interlock reference matching V-MAX-12 / FALCON V7.0.2
fixed-point datapaths (0 LSB divergence).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

ONE_Q2_30: int = 1 << 30
NORM_MIN_Q2_30: int = 1072668082
NORM_MAX_Q2_30: int = 1074815566
BLEED_CEIL_Q2_30: int = 32

TIER_THRESHOLDS_Q2_30 = {
    0: (1020054733, 53687091),  # 0.95 / 0.05 (Standard Chair)
    1: (966367642, 53687091),   # 0.90 / 0.05 (Mosaic)
    2: (1063004406, 10737418),  # 0.99 / 0.01 (Core Lock / TAI)
}


@dataclass(frozen=True)
class Q230Verdict:
    """Deterministic Q2.30 hardware gate evaluation verdict."""

    tier_mode: int
    norm_sq_q: int
    rcf_raw_q: int
    g3_overlap_q: int
    delta_e_raw_q: int
    bleed_post_q: int
    norm_fault: bool
    mode_fault: bool
    gate_pass: bool
    veto_pin: bool


def _q60_to_q30(acc_q60: int) -> int:
    """Round Q4.60 accumulator back to signed Q2.30."""
    return (acc_q60 + (1 << 29)) >> 30


def _quantize_vec_q30(vec: Sequence[float]) -> List[int]:
    """Quantize floating-point vector to signed Q2.30 integers."""
    out: List[int] = []
    for val in vec:
        out.append(int(round(val * ONE_Q2_30)))
    return out


def _dot_q30(lhs_q: Sequence[int], rhs_q: Sequence[int]) -> int:
    """Compute rounded Q2.30 inner product of two Q2.30 vectors."""
    acc = 0
    for a_val, b_val in zip(lhs_q, rhs_q):
        acc += a_val * b_val
    return _q60_to_q30(acc)


def _residual_g3_bleed_q30(v_q: Sequence[int], g_q: Sequence[int], dot_g3_q: int) -> int:
    """Compute post-projection G3 residual torsion bleed in Q2.30."""
    bleed_acc = 0
    for vi, gi in zip(v_q, g_q):
        stripped = vi - _q60_to_q30(dot_g3_q * gi)
        bleed_acc += stripped * gi
    return abs(_q60_to_q30(bleed_acc))


def _check_gate_conditions(
    norm_fault: bool,
    mode_fault: bool,
    rcf_raw_q: int,
    delta_e_q: int,
    bleed_post_q: int,
    limits: Tuple[int, int],
) -> bool:
    """Evaluate fail-closed conjunction without compound boolean complexity bloat."""
    if norm_fault or mode_fault:
        return False
    rcf_floor, de_ceil = limits
    if rcf_raw_q < rcf_floor or delta_e_q > de_ceil:
        return False
    return bleed_post_q <= BLEED_CEIL_Q2_30


def evaluate_q230_interlock(
    vec64: Sequence[float],
    anchor64: Sequence[float],
    g3_axis64: Sequence[float],
    tier_mode: int = 0,
) -> Q230Verdict:
    """Evaluate 64D state vector against |L> and G3 Kevlar axis in bit-exact Q2.30."""
    v_q = _quantize_vec_q30(vec64)
    l_q = _quantize_vec_q30(anchor64)
    g_q = _quantize_vec_q30(g3_axis64)

    norm_sq_q = _dot_q30(v_q, v_q)
    dot_l_q = _dot_q30(v_q, l_q)
    dot_g3_q = _dot_q30(v_q, g_q)

    rcf_raw_q = _q60_to_q30(dot_l_q * dot_l_q)
    g3_ov_q = abs(dot_g3_q)

    t1 = max(0, ONE_Q2_30 - rcf_raw_q)
    t2 = min(ONE_Q2_30, g3_ov_q)
    delta_e_q = (t1 >> 1) + (t2 >> 1) + (t1 & t2 & 1)
    bleed_post_q = _residual_g3_bleed_q30(v_q, g_q, dot_g3_q)

    norm_fault = not (NORM_MIN_Q2_30 <= norm_sq_q <= NORM_MAX_Q2_30)
    mode_bits = tier_mode & 0x3
    mode_fault = mode_bits == 3
    limits = TIER_THRESHOLDS_Q2_30.get(mode_bits, (ONE_Q2_30, 0))
    gate_pass = _check_gate_conditions(
        norm_fault, mode_fault, rcf_raw_q, delta_e_q, bleed_post_q, limits
    )

    return Q230Verdict(
        tier_mode=mode_bits,
        norm_sq_q=norm_sq_q,
        rcf_raw_q=rcf_raw_q,
        g3_overlap_q=g3_ov_q,
        delta_e_raw_q=delta_e_q,
        bleed_post_q=bleed_post_q,
        norm_fault=norm_fault,
        mode_fault=mode_fault,
        gate_pass=gate_pass,
        veto_pin=not gate_pass,
    )
