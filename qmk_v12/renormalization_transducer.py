"""
qmk_v12/renormalization_transducer.py

Multi-Substrate Perspective Fiber, Bounded Renormalization Ladder ("Maus-to-Lean4"),
Tomographic Blind-Spot Elimination, and THERMO-GATE-01 Intercom Energy Accounting.

Enforces:
  - `INV-V12-01`: `Zwillingsanker != Identitaet` (`D(i, j) > 0` for distinct physical substrates/twins)
  - `INV-V12-02`: Veto-monotonic coarse-graining across bounded abstraction levels (`k <= N_max`)
  - `INV-V12-03`: Self-only bounded receiver phase compensation (`|u_i| <= C_max`, peer invariant)
  - `INV-V12-04`: Exact Landauer & CMOS transaction energy accounting for N-node Intercom exchange.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Sequence, Tuple

from qmk_v11.thermo_gate_01 import ANCHOR_ENERGY_J, ANCHOR_TEMP_K, landauer_bit_energy_j

MAX_RENORM_DEPTH: int = 4


@dataclass(frozen=True)
class SubstratePerspectiveNode:
    """Physical characterization of a single observer/sensor fiber (`L1`)."""

    node_id: str
    substrate_class: str
    position_m: Tuple[float, float, float]
    sample_period_s: float
    bath_temp_k: float
    active_axes_mask: Tuple[int, ...]
    local_phase_offset_rad: float


@dataclass(frozen=True)
class RenormalizedClaimState:
    """Representation of a technical state at coarse-graining level `level_idx` (`L2`)."""

    level_idx: int
    resolution_label: str
    active_degrees_of_freedom: int
    preserved_invariants: Tuple[str, ...]
    epistemic_register: str
    hard_veto: bool


@dataclass(frozen=True)
class TransductionReport:
    """Result of coupling N distinct perspectives across the QMK Intercom (`L3`)."""

    node_count: int
    min_pairwise_divergence: float
    identity_claim_blocked: bool
    reconstructed_vector: Tuple[float, ...]
    remaining_blind_axes: int
    self_compensations_rad: Tuple[float, ...]
    intercom_energy_j: float
    landauer_floor_j: float
    hard_veto: bool
    veto_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialize report to JSON-compatible dictionary."""
        return asdict(self)


def compute_pairwise_perspective_divergence(
    node_a: SubstratePerspectiveNode,
    node_b: SubstratePerspectiveNode,
) -> float:
    """Compute strictly positive physical divergence D(A, B) from worldline, noise, and projector."""
    dx = node_a.position_m[0] - node_b.position_m[0]
    dy = node_a.position_m[1] - node_b.position_m[1]
    dz = node_a.position_m[2] - node_b.position_m[2]
    spatial_sq = dx * dx + dy * dy + dz * dz
    phase_sq = (node_a.local_phase_offset_rad - node_b.local_phase_offset_rad) ** 2
    mask_diff = sum(abs(a - b) for a, b in zip(node_a.active_axes_mask, node_b.active_axes_mask))
    rate_diff = abs(math.log10(max(node_a.sample_period_s, 1e-15) / max(node_b.sample_period_s, 1e-15)))
    return math.sqrt(spatial_sq + phase_sq + float(mask_diff) + 0.01 * rate_diff * rate_diff)


def project_through_node(
    true_field: Sequence[float],
    node: SubstratePerspectiveNode,
) -> Tuple[float, ...]:
    """Apply idempotent subspace projector P_i (`P_i^2 = P_i`) of `node` onto `true_field`."""
    projected = []
    for val, flag in zip(true_field, node.active_axes_mask):
        projected.append(float(val) if flag != 0 else 0.0)
    return tuple(projected)


def _reconstruct_across_intercom(
    true_field: Sequence[float],
    nodes: Sequence[SubstratePerspectiveNode],
) -> Tuple[Tuple[float, ...], int]:
    """Combine N node projections via Intercom weighting to eliminate orthogonal blind spots."""
    dim = len(true_field)
    accum = [0.0] * dim
    counts = [0] * dim
    for node in nodes:
        obs = project_through_node(true_field, node)
        for axis_idx in range(dim):
            if node.active_axes_mask[axis_idx] != 0:
                accum[axis_idx] += obs[axis_idx]
                counts[axis_idx] += 1
    recon = []
    blind = 0
    for axis_idx in range(dim):
        if counts[axis_idx] > 0:
            recon.append(accum[axis_idx] / float(counts[axis_idx]))
        else:
            recon.append(0.0)
            blind += 1
    return tuple(recon), blind


def _min_pairwise_divergence(nodes: Sequence[SubstratePerspectiveNode]) -> float:
    """Return minimum pairwise divergence D(i, j) across all node pairs (`0.0` if `N < 2`)."""
    n_cnt = len(nodes)
    if n_cnt < 2:
        return 0.0
    min_div = float("inf")
    for i in range(n_cnt):
        for j in range(i + 1, n_cnt):
            min_div = min(min_div, compute_pairwise_perspective_divergence(nodes[i], nodes[j]))
    return min_div


def _bounded_self_compensations(
    nodes: Sequence[SubstratePerspectiveNode],
    c_max_rad: float,
) -> Tuple[float, ...]:
    """Compute receiver-side phase offsets clamped strictly to `[-c_max_rad, +c_max_rad]`."""
    n_cnt = max(1, len(nodes))
    mean_phase = sum(nd.local_phase_offset_rad for nd in nodes) / float(n_cnt)
    return tuple(
        max(-c_max_rad, min(c_max_rad, mean_phase - nd.local_phase_offset_rad))
        for nd in nodes
    )


def evaluate_intercom_transduction(
    true_field: Sequence[float],
    nodes: Sequence[SubstratePerspectiveNode],
    c_max_rad: float = 0.50,
    assert_false_identity: bool = False,
) -> TransductionReport:
    """Execute cross-substrate / N-twin Intercom fusion, bounded self-compensation, and energy audit."""
    n_cnt = len(nodes)
    vetoes = []
    min_div = _min_pairwise_divergence(nodes)
    if assert_false_identity or (n_cnt >= 2 and min_div <= 1e-15):
        vetoes.append("INV-V12-01_IDENTITY_OR_CLONE_COLLAPSE_VETO")

    recon, blind_axes = _reconstruct_across_intercom(true_field, nodes)
    comps = _bounded_self_compensations(nodes, c_max_rad)

    n_pairs = (n_cnt * (n_cnt - 1)) // 2
    bits_exchanged = float(max(1, n_cnt) * 64 + n_pairs * 16)
    e_landauer = bits_exchanged * landauer_bit_energy_j(ANCHOR_TEMP_K)
    e_intercom = float(n_cnt) * ANCHOR_ENERGY_J + float(n_pairs) * (0.08 * ANCHOR_ENERGY_J)
    if e_intercom < e_landauer:
        vetoes.append("INV-V12-04_INTERCOM_LANDAUER_UNDERFLOW")

    return TransductionReport(
        node_count=n_cnt,
        min_pairwise_divergence=min_div,
        identity_claim_blocked=True,
        reconstructed_vector=recon,
        remaining_blind_axes=blind_axes,
        self_compensations_rad=comps,
        intercom_energy_j=e_intercom,
        landauer_floor_j=e_landauer,
        hard_veto=len(vetoes) > 0,
        veto_reasons=tuple(vetoes),
    )


def coarse_grain_renormalization_step(
    state: RenormalizedClaimState,
    attempt_drop_veto: bool = False,
) -> RenormalizedClaimState:
    """Advance one bounded renormalization step (`Lean-4` -> `Physics` -> `Engineering` -> `Maus`)."""
    labels = (
        "L0_FORMAL_LEAN4_AND_Q214_RTL",
        "L1_ANALYTICAL_LINDBLAD_AND_SI_LEDGER",
        "L2_SYSTEMS_ENGINEERING_BOM_CONTRACT",
        "L3_INTUITIVE_DIDACTIC_PROJECTION",
        "L4_BOUNDED_SUMMARY_FLOOR",
    )
    next_idx = min(MAX_RENORM_DEPTH, state.level_idx + 1)
    next_dof = max(1, state.active_degrees_of_freedom // 4)
    # INV-V12-02: Veto monotonicity — attempting to erase an active veto forces HARD_VETO
    veto_out = state.hard_veto or attempt_drop_veto
    reg_out = state.epistemic_register if state.epistemic_register != "" else "REGISTER_I"
    return RenormalizedClaimState(
        level_idx=next_idx,
        resolution_label=labels[next_idx],
        active_degrees_of_freedom=next_dof,
        preserved_invariants=state.preserved_invariants,
        epistemic_register=reg_out,
        hard_veto=veto_out,
    )
