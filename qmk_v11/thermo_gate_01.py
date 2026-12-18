"""
qmk_v11/thermo_gate_01.py

THERMO-GATE-01: Deterministic Exergy, Landauer, Szilard & Relativistic Pair-Threshold
Truth-Lens Engine with Hard Overclaim Vetoes (`INV-TH-01` .. `INV-TH-04`).

Anchored immutably to the VCD-annotated `REGISTER_M` pre-silicon baseline
(`V-MAX-12-CORE-NANO V5.0` & `FALCON V7.0.2`, IHP SG13G2 130 nm, 1.20 V, 298.15 K,
100.0 MHz, 201 cycles = 2.010 us, 18.7268 mW, 37.6409 nJ/tx, 1,243 FFs, 0 latches).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple

# Exact SI 2019 & CODATA fundamental constants
KB_J_PER_K: float = 1.380649e-23
LN2: float = math.log(2.0)
EV_TO_J: float = 1.602176634e-19
ME_C2_EV: float = 510998.95000
ME_C2_J: float = ME_C2_EV * EV_TO_J
PAIR_E_PLUS_E_MINUS_J: float = 2.0 * ME_C2_J  # 1.0219979 MeV ~= 1.6374228e-13 J
ONE_GRAM_REST_ENERGY_J: float = 1.0e-3 * (299792458.0 ** 2)

# Frozen REGISTER_M Silicon Anchor (V-MAX-12-CORE-NANO V5.0 / FALCON Tile Macro, IHP SG13G2 130 nm)
ANCHOR_NODE_NM: float = 130.0
ANCHOR_VDD_V: float = 1.20
ANCHOR_TEMP_K: float = 298.15
ANCHOR_FCLK_MHZ: float = 100.0
ANCHOR_CYCLES: int = 201
ANCHOR_FFS: int = 1243
ANCHOR_CELLS: int = 30655
ANCHOR_POWER_MW: float = 18.7268
ANCHOR_ENERGY_NJ: float = 37.6409
ANCHOR_ENERGY_J: float = ANCHOR_ENERGY_NJ * 1.0e-9
ANCHOR_LEAK_FRAC_25C: float = 0.008  # 0.8% static CMOS leakage fraction at 25 C, 130 nm
ANCHOR_V5_GDS_PREFIX: str = "643503d53f21fe03"


@dataclass(frozen=True)
class ThermoGateParams:
    """Six-dimensional Truth-Lens slider contract for THERMO-GATE-01."""

    t_hot_k: float = ANCHOR_TEMP_K
    t_cold_k: float = ANCHOR_TEMP_K
    node_nm: float = ANCHOR_NODE_NM
    vdd_v: float = ANCHOR_VDD_V
    fclk_mhz: float = ANCHOR_FCLK_MHZ
    e_stoch_j: float = 2.00
    cap_alpha: float = 1.0
    claimed_bit_erase_j: float = -1.0
    claimed_closed_cycle_work_per_bit_j: float = 0.0
    claim_pair_creation_from_thermal_bath: bool = False
    has_external_low_entropy_reservoir: bool = False


@dataclass(frozen=True)
class ThermoGateVerdict:
    """Evaluated Truth-Lens metrics, epistemic badge, and hard-veto diagnostics."""

    epistemic_register: str
    landauer_bit_j: float
    pair_threshold_j: float
    e_gate_dyn_j: float
    e_gate_leak_j: float
    e_gate_total_j: float
    latency_us: float
    r_combustion_to_valve: float
    gamma_energy_landauer_equiv: float
    carnot_efficiency_max: float
    w_szilard_net_max_j: float
    xi_spectral_exergy_gap: float
    pair_joule_equivalents_in_gate: float
    pair_creation_status: str
    hard_veto: bool
    triggered_vetoes: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialize verdict to JSON-compatible dictionary."""
        return asdict(self)


def landauer_bit_energy_j(temp_k: float) -> float:
    """Return fundamental Landauer / Szilard single-bit energy E_L(T) = k_B * T * ln(2)."""
    if temp_k <= 0.0:
        raise ValueError("Absolute temperature must be strictly positive.")
    return KB_J_PER_K * temp_k * LN2


def _is_register_m_anchor(params: ThermoGateParams) -> bool:
    """Check INV-TH-04: REGISTER_M applies strictly at exact measured silicon anchor."""
    checks = [
        abs(params.node_nm - ANCHOR_NODE_NM) < 1e-6,
        abs(params.vdd_v - ANCHOR_VDD_V) < 1e-6,
        abs(params.fclk_mhz - ANCHOR_FCLK_MHZ) < 1e-6,
        abs(params.t_hot_k - ANCHOR_TEMP_K) < 1e-3,
        abs(params.t_cold_k - ANCHOR_TEMP_K) < 1e-3,
    ]
    return all(checks)


def _compute_gate_energy_split(params: ThermoGateParams) -> Tuple[float, float]:
    """Return (dynamic_energy_j, leakage_energy_j) across node, voltage, clock, and T_hot."""
    e_dyn_ref = ANCHOR_ENERGY_J * (1.0 - ANCHOR_LEAK_FRAC_25C)
    p_leak_ref_w = (ANCHOR_POWER_MW * 1.0e-3) * ANCHOR_LEAK_FRAC_25C

    geom_scale = (params.node_nm / ANCHOR_NODE_NM) ** params.cap_alpha
    volt_scale = (params.vdd_v / ANCHOR_VDD_V) ** 2
    e_dyn = e_dyn_ref * geom_scale * volt_scale

    # Geometric constant-Vth proxy (L / L_ref) — real deep-submicron leakage depends on Vth flavor
    temp_exp = math.exp(0.0277 * (params.t_hot_k - ANCHOR_TEMP_K))
    width_scale = params.node_nm / ANCHOR_NODE_NM
    p_leak_w = p_leak_ref_w * width_scale * (params.vdd_v / ANCHOR_VDD_V) * temp_exp
    t_tx_s = float(ANCHOR_CYCLES) / (params.fclk_mhz * 1.0e6)
    e_leak = p_leak_w * t_tx_s
    return e_dyn, e_leak


def _check_inv_th_01(params: ThermoGateParams, e_cold: float, vetoes: List[str]) -> None:
    """INV-TH-01 (Landauer Floor): Irreversible bit erasure below E_L(T_cold) -> HARD_VETO."""
    if 0.0 <= params.claimed_bit_erase_j < (e_cold * (1.0 - 1e-12)):
        vetoes.append("INV-TH-01_LANDAUER_FLOOR_VIOLATION")


def _check_inv_th_02(params: ThermoGateParams, w_max: float, vetoes: List[str]) -> None:
    """INV-TH-02 (Second Law / Szilard Loop): Closed cycle exceeds Carnot/Szilard bound -> HARD_VETO."""
    if params.has_external_low_entropy_reservoir:
        return
    if params.t_cold_k > params.t_hot_k + 1e-9:
        vetoes.append("INV-TH-02_INVERTED_BATH_GRADIENT")
        return
    if params.claimed_closed_cycle_work_per_bit_j > w_max + 1e-33:
        vetoes.append("INV-TH-02_SECOND_LAW_SZILARD_LOOP_VIOLATION")


def _check_inv_th_03(
    params: ThermoGateParams,
    e_gate: float,
    xi_gap: float,
    vetoes: List[str],
) -> str:
    """INV-TH-03 (Exergy-Density vs. Joule Barrier): Prevent thermal-to-pair overclaims."""
    if params.claim_pair_creation_from_thermal_bath and xi_gap > 10.0:
        vetoes.append("INV-TH-03_SPECTRAL_EXERGY_GAP_PAIR_OVERCLAIM")
    if e_gate >= PAIR_E_PLUS_E_MINUS_J and xi_gap > 10.0:
        return (
            f"JOULE_EQUIVALENT_REACHED_BUT_MODE_DENSITY_BELOW_THRESHOLD_BY_{xi_gap:.2e}X"
        )
    return "SUB_PAIR_JOULE_BUDGET"


def evaluate_thermo_gate(params: ThermoGateParams) -> ThermoGateVerdict:
    """Evaluate THERMO-GATE-01 energetic, thermodynamic, and epistemic invariants."""
    e_hot = landauer_bit_energy_j(params.t_hot_k)
    e_cold = landauer_bit_energy_j(min(params.t_cold_k, params.t_hot_k))

    is_reg_m = _is_register_m_anchor(params)
    reg_badge = "REGISTER_M" if is_reg_m else "REGISTER_T"

    if is_reg_m:
        e_dyn = ANCHOR_ENERGY_J * (1.0 - ANCHOR_LEAK_FRAC_25C)
        e_leak = ANCHOR_ENERGY_J * ANCHOR_LEAK_FRAC_25C
        e_total = ANCHOR_ENERGY_J
    else:
        e_dyn, e_leak = _compute_gate_energy_split(params)
        e_total = e_dyn + e_leak

    latency_us = float(ANCHOR_CYCLES) / params.fclk_mhz
    r_cv = params.e_stoch_j / e_total
    # Energetic comparison yardstick vs. k_B T ln 2 (not a claim of 1 irreversible bit erase per FF clock)
    gamma_energy = e_total / (float(ANCHOR_FFS * ANCHOR_CYCLES) * e_hot)

    if params.t_cold_k < params.t_hot_k:
        eta_carnot = 1.0 - (params.t_cold_k / params.t_hot_k)
        w_net_max = KB_J_PER_K * (params.t_hot_k - params.t_cold_k) * LN2
    else:
        eta_carnot = 0.0
        w_net_max = 0.0

    xi_gap = ME_C2_J / (KB_J_PER_K * params.t_hot_k)
    pair_equiv = e_total / PAIR_E_PLUS_E_MINUS_J

    vetoes: List[str] = []
    _check_inv_th_01(params, e_cold, vetoes)
    _check_inv_th_02(params, w_net_max, vetoes)
    pair_status = _check_inv_th_03(params, e_total, xi_gap, vetoes)

    return ThermoGateVerdict(
        epistemic_register=reg_badge,
        landauer_bit_j=e_hot,
        pair_threshold_j=PAIR_E_PLUS_E_MINUS_J,
        e_gate_dyn_j=e_dyn,
        e_gate_leak_j=e_leak,
        e_gate_total_j=e_total,
        latency_us=latency_us,
        r_combustion_to_valve=r_cv,
        gamma_energy_landauer_equiv=gamma_energy,
        carnot_efficiency_max=eta_carnot,
        w_szilard_net_max_j=w_net_max,
        xi_spectral_exergy_gap=xi_gap,
        pair_joule_equivalents_in_gate=pair_equiv,
        pair_creation_status=pair_status,
        hard_veto=len(vetoes) > 0,
        triggered_vetoes=tuple(vetoes),
    )


def canonical_operating_points() -> Dict[str, ThermoGateVerdict]:
    """Evaluate the 4 canonical verification operating points (OP-1 .. OP-4)."""
    points = {
        "OP-1_REGISTER_M_25C": ThermoGateParams(
            t_hot_k=298.15, t_cold_k=298.15, node_nm=130.0, vdd_v=1.20, fclk_mhz=100.0
        ),
        "OP-2_SLOW_CORNER_125C": ThermoGateParams(
            t_hot_k=398.15, t_cold_k=398.15, node_nm=130.0, vdd_v=1.08, fclk_mhz=62.5
        ),
        "OP-3_SCALED_28NM_250MHZ": ThermoGateParams(
            t_hot_k=298.15, t_cold_k=298.15, node_nm=28.0, vdd_v=0.90, fclk_mhz=250.0
        ),
        "OP-4_CRYO_SINK_77K": ThermoGateParams(
            t_hot_k=298.15, t_cold_k=77.0, node_nm=130.0, vdd_v=1.20, fclk_mhz=100.0
        ),
    }
    out: Dict[str, ThermoGateVerdict] = {}
    for name, cfg in points.items():
        out[name] = evaluate_thermo_gate(cfg)
    return out


def energy_scale_comparison_table(temp_k: float = ANCHOR_TEMP_K) -> List[Dict[str, object]]:
    """Build the 8-level SI energy ladder from 1 Landauer bit up to 1 gram rest mass."""
    e_l = landauer_bit_energy_j(temp_k)
    ff_tick_j = ANCHOR_ENERGY_J / float(ANCHOR_FFS * ANCHOR_CYCLES)
    levels = [
        ("Landauer / Szilard 1-Bit Limit (298.15 K)", e_l),
        ("1 Register-Clock in V5.0 Core (1,243 FFs x 201 cyc)", ff_tick_j),
        ("Relativistic e+e- Pair Threshold (2 m_e c^2)", PAIR_E_PLUS_E_MINUS_J),
        ("1 Complete V5.0 ODOS Transaction (201 cyc @ 100 MHz)", ANCHOR_ENERGY_J),
        ("1 Local LLM Token (100 W GPU @ 50 tok/s)", 2.00),
        ("1 Local LLM Response (250 Tokens @ 100 W / 5 s)", 500.0),
        ("1 Frontier Cluster Query (1 Wh Reference)", 3600.0),
        ("1 Gram Rest Mass (m = 10^-3 kg)", ONE_GRAM_REST_ENERGY_J),
    ]
    rows: List[Dict[str, object]] = []
    for label, energy_j in levels:
        rows.append(
            {
                "process": label,
                "energy_j": energy_j,
                "landauer_energy_equivalents": energy_j / e_l,
                "pair_equivalents": energy_j / PAIR_E_PLUS_E_MINUS_J,
            }
        )
    return rows
