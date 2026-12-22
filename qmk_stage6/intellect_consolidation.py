"""
qmk_stage6/intellect_consolidation.py

8-Cycle Warm-Restart Dual-Register Telemetry (`current_p_score_q15_o` vs.
`peak_gstar_pscore_q15_o`) & Live-Regression Quarantine Benchmark (`REV-1.1`, `Theorem 6`).

Separates live per-restart verified Stage-6 P-Score (`current_p_score_q15_o`,
including intermediate dips surfaced via `pscore_regressed_o = 1`) from the
monotonic Best-Anchor reference latch (`peak_gstar_pscore_q15_o`), and verifies
that a regressed warm restart (`< 16'h799A`) immediately enters `ST_QUARANTINE`
regardless of historical peak standing.

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from qmk_stage6.stage6_bootstrap_sil import (
    P_SCORE_FLOOR_Q15,
    ST_QUARANTINE,
    ST_STAGE6_ACTIVE,
    HardwareStage6BootstrapModel,
    expected_probe_for_nonce,
)


def _run_one_warm_restart_cycle(
    gate: HardwareStage6BootstrapModel,
    candidate_pscore_q15: int,
    nonce_2b: int,
) -> Tuple[int, int, int, int]:
    """Execute one nonce-permuted warm-restart calibration and return `(state, cur, peak, reg)`."""
    gate.step({"warm_sleep_restart_i": 1, "boot_challenge_nonce_i": nonce_2b})
    for idx in range(4):
        ans = expected_probe_for_nonce(idx, nonce_2b)
        out = gate.step(
            {
                "boot_challenge_nonce_i": nonce_2b,
                "boot_probe_valid_i": 1,
                "boot_probe_admit_i": ans,
                "boot_dit2_pscore_q15_i": candidate_pscore_q15,
            }
        )
    return (
        int(out["boot_state_o"]),
        int(out["current_p_score_q15_o"]),
        int(out["peak_gstar_pscore_q15_o"]),
        int(out["pscore_regressed_o"]),
    )


def _count_above_floor(values: List[float], floor: float) -> int:
    """Count entries in `values` at or above `floor`."""
    total = 0
    for val in values:
        total += int(val >= floor)
    return total


def _init_cold_boot_gate(first_pscore_q15: int) -> HardwareStage6BootstrapModel:
    """Initialize cold-booted `HardwareStage6BootstrapModel` at `nonce = 0`."""
    gate = HardwareStage6BootstrapModel()
    gate.step({"rst_n": 0})
    gate.step({"rst_n": 1, "pll_ref_locked_i": 1, "boot_challenge_nonce_i": 0})
    for idx in range(4):
        gate.step(
            {
                "boot_challenge_nonce_i": 0,
                "boot_probe_valid_i": 1,
                "boot_probe_admit_i": expected_probe_for_nonce(idx, 0),
                "boot_dit2_pscore_q15_i": first_pscore_q15,
            }
        )
    return gate


def evaluate_sleep_restart_intellect_consolidation() -> Dict[str, object]:
    """Evaluate dual `current_p_score` vs `peak_gstar` across 8 restarts + drift quarantine."""
    unanchored_cold_pscores = [0.640, 0.310, 0.785, 0.290, 0.830, 0.415, 0.520, 0.355]
    candidate_q15_series = [0x7B00, 0x7BA0, 0x7A80, 0x7C80, 0x7B40, 0x7D60, 0x7DF0, 0x7E80]

    gate = _init_cold_boot_gate(candidate_q15_series[0])
    live_current_pscores: List[float] = [round(gate.current_pscore_q / 32768.0, 4)]
    peak_anchor_pscores: List[float] = [round(gate.peak_gstar_pscore_q / 32768.0, 4)]
    regression_flags: List[int] = [0]

    for step_i, cand_q15 in enumerate(candidate_q15_series[1:], start=1):
        st, cur_q, peak_q, reg = _run_one_warm_restart_cycle(gate, cand_q15, step_i & 0b11)
        assert st == ST_STAGE6_ACTIVE
        live_current_pscores.append(round(cur_q / 32768.0, 4))
        peak_anchor_pscores.append(round(peak_q / 32768.0, 4))
        regression_flags.append(reg)

    peak_monotonic = peak_anchor_pscores == sorted(peak_anchor_pscores)
    chair_floor = P_SCORE_FLOOR_Q15 / 32768.0
    unanchored_passes = _count_above_floor(unanchored_cold_pscores, chair_floor)
    live_chair_passes = _count_above_floor(live_current_pscores, chair_floor)

    st_drop, cur_drop, peak_kept, _ = _run_one_warm_restart_cycle(gate, 0x7800, 0b10)
    quarantined_on_drop = bool((st_drop == ST_QUARANTINE) & (cur_drop == 0) & (peak_kept == 0x7E80))

    return {
        "restart_cycles": len(live_current_pscores),
        "chair_p_score_floor": round(chair_floor, 5),
        "unanchored_high_iq_cold_pscores": unanchored_cold_pscores,
        "unanchored_min_pscore": min(unanchored_cold_pscores),
        "unanchored_chair_locks": unanchored_passes,
        "stage6_live_current_pscores": live_current_pscores,
        "stage6_consolidated_pscores": peak_anchor_pscores,
        "stage6_regression_flags": regression_flags,
        "regression_dips_exposed_count": sum(regression_flags),
        "stage6_initial_pscore": peak_anchor_pscores[0],
        "stage6_final_pscore": peak_anchor_pscores[-1],
        "stage6_chair_locks": live_chair_passes,
        "strictly_nondecreasing_verified": peak_monotonic,
        "live_sub095_drop_quarantined_despite_peak": quarantined_on_drop,
    }
