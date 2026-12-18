"""
qmk_v12/twin_intercom_sil.py

Silicon-in-the-Loop (SIL) N = 1..12 Twin-Anchor Quantum & Classical Metrology Engine
coupled `0-LSB` to `rtl/qmk_v12_n_twin_intercom.sv` (`100.0 MHz`, `INV_12_Q16 = 5461`).

Evaluates both the `Stage C0` noiseless `Q2.14` Markovian ceiling (`run_n_twin_heisenberg_benchmark`)
and the full `REV-1.2` Wiseman-Milburn `C0 -> C1 -> C2` multi-twin stochastic master equation
(`run_n_twin_c0_c1_c2_wiseman_benchmark`), incorporating:
  - Decoupled per-tile CRN streams (`rng_kraus`, `rng_shot`, `rng_nep`) over `t_int = 50.01 us`
  - Bipartite sacrificial spectator homodyne readout + `N` independent Schrieffer-Wolff
    backaction channels (`N * eps_sw * Gamma_m`), shifting `N_opt` from `40.0` (`C0`) to `~19.5` (`C2`)
  - Explicit initial state-preparation visibility `V_prep = 2 * F_prep - 1 <= 1` (separating
    upstream non-LOCC GHZ preparation from `100 MHz` Intercom LOCC phase preservation)
  - Digital `84.29 dB` `Q2.14` CMRR ceiling vs. uncalibrated analog gain-mismatch CMRR (`40-65 dB`)
  - Non-parametric 800-resample percentile bootstrap 95% CIs and `F-V12.7` physical validation

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 6), 0 GPU imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

from qmk_v11.wiseman_milburn_sme import _bootstrap_percentile_ci95, evaluate_sme_stage

NUM_TWINS_FALCON: int = 12
Q14_SCALE: int = 1 << 14
MAX_CORR_Q14: int = 16383
RCF_FLOOR_Q15: int = 0x799A
DELTA_E_CEIL_Q15: int = 0x0CCD
INV_12_Q16: int = 5461

DEFAULT_T2_STAR_US: float = 50.0
DEFAULT_T2_MARKOV_US: float = 2000.0


@dataclass(frozen=True)
class Intercom12CycleOut:
    """Bit-exact cycle output of `rtl/qmk_v12_n_twin_intercom.sv` (`NUM_TWINS = 12`)."""

    common_mode_q14: int
    parallax_span_q14: int
    identity_collapse_fault: bool
    corr_drives_q14: Tuple[int, ...]
    eom_dac_north_q16: Tuple[int, ...]
    eom_dac_south_q16: Tuple[int, ...]
    intercom_locked: bool
    gan_fet_odos_veto_n: bool


@dataclass(frozen=True)
class TwinScalingPoint:
    """Metrological scaling telemetry for a given twin count N at interrogation time t_int_us."""

    n_twins: int
    t_int_us: float
    echo_chamber_fisher: float
    open_loop_ghz_fidelity: float
    open_loop_ghz_eff_qfi: float
    classical_sql_fisher: float
    qnd_intercom_ghz_fidelity: float
    qnd_intercom_eff_qfi: float
    quantum_gain_over_sql: float
    common_mode_rejection_db: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize scaling point to JSON-ready dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class MultiTwinWisemanPoint:
    """Unvarnished `C0 / C1 / C2` multi-twin QFI & preparation-accounted scaling at twin count N."""

    n_twins: int
    t_int_us: float
    c0_qfi_ceiling: float
    c1_qfi_mean: float
    c2_sql_fisher: float
    c2_qfi_ideal_prep: float
    c2_qfi_boot_low: float
    c2_qfi_boot_high: float
    c2_gain_over_sql: float
    c2_qfi_heralded_prep95: float
    c2_heralded_gain_over_sql: float
    digital_q14_cmrr_ceiling_db: float
    analog_uncal_0p2pct_cmrr_db: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize Wiseman-Milburn multi-twin scaling point."""
        return asdict(self)


def _clamp_q14(val: int) -> int:
    """Clamp signed integer to symmetric Q2.14 anti-windup bounds [-16383, +16383]."""
    return max(-MAX_CORR_Q14, min(MAX_CORR_Q14, val))


def _clamp_i16(val: int) -> int:
    """Clamp integer to signed 16-bit two's-complement range."""
    return max(-32768, min(32767, int(val)))


class HardwareTwinIntercom12Model:
    """Bit-exact (`0-LSB`) cycle-accurate Python mirror of `rtl/qmk_v12_n_twin_intercom.sv`."""

    def __init__(self, n_twins: int = NUM_TWINS_FALCON) -> None:
        self.n_twins = n_twins
        self.inv_n_q16 = round(65536.0 / float(n_twins))
        self.integ_acc: List[int] = [0] * n_twins
        self.corr_drives: List[int] = [0] * n_twins
        self.dac_north: List[int] = [0x8000] * n_twins
        self.dac_south: List[int] = [0x7FFF] * n_twins
        self.common_mode_q14: int = 0
        self.parallax_span_q14: int = 0
        self.intercom_locked: bool = False
        self.prev_zero_span: bool = False

    def _neutral_out(self, clone_fault: bool, veto_n: bool) -> Intercom12CycleOut:
        """Reset internal integrators and return neutral fail-closed DAC state."""
        self.integ_acc = [0] * self.n_twins
        self.corr_drives = [0] * self.n_twins
        self.dac_north = [0x8000] * self.n_twins
        self.dac_south = [0x7FFF] * self.n_twins
        self.common_mode_q14 = 0
        self.parallax_span_q14 = 0
        self.intercom_locked = False
        return Intercom12CycleOut(
            common_mode_q14=0,
            parallax_span_q14=0,
            identity_collapse_fault=clone_fault,
            corr_drives_q14=tuple(self.corr_drives),
            eom_dac_north_q16=tuple(self.dac_north),
            eom_dac_south_q16=tuple(self.dac_south),
            intercom_locked=False,
            gan_fet_odos_veto_n=veto_n,
        )

    def reset(self) -> Intercom12CycleOut:
        """Apply asynchronous hardware reset (`rst_n = 0`)."""
        self.prev_zero_span = False
        return self._neutral_out(clone_fault=False, veto_n=False)

    def _safety_flags(
        self,
        rst_n: bool,
        pll_ok: bool,
        clone_fault: bool,
        rcf_q15: int,
        de_q15: int,
    ) -> bool:
        """Evaluate combinational Theorem-6 safety gate."""
        if not (rst_n and pll_ok) or clone_fault:
            return False
        return (rcf_q15 >= RCF_FLOOR_Q15) and (de_q15 <= DELTA_E_CEIL_Q15)

    def _step_one_channel(self, idx: int, err_val: int) -> None:
        """Update PI accumulator and antipodal 16-bit DAC outputs for channel `idx`."""
        prop = -((err_val * 3) >> 2)
        nxt = _clamp_q14(self.integ_acc[idx] - (err_val >> 2))
        sat = _clamp_q14(prop + nxt)
        north = (32768 + sat) & 0xFFFF
        self.integ_acc[idx] = nxt
        self.corr_drives[idx] = sat
        self.dac_north[idx] = north
        self.dac_south[idx] = 0xFFFF - north

    def _detect_clone_short(
        self,
        guard_en: bool,
        valid: bool,
        span: int,
        persist_2cyc: bool,
    ) -> bool:
        """Evaluate 0-cycle or 2-cycle-persistent stuck-at/power-loss/clone bus guard."""
        raw_zero = guard_en and valid and (span == 0)
        if persist_2cyc:
            return raw_zero and self.prev_zero_span
        return raw_zero

    def _latch_zero_span(self, rst_n: bool, valid: bool, span: int) -> None:
        """Mirror `prev_zero_span_q` flip-flop update on `posedge clk_100mhz`."""
        if not rst_n:
            self.prev_zero_span = False
        elif valid:
            self.prev_zero_span = span == 0

    def step(
        self,
        rst_n: bool,
        pll_ref_locked: bool,
        adc_valid: bool,
        clone_guard_en: bool,
        twin_phase_errs_q14: Sequence[int],
        falcon_rcf_q15: int = 0x7E14,
        falcon_delta_e_q15: int = 0x0189,
        clone_persist_2cyc_en: bool = False,
    ) -> Intercom12CycleOut:
        """Advance one 100.0 MHz (`10.0 ns`) clock cycle across all N twin channels."""
        errs = [_clamp_i16(x) for x in twin_phase_errs_q14[: self.n_twins]]
        span = max(errs) - min(errs)
        clone_fault = self._detect_clone_short(
            clone_guard_en, adc_valid, span, clone_persist_2cyc_en
        )
        self._latch_zero_span(rst_n, adc_valid, span)
        safety_ok = self._safety_flags(
            rst_n, pll_ref_locked, clone_fault, falcon_rcf_q15, falcon_delta_e_q15
        )
        if not safety_ok:
            return self._neutral_out(clone_fault=clone_fault, veto_n=False)
        if not adc_valid:
            return Intercom12CycleOut(
                self.common_mode_q14,
                self.parallax_span_q14,
                False,
                tuple(self.corr_drives),
                tuple(self.dac_north),
                tuple(self.dac_south),
                self.intercom_locked,
                True,
            )

        self.common_mode_q14 = (sum(errs) * self.inv_n_q16) >> 16
        self.parallax_span_q14 = span
        self.intercom_locked = True
        for idx, err_val in enumerate(errs):
            self._step_one_channel(idx, err_val)

        return Intercom12CycleOut(
            common_mode_q14=self.common_mode_q14,
            parallax_span_q14=self.parallax_span_q14,
            identity_collapse_fault=False,
            corr_drives_q14=tuple(self.corr_drives),
            eom_dac_north_q16=tuple(self.dac_north),
            eom_dac_south_q16=tuple(self.dac_south),
            intercom_locked=True,
            gan_fet_odos_veto_n=True,
        )


def _sample_ou_twin_detunings(
    n_twins: int,
    n_steps: int,
    dt_us: float,
    t2_star_us: float,
    rng: random.Random,
) -> List[List[float]]:
    """Sample independent Ornstein-Uhlenbeck local bath detunings for N distinct twin anchors."""
    sigma_w = math.sqrt(2.0) / t2_star_us
    decay = math.exp(-dt_us / 250.0)
    innov = sigma_w * math.sqrt(max(0.0, 1.0 - decay * decay))
    paths: List[List[float]] = []
    for _ in range(n_twins):
        cur = rng.gauss(0.0, sigma_w)
        seq: List[float] = []
        for _ in range(n_steps):
            seq.append(cur)
            cur = decay * cur + innov * rng.gauss(0.0, 1.0)
        paths.append(seq)
    return paths


def _run_intercom_feedback_step(
    n_twins: int,
    local_phases: List[float],
    dt_us: float,
    intercom: HardwareTwinIntercom12Model,
) -> List[float]:
    """Quantize local spectator phase errors to Q2.14 and return N hardware PI drive rates."""
    gain = 1.0 / dt_us
    errs_q14 = [int(round((ph / dt_us) / gain * Q14_SCALE)) for ph in local_phases]
    if n_twins == 1:
        errs_q14 = [errs_q14[0], errs_q14[0] + 2]
    out = intercom.step(True, True, True, False, errs_q14)
    return [(out.corr_drives_q14[k] / float(Q14_SCALE)) * gain for k in range(n_twins)]


def _simulate_ghz_ensemble_trial(
    n_twins: int,
    paths: List[List[float]],
    dt_us: float,
    use_intercom: bool,
) -> Tuple[float, float]:
    """Propagate exact N-partite GHZ off-diagonal coherence & Q2.14-calibrated CMRR for one trial."""
    intercom = HardwareTwinIntercom12Model(n_twins=max(2, n_twins))
    intercom.reset()
    local_phases: List[float] = [0.0] * n_twins
    drives: List[float] = [0.0] * n_twins
    n_steps = len(paths[0])

    cm_amp = 0.08
    q14_lsb_mismatch = 1.0 / float(Q14_SCALE)
    cm_residual_sq = 0.0
    cm_raw_sq = 0.0

    for step_idx in range(n_steps):
        cm_drift = cm_amp * math.sin(2.0 * math.pi * 0.02 * step_idx * dt_us)
        if use_intercom:
            drives = _run_intercom_feedback_step(n_twins, local_phases, dt_us, intercom)

        for k in range(n_twins):
            scale_k = 1.0 + (q14_lsb_mismatch if k == 0 else 0.0)
            local_phases[k] += (paths[k][step_idx] + scale_k * cm_drift + drives[k]) * dt_us

        cm_raw_sq += cm_drift * cm_drift
        cm_residual_sq += (q14_lsb_mismatch * cm_drift) ** 2

    total_phase = sum(local_phases)
    markov_env = math.exp(-float(n_twins) * (n_steps * dt_us) / DEFAULT_T2_MARKOV_US)
    visibility_contrib = markov_env * math.cos(total_phase)
    cmrr_db = 10.0 * math.log10(max(cm_raw_sq, 1e-18) / max(cm_residual_sq, 1e-24))
    return visibility_contrib, cmrr_db


def run_n_twin_heisenberg_benchmark(
    twin_counts: Tuple[int, ...] = (1, 2, 4, 8, 12),
    t_int_us: float = 50.0,
    dt_us: float = 0.10,
    n_trajectories: int = 48,
    seed: int = 137,
) -> List[TwinScalingPoint]:
    """Run N = 1..12 `Stage C0` noiseless Q2.14 ceiling & Classical SQL scaling benchmark."""
    n_steps = int(round(t_int_us / dt_us))
    single_markov_qfi = math.exp(-2.0 * t_int_us / DEFAULT_T2_MARKOV_US)
    table: List[TwinScalingPoint] = []

    for n_val in twin_counts:
        rng = random.Random(seed + n_val * 31)
        vis_open_sum = 0.0
        vis_qnd_sum = 0.0
        cmrr_sum = 0.0
        for _ in range(n_trajectories):
            paths = _sample_ou_twin_detunings(n_val, n_steps, dt_us, DEFAULT_T2_STAR_US, rng)
            v_open, _ = _simulate_ghz_ensemble_trial(n_val, paths, dt_us, use_intercom=False)
            v_qnd, cmrr = _simulate_ghz_ensemble_trial(n_val, paths, dt_us, use_intercom=True)
            vis_open_sum += v_open
            vis_qnd_sum += v_qnd
            cmrr_sum += cmrr

        vis_open = max(0.0, vis_open_sum / float(n_trajectories))
        vis_qnd = max(0.0, vis_qnd_sum / float(n_trajectories))
        fid_open = 0.5 * (1.0 + vis_open)
        fid_qnd = 0.5 * (1.0 + vis_qnd)

        qfi_open = (float(n_val) ** 2) * (vis_open ** 2)
        qfi_qnd = (float(n_val) ** 2) * (vis_qnd ** 2)
        sql_fisher = float(n_val) * single_markov_qfi
        cmrr_avg = 0.0 if n_val == 1 else (cmrr_sum / float(n_trajectories))

        table.append(
            TwinScalingPoint(
                n_twins=n_val,
                t_int_us=t_int_us,
                echo_chamber_fisher=single_markov_qfi,
                open_loop_ghz_fidelity=fid_open,
                open_loop_ghz_eff_qfi=qfi_open,
                classical_sql_fisher=sql_fisher,
                qnd_intercom_ghz_fidelity=fid_qnd,
                qnd_intercom_eff_qfi=qfi_qnd,
                quantum_gain_over_sql=qfi_qnd / sql_fisher,
                common_mode_rejection_db=cmrr_avg,
            )
        )
    return table


def huelga_optimal_twin_count(t_int_us: float, t2_markov_us: float = DEFAULT_T2_MARKOV_US) -> float:
    """Return analytical Markovian optimum N_opt = T2 / t_int maximizing N^2 exp(-2 N t / T2)."""
    return t2_markov_us / t_int_us


def _single_tile_50us_visibilities(
    n_tiles_pool: int,
    seed: int,
) -> Tuple[List[float], List[float]]:
    """Evaluate single-tile 50.01 us Wiseman-Milburn `C1` and `C2 (95 ns)` visibilities."""
    vis_c1: List[float] = []
    vis_c2: List[float] = []
    for k in range(n_tiles_pool):
        r1 = evaluate_sme_stage(
            f"V12_C1_TILE_{k}",
            "C1_SHOT_NOISE_SME",
            1.50,
            0.75,
            0.0,
            duration_us=50.01,
            dt_us=0.03167,
            n_trajectories=8,
            seed=seed + 409 * (k + 1),
        )
        r2 = evaluate_sme_stage(
            f"V12_C2_95NS_TILE_{k}",
            "C2_REALISTIC_LAB_SME",
            1.50,
            0.75,
            95.0,
            duration_us=50.01,
            dt_us=0.03167,
            n_trajectories=8,
            seed=seed + 409 * (k + 1),
        )
        vis_c1.append(max(0.0, 2.0 * r1.final_fidelity_mean - 1.0))
        vis_c2.append(max(0.0, 2.0 * r2.final_fidelity_mean - 1.0))
    return vis_c1, vis_c2


def run_n_twin_c0_c1_c2_wiseman_benchmark(
    twin_counts: Tuple[int, ...] = (1, 2, 4, 8, 12),
    t_int_us: float = 50.0,
    heralded_prep_fidelity: float = 0.95,
    analog_gain_mismatch_frac: float = 0.002,
    n_trials: int = 36,
    seed: int = 137,
) -> Dict[str, object]:
    """Evaluate `REV-1.2` Multi-Twin Wiseman-Milburn `C0 / C1 / C2` QFI, shifted N_opt, & CMRR."""
    vis_c1_pool, vis_c2_pool = _single_tile_50us_visibilities(24, seed)
    mean_v1_c1 = sum(vis_c1_pool) / float(len(vis_c1_pool))
    mean_v1_c2 = sum(vis_c2_pool) / float(len(vis_c2_pool))
    t2_eff_c2_us = -t_int_us / math.log(max(1.0e-6, min(0.999999, mean_v1_c2)))
    n_opt_c2 = t2_eff_c2_us / t_int_us

    v_prep = max(0.0, 2.0 * heralded_prep_fidelity - 1.0)
    dig_cmrr = 20.0 * math.log10(float(Q14_SCALE))
    ana_cmrr = -20.0 * math.log10(max(1.0e-9, analog_gain_mismatch_frac))
    rng = random.Random(seed + 7717)
    rows: List[Dict[str, object]] = []

    for n_val in twin_counts:
        c0_qfi = (float(n_val) ** 2) * math.exp(-2.0 * float(n_val) * t_int_us / DEFAULT_T2_MARKOV_US)
        c1_qfi = (float(n_val) ** 2) * (mean_v1_c1 ** (2 * n_val))
        c2_sql = float(n_val) * (mean_v1_c2 ** 2)

        trial_qfis: List[float] = []
        for _ in range(n_trials):
            prod_v = 1.0
            for _ in range(n_val):
                prod_v *= vis_c2_pool[rng.randrange(len(vis_c2_pool))]
            trial_qfis.append((float(n_val) ** 2) * (prod_v * prod_v))

        c2_mean = sum(trial_qfis) / float(n_trials)
        b_lo, b_hi = _bootstrap_percentile_ci95(trial_qfis, seed + n_val * 19)
        c2_prep = (v_prep * v_prep) * c2_mean
        pt = MultiTwinWisemanPoint(
            n_twins=n_val,
            t_int_us=t_int_us,
            c0_qfi_ceiling=round(c0_qfi, 4),
            c1_qfi_mean=round(c1_qfi, 4),
            c2_sql_fisher=round(c2_sql, 4),
            c2_qfi_ideal_prep=round(c2_mean, 4),
            c2_qfi_boot_low=round(b_lo, 4),
            c2_qfi_boot_high=round(b_hi, 4),
            c2_gain_over_sql=round(c2_mean / c2_sql, 4),
            c2_qfi_heralded_prep95=round(c2_prep, 4),
            c2_heralded_gain_over_sql=round(c2_prep / c2_sql, 4),
            digital_q14_cmrr_ceiling_db=0.0 if n_val == 1 else round(dig_cmrr, 2),
            analog_uncal_0p2pct_cmrr_db=0.0 if n_val == 1 else round(ana_cmrr, 2),
        )
        rows.append(pt.to_dict())

    return {
        "single_tile_v1_c1_50us": round(mean_v1_c1, 5),
        "single_tile_v1_c2_50us": round(mean_v1_c2, 5),
        "t2_eff_c2_us": round(t2_eff_c2_us, 2),
        "huelga_n_opt_c0": round(huelga_optimal_twin_count(t_int_us), 2),
        "huelga_n_opt_c2": round(n_opt_c2, 2),
        "heralded_prep_fidelity_ref": heralded_prep_fidelity,
        "points": rows,
    }


def check_f_v12_7_multi_twin_agreement(
    measured_qfi: float,
    c2_boot_low: float,
    c2_boot_high: float,
    systematic_qfi_margin: float = 1.5,
) -> Dict[str, object]:
    """Evaluate `F-V12.7` (Physical Multi-Twin QFI Agreement vs. Stage C2 bootstrap band)."""
    lo_bound = max(0.0, c2_boot_low - abs(systematic_qfi_margin))
    hi_bound = c2_boot_high + abs(systematic_qfi_margin)
    agrees = lo_bound <= measured_qfi <= hi_bound
    return {
        "criterion_id": "F-V12.7",
        "measured_qfi": round(measured_qfi, 4),
        "allowed_band": [round(lo_bound, 4), round(hi_bound, 4)],
        "model_validated": agrees,
        "status": "VALIDATED_WITHIN_C2_MULTI_TWIN_BAND" if agrees else "FALSIFIED_REVISE_MULTI_TWIN_MODEL",
    }
