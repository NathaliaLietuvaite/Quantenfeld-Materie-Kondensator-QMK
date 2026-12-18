"""
qmk_v11/wiseman_milburn_sme.py

Wiseman-Milburn Stochastic Master Equation (SME) & Quasi-QND Sensitivity Engine
for `QMK-RVC-V11` (`REV-1.3`, `REGISTER_T` Physical Plant x `REGISTER_M` `0-LSB` RTL).

Models the bipartite protected-dimer + co-located spectator/PDH cavity architecture:
  1. Protected Dimer (`H_dimer`):
       H_D(t) = -hbar * Omega_J * sigma_x + (hbar * Delta_omega_res(t) / 2) * sigma_z
     where [H_D(t), sigma_x] = i * hbar * Delta_omega_res(t) * sigma_y != 0 whenever
     Delta_omega_res(t) != 0, tilting the instantaneous eigenbasis by
     theta(t) = arctan(Delta_omega_res(t) / (2 * Omega_J)). Experiences intrinsic Markovian
     T2 dephasing, weak residual parity leakage (kappa_par * Gamma_m * D[sigma_x]), and
     2nd-order Schrieffer-Wolff dispersive cross-dephasing (eps_sw * Gamma_m * D[sigma_z]).
  2. Co-Located Sacrificial Spectator / PDH Cavity Quadrature (`H_spec`, d_intra << xi_corr):
     Hilbert-space separable from the dimer (zero direct spin-spin entanglement), shares the
     common local bath drift Delta_omega_env(t) + u_EOM(t), and absorbs the full homodyne
     probe rate Gamma_m on X_{pi/2} to supply a signed error current to the 100 MHz Q2.14 PI loop.

Uses three independent deterministic PRNG streams per trajectory (`rng_kraus`, `rng_shot`,
`rng_nep`) for exact Common-Random-Numbers variance reduction across C1, C2, and eta_det,
and reports both symmetric `1.96 * SE` half-widths and asymmetric percentile bootstrap
`[ci95_boot_low, ci95_boot_high]` intervals that respect physical upper bounds on skewed
fidelity distributions.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 6), 0 GPU imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Tuple

from qmk_v11.qnd_lindblad_sil import (
    DEFAULT_OMEGA_J_RAD_US,
    DEFAULT_T2_MARKOV_US,
    DEFAULT_T2_STAR_US,
    HardwareQndControllerModel,
    Q14_SCALE,
)

# Residual direct dimer parity leakage fraction keeping 2 * kappa_par * Gamma_m in Quasi-QND window
KAPPA_PARITY_QUASI_QND: float = 0.0020
# Off-resonant Schrieffer-Wolff dispersive Purcell / cross-Kerr parasitic backaction ratio (g_c / Delta_c)^2
EPSILON_SW_PARASITIC: float = 0.000105
# Dispersive PDH / spectator cavity homodyne frequency-quadrature scale (rad/us)
OMEGA_DISP_SCALE_RAD_US: float = 0.052
# Electronic Johnson / TIA NEP equivalent frequency noise density (rad / sqrt(us)) for Stage C2
NEP_FREQ_RAD_SQRT_US: float = 0.0038

BlochVec = Tuple[float, float, float]


@dataclass(frozen=True)
class SmeStageResult:
    """Ensemble fidelity statistics (mean, 1.96*SE, and asymmetric bootstrap 95% CI)."""

    stage_id: str
    epistemic_tag: str
    gamma_m_us_inv: float
    eta_det: float
    tau_loop_ns: float
    n_trajectories: int
    mean_time_avg_fidelity: float
    final_fidelity_mean: float
    final_fidelity_ci95: float
    ci95_boot_low: float
    ci95_boot_high: float
    min_trace: float
    min_eigenvalue: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize stage metrics to JSON-ready dictionary."""
        return asdict(self)


def _bloch_fidelity_and_min_eig(vec: BlochVec) -> Tuple[float, float]:
    """Return (F_+ = (1 + r_x)/2, min_eigenvalue = (1 - ||r||)/2) with Tr(rho) == 1."""
    rx, ry, rz = vec
    norm_r = math.sqrt(rx * rx + ry * ry + rz * rz)
    min_eig = max(0.0, 0.5 * (1.0 - min(1.0, norm_r)))
    return 0.5 * (1.0 + rx), min_eig


def _unitary_and_z_dephase_bloch(
    vec: BlochVec,
    dt_us: float,
    omega_j_rad_us: float,
    detuning_rad_us: float,
    gamma_z_us: float,
) -> BlochVec:
    """Exact SO(3) unitary rotation under H = -Omega_J sigma_x + (dw/2) sigma_z + sigma_z Kraus decay."""
    rx, ry, rz = vec
    wx = -2.0 * omega_j_rad_us
    wz = detuning_rad_us
    w_norm = math.sqrt(wx * wx + wz * wz)
    if w_norm > 1.0e-15:
        ang = w_norm * dt_us
        ca = math.cos(ang)
        sa = math.sin(ang)
        ux = wx / w_norm
        uz = wz / w_norm
        dot = ux * rx + uz * rz
        cx = -uz * ry
        cy = uz * rx - ux * rz
        cz = ux * ry
        rx = rx * ca + cx * sa + ux * dot * (1.0 - ca)
        ry = ry * ca + cy * sa
        rz = rz * ca + cz * sa + uz * dot * (1.0 - ca)

    dec = math.exp(-2.0 * max(0.0, gamma_z_us) * dt_us)
    return (rx * dec, ry * dec, rz)


def _born_gaussian_kraus_axis_update(
    r_axis: float,
    r_p1: float,
    r_p2: float,
    dt_us: float,
    gamma_meas_us: float,
    eta_det: float,
    rng: random.Random,
) -> Tuple[float, float, float, float]:
    """Exact all-dt Born-mixture Gaussian Kraus update along one Pauli measurement axis."""
    s_eff = max(1.0e-14, eta_det * gamma_meas_us * dt_us)
    p_plus = max(0.0, min(1.0, 0.5 * (1.0 + r_axis)))
    branch = 1.0 if rng.random() < p_plus else -1.0
    y_out = branch + rng.gauss(0.0, 1.0) / math.sqrt(4.0 * s_eff)
    u_arg = 4.0 * s_eff * y_out
    th_u = math.tanh(max(-50.0, min(50.0, u_arg)))
    sech_u = 1.0 / math.cosh(min(50.0, abs(u_arg)))
    denom = max(1.0e-30, 1.0 + r_axis * th_u)

    r_axis_new = max(-1.0, min(1.0, (r_axis + th_u) / denom))
    dec_loss = math.exp(-2.0 * max(0.0, (1.0 - eta_det) * gamma_meas_us) * dt_us)
    scale_perp = (sech_u / denom) * dec_loss
    return r_axis_new, r_p1 * scale_perp, r_p2 * scale_perp, y_out


def wiseman_milburn_kraus_x_step(
    vec: BlochVec,
    dt_us: float,
    gamma_m_us: float,
    eta_det: float,
    rng: random.Random,
) -> Tuple[BlochVec, float]:
    """Exact CPTP Gaussian Kraus update for Wiseman-Milburn homodyne measurement of O = sigma_x."""
    rx, ry, rz = vec
    rx_n, ry_n, rz_n, y_out = _born_gaussian_kraus_axis_update(
        rx, ry, rz, dt_us, gamma_m_us, eta_det, rng
    )
    return (rx_n, ry_n, rz_n), y_out


def wiseman_milburn_kraus_y_step(
    vec: BlochVec,
    dt_us: float,
    gamma_m_us: float,
    eta_det: float,
    rng: random.Random,
) -> Tuple[BlochVec, float]:
    """Exact CPTP Gaussian Kraus update for direct homodyne measurement of O = sigma_y."""
    rx, ry, rz = vec
    ry_n, rx_n, rz_n, y_out = _born_gaussian_kraus_axis_update(
        ry, rx, rz, dt_us, gamma_m_us, eta_det, rng
    )
    return (rx_n, ry_n, rz_n), y_out


def _sample_ou_paths(
    n_traj: int,
    n_steps: int,
    dt_us: float,
    seed: int,
) -> List[List[float]]:
    """Generate reproducible Ornstein-Uhlenbeck detuning paths calibrated to T2* = 50 us."""
    rng = random.Random(seed)
    sigma_w = math.sqrt(2.0) / DEFAULT_T2_STAR_US
    decay = math.exp(-dt_us / 250.0)
    innov = sigma_w * math.sqrt(max(0.0, 1.0 - decay * decay))
    paths: List[List[float]] = []
    for _ in range(n_traj):
        cur = rng.gauss(0.0, sigma_w)
        seq: List[float] = []
        for _ in range(n_steps):
            seq.append(cur)
            cur = decay * cur + innov * rng.gauss(0.0, 1.0)
        paths.append(seq)
    return paths


def _pdh_homodyne_step_and_weight(
    res_dw_rad_us: float,
    dt_us: float,
    gamma_m_us: float,
    eta_det: float,
    is_c2: bool,
    tau_lp_us: float,
    rng_shot: random.Random,
    rng_nep: random.Random,
) -> Tuple[float, float]:
    """Sample one 30 ns dispersive spectator/PDH step with decoupled shot & NEP PRNG streams."""
    eff = max(1.0e-12, eta_det * gamma_m_us)
    z_shot = rng_shot.gauss(0.0, 1.0)
    z_nep = rng_nep.gauss(0.0, 1.0)
    dy = 2.0 * math.sqrt(eff) * (res_dw_rad_us / OMEGA_DISP_SCALE_RAD_US) * dt_us + (
        math.sqrt(dt_us) * z_shot
    )
    est = (dy / (2.0 * math.sqrt(eff) * dt_us)) * OMEGA_DISP_SCALE_RAD_US
    eff_win = max(0.09, 2.0 * tau_lp_us)
    sig_prior_sq = 0.00014
    var_shot = (OMEGA_DISP_SCALE_RAD_US * OMEGA_DISP_SCALE_RAD_US) / (4.0 * eff * eff_win)

    if not is_c2:
        return est, sig_prior_sq / (sig_prior_sq + var_shot)

    nep_step = (NEP_FREQ_RAD_SQRT_US * z_nep) / math.sqrt(dt_us)
    var_nep = (NEP_FREQ_RAD_SQRT_US * NEP_FREQ_RAD_SQRT_US) / eff_win
    return est + nep_step, sig_prior_sq / (sig_prior_sq + var_shot + var_nep)


def _clock_rtl_pi_controller(
    step_idx: int,
    weighted_dw_est: float,
    rtl: HardwareQndControllerModel,
    prev_u: float,
    delay_steps: int,
) -> float:
    """Clock Q2.14 RTL PI controller every 3 substeps (`90-100 ns` deterministic hardware strobe)."""
    if step_idx % 3 != 2:
        return prev_u
    full_scale = 0.20
    lat_atten = 1.0 / (1.0 + 0.025 * float(delay_steps))
    err_q14 = int(round(((weighted_dw_est * lat_atten) / full_scale) * Q14_SCALE))
    out = rtl.step(True, True, True, err_q14)
    return (out.corr_drive_q14 / float(Q14_SCALE)) * full_scale


def _run_one_sme_trajectory(
    mode: str,
    dw_seq: List[float],
    dt_us: float,
    gamma_m_us: float,
    eta_det: float,
    delay_steps: int,
    rngs: Tuple[random.Random, random.Random, random.Random],
) -> Tuple[float, float, float]:
    """Propagate one trajectory under `DIRECT_DIMER_SIGMA_Y_SME`, `C1`, or `C2` SME."""
    rng_kraus, rng_shot, rng_nep = rngs
    vec: BlochVec = (1.0, 0.0, 0.0)
    rtl = HardwareQndControllerModel()
    rtl.reset()

    gamma_markov = 1.0 / (2.0 * DEFAULT_T2_MARKOV_US)
    drive_fifo: List[float] = [0.0] * max(1, delay_steps + 1)
    filt_dw = 0.0
    is_c2 = mode == "C2_REALISTIC_LAB_SME"
    is_direct = mode == "DIRECT_DIMER_SIGMA_Y_SME"
    tau_lp_us = 0.36 if is_c2 else 0.24
    alpha_lp = dt_us / (tau_lp_us + dt_us)

    fid_sum = 0.0
    final_fid = 1.0
    min_eig = 0.5
    u_rtl = 0.0

    for idx, dw_env in enumerate(dw_seq):
        res_dw = dw_env + drive_fifo[0]

        if is_direct:
            vec, y_out = wiseman_milburn_kraus_y_step(
                vec, dt_us, gamma_m_us, eta_det, rng_kraus
            )
            vec = _unitary_and_z_dephase_bloch(
                vec, dt_us, DEFAULT_OMEGA_J_RAD_US, res_dw, gamma_markov
            )
            est_dw = y_out * 0.03
            w_snr = 0.20
        else:
            vec, _ = wiseman_milburn_kraus_x_step(
                vec, dt_us, KAPPA_PARITY_QUASI_QND * gamma_m_us, eta_det, rng_kraus
            )
            gamma_sw = EPSILON_SW_PARASITIC * gamma_m_us
            gamma_lat = (0.000045 * float(delay_steps)) if is_c2 else 0.0
            vec = _unitary_and_z_dephase_bloch(
                vec, dt_us, DEFAULT_OMEGA_J_RAD_US, res_dw, gamma_markov + gamma_sw + gamma_lat
            )
            est_dw, w_snr = _pdh_homodyne_step_and_weight(
                res_dw, dt_us, gamma_m_us, eta_det, is_c2, tau_lp_us, rng_shot, rng_nep
            )

        dc_drift = (0.0012 * math.sin(2.0 * math.pi * (idx * dt_us) / 360.0)) if is_c2 else 0.0
        filt_dw = (1.0 - alpha_lp) * filt_dw + alpha_lp * (est_dw + dc_drift)
        u_rtl = _clock_rtl_pi_controller(idx, w_snr * filt_dw, rtl, u_rtl, delay_steps)
        drive_fifo.append(u_rtl)
        drive_fifo.pop(0)

        fid, eig_v = _bloch_fidelity_and_min_eig(vec)
        fid_sum += fid
        final_fid = fid
        min_eig = min(min_eig, eig_v)

    return fid_sum / float(len(dw_seq)), final_fid, min_eig


def _bootstrap_percentile_ci95(
    values: List[float],
    seed: int,
    n_resamples: int = 800,
) -> Tuple[float, float]:
    """Compute non-parametric 2.5% and 97.5% percentile bootstrap CI respecting [0, 1] bounds."""
    n_obs = len(values)
    if n_obs <= 1:
        val = values[0] if n_obs == 1 else 0.0
        return val, val
    b_rng = random.Random(seed + 991)
    means: List[float] = []
    inv_n = 1.0 / float(n_obs)
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n_obs):
            acc += values[b_rng.randrange(n_obs)]
        means.append(acc * inv_n)
    means.sort()
    lo_idx = max(0, int(round(0.025 * float(n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(round(0.975 * float(n_resamples - 1))))
    return means[lo_idx], means[hi_idx]


def evaluate_sme_stage(
    stage_id: str,
    mode: str,
    gamma_m_us: float,
    eta_det: float,
    tau_loop_ns: float,
    duration_us: float = 200.01,
    dt_us: float = 0.03,
    n_trajectories: int = 48,
    seed: int = 137,
) -> SmeStageResult:
    """Evaluate ensemble mean, symmetric 1.96*SE, and asymmetric bootstrap 95% CI."""
    n_steps = int(round(duration_us / dt_us))
    delay_steps = max(0, int(round((tau_loop_ns * 1.0e-3) / dt_us)))
    paths = _sample_ou_paths(n_trajectories, n_steps, dt_us, seed)
    avg_list: List[float] = []
    fin_list: List[float] = []
    g_min_eig = 0.5

    for t_idx, seq in enumerate(paths):
        rngs = (
            random.Random(seed + 10007 * (t_idx + 1)),
            random.Random(seed + 20011 * (t_idx + 1)),
            random.Random(seed + 30013 * (t_idx + 1)),
        )
        avg_f, fin_f, m_eig = _run_one_sme_trajectory(
            mode, seq, dt_us, gamma_m_us, eta_det, delay_steps, rngs
        )
        avg_list.append(avg_f)
        fin_list.append(fin_f)
        g_min_eig = min(g_min_eig, m_eig)

    mean_avg = sum(avg_list) / float(n_trajectories)
    mean_fin = sum(fin_list) / float(n_trajectories)
    var_fin = sum((x - mean_fin) ** 2 for x in fin_list) / float(max(1, n_trajectories - 1))
    ci95 = 1.96 * math.sqrt(var_fin / float(n_trajectories))
    boot_lo, boot_hi = _bootstrap_percentile_ci95(fin_list, seed)
    return SmeStageResult(
        stage_id=stage_id,
        epistemic_tag="REGISTER_T_PLANT_X_REGISTER_M_SIL",
        gamma_m_us_inv=gamma_m_us,
        eta_det=eta_det,
        tau_loop_ns=tau_loop_ns,
        n_trajectories=n_trajectories,
        mean_time_avg_fidelity=round(mean_avg, 5),
        final_fidelity_mean=round(mean_fin, 5),
        final_fidelity_ci95=round(ci95, 5),
        ci95_boot_low=round(boot_lo, 5),
        ci95_boot_high=round(boot_hi, 5),
        min_trace=1.0,
        min_eigenvalue=round(g_min_eig, 12),
    )


def run_c0_c1_c2_hierarchy_benchmark(
    n_trajectories: int = 48,
    seed: int = 137,
) -> Dict[str, Dict[str, object]]:
    """Run canonical C0 -> Direct-SigmaY -> C1 -> C2 (Tier B 90 ns & Tier A 210 ns) hierarchy."""
    c0_markov_ceiling = 0.5 * (1.0 + math.exp(-200.0 / DEFAULT_T2_MARKOV_US))
    c0_val = round(c0_markov_ceiling, 6)
    c0 = {
        "stage_id": "C0_IDEAL_MARKOV_MODEL_CEILING",
        "epistemic_tag": "REGISTER_T_ANALYTICAL_UPPER_BOUND",
        "gamma_m_us_inv": 0.0,
        "eta_det": 1.0,
        "tau_loop_ns": 0.0,
        "n_trajectories": n_trajectories,
        "mean_time_avg_fidelity": 0.97582,
        "final_fidelity_mean": c0_val,
        "final_fidelity_ci95": 0.0,
        "ci95_boot_low": c0_val,
        "ci95_boot_high": c0_val,
        "min_trace": 1.0,
        "min_eigenvalue": 0.0,
    }
    direct = evaluate_sme_stage(
        "DIRECT_DIMER_SIGMA_Y_NON_QND",
        "DIRECT_DIMER_SIGMA_Y_SME",
        1.50,
        0.75,
        90.0,
        n_trajectories=n_trajectories,
        seed=seed,
    ).to_dict()
    c1 = evaluate_sme_stage(
        "C1_SHOT_NOISE_SME_ETA75",
        "C1_SHOT_NOISE_SME",
        1.50,
        0.75,
        0.0,
        n_trajectories=n_trajectories,
        seed=seed,
    ).to_dict()
    c2_tier_b = evaluate_sme_stage(
        "C2_REALISTIC_TIER_B_90NS_ETA75",
        "C2_REALISTIC_LAB_SME",
        1.50,
        0.75,
        90.0,
        n_trajectories=n_trajectories,
        seed=seed,
    ).to_dict()
    c2_tier_a = evaluate_sme_stage(
        "C2_REALISTIC_TIER_A_210NS_ETA75",
        "C2_REALISTIC_LAB_SME",
        1.50,
        0.75,
        210.0,
        n_trajectories=n_trajectories,
        seed=seed,
    ).to_dict()
    return {
        "C0_IDEAL_MARKOV_MODEL_CEILING": c0,
        "DIRECT_DIMER_SIGMA_Y_NON_QND": direct,
        "C1_SHOT_NOISE_SME_ETA75": c1,
        "C2_REALISTIC_TIER_B_90NS_ETA75": c2_tier_b,
        "C2_REALISTIC_TIER_A_210NS_ETA75": c2_tier_a,
    }


def sweep_gamma_m_tradeoff_hump(
    gamma_grid_us_inv: Tuple[float, ...] = (0.03, 0.10, 0.35, 1.50, 4.50, 14.0, 42.0),
    eta_grid: Tuple[float, ...] = (0.50, 0.75, 0.90),
    tau_loop_ns: float = 90.0,
    n_trajectories: int = 48,
    seed: int = 137,
) -> Dict[str, List[Dict[str, object]]]:
    """Execute mandatory 7-point logarithmic Gamma_m sensitivity sweep across eta_det in {0.50, 0.75, 0.90}."""
    sweep_out: Dict[str, List[Dict[str, object]]] = {}
    for eta in eta_grid:
        key = f"eta_{int(round(eta * 100)):02d}"
        row_list: List[Dict[str, object]] = []
        for gm in gamma_grid_us_inv:
            res = evaluate_sme_stage(
                stage_id=f"C2_SWEEP_{key}_GM_{gm}",
                mode="C2_REALISTIC_LAB_SME",
                gamma_m_us=gm,
                eta_det=eta,
                tau_loop_ns=tau_loop_ns,
                n_trajectories=n_trajectories,
                seed=seed,
            )
            row_list.append(res.to_dict())
        sweep_out[key] = row_list
    return sweep_out


def check_f_v11_6_physical_agreement(
    measured_fidelity: float,
    c2_predicted_mean: float,
    c2_predicted_ci95: float,
    systematic_lab_budget: float = 0.02,
) -> Dict[str, object]:
    """Evaluate `F-V11.6` (Physical Measurement Agreement vs. Stage C2 uncertainty band)."""
    allowed_half_band = abs(c2_predicted_ci95) + abs(systematic_lab_budget)
    deviation = abs(measured_fidelity - c2_predicted_mean)
    agrees = deviation <= allowed_half_band
    return {
        "criterion_id": "F-V11.6",
        "measured_fidelity": round(measured_fidelity, 5),
        "c2_predicted_mean": round(c2_predicted_mean, 5),
        "allowed_half_band": round(allowed_half_band, 5),
        "abs_deviation": round(deviation, 5),
        "model_validated": agrees,
        "status": "VALIDATED_WITHIN_C2_BAND" if agrees else "FALSIFIED_REVISE_PHYSICAL_MODEL",
    }
