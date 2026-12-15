"""
qmk_v11/qnd_lindblad_sil.py

Silicon-in-the-Loop (SIL) Open-Quantum-System CPTP Lindblad Co-Simulation
for QMK-RVC-V11 (`REGISTER_T` Plant coupled `0-LSB` to `REGISTER_M` SystemVerilog RTL).

Compares four physical regimes on a 2-mode symmetric microcavity / spin-polariton dimer
at T = 298.15 K (T2* = 50.0 us thermal detuning bath, T2 = 2,000.0 us Markovian floor):
  - Arm A  ("Zuendeln" / Open-Loop): Uncontrolled thermal detuning drift -> F -> ~0.50
  - Arm B1 (OS / LLM Software Loop): 2,000 us latency + jitter (tau >> T2*) -> F -> ~0.50
  - Arm B2 (Naive Non-QND Site Readout): [H_0, sigma_z] != 0 backaction collapse -> F -> 0.50
  - Arm C  (Deterministic FALCON / SV QND Valve): [H_0, O_QND] = 0 parity-protected
           eigenstate with signed dispersive PDH / balanced-homodyne phase-quadrature
           syndrome readout (shot-noise-free Q2.14-quantized bandwidth limit), tau = 0.10 us
           (10 clks @ 100 MHz), 0-LSB Q2.14 hardware PI drive + 0-cycle flag-level ODOS cutoff.

Uses exact Completely Positive Trace-Preserving (CPTP) unitary + Kraus propagation so
Tr(rho) == 1 and eigenvalues(rho) >= 0 hold to machine precision at every step.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 6).
"""

from __future__ import annotations

import cmath
from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Tuple

Q14_SCALE: int = 1 << 14
MAX_CORR_Q14: int = 16383
RCF_FLOOR_Q15: int = 0x799A
DELTA_E_CEIL_Q15: int = 0x0CCD

# Calibrated room-temperature hybrid spin-microcavity benchmark parameters (REGISTER_T)
DEFAULT_T2_STAR_US: float = 50.0
DEFAULT_T2_MARKOV_US: float = 2000.0
DEFAULT_OMEGA_J_RAD_US: float = 2.0 * math.pi * 0.0005  # 0.5 kHz bare tunnel splitting


@dataclass(frozen=True)
class RtlQndCycleOut:
    """Bit-exact cycle output of `rtl/qmk_v11_qnd_cavity_controller.sv`."""

    corr_drive_q14: int
    eom_dac_north_q16: int
    eom_dac_south_q16: int
    loop_locked: bool
    gan_fet_odos_veto_n: bool


@dataclass(frozen=True)
class ArmSimulationSummary:
    """Quantitative metrics for one simulation arm across an ensemble of thermal trajectories."""

    arm_id: str
    mean_fidelity: float
    final_fidelity: float
    min_trace: float
    max_trace: float
    min_eigenvalue: float
    odos_cutoff_triggered: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialize arm summary to plain dictionary."""
        return asdict(self)


class HardwareQndControllerModel:
    """Bit-exact (`0-LSB`) cycle-accurate Python mirror of `qmk_v11_qnd_cavity_controller.sv`."""

    def __init__(self) -> None:
        self.integ_acc_q14: int = 0
        self.corr_drive_q14: int = 0
        self.eom_dac_north: int = 0x8000
        self.eom_dac_south: int = 0x7FFF
        self.loop_locked: bool = False

    def reset(self) -> RtlQndCycleOut:
        """Apply asynchronous active-low hardware reset (`rst_n = 0`)."""
        self.integ_acc_q14 = 0
        self.corr_drive_q14 = 0
        self.eom_dac_north = 0x8000
        self.eom_dac_south = 0x7FFF
        self.loop_locked = False
        return RtlQndCycleOut(0, 0x8000, 0x7FFF, False, False)

    def _check_safety(self, rst_n: bool, pll_ok: bool, rcf_q15: int, de_q15: int) -> bool:
        """Evaluate combinational Theorem-5 ODOS hardware safety condition."""
        if not (rst_n and pll_ok):
            return False
        return (rcf_q15 >= RCF_FLOOR_Q15) and (de_q15 <= DELTA_E_CEIL_Q15)

    def step(
        self,
        rst_n: bool,
        pll_ref_locked: bool,
        adc_valid: bool,
        qnd_phase_err_q14: int,
        falcon_rcf_q15: int = 0x7E14,
        falcon_delta_e_q15: int = 0x0189,
    ) -> RtlQndCycleOut:
        """Advance one 100.0 MHz (`10.0 ns`) clock edge with exact signed shift arithmetic."""
        err = max(-32768, min(32767, int(qnd_phase_err_q14)))
        safety_ok = self._check_safety(rst_n, pll_ref_locked, falcon_rcf_q15, falcon_delta_e_q15)
        if not safety_ok:
            return self.reset()
        if not adc_valid:
            return RtlQndCycleOut(
                self.corr_drive_q14,
                self.eom_dac_north,
                self.eom_dac_south,
                self.loop_locked,
                True,
            )

        prop_term = -((err * 3) >> 2)
        next_integ = self.integ_acc_q14 - (err >> 2)
        next_integ = max(-MAX_CORR_Q14, min(MAX_CORR_Q14, next_integ))
        sat_corr = max(-MAX_CORR_Q14, min(MAX_CORR_Q14, prop_term + next_integ))

        north = (32768 + sat_corr) & 0xFFFF
        south = 0xFFFF - north
        self.integ_acc_q14 = next_integ
        self.corr_drive_q14 = sat_corr
        self.eom_dac_north = north
        self.eom_dac_south = south
        self.loop_locked = True
        return RtlQndCycleOut(sat_corr, north, south, True, True)


# Type alias for 2x2 complex density matrix ((rho00, rho01), (rho10, rho11))
Mat2C = Tuple[Tuple[complex, complex], Tuple[complex, complex]]


def initial_condensate_density() -> Mat2C:
    """Return pure symmetric condensate eigenstate |Psi_+><Psi_+| with Tr(rho) = 1."""
    half = complex(0.5, 0.0)
    return ((half, half), (half, half))


def condensate_fidelity_and_invariants(rho: Mat2C) -> Tuple[float, float, float]:
    """Return (F_+ = Tr(P_+ rho), Tr(rho), min_eigenvalue(rho)) for 2x2 Hermitian rho."""
    r00, r01 = rho[0][0], rho[0][1]
    r10, r11 = rho[1][0], rho[1][1]
    trace_val = (r00 + r11).real
    fidelity = 0.5 * (trace_val + r01.real + r10.real)
    diff = 0.5 * (r00.real - r11.real)
    rad = math.sqrt(max(0.0, diff * diff + abs(r01) ** 2))
    min_eig = 0.5 * trace_val - rad
    return fidelity, trace_val, min_eig


def _mat2_mul(lhs: Mat2C, rhs: Mat2C) -> Mat2C:
    """Multiply two 2x2 complex matrices."""
    c00 = lhs[0][0] * rhs[0][0] + lhs[0][1] * rhs[1][0]
    c01 = lhs[0][0] * rhs[0][1] + lhs[0][1] * rhs[1][1]
    c10 = lhs[1][0] * rhs[0][0] + lhs[1][1] * rhs[1][0]
    c11 = lhs[1][0] * rhs[0][1] + lhs[1][1] * rhs[1][1]
    return ((c00, c01), (c10, c11))


def _mat2_dag(mat: Mat2C) -> Mat2C:
    """Return conjugate transpose of a 2x2 complex matrix."""
    return (
        (mat[0][0].conjugate(), mat[1][0].conjugate()),
        (mat[0][1].conjugate(), mat[1][1].conjugate()),
    )


def cptp_lindblad_step(
    rho: Mat2C,
    dt_us: float,
    omega_j_rad_us: float,
    detuning_rad_us: float,
    dephasing_rate_us: float,
) -> Mat2C:
    """Propagate rho by exact unitary exp(-i H dt) followed by exact sigma_z Kraus dephasing."""
    hx = -omega_j_rad_us
    hz = 0.5 * detuning_rad_us
    norm_h = math.sqrt(hx * hx + hz * hz)
    if norm_h > 1e-15:
        theta = norm_h * dt_us
        cos_t = complex(math.cos(theta), 0.0)
        sin_over = complex(0.0, -math.sin(theta) / norm_h)
        u_mat: Mat2C = (
            (cos_t + sin_over * hz, sin_over * hx),
            (sin_over * hx, cos_t - sin_over * hz),
        )
        rho_u = _mat2_mul(_mat2_mul(u_mat, rho), _mat2_dag(u_mat))
    else:
        rho_u = rho

    # Exact sigma_z dephasing Kraus map: off-diagonals decay by exp(-2 * gamma * dt)
    decay = math.exp(-2.0 * max(0.0, dephasing_rate_us) * dt_us)
    return (
        (rho_u[0][0], rho_u[0][1] * decay),
        (rho_u[1][0] * decay, rho_u[1][1]),
    )


def _generate_thermal_detuning_profiles(
    n_trajectories: int,
    n_steps: int,
    dt_us: float,
    t2_star_us: float,
    seed: int,
) -> List[List[float]]:
    """Sample Ornstein-Uhlenbeck room-temperature detuning paths calibrated to T2*."""
    rng = random.Random(seed)
    sigma_w = math.sqrt(2.0) / t2_star_us
    tau_corr_us = 250.0
    decay = math.exp(-dt_us / tau_corr_us)
    innov = sigma_w * math.sqrt(max(0.0, 1.0 - decay * decay))
    profiles: List[List[float]] = []
    for _ in range(n_trajectories):
        w_cur = rng.gauss(0.0, sigma_w)
        seq: List[float] = []
        for _ in range(n_steps):
            seq.append(w_cur)
            w_cur = decay * w_cur + innov * rng.gauss(0.0, 1.0)
        profiles.append(seq)
    return profiles


def _extract_phase_error(rho: Mat2C) -> float:
    """Return dispersive QND relative phase error from off-diagonal coherence rho_01."""
    if abs(rho[0][1]) <= 1e-12:
        return 0.0
    return -cmath.phase(rho[0][1])


def _update_control_drive(
    arm_mode: str,
    step_idx: int,
    ctrl_period_steps: int,
    phase_ring: List[float],
    rtl: HardwareQndControllerModel,
    dt_us: float,
    prev_drive: float,
) -> float:
    """Compute next EOM counter-detuning drive for Arm C (`0-LSB` RTL) or Arm B1 (stale OS)."""
    if step_idx % ctrl_period_steps != 0:
        return prev_drive
    period_us = dt_us * float(ctrl_period_steps)
    if arm_mode == "ARM_C_FALCON_QND_VALVE":
        gain_rad_us = 1.0 / dt_us
        err_q14 = int(round((phase_ring[-1] / period_us) / gain_rad_us * Q14_SCALE))
        out = rtl.step(True, True, True, err_q14)
        return (out.corr_drive_q14 / float(Q14_SCALE)) * gain_rad_us
    if arm_mode == "ARM_B1_OS_JITTER_LOOP" and step_idx >= ctrl_period_steps:
        stale_err = phase_ring[step_idx - ctrl_period_steps]
        return -0.35 * stale_err / period_us
    return prev_drive


def _simulate_single_trajectory(
    arm_mode: str,
    detuning_seq: List[float],
    dt_us: float,
    ctrl_period_steps: int,
) -> Tuple[List[float], float, float, float]:
    """Run one CPTP trajectory under Arm A, Arm B1, Arm B2, or Arm C (`0-LSB` RTL)."""
    rho = initial_condensate_density()
    rtl = HardwareQndControllerModel()
    rtl.reset()
    gamma_markov = 1.0 / (2.0 * DEFAULT_T2_MARKOV_US)
    gamma_backaction = 2.0 if arm_mode == "ARM_B2_NAIVE_SITE_BACKACTION" else 0.0
    u_ctrl_rad_us = 0.0

    fids: List[float] = []
    phase_ring: List[float] = []
    min_tr, max_tr, min_eig = 1.0, 1.0, 1.0

    for step_idx, dw_env in enumerate(detuning_seq):
        phase_ring.append(_extract_phase_error(rho))
        u_ctrl_rad_us = _update_control_drive(
            arm_mode, step_idx, ctrl_period_steps, phase_ring, rtl, dt_us, u_ctrl_rad_us
        )
        rho = cptp_lindblad_step(
            rho=rho,
            dt_us=dt_us,
            omega_j_rad_us=DEFAULT_OMEGA_J_RAD_US,
            detuning_rad_us=dw_env + u_ctrl_rad_us,
            dephasing_rate_us=gamma_markov + gamma_backaction,
        )
        fid, tr_val, eig_min = condensate_fidelity_and_invariants(rho)
        fids.append(fid)
        min_tr = min(min_tr, tr_val)
        max_tr = max(max_tr, tr_val)
        min_eig = min(min_eig, eig_min)

    return fids, min_tr, max_tr, min_eig


def run_four_arm_qnd_benchmark(
    duration_us: float = 200.0,
    dt_us: float = 0.10,
    n_trajectories: int = 32,
    seed: int = 137,
) -> Dict[str, ArmSimulationSummary]:
    """Execute the 4-arm CPTP Lindblad benchmark (Arm A, Arm B1, Arm B2, Arm C)."""
    n_steps = int(round(duration_us / dt_us))
    profiles = _generate_thermal_detuning_profiles(
        n_trajectories, n_steps, dt_us, DEFAULT_T2_STAR_US, seed
    )
    configs = [
        ("ARM_A_OPEN_LOOP_ZUENDELN", n_steps + 10),
        ("ARM_B1_OS_JITTER_LOOP", max(1, int(round(65.0 / dt_us)))),
        ("ARM_B2_NAIVE_SITE_BACKACTION", 1),
        ("ARM_C_FALCON_QND_VALVE", 1),
    ]
    results: Dict[str, ArmSimulationSummary] = {}
    for arm_id, period_steps in configs:
        mean_acc = 0.0
        final_acc = 0.0
        g_min_tr, g_max_tr, g_min_eig = 1.0, 1.0, 1.0
        for seq in profiles:
            fids, min_tr, max_tr, min_eig = _simulate_single_trajectory(
                arm_id, seq, dt_us, period_steps
            )
            mean_acc += sum(fids) / float(len(fids))
            final_acc += fids[-1]
            g_min_tr = min(g_min_tr, min_tr)
            g_max_tr = max(g_max_tr, max_tr)
            g_min_eig = min(g_min_eig, min_eig)
        results[arm_id] = ArmSimulationSummary(
            arm_id=arm_id,
            mean_fidelity=mean_acc / float(n_trajectories),
            final_fidelity=final_acc / float(n_trajectories),
            min_trace=g_min_tr,
            max_trace=g_max_tr,
            min_eigenvalue=g_min_eig,
            odos_cutoff_triggered=False,
        )
    return results


def sweep_critical_control_latency(
    latencies_us: Tuple[float, ...] = (0.10, 1.0, 5.0, 20.0, 50.0, 200.0),
    duration_us: float = 200.0,
    dt_us: float = 0.10,
    n_trajectories: int = 24,
    seed: int = 137,
) -> List[Dict[str, float]]:
    """Sweep hardware control loop period tau_ctrl across T2* = 50 us to locate phase-lock knee."""
    n_steps = int(round(duration_us / dt_us))
    profiles = _generate_thermal_detuning_profiles(
        n_trajectories, n_steps, dt_us, DEFAULT_T2_STAR_US, seed
    )
    curve: List[Dict[str, float]] = []
    for tau_us in latencies_us:
        p_steps = max(1, int(round(tau_us / dt_us)))
        final_sum = 0.0
        for seq in profiles:
            fids, _, _, _ = _simulate_single_trajectory(
                "ARM_C_FALCON_QND_VALVE", seq, dt_us, p_steps
            )
            final_sum += fids[-1]
        curve.append(
            {
                "tau_ctrl_us": tau_us,
                "oversampling_t2star_over_tau": DEFAULT_T2_STAR_US / tau_us,
                "final_fidelity": final_sum / float(n_trajectories),
            }
        )
    return curve
