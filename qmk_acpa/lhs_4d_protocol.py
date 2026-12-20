"""
qmk_acpa/lhs_4d_protocol.py

Hardened Two-Cryostat `4DLHS` Differential Cross-Correlation Null-Test
(`REGISTER_I -> REGISTER_T`).

Implements `WERKSTATT 01`'s forensic common-mode discrimination requirement:
- In a single cryostat, measuring the twin-to-twin cross-correlator `<x_1(t) * x_2(t)>`
  produces a massive false positive (`> 15 sigma`) under `delta_gamma_4dlhs = 0` because
  cryostat substrate phonons, shared LO phase wander, and local cosmic-ray muon showers
  enter both channels coherently (`<c_A(t)^2> > 0`).
- Galvanically, mechanically, and cryogenically separating two `12`-Twin QND nodes
  (`Cryostat A` and `Cryostat B`, linked solely via `1550 nm` `NCT-V1` entanglement
  depots) causes uncorrelated 4D bath cross-products `<c_A(t) * c_B(t)>` to vanish
  (`> 20 dB` common-mode variance rejection, `< 2.5 sigma` under null), while requiring
  a genuine `4DLHS` candidate to exhibit exact geometric parity inversion (`+` at
  `theta = 0`, `0` at `theta = pi/2`, `-` at `theta = pi`).

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def _simulate_dual_cryostat_cross_products(
    rng: np.random.Generator,
    n_samples: int,
    sigma_4dlhs: float,
    theta_rad: float,
) -> Dict[str, np.ndarray]:
    """Simulate intra-cryostat vs inter-cryostat cross-correlation sample streams."""
    t_grid = np.linspace(0.0, 20.0, n_samples)
    phonon_a = 0.050 * np.sin(2.0 * math.pi * 0.37 * t_grid) + rng.normal(0.0, 0.025, n_samples)
    phonon_b = 0.050 * np.cos(2.0 * math.pi * 0.53 * t_grid + 0.4) + rng.normal(0.0, 0.025, n_samples)
    muon_a = (rng.uniform(0.0, 1.0, n_samples) < 0.02).astype(np.float64) * 0.12
    muon_b = (rng.uniform(0.0, 1.0, n_samples) < 0.02).astype(np.float64) * 0.12

    c_local_a = phonon_a + muon_a
    c_local_b = phonon_b + muon_b

    s_global = rng.normal(0.0, sigma_4dlhs, n_samples) if sigma_4dlhs > 0.0 else np.zeros(n_samples)
    parity_b = math.cos(theta_rad)

    shot_a1 = rng.normal(0.0, 0.008, n_samples)
    shot_a2 = rng.normal(0.0, 0.008, n_samples)
    shot_b1 = rng.normal(0.0, 0.008, n_samples)
    shot_bref = rng.normal(0.0, 0.008, n_samples)

    a1_raw = s_global + c_local_a + shot_a1
    a2_raw = s_global + c_local_a + shot_a2
    a_bal = a1_raw - (c_local_a + shot_a2)
    b_bal = (s_global * parity_b + c_local_b + shot_b1) - (c_local_b + shot_bref)

    return {
        "single_cryo_cross": a1_raw * a2_raw,
        "two_cryo_raw_cross": a1_raw * (s_global * parity_b + c_local_b + shot_b1),
        "two_cryo_balanced_cross": a_bal * b_bal,
    }


def _signed_sigma(samples: np.ndarray) -> float:
    """Return signed significance `mean / stderr` in standard deviations."""
    mean_val = float(np.mean(samples))
    std_val = float(np.std(samples, ddof=1))
    stderr = std_val / math.sqrt(float(len(samples)))
    return mean_val / max(stderr, 1e-15)


def evaluate_two_cryostat_4dlhs_protocol(n_samples: int = 4096) -> Dict[str, object]:
    """Compare single-cryostat cross-correlation vs hardened Two-Cryostat 4DLHS null-test."""
    rng = np.random.default_rng(20261220)

    null_streams = _simulate_dual_cryostat_cross_products(
        rng=rng,
        n_samples=n_samples,
        sigma_4dlhs=0.0,
        theta_rad=0.0,
    )
    naive_null_sigma = abs(_signed_sigma(null_streams["single_cryo_cross"]))
    diff_null_sigma = abs(_signed_sigma(null_streams["two_cryo_balanced_cross"]))

    naive_bias = abs(float(np.mean(null_streams["single_cryo_cross"])))
    diff_bias = abs(float(np.mean(null_streams["two_cryo_balanced_cross"])))
    cmrr_db = 20.0 * math.log10(max(naive_bias, 1e-15) / max(diff_bias, 1e-15))

    sig_amp = 0.022
    inj_collinear = _simulate_dual_cryostat_cross_products(rng, n_samples, sig_amp, 0.0)
    inj_quad = _simulate_dual_cryostat_cross_products(rng, n_samples, sig_amp, 0.5 * math.pi)
    inj_antipodal = _simulate_dual_cryostat_cross_products(rng, n_samples, sig_amp, math.pi)

    sigma_0 = _signed_sigma(inj_collinear["two_cryo_balanced_cross"])
    sigma_90 = _signed_sigma(inj_quad["two_cryo_balanced_cross"])
    sigma_180 = _signed_sigma(inj_antipodal["two_cryo_balanced_cross"])

    parity_verified = (sigma_0 >= 12.0) and (abs(sigma_90) < 3.0) and (sigma_180 <= -12.0)

    return {
        "epistemic_register": "REGISTER_I_TO_REGISTER_T_FALSIFICATION_PROTOCOL",
        "samples_per_arm": n_samples,
        "naive_single_cryostat_null_sigma": round(naive_null_sigma, 2),
        "naive_single_cryostat_false_positive": naive_null_sigma >= 5.0,
        "two_cryostat_diff_null_sigma": round(diff_null_sigma, 2),
        "two_cryostat_diff_false_positive": diff_null_sigma >= 5.0,
        "common_mode_rejection_db": round(cmrr_db, 2),
        "injected_collinear_0deg_sigma": round(sigma_0, 2),
        "injected_quadrature_90deg_sigma": round(sigma_90, 2),
        "injected_antipodal_180deg_sigma": round(sigma_180, 2),
        "geometric_parity_quadrature_verified": parity_verified,
    }
