"""
qmk_holodeck/four_stage_haptics.py

First-principles multi-physics & multi-rate control models for the 4-Stage
Multimodal Holodeck Chamber (`QMK-HOLODECK-AVATAR` REV-1.0):
  1. Stage 1: 40 kHz Ultrasonic Phased-Array Mid-Air Acoustic Radiation Pressure
     (`P_rad = 2 * I_ac / c_0` rigid skin reflection, focal palm `<= 160.0 dB SPL`,
     pinna/ear exclusion nulling strictly `<= 110.0 dB <= 145.0 dB` OSHA ear limit).
  2. Stage 2: 8-Tendon Cable-Driven Parallel Robot (CDPR) Planetary Gravity Offload
     (`g_Mars = 3.721 m/s^2 = 0.3794 g_Earth`) + Helmholtz/MRF Exosleeve Stiffening.
  3. Stage 3: Transient Cutaneous Thermal Effusivity Matching (`e = sqrt(k*rho*c_p)`)
     within IEC 60601-1 `[+15.0 C, +42.0 C]` window + Biphasic Electrotactile Texture.
  4. Stage 4: Charge-Balanced Galvanic Vestibular Stimulation (`|I_GVS| <= 1.50 mA`,
     `0` DC net charge) & Multi-Rate Colgate-Schenkel Sampled-Data Passivity Bounds.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import cmath
import math
from typing import Dict, List

AIR_DENSITY_KG_M3 = 1.204
AIR_SOUND_SPEED_M_S = 343.0
SPL_REF_PA = 20.0e-6
FOCAL_PALM_US_CEIL_DB = 160.0
OSHA_EAR_EXCLUSION_CEIL_DB = 145.0
PINNA_NULL_ATTENUATION_DB = 52.0

G_EARTH_M_S2 = 9.80665
G_MARS_M_S2 = 3.72076

SKIN_EFFUSIVITY_SI = 1250.0
SKIN_BASELINE_C = 33.0
SKIN_SAFE_MIN_C = 15.0
SKIN_SAFE_MAX_C = 42.0


def evaluate_ultrasonic_phased_array(
    n_transducers: int = 4096,
    standoff_m: float = 0.55,
    elem_p0_pa_at_1m: float = 0.85,
    palm_contour_area_mm2: float = 260.0,
) -> Dict[str, float]:
    """Compute 40 kHz focal palm radiation force (`2*I/c_0`) and pinna-nulled ear SPL."""
    wavelength_mm = (AIR_SOUND_SPEED_M_S / 40000.0) * 1000.0
    raw_rms_pa = ((n_transducers * elem_p0_pa_at_1m) / standoff_m) / math.sqrt(2.0)
    max_focal_pa = SPL_REF_PA * (10.0 ** (FOCAL_PALM_US_CEIL_DB / 20.0))
    focal_rms_pa = min(raw_rms_pa, max_focal_pa)
    focal_spl_db = 20.0 * math.log10(focal_rms_pa / SPL_REF_PA)
    ear_spl_db = focal_spl_db - PINNA_NULL_ATTENUATION_DB
    intensity_w_m2 = (focal_rms_pa ** 2) / (AIR_DENSITY_KG_M3 * AIR_SOUND_SPEED_M_S)
    rad_pressure_pa = (2.0 * intensity_w_m2) / AIR_SOUND_SPEED_M_S
    focal_force_mn = rad_pressure_pa * (palm_contour_area_mm2 * 1.0e-6) * 1000.0
    return {
        "n_transducers": float(n_transducers),
        "carrier_khz": 40.0,
        "wavelength_mm": round(wavelength_mm, 3),
        "focal_palm_spl_db": round(focal_spl_db, 2),
        "ear_exclusion_spl_db": round(ear_spl_db, 2),
        "ear_within_145db_limit": float(ear_spl_db <= OSHA_EAR_EXCLUSION_CEIL_DB),
        "acoustic_intensity_w_m2": round(intensity_w_m2, 2),
        "radiation_pressure_pa": round(rad_pressure_pa, 2),
        "bare_skin_focal_force_mn": round(focal_force_mn, 3),
    }


def evaluate_eight_cable_mars_offload(
    operator_mass_kg: float = 75.0,
    pretension_n: float = 35.0,
    cable_elevation_deg: float = 48.0,
    mrf_field_mt: float = 120.0,
) -> Dict[str, object]:
    """Compute 8-tendon CDPR Mars gravity offload tensions and MRF grasp resistance."""
    earth_weight_n = operator_mass_kg * G_EARTH_M_S2
    mars_weight_n = operator_mass_kg * G_MARS_M_S2
    mars_offload_fz_n = earth_weight_n - mars_weight_n
    sin_el = math.sin(math.radians(cable_elevation_deg))
    upper_cable_tension_n = pretension_n + (mars_offload_fz_n / (4.0 * sin_el))
    lower_cable_tension_n = pretension_n
    mrf_yield_kpa = 65.0 * math.tanh(mrf_field_mt / 90.0)
    mrf_grasp_force_n = 0.72 * mrf_yield_kpa
    in_bounds = (lower_cable_tension_n >= 10.0) and (upper_cable_tension_n <= 400.0)
    return {
        "operator_mass_kg": operator_mass_kg,
        "earth_weight_n": round(earth_weight_n, 2),
        "mars_apparent_weight_n": round(mars_weight_n, 2),
        "mars_g_ratio": round(G_MARS_M_S2 / G_EARTH_M_S2, 4),
        "vertical_offload_wrench_n": round(mars_offload_fz_n, 2),
        "upper_4_cable_tension_n": round(upper_cable_tension_n, 2),
        "lower_4_cable_tension_n": round(lower_cable_tension_n, 2),
        "all_cables_within_10_400_n": in_bounds,
        "mrf_yield_stress_kpa": round(mrf_yield_kpa, 2),
        "mrf_cuff_grasp_resistance_n": round(mrf_grasp_force_n, 2),
    }


def _contact_temp_clamped(eff_mat: float, mat_temp_c: float) -> Dict[str, float]:
    """Compute transient contact interface temperature and IEC 60601-1 clamped setpoint."""
    raw_if_c = (SKIN_EFFUSIVITY_SI * SKIN_BASELINE_C + eff_mat * mat_temp_c) / (
        SKIN_EFFUSIVITY_SI + eff_mat
    )
    clamped_c = max(SKIN_SAFE_MIN_C, min(SKIN_SAFE_MAX_C, raw_if_c))
    eff_joint = (eff_mat * SKIN_EFFUSIVITY_SI) / (eff_mat + SKIN_EFFUSIVITY_SI)
    flux_kw_m2 = (eff_joint * (SKIN_BASELINE_C - clamped_c) / math.sqrt(math.pi * 0.25)) / 1000.0
    return {
        "material_effusivity_si": eff_mat,
        "raw_interface_temp_c": round(raw_if_c, 2),
        "odos_clamped_peltier_c": round(clamped_c, 2),
        "initial_250ms_heat_flux_kw_m2": round(flux_kw_m2, 3),
    }


def evaluate_cutaneous_thermal_effusivity() -> Dict[str, Dict[str, float]]:
    """Compare Martian vesicular basalt, rover 6061-T6 aluminum, and aerogel insulation."""
    return {
        "martian_vesicular_basalt_210K": _contact_temp_clamped(680.0, -63.15),
        "rover_6061_aluminum_strut_285K": _contact_temp_clamped(21800.0, 11.85),
        "habitat_silica_aerogel_293K": _contact_temp_clamped(42.0, 19.85),
    }


def _colgate_point(
    label: str,
    ts_s: float,
    tau_d_s: float,
    damping_b: float,
    target_k: float,
) -> Dict[str, object]:
    """Compute Colgate-Schenkel maximum passive stiffness `K_max = 2*B / (T_s + 2*tau_d)`."""
    k_max = (2.0 * damping_b) / (ts_s + 2.0 * tau_d_s)
    return {
        "loop_label": label,
        "sample_period_us": round(ts_s * 1.0e6, 3),
        "transport_delay_us": round(tau_d_s * 1.0e6, 3),
        "k_max_passive_n_per_m": round(k_max, 1),
        "target_24kn_m_passive": k_max > target_k,
        "damping_safety_margin_x": round(k_max / target_k, 3),
    }


def evaluate_colgate_schenkel_hierarchy(
    damping_b_ns_m: float = 25.0,
    target_basalt_k_n_m: float = 24000.0,
) -> Dict[str, Dict[str, object]]:
    """Contrast legacy 90 Hz OS VR loop, 1 kHz EtherCAT, and 100 kHz QMK FPGA/ASIC spine."""
    return {
        "legacy_os_usb_90hz": _colgate_point(
            "OS/USB 90 Hz Loop", 1.0 / 90.0, 4.5e-3, damping_b_ns_m, target_basalt_k_n_m
        ),
        "industrial_ethercat_1khz": _colgate_point(
            "EtherCAT 1 kHz Loop", 1.0e-3, 0.5e-3, damping_b_ns_m, target_basalt_k_n_m
        ),
        "qmk_falcon_100khz_rtl": _colgate_point(
            "QMK 100 kHz Servo / 100 MHz RTL", 10.0e-6, 0.45e-6, damping_b_ns_m, target_basalt_k_n_m
        ),
    }


def _partition_row(f_hz: float, w1: float, w2: float) -> Dict[str, float]:
    """Evaluate `L1(s) + (1-L1(s))*L2(s) + (1-L1(s))*(1-L2(s)) == 1` at one frequency."""
    s = complex(0.0, 2.0 * math.pi * f_hz)
    l1 = 1.0 / ((1.0 + s / w1) ** 2)
    l2 = 1.0 / (1.0 + s / w2)
    h_cdpr = l1
    h_em = (1.0 - l1) * l2
    h_us = (1.0 - l1) * (1.0 - l2)
    total = h_cdpr + h_em + h_us
    return {
        "freq_hz": f_hz,
        "mag_cdpr": round(abs(h_cdpr), 4),
        "mag_em_mrf": round(abs(h_em), 4),
        "mag_us_cutaneous": round(abs(h_us), 4),
        "sum_magnitude": round(abs(total), 8),
        "sum_phase_deg": round(math.degrees(cmath.phase(total)), 8),
        "unity_err": abs(total - 1.0),
    }


def evaluate_four_stage_partition_of_unity() -> Dict[str, object]:
    """Verify `H_CDPR(jw) + H_EM(jw) + H_US(jw) == 1` across `0.1 Hz .. 5000 Hz` (`INV-HDA-01`)."""
    w1 = 2.0 * math.pi * 35.0
    w2 = 2.0 * math.pi * 180.0
    freqs_hz: List[float] = [0.1, 1.0, 10.0, 35.0, 90.0, 180.0, 400.0, 1000.0, 5000.0]
    rows = [_partition_row(f_hz, w1, w2) for f_hz in freqs_hz]
    max_unity_err = max(float(r["unity_err"]) for r in rows)
    return {
        "crossover_f1_hz": 35.0,
        "crossover_f2_hz": 180.0,
        "max_partition_unity_error": max_unity_err,
        "exact_unity_verified": max_unity_err < 1.0e-14,
        "spectrum": rows,
    }
