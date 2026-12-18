"""
qmk_robot/robot_odos_sil.py

Bit-exact `0-LSB` Python cycle-accurate hardware twin (`HardwareRobotOdosSupervisorModel`)
for `rtl/robot_odos_supervisor.sv` (`REV-1.1`), implementing:
  - `IEC 61800-5-2` two-tier safety split: `power_sto_release_n` (`STO` fatal leg/body
    crowbar on `Bit 0, 2, 4, 5`) vs. `policy_bypass_n` (`SS1/SS2` active-posture policy
    decoupling keeping leg motors energized on `Bit 1` Watchdog `Safe-Idle`, `Bit 3`
    Teleop `Safe-Idle`, `Bit 6` `gripper_power_release_n`, and `Bit 7` `Safe-Crouch`).
  - Stance-leg-preserving symmetric capsule projector (`stance_right_i` + `|dx| < 140 mm`).
  - `3.5 ms` (`7`-sample @ `2 kHz`) sole-slip persistence filter rejecting heel transients.

100 % MIT License. Zero external neural weights. `torch_imported = False`.
OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple


def _clamp_i16(val: int) -> int:
    """Clamp signed integer to 16-bit two's-complement range `[-32768, +32767]`."""
    return max(-32768, min(32767, val))


def _capsule_projection(
    stance_right: bool,
    dx_mm: int,
    left_cmd: int,
    right_cmd: int,
) -> Tuple[bool, bool, int, int]:
    """Compute `(overlap, breach, left_safe_mm, right_safe_mm)` preserving stance foot."""
    overlap = abs(dx_mm) < 140
    breach = overlap and ((left_cmd - right_cmd) < 110)
    if not breach:
        return overlap, False, left_cmd, right_cmd
    if stance_right:
        return overlap, True, _clamp_i16(right_cmd + 110), right_cmd
    return overlap, True, left_cmd, _clamp_i16(left_cmd - 110)


def _proj_slip_cnt(curr_cnt: int, raw_slide: bool, sample_tick: bool) -> int:
    """Project combinational 4-bit sole-slip persistence counter matching RTL."""
    if not raw_slide:
        return 0
    if sample_tick:
        return min(15, curr_cnt + 1)
    return curr_cnt


def _fault_low4(inp: Dict[str, int], wd_expired: bool) -> int:
    """Compute bits `[3:0]` (`rst/pll`, `watchdog`, `UQ1.15 0x0666`, `NCT CHSH`)."""
    rst_ok = bool(inp.get("rst_n", 1)) and bool(inp.get("pll_ref_locked", 1))
    b0 = int(not rst_ok)
    b1 = int(wd_expired)
    rcf = int(inp.get("falcon_rcf_q15_i", 0x7E14))
    de = int(inp.get("falcon_delta_e_q15_i", 0x0189))
    b2 = int((rcf < 0x799A) or (de > 0x0666))
    nct_en = bool(inp.get("nct_teleop_en_i", 0))
    chsh_bad = abs(int(inp.get("nct_chsh_s_q13_i", 22830))) < 18022
    b3 = int(nct_en and chsh_bad)
    return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)


def _fault_bit4_motor(inp: Dict[str, int]) -> int:
    """Compute bit `4` (`>85.0 C` thermal ceiling, `>120 Nm` torque, or `>3.0 rad` pos)."""
    temp_bad = int(inp.get("motor_max_temp_c_q7_i", 7680)) > 10880
    trq_bad = int(inp.get("joint_max_torque_nm_q6_i", 2560)) > 7680
    pos_bad = abs(int(inp.get("policy_joint_cmd_q13_i", 4096))) > 24576
    if temp_bad or trq_bad:
        return 1 << 4
    return (1 << 4) if pos_bad else 0


def _fault_bits5_to_7(
    inp: Dict[str, int],
    overlap: bool,
    cmd_breach: bool,
    debounced_slide: bool,
) -> int:
    """Compute bits `[7:5]` (`INV-RBT-02` capsule, `INV-RBT-03` gripper, `INV-RBT-04` sole)."""
    phys_crash = overlap and (int(inp.get("measured_leg_dist_mm_i", 200)) < 110)
    hard_cap = bool(inp.get("capsule_hard_veto_en_i", 0)) and cmd_breach
    b5 = int(phys_crash or hard_cap)
    grip_ov = int(inp.get("gripper_force_n_q6_i", 960)) > 3840
    b6 = int(grip_ov or bool(inp.get("gripper_unrecov_slip_i", 0)))
    b7 = int(debounced_slide or bool(inp.get("sole_zmp_tip_hazard_i", 0)))
    return (b5 << 5) | (b6 << 6) | (b7 << 7)


def _mux_active_posture(
    crouch: int,
    idle: int,
    sto_rel: int,
    q_pol: int,
    q_idle: int,
    q_crouch: int,
) -> int:
    """Select active joint target across nominal policy, Safe-Idle, and Safe-Crouch."""
    if crouch:
        return q_crouch
    if idle or (not sto_rel):
        return q_idle
    return q_pol


@dataclass
class HardwareRobotOdosSupervisorModel:
    """Bit-exact `0-LSB` Python reference twin of `rtl/robot_odos_supervisor.sv` (`REV-1.1`)."""

    watchdog_timeout_cyc: int = 4
    sole_slip_persist_samples: int = 7
    watchdog_cnt_q: int = 0
    slip_persist_cnt_q: int = 0
    tank_q: int = 4096

    def reset(self) -> None:
        """Reset watchdog, slip persistence, and 24-bit energy tank to defaults."""
        self.watchdog_cnt_q = 0
        self.slip_persist_cnt_q = 0
        self.tank_q = 4096

    def evaluate_comb(self, inp: Dict[str, int]) -> Dict[str, int]:
        """Evaluate 0-cycle combinational supervisor outputs prior to clock edge."""
        wd_exp = bool(inp.get("heartbeat_timeout_i", 0)) or (
            self.watchdog_cnt_q >= self.watchdog_timeout_cyc
        )
        overlap, cap_breach, left_safe, right_safe = _capsule_projection(
            bool(inp.get("stance_right_i", 0)),
            int(inp.get("shank_dx_mm_i", 20)),
            int(inp.get("left_shank_y_cmd_mm_i", 100)),
            int(inp.get("right_shank_y_cmd_mm_i", -100)),
        )
        raw_slide = (int(inp.get("sole_total_load_n_q6_i", 22400)) > 1280) and (
            int(inp.get("sole_horiz_slip_mms_i", 20)) > 400
        )
        proj_slip = _proj_slip_cnt(
            self.slip_persist_cnt_q,
            raw_slide,
            bool(inp.get("sole_sample_tick_i", 0)),
        )
        debounced_slide = proj_slip >= self.sole_slip_persist_samples
        fault_vec = (
            _fault_low4(inp, wd_exp)
            | _fault_bit4_motor(inp)
            | _fault_bits5_to_7(inp, overlap, cap_breach, debounced_slide)
        )
        sto_mask = 0b00110101
        sto_rel = int((fault_vec & sto_mask) == 0)
        bypass_n = int(fault_vec == 0)
        grip_rel = int(bool(sto_rel) and (((fault_vec >> 6) & 1) == 0))
        idle_act = int(((fault_vec >> 1) & 1) or ((fault_vec >> 3) & 1))
        crouch_act = (fault_vec >> 7) & 1
        cmd_out = _mux_active_posture(
            crouch_act,
            idle_act,
            sto_rel,
            int(inp.get("policy_joint_cmd_q13_i", 4096)),
            int(inp.get("q_safe_idle_q13_i", 512)),
            int(inp.get("q_safe_crouch_q13_i", -3200)),
        )
        grip_f = int(inp.get("gripper_force_n_q6_i", 960))
        zmq_flags = (
            (int(grip_f > 3840) << 2)
            | (int(bool(inp.get("gripper_slip_detected_i", 0))) << 1)
            | int(grip_f >= 64)
        )
        avail = min(0xFFFFFF, self.tank_q + int(inp.get("dissipated_energy_q14_i", 0)))
        req_ext = int(inp.get("requested_extract_q14_i", 0))
        clamped_ext = min(avail, req_ext)
        return {
            "safety_fault_vec_o": fault_vec,
            "power_sto_release_n": sto_rel,
            "policy_bypass_n": bypass_n,
            "gripper_power_release_n": grip_rel,
            "safe_idle_active_o": idle_act,
            "safe_crouch_active_o": crouch_act,
            "cmd_joint_target_q13_o": cmd_out,
            "left_shank_y_safe_mm_o": left_safe,
            "right_shank_y_safe_mm_o": right_safe,
            "capsule_projected_o": int(cap_breach),
            "zmq_tactile_flags_o": zmq_flags,
            "sole_slip_cnt_o": self.slip_persist_cnt_q,
            "watchdog_cnt_o": self.watchdog_cnt_q,
            "passivity_tank_q14_o": self.tank_q,
            "clamped_extract_q14_o": clamped_ext,
            "tdpc_damping_active_o": int(req_ext > avail),
            "_avail": avail,
            "_proj_slip": proj_slip,
        }

    def _step_watchdog(self, hb_pulse: bool) -> None:
        """Update sequential heartbeat watchdog counter."""
        if hb_pulse:
            self.watchdog_cnt_q = 0
        elif self.watchdog_cnt_q < 0xFFFFFF:
            self.watchdog_cnt_q += 1

    def step_clock(self, inp: Dict[str, int]) -> Dict[str, int]:
        """Advance one `100.0 MHz` rising clock edge and return post-edge state."""
        if not bool(inp.get("rst_n", 1)):
            self.reset()
            return self.evaluate_comb(inp)
        pre = self.evaluate_comb(inp)
        self._step_watchdog(bool(inp.get("heartbeat_pulse_i", 0)))
        self.slip_persist_cnt_q = int(pre["_proj_slip"])
        if bool(inp.get("servo_tick_i", 1)) and bool(pre["power_sto_release_n"]):
            self.tank_q = pre["_avail"] - pre["clamped_extract_q14_o"]
        return self.evaluate_comb(inp)


def evaluate_tactile_gripper_passivity(
    finger_damping_b_ns_m: float = 4.5,
    rigid_object_k_n_m: float = 6500.0,
) -> Dict[str, object]:
    """Contrast `50 Hz` + `100 ms` visual MLP grasp vs. local `2 kHz` System -1 tactile loop."""
    k_max_mlp = (2.0 * finger_damping_b_ns_m) / (0.020 + 2.0 * 0.100)
    k_max_sysm1 = (2.0 * finger_damping_b_ns_m) / (0.0005 + 2.0 * 0.000045)
    return {
        "visual_50hz_mlp_k_max_n_m": round(k_max_mlp, 2),
        "visual_50hz_passive_on_6500_n_m": k_max_mlp > rigid_object_k_n_m,
        "system_minus1_2khz_k_max_n_m": round(k_max_sysm1, 2),
        "system_minus1_passive_on_6500_n_m": k_max_sysm1 > rigid_object_k_n_m,
        "passivity_ceiling_gain_x": round(k_max_sysm1 / k_max_mlp, 2),
        "system_minus1_damping_margin_x": round(k_max_sysm1 / rigid_object_k_n_m, 3),
    }


def _sim_sidestep_collision() -> Dict[str, object]:
    """Scenario A: Alternating left/right stance sidestep (`SuperSONIC` Tab. 6 `12-23 %`)."""
    sup = HardwareRobotOdosSupervisorModel()
    unprot_collisions = 0
    prot_collisions = 0
    min_unprot_mm = 999
    min_prot_mm = 999
    for step in range(200):
        stance_r = int((step // 25) % 2 == 1)
        swing_mm = int(round(52.0 * math.sin(0.19 * step)))
        left_cmd = 90 - swing_mm if stance_r else 90
        right_cmd = -60 if stance_r else -60 + swing_mm
        raw_clear = left_cmd - right_cmd
        min_unprot_mm = min(min_unprot_mm, raw_clear)
        unprot_collisions += int(raw_clear < 110)
        out = sup.evaluate_comb(
            {
                "stance_right_i": stance_r,
                "shank_dx_mm_i": 25,
                "left_shank_y_cmd_mm_i": left_cmd,
                "right_shank_y_cmd_mm_i": right_cmd,
            }
        )
        safe_clear = out["left_shank_y_safe_mm_o"] - out["right_shank_y_safe_mm_o"]
        min_prot_mm = min(min_prot_mm, safe_clear)
        prot_collisions += int(safe_clear < 110)
    return {
        "steps": 200,
        "unprotected_collision_rate_pct": round((100.0 * unprot_collisions) / 200.0, 2),
        "protected_collision_rate_pct": round((100.0 * prot_collisions) / 200.0, 2),
        "unprotected_min_clearance_mm": min_unprot_mm,
        "protected_min_clearance_mm": min_prot_mm,
    }


def _sim_stair_edge_slip() -> Dict[str, object]:
    """Scenario B: Sustained stair-nosing slip (`3.5 ms` debounce -> energized `Safe-Crouch`)."""
    sup = HardwareRobotOdosSupervisorModel(sole_slip_persist_samples=7)
    dt = 0.001
    pitch_unprot = 0.12
    omega_unprot = 1.65
    pitch_prot = 0.12
    omega_prot = 1.65
    slip_inp = {
        "rst_n": 1,
        "pll_ref_locked": 1,
        "heartbeat_pulse_i": 1,
        "sole_sample_tick_i": 1,
        "sole_total_load_n_q6_i": 17920,
        "sole_horiz_slip_mms_i": 620,
    }
    state = sup.evaluate_comb(slip_inp)
    for ms in range(350):
        state = sup.step_clock(slip_inp)
        state = sup.step_clock(slip_inp)
        omega_unprot += (9.81 / 0.72) * math.sin(pitch_unprot) * dt
        pitch_unprot += omega_unprot * dt
        if bool(state["safe_crouch_active_o"]) and bool(state["power_sto_release_n"]):
            omega_prot += (-42.0 * pitch_prot - 14.5 * omega_prot) * dt
        else:
            omega_prot += (9.81 / 0.72) * math.sin(pitch_prot) * dt
        pitch_prot += omega_prot * dt
    unprot_deg = round(math.degrees(pitch_unprot), 2)
    prot_deg = round(math.degrees(abs(pitch_prot)), 2)
    return {
        "safe_crouch_debounced_3p5ms_engaged": bool(state["safe_crouch_active_o"]),
        "leg_power_sto_kept_energized": bool(state["power_sto_release_n"]),
        "unprotected_peak_pitch_deg": unprot_deg,
        "unprotected_fell": unprot_deg > 25.6,
        "protected_peak_pitch_deg": prot_deg,
        "protected_fell": prot_deg > 25.6,
    }


def _sim_heartbeat_drop() -> Dict[str, object]:
    """Scenario C: Sudden `System 1/2` planner/ZMQ drop -> energized `Safe-Idle` braking."""
    sup = HardwareRobotOdosSupervisorModel(watchdog_timeout_cyc=50)
    com_unprot_mm = 0.0
    com_prot_mm = 0.0
    vel_unprot = 600.0
    vel_prot = 600.0
    state = sup.evaluate_comb({})
    for ms in range(1, 501):
        hb = int(ms <= 50)
        state = sup.step_clock({"rst_n": 1, "pll_ref_locked": 1, "heartbeat_pulse_i": hb})
        com_unprot_mm += vel_unprot * 0.001
        if bool(state["safe_idle_active_o"]) and bool(state["power_sto_release_n"]):
            vel_prot *= 0.90
            com_prot_mm += (vel_prot - 5.5 * com_prot_mm) * 0.001
        else:
            com_prot_mm += vel_prot * 0.001
    return {
        "watchdog_safe_idle_engaged": bool(state["safe_idle_active_o"]),
        "leg_power_sto_kept_energized": bool(state["power_sto_release_n"]),
        "unprotected_com_drift_mm": round(com_unprot_mm, 2),
        "unprotected_tip_over": com_unprot_mm > 130.0,
        "protected_com_excursion_mm": round(abs(com_prot_mm), 2),
        "protected_tip_over": abs(com_prot_mm) > 130.0,
    }


def run_three_scenario_humanoid_sil_benchmark() -> Dict[str, object]:
    """Execute WP-4.2 3-scenario dynamics SIL comparison (unprotected 50 Hz vs ROBOT-GATE-01)."""
    return {
        "scenario_a_sidestep_capsule": _sim_sidestep_collision(),
        "scenario_b_stair_edge_slip": _sim_stair_edge_slip(),
        "scenario_c_heartbeat_loss": _sim_heartbeat_drop(),
    }
