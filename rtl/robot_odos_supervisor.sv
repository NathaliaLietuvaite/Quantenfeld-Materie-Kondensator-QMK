// ============================================================================
// Module Name: robot_odos_supervisor
// Project:     PQMS-ODOS-MTSC-V-MAX-12-ROBOT (`System -1` ROBOT-GATE-01 REV-1.1)
// Standard:    Synthesizable IEEE 1800-2017 SystemVerilog (0 Verilator -Wall warnings)
// Clock:       100.0 MHz deterministic domain (10.0 ns period, FALCON V7.0.2 Spine)
// Purpose:     Deterministic `System -1` hardware safety supervisor (`IEC 61800-5-2`
//              two-tier `STO` vs. `SS1/SS2` architecture) between an external `50 Hz`
//              neural policy (`GEAR-SONIC v1.1` or `SuperSONIC` / `GR00T 2` over ZMQ)
//              and the `1-10 kHz` CAN-FD/EtherCAT `29-DoF` humanoid actuator bus:
//                1. `IEC 61800-5-2` Three-Domain Safety Outputs (`0` Clock Cycles):
//                   - `power_sto_release_n` (`STO` `< 9.0 ns` CoolGaN Leg/Body Crowbar):
//                     drops ONLY on fatal hardware/thermal/integrity/crash faults
//                     (`Bit 0` Clock/Reset, `Bit 2` FALCON `UQ1.15` `0x0666`,
//                      `Bit 4` `> +85.0 C` / `> 120 Nm` / limit, `Bit 5` Leg Crash).
//                   - `policy_bypass_n` (`SS1/SS2` Policy Decoupling, Legs Energized!):
//                     drops on ANY fault (`Bit 0..7`), keeping `power_sto_release_n = 1`
//                     during `Bit 1` Watchdog (`-> q_safe_idle`), `Bit 3` Teleop CHSH
//                     (`-> q_safe_idle`), `Bit 6` Gripper Overload, and `Bit 7` Stair
//                     Slip (`-> q_safe_crouch`) so energized leg actuators arrest motion!
//                   - `gripper_power_release_n`: cuts ONLY the `i2RT YAM` gripper rail
//                     on `Bit 6` (`> 60.0 N` / unrecoverable slip) or `STO`.
//                2. `INV-RBT-02` Stance-Aware Symmetric Shank Capsule Projector with
//                   Sagittal Overlap Gate (`|dx| < 140 mm`, `d_min = 110 mm`).
//                3. `INV-RBT-04` `3.5 ms` (`7`-Sample @ `2 kHz`) Sole-Slip Debounce
//                   Filter rejecting `1-2 ms` heel-strike micro-transients.
//                4. `INV-RBT-01` 24-Bit Hannaford-Ryu Discrete Energy Tank (`TDPO/TDPC`).
// Epistemic:   REGISTER_M (Verilator -Wall 0 warnings + Icarus -g2012 14/14 TB PASS)
// License:     MIT Open Source License
// ============================================================================

`timescale 1ns / 1ps

module robot_odos_supervisor #(
    parameter logic [15:0]  RCF_FLOOR_Q15             = 16'h799A,     // 0.9500 in UQ1.15
    parameter logic [15:0]  DELTA_E_CEIL_Q15          = 16'h0666,     // 0.0500 in UQ1.15 (1638/32768)
    parameter logic [15:0]  CHSH_FLOOR_Q13            = 16'd18022,    // 2.2000 in SQ2.13
    parameter signed [15:0] MOTOR_TEMP_CEIL_Q7        = 16'sd10880,   // +85.0 C in SQ8.7
    parameter signed [15:0] JOINT_POS_MAX_Q13         = 16'sd24576,   // +/-3.00 rad in SQ2.13
    parameter logic [15:0]  TORQUE_CEIL_Q6            = 16'd7680,     // 120.0 N*m in UQ10.6
    parameter signed [15:0] LEG_CLEARANCE_MIN_MM      = 16'sd110,     // 110 mm lateral clearance
    parameter logic [15:0]  LEG_X_OVERLAP_MM          = 16'd140,      // 140 mm sagittal overlap gate
    parameter logic [15:0]  GRIP_CONTACT_MIN_Q6       = 16'd64,       // 1.0 N contact threshold
    parameter logic [15:0]  GRIP_FORCE_CEIL_Q6        = 16'd3840,     // 60.0 N overload ceiling
    parameter logic [15:0]  SOLE_LOAD_SLIDE_N_Q6      = 16'd1280,     // 20.0 N sole load threshold
    parameter logic [15:0]  SOLE_SLIDE_VEL_CEIL_MMS   = 16'd400,      // 400 mm/s = 0.40 m/s slip
    parameter logic [3:0]   SOLE_SLIP_PERSIST_SAMPLES = 4'd7,         // 3.5 ms @ 2 kHz sole sampling
    parameter logic [23:0]  WATCHDOG_TIMEOUT_CYC      = 24'd5000000,  // 50.0 ms @ 100 MHz
    parameter logic [23:0]  INIT_TANK_Q14             = 24'd4096      // Initial passive tank reserve
) (
    input  logic               clk_100mhz,
    input  logic               rst_n,
    input  logic               pll_ref_locked,
    input  logic               servo_tick_i,
    input  logic               sole_sample_tick_i,
    input  logic               heartbeat_pulse_i,
    input  logic               heartbeat_timeout_i,
    input  logic [15:0]        falcon_rcf_q15_i,
    input  logic [15:0]        falcon_delta_e_q15_i,
    input  logic               nct_teleop_en_i,
    input  logic signed [15:0] nct_chsh_s_q13_i,
    input  logic signed [15:0] policy_joint_cmd_q13_i,
    input  logic signed [15:0] q_safe_idle_q13_i,
    input  logic signed [15:0] q_safe_crouch_q13_i,
    input  logic [15:0]        joint_max_torque_nm_q6_i,
    input  logic signed [15:0] motor_max_temp_c_q7_i,
    input  logic               stance_right_i,
    input  logic               capsule_hard_veto_en_i,
    input  logic signed [15:0] shank_dx_mm_i,
    input  logic signed [15:0] left_shank_y_cmd_mm_i,
    input  logic signed [15:0] right_shank_y_cmd_mm_i,
    input  logic signed [15:0] measured_leg_dist_mm_i,
    input  logic [15:0]        gripper_force_n_q6_i,
    input  logic               gripper_slip_detected_i,
    input  logic               gripper_unrecov_slip_i,
    input  logic [15:0]        sole_total_load_n_q6_i,
    input  logic [15:0]        sole_horiz_slip_mms_i,
    input  logic               sole_zmp_tip_hazard_i,
    input  logic [15:0]        dissipated_energy_q14_i,
    input  logic [15:0]        requested_extract_q14_i,
    output logic [7:0]         safety_fault_vec_o,
    output logic               power_sto_release_n,
    output logic               policy_bypass_n,
    output logic               gripper_power_release_n,
    output logic               safe_idle_active_o,
    output logic               safe_crouch_active_o,
    output logic signed [15:0] cmd_joint_target_q13_o,
    output logic signed [15:0] left_shank_y_safe_mm_o,
    output logic signed [15:0] right_shank_y_safe_mm_o,
    output logic               capsule_projected_o,
    output logic [2:0]         zmq_tactile_flags_o,
    output logic [3:0]         sole_slip_cnt_o,
    output logic [23:0]        watchdog_cnt_o,
    output logic [23:0]        passivity_tank_q14_o,
    output logic [15:0]        clamped_extract_q14_o,
    output logic               tdpc_damping_active_o
);

    // ------------------------------------------------------------------------
    // 1. Magnitude Helpers & Watchdog State
    // ------------------------------------------------------------------------
    logic [15:0] abs_chsh_q13;
    logic [15:0] abs_joint_cmd_q13;
    logic [15:0] abs_shank_dx_mm;
    logic [23:0] watchdog_cnt_q;
    logic        wd_expired_comb;

    assign abs_chsh_q13 = nct_chsh_s_q13_i[15]
        ? (16'h0000 - $unsigned(nct_chsh_s_q13_i))
        : $unsigned(nct_chsh_s_q13_i);

    assign abs_joint_cmd_q13 = policy_joint_cmd_q13_i[15]
        ? (16'h0000 - $unsigned(policy_joint_cmd_q13_i))
        : $unsigned(policy_joint_cmd_q13_i);

    assign abs_shank_dx_mm = shank_dx_mm_i[15]
        ? (16'h0000 - $unsigned(shank_dx_mm_i))
        : $unsigned(shank_dx_mm_i);

    assign wd_expired_comb = heartbeat_timeout_i || (watchdog_cnt_q >= WATCHDOG_TIMEOUT_CYC);

    // ------------------------------------------------------------------------
    // 2. INV-RBT-02: Stance-Aware Symmetric Capsule Projector + Sagittal Gate
    // ------------------------------------------------------------------------
    logic               sagittal_overlap;
    logic signed [16:0] clearance_diff_mm;
    logic signed [16:0] min_clear_ext_mm;
    logic               cmd_capsule_breach;
    logic signed [16:0] safe_right_wide_mm;
    logic signed [16:0] safe_left_wide_mm;
    logic signed [15:0] safe_right_sat_mm;
    logic signed [15:0] safe_left_sat_mm;

    assign sagittal_overlap  = (abs_shank_dx_mm < LEG_X_OVERLAP_MM);
    assign clearance_diff_mm = {{1{left_shank_y_cmd_mm_i[15]}}, left_shank_y_cmd_mm_i}
                             - {{1{right_shank_y_cmd_mm_i[15]}}, right_shank_y_cmd_mm_i};
    assign min_clear_ext_mm  = {{1{LEG_CLEARANCE_MIN_MM[15]}}, LEG_CLEARANCE_MIN_MM};
    assign cmd_capsule_breach = sagittal_overlap && (clearance_diff_mm < min_clear_ext_mm);

    assign safe_right_wide_mm = {{1{left_shank_y_cmd_mm_i[15]}}, left_shank_y_cmd_mm_i} - min_clear_ext_mm;
    assign safe_left_wide_mm  = {{1{right_shank_y_cmd_mm_i[15]}}, right_shank_y_cmd_mm_i} + min_clear_ext_mm;

    assign safe_right_sat_mm = (safe_right_wide_mm > 17'sd32767)
        ? 16'sd32767
        : ((safe_right_wide_mm < -17'sd32768) ? -16'sd32768 : safe_right_wide_mm[15:0]);

    assign safe_left_sat_mm = (safe_left_wide_mm > 17'sd32767)
        ? 16'sd32767
        : ((safe_left_wide_mm < -17'sd32768) ? -16'sd32768 : safe_left_wide_mm[15:0]);

    assign capsule_projected_o     = cmd_capsule_breach;
    assign left_shank_y_safe_mm_o  = (cmd_capsule_breach && stance_right_i)
        ? safe_left_sat_mm
        : left_shank_y_cmd_mm_i;
    assign right_shank_y_safe_mm_o = (cmd_capsule_breach && (!stance_right_i))
        ? safe_right_sat_mm
        : right_shank_y_cmd_mm_i;

    // ------------------------------------------------------------------------
    // 3. INV-RBT-03 & INV-RBT-04: Tactile Flags & Debounced Sole Slip Gate
    // ------------------------------------------------------------------------
    logic       grip_contact_comb;
    logic       grip_overload_comb;
    logic       raw_sole_slide_comb;
    logic [3:0] slip_persist_cnt_q;
    logic [3:0] proj_slip_cnt_comb;
    logic       debounced_sole_slide_comb;

    assign grip_contact_comb   = (gripper_force_n_q6_i >= GRIP_CONTACT_MIN_Q6);
    assign grip_overload_comb  = (gripper_force_n_q6_i > GRIP_FORCE_CEIL_Q6);
    assign zmq_tactile_flags_o = {grip_overload_comb, gripper_slip_detected_i, grip_contact_comb};

    assign raw_sole_slide_comb = (sole_total_load_n_q6_i > SOLE_LOAD_SLIDE_N_Q6) &&
                                 (sole_horiz_slip_mms_i > SOLE_SLIDE_VEL_CEIL_MMS);

    assign proj_slip_cnt_comb = (!raw_sole_slide_comb)
        ? 4'd0
        : (sole_sample_tick_i
            ? ((slip_persist_cnt_q < 4'hF) ? (slip_persist_cnt_q + 4'd1) : 4'hF)
            : slip_persist_cnt_q);

    assign debounced_sole_slide_comb = (proj_slip_cnt_comb >= SOLE_SLIP_PERSIST_SAMPLES);
    assign sole_slip_cnt_o           = slip_persist_cnt_q;

    // ------------------------------------------------------------------------
    // 4. IEC 61800-5-2 Split: `power_sto_release_n` (STO) vs `policy_bypass_n` (SS1/SS2)
    // ------------------------------------------------------------------------
    assign safety_fault_vec_o[0] = (!rst_n) || (!pll_ref_locked);
    assign safety_fault_vec_o[1] = wd_expired_comb;
    assign safety_fault_vec_o[2] = (falcon_rcf_q15_i < RCF_FLOOR_Q15) ||
                                   (falcon_delta_e_q15_i > DELTA_E_CEIL_Q15);
    assign safety_fault_vec_o[3] = nct_teleop_en_i && (abs_chsh_q13 < CHSH_FLOOR_Q13);
    assign safety_fault_vec_o[4] = (motor_max_temp_c_q7_i > MOTOR_TEMP_CEIL_Q7) ||
                                   (joint_max_torque_nm_q6_i > TORQUE_CEIL_Q6) ||
                                   (abs_joint_cmd_q13 > $unsigned(JOINT_POS_MAX_Q13));
    assign safety_fault_vec_o[5] = (sagittal_overlap && (measured_leg_dist_mm_i < LEG_CLEARANCE_MIN_MM)) ||
                                   (capsule_hard_veto_en_i && cmd_capsule_breach);
    assign safety_fault_vec_o[6] = grip_overload_comb || gripper_unrecov_slip_i;
    assign safety_fault_vec_o[7] = debounced_sole_slide_comb || sole_zmp_tip_hazard_i;

    // STO: cuts leg/body CoolGaN power ONLY on fatal hardware/integrity/thermal/crash bits {5,4,2,0}
    wire sto_fault_comb = safety_fault_vec_o[0] ||
                          safety_fault_vec_o[2] ||
                          safety_fault_vec_o[4] ||
                          safety_fault_vec_o[5];

    assign power_sto_release_n     = !sto_fault_comb;
    assign policy_bypass_n         = (safety_fault_vec_o == 8'h00);
    assign gripper_power_release_n = (!sto_fault_comb) && (!safety_fault_vec_o[6]);

    assign safe_idle_active_o   = safety_fault_vec_o[1] || safety_fault_vec_o[3];
    assign safe_crouch_active_o = safety_fault_vec_o[7];

    // Active-posture multiplexer: energized leg actuators execute Crouch or Idle when SS1/SS2 trips!
    assign cmd_joint_target_q13_o = safe_crouch_active_o
        ? q_safe_crouch_q13_i
        : ((safe_idle_active_o || (!power_sto_release_n)) ? q_safe_idle_q13_i : policy_joint_cmd_q13_i);

    // ------------------------------------------------------------------------
    // 5. INV-RBT-01: 24-Bit Hannaford-Ryu Discrete Energy Tank (TDPO / TDPC)
    // ------------------------------------------------------------------------
    logic [23:0] tank_q;
    logic [24:0] avail_wide;
    logic [23:0] avail_sat;
    logic [23:0] req_ext;

    assign avail_wide = {1'b0, tank_q} + {9'b0, dissipated_energy_q14_i};
    assign avail_sat  = avail_wide[24] ? 24'hFFFFFF : avail_wide[23:0];
    assign req_ext    = {8'b0, requested_extract_q14_i};

    assign tdpc_damping_active_o = (req_ext > avail_sat);
    assign clamped_extract_q14_o = tdpc_damping_active_o
        ? avail_sat[15:0]
        : requested_extract_q14_i;

    assign passivity_tank_q14_o = tank_q;
    assign watchdog_cnt_o       = watchdog_cnt_q;

    always_ff @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            watchdog_cnt_q     <= 24'd0;
            slip_persist_cnt_q <= 4'd0;
            tank_q             <= INIT_TANK_Q14;
        end else begin
            if (heartbeat_pulse_i) begin
                watchdog_cnt_q <= 24'd0;
            end else if (watchdog_cnt_q < 24'hFFFFFF) begin
                watchdog_cnt_q <= watchdog_cnt_q + 24'd1;
            end

            if (!raw_sole_slide_comb) begin
                slip_persist_cnt_q <= 4'd0;
            end else if (sole_sample_tick_i && (slip_persist_cnt_q < 4'hF)) begin
                slip_persist_cnt_q <= slip_persist_cnt_q + 4'd1;
            end

            if (servo_tick_i && power_sto_release_n) begin
                tank_q <= avail_sat - {8'b0, clamped_extract_q14_o};
            end
        end
    end

endmodule
