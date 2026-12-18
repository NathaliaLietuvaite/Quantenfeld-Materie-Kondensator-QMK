`timescale 1ns / 1ps

module tb_robot_odos_supervisor;

    logic               clk_100mhz               = 1'b0;
    logic               rst_n                    = 1'b0;
    logic               pll_ref_locked           = 1'b0;
    logic               servo_tick_i             = 1'b0;
    logic               sole_sample_tick_i       = 1'b0;
    logic               heartbeat_pulse_i        = 1'b0;
    logic               heartbeat_timeout_i      = 1'b0;
    logic [15:0]        falcon_rcf_q15_i         = 16'h7E14;   // 0.9850
    logic [15:0]        falcon_delta_e_q15_i     = 16'h0189;   // 0.0120
    logic               nct_teleop_en_i          = 1'b0;
    logic signed [15:0] nct_chsh_s_q13_i         = 16'sd22830; // +2.7869
    logic signed [15:0] policy_joint_cmd_q13_i   = 16'sd4096;  // +0.50 rad
    logic signed [15:0] q_safe_idle_q13_i        = 16'sd512;   // +0.0625 rad balanced idle
    logic signed [15:0] q_safe_crouch_q13_i      = -16'sd3200; // compliant crouch knee target
    logic [15:0]        joint_max_torque_nm_q6_i = 16'd2560;   // 40.0 N*m
    logic signed [15:0] motor_max_temp_c_q7_i    = 16'sd7680;  // +60.0 C
    logic               stance_right_i           = 1'b0;
    logic               capsule_hard_veto_en_i   = 1'b0;
    logic signed [15:0] shank_dx_mm_i            = 16'sd20;    // < 140 mm sagittal overlap
    logic signed [15:0] left_shank_y_cmd_mm_i    = 16'sd100;
    logic signed [15:0] right_shank_y_cmd_mm_i   = -16'sd100;  // 200 mm clearance >= 110 mm
    logic signed [15:0] measured_leg_dist_mm_i   = 16'sd200;
    logic [15:0]        gripper_force_n_q6_i     = 16'd960;    // 15.0 N normal grasp
    logic               gripper_slip_detected_i  = 1'b0;
    logic               gripper_unrecov_slip_i   = 1'b0;
    logic [15:0]        sole_total_load_n_q6_i   = 16'd22400;  // 350.0 N stance load
    logic [15:0]        sole_horiz_slip_mms_i    = 16'd20;     // 0.02 m/s nominal micro-creep
    logic               sole_zmp_tip_hazard_i    = 1'b0;
    logic [15:0]        dissipated_energy_q14_i  = 16'd400;
    logic [15:0]        requested_extract_q14_i  = 16'd250;

    logic [7:0]         safety_fault_vec_o;
    logic               power_sto_release_n;
    logic               policy_bypass_n;
    logic               gripper_power_release_n;
    logic               safe_idle_active_o;
    logic               safe_crouch_active_o;
    logic signed [15:0] cmd_joint_target_q13_o;
    logic signed [15:0] left_shank_y_safe_mm_o;
    logic signed [15:0] right_shank_y_safe_mm_o;
    logic               capsule_projected_o;
    logic [2:0]         zmq_tactile_flags_o;
    logic [3:0]         sole_slip_cnt_o;
    logic [23:0]        watchdog_cnt_o;
    logic [23:0]        passivity_tank_q14_o;
    logic [15:0]        clamped_extract_q14_o;
    logic               tdpc_damping_active_o;

    always #5.0 clk_100mhz = ~clk_100mhz;

    robot_odos_supervisor #(
        .WATCHDOG_TIMEOUT_CYC(24'd4),
        .SOLE_SLIP_PERSIST_SAMPLES(4'd7)
    ) dut (
        .clk_100mhz              (clk_100mhz),
        .rst_n                   (rst_n),
        .pll_ref_locked          (pll_ref_locked),
        .servo_tick_i            (servo_tick_i),
        .sole_sample_tick_i      (sole_sample_tick_i),
        .heartbeat_pulse_i       (heartbeat_pulse_i),
        .heartbeat_timeout_i     (heartbeat_timeout_i),
        .falcon_rcf_q15_i        (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i    (falcon_delta_e_q15_i),
        .nct_teleop_en_i         (nct_teleop_en_i),
        .nct_chsh_s_q13_i        (nct_chsh_s_q13_i),
        .policy_joint_cmd_q13_i  (policy_joint_cmd_q13_i),
        .q_safe_idle_q13_i       (q_safe_idle_q13_i),
        .q_safe_crouch_q13_i     (q_safe_crouch_q13_i),
        .joint_max_torque_nm_q6_i(joint_max_torque_nm_q6_i),
        .motor_max_temp_c_q7_i   (motor_max_temp_c_q7_i),
        .stance_right_i          (stance_right_i),
        .capsule_hard_veto_en_i  (capsule_hard_veto_en_i),
        .shank_dx_mm_i           (shank_dx_mm_i),
        .left_shank_y_cmd_mm_i   (left_shank_y_cmd_mm_i),
        .right_shank_y_cmd_mm_i  (right_shank_y_cmd_mm_i),
        .measured_leg_dist_mm_i  (measured_leg_dist_mm_i),
        .gripper_force_n_q6_i    (gripper_force_n_q6_i),
        .gripper_slip_detected_i (gripper_slip_detected_i),
        .gripper_unrecov_slip_i  (gripper_unrecov_slip_i),
        .sole_total_load_n_q6_i  (sole_total_load_n_q6_i),
        .sole_horiz_slip_mms_i   (sole_horiz_slip_mms_i),
        .sole_zmp_tip_hazard_i   (sole_zmp_tip_hazard_i),
        .dissipated_energy_q14_i (dissipated_energy_q14_i),
        .requested_extract_q14_i (requested_extract_q14_i),
        .safety_fault_vec_o      (safety_fault_vec_o),
        .power_sto_release_n     (power_sto_release_n),
        .policy_bypass_n         (policy_bypass_n),
        .gripper_power_release_n (gripper_power_release_n),
        .safe_idle_active_o      (safe_idle_active_o),
        .safe_crouch_active_o    (safe_crouch_active_o),
        .cmd_joint_target_q13_o  (cmd_joint_target_q13_o),
        .left_shank_y_safe_mm_o  (left_shank_y_safe_mm_o),
        .right_shank_y_safe_mm_o (right_shank_y_safe_mm_o),
        .capsule_projected_o     (capsule_projected_o),
        .zmq_tactile_flags_o     (zmq_tactile_flags_o),
        .sole_slip_cnt_o         (sole_slip_cnt_o),
        .watchdog_cnt_o          (watchdog_cnt_o),
        .passivity_tank_q14_o    (passivity_tank_q14_o),
        .clamped_extract_q14_o   (clamped_extract_q14_o),
        .tdpc_damping_active_o   (tdpc_damping_active_o)
    );

    task automatic fail_if(input bit cond, input string msg);
        if (cond) begin
            $display("[FAIL] %s", msg);
            $fatal(1);
        end
    endtask

    integer cyc;

    initial begin
        // RBT-T1: Reset fail-closed (both STO & SS1/SS2 low)
        #12.0;
        fail_if(power_sto_release_n !== 1'b0, "T1: STO must be 0 in reset");
        fail_if(policy_bypass_n !== 1'b0, "T1: policy_bypass_n must be 0 in reset");
        fail_if(cmd_joint_target_q13_o !== q_safe_idle_q13_i, "T1: reset target != q_safe_idle");

        // RBT-T2: Nominal 50 Hz policy pass-through
        @(negedge clk_100mhz);
        rst_n             = 1'b1;
        pll_ref_locked    = 1'b1;
        servo_tick_i      = 1'b1;
        heartbeat_pulse_i = 1'b1;
        #0.2;
        fail_if(power_sto_release_n !== 1'b1, "T2: nominal STO release failed");
        fail_if(policy_bypass_n !== 1'b1, "T2: nominal policy_bypass_n release failed");
        fail_if(gripper_power_release_n !== 1'b1, "T2: nominal gripper release failed");
        fail_if(cmd_joint_target_q13_o !== 16'sd4096, "T2: policy joint pass-through failed");

        // RBT-T3: INV-RBT-01 Hannaford-Ryu Passivity Tank Clamp
        @(posedge clk_100mhz);
        #0.2;
        fail_if(passivity_tank_q14_o !== 24'd4246, "T3a: tank update != 4246");
        @(negedge clk_100mhz);
        dissipated_energy_q14_i = 16'd54;
        requested_extract_q14_i = 16'd9000;
        #0.2;
        fail_if(tdpc_damping_active_o !== 1'b1, "T3b: TDPC clamp flag failed");
        fail_if(clamped_extract_q14_o !== 16'd4300, "T3b: clamped extract != 4300");
        @(posedge clk_100mhz);
        #0.2;
        fail_if(passivity_tank_q14_o !== 24'd0, "T3c: post-clamp tank != 0");
        requested_extract_q14_i = 16'd0;

        // RBT-T4: INV-RBT-02 Left-Stance Capsule Projection (loaded left foot invariant, right projected)
        @(negedge clk_100mhz);
        stance_right_i         = 1'b0;
        shank_dx_mm_i          = 16'sd30;
        left_shank_y_cmd_mm_i  = 16'sd80;
        right_shank_y_cmd_mm_i = 16'sd10;
        #0.2;
        fail_if(capsule_projected_o !== 1'b1, "T4a: left-stance projection flag failed");
        fail_if(left_shank_y_safe_mm_o !== 16'sd80, "T4b: loaded left stance foot must not move!");
        fail_if(right_shank_y_safe_mm_o !== -16'sd30, "T4c: right swing foot != -30 mm");

        // RBT-T5: INV-RBT-02 Right-Stance Capsule Projection & Sagittal Corridor Gate (|dx| >= 140 mm)
        stance_right_i = 1'b1;
        #0.2;
        fail_if(right_shank_y_safe_mm_o !== 16'sd10, "T5a: loaded right stance foot must not move!");
        fail_if(left_shank_y_safe_mm_o !== 16'sd120, "T5b: left swing foot 10 + 110 != +120 mm");
        shank_dx_mm_i = 16'sd160; // Fore-aft separated stride in narrow doorway -> no projection!
        #0.2;
        fail_if(capsule_projected_o !== 1'b0, "T5c: sagittal clearance >= 140 mm must bypass projection");
        fail_if(left_shank_y_safe_mm_o !== 16'sd80, "T5d: sagittal bypass must pass raw left cmd");
        shank_dx_mm_i          = 16'sd20;
        stance_right_i         = 1'b0;
        left_shank_y_cmd_mm_i  = 16'sd100;
        right_shank_y_cmd_mm_i = -16'sd100;

        // RBT-T6: Physical Shank Crash (<110 mm with overlap) -> Fatal STO (power_sto_release_n == 0)
        measured_leg_dist_mm_i = 16'sd109;
        #0.1;
        fail_if(safety_fault_vec_o[5] !== 1'b1, "T6a: Bit 5 physical crash failed");
        fail_if(power_sto_release_n !== 1'b0, "T6b: physical crash must trip STO");
        measured_leg_dist_mm_i = 16'sd200;
        #0.1;

        // RBT-T7: Motor Thermal > +85.0 C (10881 SQ8.7) -> Fatal STO (power_sto_release_n == 0)
        motor_max_temp_c_q7_i = 16'sd10881;
        #0.1;
        fail_if(power_sto_release_n !== 1'b0, "T7: >85 C must trip fatal STO");
        motor_max_temp_c_q7_i = 16'sd7680;
        #0.1;

        // RBT-T8: UQ1.15 Delta-E Exact Boundary 16'h0666 PASS vs 16'h0667 Fatal STO
        falcon_delta_e_q15_i = 16'h0666;
        #0.1;
        fail_if(power_sto_release_n !== 1'b1, "T8a: Delta-E 0x0666 must pass");
        falcon_delta_e_q15_i = 16'h0667;
        #0.1;
        fail_if(power_sto_release_n !== 1'b0, "T8b: Delta-E 0x0667 must trip fatal STO");
        falcon_delta_e_q15_i = 16'h0189;
        #0.1;

        // RBT-T9: Teleop CHSH Drop -> SS1/SS2 Safe-Idle with LEGS ENERGIZED (power_sto_release_n == 1!)
        nct_teleop_en_i  = 1'b1;
        nct_chsh_s_q13_i = 16'sd11174; // Eve 1.3640 < 2.20
        #0.1;
        fail_if(policy_bypass_n !== 1'b0, "T9a: CHSH drop must decouple policy in 0 cycles");
        fail_if(power_sto_release_n !== 1'b1, "T9b: CHSH drop MUST keep leg actuators energized (STO==1)!");
        fail_if(cmd_joint_target_q13_o !== q_safe_idle_q13_i, "T9c: CHSH drop must mux to q_safe_idle");
        nct_teleop_en_i = 1'b0;
        #0.1;

        // RBT-T10: Gripper Overload (>60 N) -> Cuts ONLY Gripper Rail; Leg STO Stays 1!
        gripper_force_n_q6_i = 16'd3841;
        #0.1;
        fail_if(gripper_power_release_n !== 1'b0, "T10a: gripper rail must cut in 0 cycles");
        fail_if(power_sto_release_n !== 1'b1, "T10b: gripper overload MUST NOT cut leg power (STO==1)!");
        fail_if(policy_bypass_n !== 1'b0, "T10c: policy_bypass_n must drop on Bit 6");
        gripper_force_n_q6_i = 16'd960;
        #0.1;

        // RBT-T11: Heel-Strike 2 ms Transient (4 samples < 7 @ 2 kHz) Rides Through Without False Crouch!
        @(negedge clk_100mhz);
        sole_sample_tick_i     = 1'b1;
        sole_total_load_n_q6_i = 16'd1500;
        sole_horiz_slip_mms_i  = 16'd450;
        for (cyc = 0; cyc < 4; cyc = cyc + 1) begin
            @(posedge clk_100mhz);
            #0.2;
            fail_if(safe_crouch_active_o !== 1'b0, "T11a: <7 samples heel transient must not false-trip crouch");
        end
        // Heel settles -> counter resets to 0
        @(negedge clk_100mhz);
        sole_horiz_slip_mms_i = 16'd20;
        @(posedge clk_100mhz);
        #0.2;
        fail_if(sole_slip_cnt_o !== 4'd0, "T11b: grip recovery must reset slip persistence counter to 0");

        // RBT-T12: Sustained Stair Slip (7 samples = 3.5 ms @ 2 kHz) -> SS1/SS2 Safe-Crouch with LEGS ENERGIZED!
        @(negedge clk_100mhz);
        sole_horiz_slip_mms_i = 16'd450;
        for (cyc = 0; cyc < 6; cyc = cyc + 1) begin
            @(posedge clk_100mhz);
            #0.2;
        end
        // On 7th sample (projected combinational count == 7), Safe-Crouch engages with STO == 1!
        fail_if(safe_crouch_active_o !== 1'b1, "T12a: 7th slip sample (3.5 ms) must engage Safe-Crouch");
        fail_if(power_sto_release_n !== 1'b1, "T12b: Safe-Crouch MUST keep leg actuators energized (STO==1)!");
        fail_if(policy_bypass_n !== 1'b0, "T12c: Safe-Crouch must decouple policy");
        fail_if(cmd_joint_target_q13_o !== q_safe_crouch_q13_i, "T12d: joint mux must command q_safe_crouch");
        sole_horiz_slip_mms_i = 16'd20;
        sole_sample_tick_i    = 1'b0;
        #0.2;

        // RBT-T13: Watchdog Expiry -> SS1/SS2 Safe-Idle with LEGS ENERGIZED (power_sto_release_n == 1!)
        @(negedge clk_100mhz);
        heartbeat_pulse_i = 1'b0;
        for (cyc = 0; cyc < 4; cyc = cyc + 1) begin
            @(posedge clk_100mhz);
            #0.2;
        end
        fail_if(safe_idle_active_o !== 1'b1, "T13a: watchdog timeout must assert safe_idle_active_o");
        fail_if(power_sto_release_n !== 1'b1, "T13b: watchdog Safe-Idle MUST keep leg actuators energized!");
        fail_if(policy_bypass_n !== 1'b0, "T13c: watchdog must decouple policy");
        fail_if(cmd_joint_target_q13_o !== q_safe_idle_q13_i, "T13d: mux must command q_safe_idle");

        // RBT-T14: Heartbeat Recovery
        @(negedge clk_100mhz);
        heartbeat_pulse_i = 1'b1;
        @(posedge clk_100mhz);
        #0.2;
        fail_if(policy_bypass_n !== 1'b1, "T14: policy_bypass_n must recover on valid heartbeat");
        fail_if(cmd_joint_target_q13_o !== 16'sd4096, "T14: nominal joint tracking must resume");

        $display("[VMAX12-ROBOT-GATE-01-RTL-TB] 14/14 HARDWARE SIMULATION CHECKS PASSED");
        $finish;
    end

endmodule
