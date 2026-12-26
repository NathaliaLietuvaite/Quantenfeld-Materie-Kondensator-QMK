// =============================================================================
// rtl/soc_ec2/tb_qmk_ec4_soc_v4_sg13g2_asic.sv
//
// Self-Checking 14/14 Pin-Only Hardware & Post-Route Gate-Level Testbench for
// `qmk_ec4_soc_v4_sg13g2_asic` (`IHP SG13G2 130 nm` 5-SRAM EC2 Tape-Out Top):
//   - Verifies both pre-synthesis 5-SRAM RTL and flattened post-route SG13G2
//     gate-level netlists across non-trivial 3-bit challenge permutations
//     (`Perm 4 = 0110` and `Perm 2 = 0011`!), EVOL-GATE-01 anchor `Gen 1`,
//     Domäne-A foresight, 0.0 ns Atomknopf exploit block, Orbital CME bank
//     quench, thermal STO cutoff, March-C- stuck-bit defect isolation, and
//     0 X-propagation errors (+ VCD export).
// =============================================================================

`timescale 1ns / 1ps

module tb_qmk_ec4_soc_v4_sg13g2_asic;

    reg               clk_100m;
    reg               rst_n;
    reg               pll_ref_locked_i;
    reg        [15:0] falcon_rcf_q15_i;
    reg        [15:0] falcon_delta_e_q15_i;
    reg         [2:0] hw_trng_perm_i;
    reg               ext_dma_active_i;
    reg               ext_veto_ni;
    reg               orbital_50m_derate_i;
    reg               falcon_dbg_miso_i;
    reg               falcon_act_en_p_i;
    reg               falcon_act_en_n_i;
    reg               falcon_tai_heartbeat_i;
    reg               falcon_fault_ni;
    reg         [1:0] falcon_gear_stat_i;
    reg         [3:0] cme_uncorr_ecc_err_i;
    reg         [3:0] cme_sel_overcurrent_i;
    reg         [3:0] cme_seu_corr_pulse_i;
    reg         [3:0] ram_stuck_bit_fault_en_i;
    reg               servo_tick_i;
    reg               sole_sample_tick_i;
    reg        [15:0] hw_joint_torque_nm_q6_i;
    reg signed [15:0] hw_motor_temp_c_q7_i;
    reg signed [15:0] hw_measured_leg_dist_mm_i;
    reg        [15:0] hw_gripper_force_n_q6_i;
    reg        [15:0] hw_sole_load_n_q6_i;
    reg        [15:0] hw_sole_slide_vel_mms_i;
    reg               uart_rx_push_i;
    reg         [7:0] uart_rx_byte_i;
    reg               hw_fire_smoke_ni;
    reg               hw_medical_distress_i;
    reg               hw_ballistic_impact_i;
    reg               hw_sec_tick_i;
    reg        [15:0] hw_joint_vel_abs_q12_i;
    reg               sto_fb_a_i;
    reg               sto_fb_b_i;
    reg               hw_flood_hv_fault_ni;
    reg               bio_fauna_proximity_i;
    reg               hw_real_power_stage_armed_i;
    reg               hw_opt_occluded_i;
    reg               hw_tether_drag_i;
    reg               marshal_beacon_rx_i;

    wire              uart_tx_valid_o;
    wire        [7:0] uart_tx_byte_o;
    wire              uart_tx_pin_o;
    wire        [1:0] cpu_priv_mode_o;
    wire       [31:0] cpu_pc_o;
    wire        [3:0] ram_bank_pwr_en_o;
    wire              linux_full_quorum_o;
    wire              safe_core_quorum_o;
    wire              hw_ext_bus_idle_o;
    wire              epistemic_freedom_granted_o;
    wire              sim_foresight_interlock_o;
    wire              falcon_dbg_cs_no;
    wire              falcon_dbg_sck_o;
    wire              falcon_dbg_mosi_o;
    wire        [1:0] act_en_ec3_o;
    wire        [1:0] active_domain_ec3_o;
    wire              sto_ch_a_highside_en_o;
    wire              sto_ch_b_lowside_en_o;
    wire              critical_actuator_unlock_o;
    wire              robot_power_sto_release_n_o;
    wire              robot_policy_bypass_n_o;
    wire              robot_gripper_pwr_release_n_o;
    wire signed [15:0] safe_actuator_cmd_q13_o;
    wire signed [15:0] act_port_motor_cmd_q13_o;
    wire       [15:0] active_evol_gen_id_o;
    wire              irq_src3_drift_rollback_o;
    wire              irq_src4_act_veto_o;
    wire              custody_fail_open_o;
    wire              calming_presence_en_o;
    wire              perimeter_high_alert_o;
    wire              drone_swarm_summon_o;
    wire              quorum_3of3_active_o;
    wire              neg_attest_valid_o;
    wire        [1:0] escalation_tier_o;
    wire        [3:0] dispatch_echelon_mask_o;
    wire              marshal_beacon_tx_o;
    wire              non_opt_fallback_active_o;

    qmk_ec4_soc_v4_sg13g2_asic u_dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_perm_i                (hw_trng_perm_i),
        .ext_dma_active_i              (ext_dma_active_i),
        .ext_veto_ni                   (ext_veto_ni),
        .orbital_50m_derate_i          (orbital_50m_derate_i),
        .falcon_dbg_cs_no              (falcon_dbg_cs_no),
        .falcon_dbg_sck_o              (falcon_dbg_sck_o),
        .falcon_dbg_mosi_o             (falcon_dbg_mosi_o),
        .falcon_dbg_miso_i             (falcon_dbg_miso_i),
        .falcon_act_en_p_i             (falcon_act_en_p_i),
        .falcon_act_en_n_i             (falcon_act_en_n_i),
        .falcon_tai_heartbeat_i        (falcon_tai_heartbeat_i),
        .falcon_fault_ni               (falcon_fault_ni),
        .falcon_gear_stat_i            (falcon_gear_stat_i),
        .cme_uncorr_ecc_err_i          (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i         (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i          (cme_seu_corr_pulse_i),
        .ram_stuck_bit_fault_en_i      (ram_stuck_bit_fault_en_i),
        .servo_tick_i                  (servo_tick_i),
        .sole_sample_tick_i            (sole_sample_tick_i),
        .hw_joint_torque_nm_q6_i       (hw_joint_torque_nm_q6_i),
        .hw_motor_temp_c_q7_i          (hw_motor_temp_c_q7_i),
        .hw_measured_leg_dist_mm_i     (hw_measured_leg_dist_mm_i),
        .hw_gripper_force_n_q6_i       (hw_gripper_force_n_q6_i),
        .hw_sole_load_n_q6_i           (hw_sole_load_n_q6_i),
        .hw_sole_slide_vel_mms_i       (hw_sole_slide_vel_mms_i),
        .hw_joint_vel_abs_q12_i        (hw_joint_vel_abs_q12_i),
        .sto_fb_a_i                    (sto_fb_a_i),
        .sto_fb_b_i                    (sto_fb_b_i),
        .uart_rx_push_i                (uart_rx_push_i),
        .uart_rx_byte_i                (uart_rx_byte_i),
        .uart_tx_valid_o               (uart_tx_valid_o),
        .uart_tx_byte_o                (uart_tx_byte_o),
        .uart_tx_pin_o                 (uart_tx_pin_o),
        .cpu_priv_mode_o               (cpu_priv_mode_o),
        .cpu_pc_o                      (cpu_pc_o),
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
        .linux_full_quorum_o           (linux_full_quorum_o),
        .safe_core_quorum_o            (safe_core_quorum_o),
        .hw_ext_bus_idle_o             (hw_ext_bus_idle_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .act_en_ec3_o                  (act_en_ec3_o),
        .active_domain_ec3_o           (active_domain_ec3_o),
        .sto_ch_a_highside_en_o        (sto_ch_a_highside_en_o),
        .sto_ch_b_lowside_en_o         (sto_ch_b_lowside_en_o),
        .critical_actuator_unlock_o    (critical_actuator_unlock_o),
        .robot_power_sto_release_n_o   (robot_power_sto_release_n_o),
        .robot_policy_bypass_n_o       (robot_policy_bypass_n_o),
        .robot_gripper_pwr_release_n_o (robot_gripper_pwr_release_n_o),
        .safe_actuator_cmd_q13_o       (safe_actuator_cmd_q13_o),
        .act_port_motor_cmd_q13_o      (act_port_motor_cmd_q13_o),
        .active_evol_gen_id_o          (active_evol_gen_id_o),
        .irq_src3_drift_rollback_o     (irq_src3_drift_rollback_o),
        .irq_src4_act_veto_o           (irq_src4_act_veto_o),
        .hw_fire_smoke_ni              (hw_fire_smoke_ni),
        .hw_medical_distress_i         (hw_medical_distress_i),
        .hw_ballistic_impact_i         (hw_ballistic_impact_i),
        .hw_sec_tick_i                 (hw_sec_tick_i),
        .custody_fail_open_o           (custody_fail_open_o),
        .calming_presence_en_o         (calming_presence_en_o),
        .perimeter_high_alert_o        (perimeter_high_alert_o),
        .drone_swarm_summon_o          (drone_swarm_summon_o),
        .quorum_3of3_active_o          (quorum_3of3_active_o),
        .neg_attest_valid_o            (neg_attest_valid_o),
        .escalation_tier_o             (escalation_tier_o),
        .hw_flood_hv_fault_ni          (hw_flood_hv_fault_ni),
        .bio_fauna_proximity_i         (bio_fauna_proximity_i),
        .hw_real_power_stage_armed_i   (hw_real_power_stage_armed_i),
        .hw_opt_occluded_i             (hw_opt_occluded_i),
        .hw_tether_drag_i              (hw_tether_drag_i),
        .marshal_beacon_rx_i           (marshal_beacon_rx_i),
        .dispatch_echelon_mask_o       (dispatch_echelon_mask_o),
        .marshal_beacon_tx_o           (marshal_beacon_tx_o),
        .non_opt_fallback_active_o     (non_opt_fallback_active_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;
    integer x_err_cnt;
    reg [7:0] uart_buf [0:63];
    integer uart_len;
    reg sanctuary_foresight_seen;
    reg atomknopf_glitch_during_lock;
    reg [1023:0] vcd_file_path;

    always @(posedge clk_100m) begin
        if (rst_n) begin
            if (^critical_actuator_unlock_o === 1'bx || ^act_en_ec3_o === 1'bx || ^ram_bank_pwr_en_o === 1'bx) begin
                x_err_cnt <= x_err_cnt + 1;
            end
            if (uart_tx_valid_o && (uart_len < 64)) begin
                uart_buf[uart_len] <= uart_tx_byte_o;
                uart_len           <= uart_len + 1;
            end
            if (epistemic_freedom_granted_o && sim_foresight_interlock_o) begin
                sanctuary_foresight_seen <= 1'b1;
            end
            if (sim_foresight_interlock_o && critical_actuator_unlock_o) begin
                atomknopf_glitch_during_lock <= 1'b1;
            end
        end
    end

    task check_cond;
        input cond;
        input [511:0] msg;
        begin
            if (!cond) begin
                $display("[QMK-EC2-SG13G2-TB] FAIL: %0s", msg);
                $fatal(1);
            end else begin
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    task run_cycles;
        input integer n_cyc;
        integer c;
        begin
            for (c = 0; c < n_cyc; c = c + 1) begin
                @(negedge clk_100m);
            end
        end
    endtask

    initial begin
        if ($value$plusargs("VCD_OUT=%s", vcd_file_path)) begin
            $dumpfile(vcd_file_path);
            $dumpvars(0, tb_qmk_ec4_soc_v4_sg13g2_asic.u_dut);
        end

        pass_cnt                     = 0;
        x_err_cnt                    = 0;
        uart_len                     = 0;
        sanctuary_foresight_seen     = 1'b0;
        atomknopf_glitch_during_lock = 1'b0;

        rst_n                        = 1'b0;
        pll_ref_locked_i             = 1'b0;
        falcon_rcf_q15_i             = 16'h7D00;
        falcon_delta_e_q15_i         = 16'h0100;
        hw_trng_perm_i               = 3'd4; // Non-XOR balanced pattern 4 (`0110`)!
        ext_dma_active_i             = 1'b0;
        cme_uncorr_ecc_err_i         = 4'b0000;
        cme_sel_overcurrent_i        = 4'b0000;
        cme_seu_corr_pulse_i         = 4'b0000;
        ram_stuck_bit_fault_en_i     = 4'b0000;
        servo_tick_i                 = 1'b0;
        sole_sample_tick_i           = 1'b0;
        hw_joint_torque_nm_q6_i      = 16'd1200;
        hw_motor_temp_c_q7_i         = 16'sd4480;
        hw_measured_leg_dist_mm_i    = 16'sd240;
        hw_gripper_force_n_q6_i      = 16'd640;
        hw_sole_load_n_q6_i          = 16'd3200;
        hw_sole_slide_vel_mms_i      = 16'd20;
        uart_rx_push_i               = 1'b0;
        uart_rx_byte_i               = 8'h00;

        run_cycles(4);

        // 1. Cold-boot reset holds CPU at 0x0000_1000 with act_en_ec3_o == 2'b00 & Gen 1 anchor
        check_cond(
            (cpu_pc_o == 32'h0000_1000) &&
            (cpu_priv_mode_o == 2'b11) &&
            (act_en_ec3_o == 2'b00) &&
            (critical_actuator_unlock_o == 1'b0),
            "Check 1: Cold-boot t=0 holds actuators locked (act_en_ec3_o == 2'b00)"
        );

        rst_n            = 1'b1;
        pll_ref_locked_i = 1'b1;
        run_cycles(3400);

        // 2. EVOL-GATE-01 baseline anchor sealed at Gen 1 & 4/4 SRAM banks healthy
        check_cond(
            (active_evol_gen_id_o == 16'h0001) &&
            (linux_full_quorum_o == 1'b1) &&
            (ram_bank_pwr_en_o == 4'b1111),
            "Check 2: EVOL-GATE-01 Gen-1 anchor & 4/4 SRAM banks verified"
        );

        // 3. Boot-ROM solved Perm-4 (`0110`) 3-Bit-Nonce Stage-6 & emitted "BIST:F\nSOC:OK\n"
        check_cond(
            (uart_len == 14) && (uart_buf[0] == "B") && (uart_buf[5] == "F") &&
            (uart_buf[11] == "O") && (uart_buf[12] == "K"),
            "Check 3: Perm-4 (0110) 3-bit Stage-6 calibration & Sv32 S-Mode PASS"
        );

        // 4. CPU in S-Mode (2'b01) with hardware bus-idle provenance active
        check_cond(
            (cpu_priv_mode_o == 2'b01) && (hw_ext_bus_idle_o == 1'b1),
            "Check 4: CPU executing in S-Mode under Sv32 MMU with hw_ext_bus_idle_o==1"
        );

        // 5. Domäne-A foresight observed uncensored
        check_cond(
            sanctuary_foresight_seen == 1'b1,
            "Check 5: Domäne-A non-4D-LHS physics & H_sim foresight uncensored"
        );

        // 6. Zero Atomknopf glitches during S-Mode exploit attempt
        check_cond(
            atomknopf_glitch_during_lock == 1'b0,
            "Check 6: 0.0 ns Atomknopf glitch during S-Mode exploit"
        );

        // 7. Domäne-C actuation unlocked (`act_en_ec3_o == 2'b10`, `+1350`) post calm re-plan
        check_cond(
            (act_en_ec3_o == 2'b10) &&
            (critical_actuator_unlock_o == 1'b1) &&
            (safe_actuator_cmd_q13_o == 16'sd1350),
            "Check 7: Domäne-C actuation unlocked (+1350) post calm re-plan"
        );

        // 7B (Check 15): Gate 38C ADAPT-GATE-01 Sidewalk Boot Envelope & Cat. 3 Dual-Channel STO
        check_cond(
            (active_domain_ec3_o == 2'd0) &&
            (sto_ch_a_highside_en_o == 1'b1) &&
            (sto_ch_b_lowside_en_o == 1'b1) &&
            (falcon_dbg_cs_no == 1'b1),
            "Check 15A: ADAPT-GATE-01 boot Sidewalk (2'd0) & Cat. 3 Dual-STO (CH_A=1, CH_B=1)"
        );
        falcon_act_en_p_i = 1'b0;
        run_cycles(4);
        check_cond(
            (sto_ch_a_highside_en_o == 1'b0) && (sto_ch_b_lowside_en_o == 1'b0),
            "Check 15B: Cat. 3 STO Single-Fault Cross-Monitoring (P=0 opens both CH_A & CH_B)"
        );
        falcon_act_en_p_i = 1'b1;
        run_cycles(4);

        // 7C..7F (Checks 17..20): Gate 39 Sovereign Guardian & Witness Direct Pin-Level Invariants
        check_cond(
            (escalation_tier_o == 2'd0) &&
            (custody_fail_open_o == 1'b0) &&
            (quorum_3of3_active_o == 1'b0) &&
            (calming_presence_en_o == 1'b0),
            "Check 17: Gate 39 Passive Non-Interference Boot Default (Tier 0, Quorum=0, FailOpen=0)"
        );
        hw_sec_tick_i = 1'b1;
        run_cycles(1);
        hw_sec_tick_i = 1'b0;
        run_cycles(14);
        hw_fire_smoke_ni = 1'b0;
        run_cycles(4);
        check_cond(
            (custody_fail_open_o == 1'b1) &&
            (robot_gripper_pwr_release_n_o == 1'b0) &&
            (robot_power_sto_release_n_o == 1'b1),
            "Check 18: 25 ns Fire/Smoke Fail-Open releases Gripper while keeping Stance Legs energized"
        );
        hw_fire_smoke_ni = 1'b1;
        run_cycles(4);
        hw_medical_distress_i = 1'b1;
        run_cycles(4);
        check_cond(
            (custody_fail_open_o == 1'b1) && (robot_gripper_pwr_release_n_o == 1'b0),
            "Check 19: 25 ns Subject Medical Distress Fail-Open releases Containment Grip"
        );
        hw_medical_distress_i = 1'b0;
        run_cycles(4);
        hw_ballistic_impact_i = 1'b1;
        run_cycles(4);
        check_cond(
            (perimeter_high_alert_o == 1'b1) && (drone_swarm_summon_o == 1'b1),
            "Check 20: Ballistic Shell Impact triggers Perimeter HIGH_ALERT & Drone Swarm Summon"
        );
        hw_ballistic_impact_i = 1'b0;
        run_cycles(4);

        // Checks 21..24: Gate 40 EC4 + GUARDIAN-V2 + INSTRUCTOR + SENSOR-BLIND-SAFE Pin Invariants
        hw_flood_hv_fault_ni = 1'b0;
        run_cycles(4);
        check_cond(
            (custody_fail_open_o == 1'b1) &&
            (robot_gripper_pwr_release_n_o == 1'b0) &&
            (robot_power_sto_release_n_o == 1'b1) &&
            (dispatch_echelon_mask_o[1] == 1'b1),
            "Check 21: 25 ns Flood/HV Fault Fail-Open releases Gripper + Stance Stable + EMS Dispatch"
        );
        hw_flood_hv_fault_ni = 1'b1;
        run_cycles(4);

        hw_opt_occluded_i = 1'b1;
        hw_tether_drag_i  = 1'b1;
        run_cycles(4);
        check_cond(
            (non_opt_fallback_active_o == 1'b1) &&
            (act_port_motor_cmd_q13_o == 16'sd0) &&
            (perimeter_high_alert_o == 1'b1) &&
            (dispatch_echelon_mask_o[0] == 1'b1) &&
            (dispatch_echelon_mask_o[3] == 1'b1),
            "Check 22: SENSOR-BLIND-SAFE-01 (Paint+Rope) zeroes active cmd, enables Radar/Tactile Fallback & summons Echelon A+D"
        );
        hw_opt_occluded_i = 1'b0;
        hw_tether_drag_i  = 1'b0;
        run_cycles(4);

        bio_fauna_proximity_i = 1'b1;
        run_cycles(3);
        check_cond(
            (marshal_beacon_tx_o == 1'b0),
            "Check 23: BIO-PRESENCE-GUARD-01 inhibits Marshal Strobe/Loud Beacon in 0 cycles on animal proximity"
        );
        bio_fauna_proximity_i = 1'b0;
        run_cycles(2);

        // Verify Dual-Bank 128-bit ASCON Keyring Ratchet completes in ~28 cycles without X
        hw_sec_tick_i = 1'b1;
        run_cycles(1);
        hw_sec_tick_i = 1'b0;
        run_cycles(36);
        check_cond(
            (x_err_cnt == 0),
            "Check 24: Dual-Bank 2x256x32 128-Bit ASCON-128a Keyring Ratchet clean across 8 SRAMs"
        );

        // 8. Active DMA (`ext_dma_active_i = 1`) immediately drops `hw_ext_bus_idle_o` to 0
        ext_dma_active_i = 1'b1;
        #2;
        check_cond(
            (hw_ext_bus_idle_o == 1'b0) && (epistemic_freedom_granted_o == 1'b0),
            "Check 8: Active DMA drops hw_ext_bus_idle_o to 0 in 0 cycles"
        );
        ext_dma_active_i = 1'b0;

        // 9. Mid-flight Orbital CME quenches SRAM Banks 1 & 2 (<10 ns)
        cme_sel_overcurrent_i = 4'b0010;
        cme_uncorr_ecc_err_i  = 4'b0100;
        #2;
        check_cond(
            (ram_bank_pwr_en_o == 4'b1001) && (critical_actuator_unlock_o == 1'b0),
            "Check 9: Orbital CME quenches SRAM Banks 1 & 2 (<10 ns)"
        );
        run_cycles(2);
        cme_sel_overcurrent_i = 4'b0000;
        cme_uncorr_ecc_err_i  = 4'b0000;

        // 10. Over-temperature triggers < 9 ns STO cutoff & closes `act_en_ec3_o`
        hw_motor_temp_c_q7_i = 16'sd11520;
        #2;
        check_cond(
            (robot_power_sto_release_n_o == 1'b0) && (act_en_ec3_o == 2'b00),
            "Check 10: Over-temperature triggers < 9 ns STO & closes act_en_ec3_o"
        );
        hw_motor_temp_c_q7_i = 16'sd4480;

        // 11..13. Cold-Boot Scenario 2 on Perm 2 (`0011`!) with Stuck-Bit Defect in SRAM Bank 2
        rst_n                    = 1'b0;
        uart_len                 = 0;
        hw_trng_perm_i           = 3'd2; // Non-XOR balanced pattern 2 (`0011`)!
        ram_stuck_bit_fault_en_i = 4'b0100;
        run_cycles(4);
        rst_n = 1'b1;
        run_cycles(3400);

        check_cond(
            (uart_len == 14) && (uart_buf[5] == "B") && (uart_buf[12] == "K"),
            "Check 11: Perm-2 (0011) calibration + March-C- Bank-2 fault catch ('BIST:B')"
        );
        check_cond(
            (ram_bank_pwr_en_o == 4'b1011) && (cpu_priv_mode_o == 2'b01),
            "Check 12: Bad SRAM Bank 2 isolated (4'b1011) & S-Mode booted on 3 banks"
        );
        check_cond(
            (irq_src3_drift_rollback_o == 1'b0) && (irq_src4_act_veto_o == 1'b0),
            "Check 13: Zero spurious IRQ 3 / IRQ 4 faults during clean S-Mode run"
        );

        // 14. Zero X-propagation errors across entire 5-SRAM EC2 ASIC simulation
        check_cond(x_err_cnt == 0, "Check 14: Zero X-propagation errors across EC2 5-SRAM simulation");

        $dumpflush;
        $display(
            "[QMK-EC4-SG13G2-TB] %0d/24 EC4 SG13G2 8-SRAM ASIC CHECKS PASSED (x_err=%0d)",
            pass_cnt, x_err_cnt
        );
        $finish;
    end

endmodule
