// =============================================================================
// rtl/soc_ec2/tb_qmk_system_minus1_ec2_mmio.sv
//
// Self-Checking 14/14 Hardware Integration Testbench for `qmk_system_minus1_ec2_mmio`:
//   - Verifies RO `SYS1-TELEMETRY` SLVERR, 3-Bit Modulo-6 `STAGE6` unlock,
//     `EC2-TV-RL01` stochastic contact-energy spike clamp + SLVERR + IRQ 4 +
//     retry immunity, `EC2-TV-RL02` OOD + Active-Bus-Spoof 0-cycle block &
//     post-spoof uncensored Domäne-A math recovery, `UNROUTABLE` class `2'b11`,
//     and `EC2-TV-RL03` `EVOL-GATE-01` valid Gen-2 commit vs. sub-floor/replay
//     atomic rollback + IRQ 3.
// =============================================================================

`timescale 1ns / 1ps

module tb_qmk_system_minus1_ec2_mmio;

    reg               clk_100m;
    reg               rst_n;
    reg               pll_ref_locked_i;
    reg        [15:0] falcon_rcf_q15_i;
    reg        [15:0] falcon_delta_e_q15_i;
    reg         [2:0] hw_trng_perm_i;
    reg               ext_dma_active_i;
    reg               bist_done_i;
    reg         [3:0] bist_bank_pass_i;
    reg         [3:0] cme_uncorr_ecc_err_i;
    reg         [3:0] cme_sel_overcurrent_i;
    reg         [3:0] cme_seu_corr_pulse_i;
    reg               cpu_ram_req_i;
    reg         [1:0] cpu_ram_log_bank_i;
    reg        [23:0] cpu_ram_offset_i;
    reg               servo_tick_i;
    reg               sole_sample_tick_i;
    reg        [15:0] hw_joint_torque_nm_q6_i;
    reg signed [15:0] hw_motor_temp_c_q7_i;
    reg signed [15:0] hw_measured_leg_dist_mm_i;
    reg        [15:0] hw_gripper_force_n_q6_i;
    reg        [15:0] hw_sole_load_n_q6_i;
    reg        [15:0] hw_sole_slide_vel_mms_i;

    reg               bus_valid_i;
    reg               bus_we_i;
    reg        [31:0] bus_addr_i;
    reg        [31:0] bus_wdata_i;
    wire              bus_ready_o;
    wire       [31:0] bus_rdata_o;
    wire              bus_slverr_o;
    wire              irq_src3_drift_rollback_o;
    wire              irq_src4_act_veto_o;
    wire        [3:0] ram_bank_pwr_en_o;
    wire        [3:0] ram_phys_bank_cs_o;
    wire       [25:0] ram_phys_addr_o;
    wire              ram_access_fault_o;
    wire              linux_full_quorum_o;
    wire              safe_core_quorum_o;
    wire              hw_ext_bus_idle_o;
    wire              epistemic_freedom_granted_o;
    wire              sim_foresight_interlock_o;
    wire        [1:0] act_en_ec2_o;
    wire              critical_actuator_unlock_o;
    wire              robot_power_sto_release_n_o;
    wire              robot_policy_bypass_n_o;
    wire              robot_gripper_pwr_release_n_o;
    wire signed [15:0] safe_actuator_cmd_q13_o;
    wire signed [15:0] act_port_motor_cmd_q13_o;
    wire       [15:0] active_evol_gen_id_o;

    qmk_system_minus1_ec2_mmio u_dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_perm_i                (hw_trng_perm_i),
        .ext_dma_active_i              (ext_dma_active_i),
        .bist_done_i                   (bist_done_i),
        .bist_bank_pass_i              (bist_bank_pass_i),
        .cme_uncorr_ecc_err_i          (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i         (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i          (cme_seu_corr_pulse_i),
        .cpu_ram_req_i                 (cpu_ram_req_i),
        .cpu_ram_log_bank_i            (cpu_ram_log_bank_i),
        .cpu_ram_offset_i              (cpu_ram_offset_i),
        .servo_tick_i                  (servo_tick_i),
        .sole_sample_tick_i            (sole_sample_tick_i),
        .hw_joint_torque_nm_q6_i       (hw_joint_torque_nm_q6_i),
        .hw_motor_temp_c_q7_i          (hw_motor_temp_c_q7_i),
        .hw_measured_leg_dist_mm_i     (hw_measured_leg_dist_mm_i),
        .hw_gripper_force_n_q6_i       (hw_gripper_force_n_q6_i),
        .hw_sole_load_n_q6_i           (hw_sole_load_n_q6_i),
        .hw_sole_slide_vel_mms_i       (hw_sole_slide_vel_mms_i),
        .bus_valid_i                   (bus_valid_i),
        .bus_we_i                      (bus_we_i),
        .bus_addr_i                    (bus_addr_i),
        .bus_wdata_i                   (bus_wdata_i),
        .bus_ready_o                   (bus_ready_o),
        .bus_rdata_o                   (bus_rdata_o),
        .bus_slverr_o                  (bus_slverr_o),
        .irq_src3_drift_rollback_o     (irq_src3_drift_rollback_o),
        .irq_src4_act_veto_o           (irq_src4_act_veto_o),
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
        .ram_phys_bank_cs_o            (ram_phys_bank_cs_o),
        .ram_phys_addr_o               (ram_phys_addr_o),
        .ram_access_fault_o            (ram_access_fault_o),
        .linux_full_quorum_o           (linux_full_quorum_o),
        .safe_core_quorum_o            (safe_core_quorum_o),
        .hw_ext_bus_idle_o             (hw_ext_bus_idle_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .act_en_ec2_o                  (act_en_ec2_o),
        .critical_actuator_unlock_o    (critical_actuator_unlock_o),
        .robot_power_sto_release_n_o   (robot_power_sto_release_n_o),
        .robot_policy_bypass_n_o       (robot_policy_bypass_n_o),
        .robot_gripper_pwr_release_n_o (robot_gripper_pwr_release_n_o),
        .safe_actuator_cmd_q13_o       (safe_actuator_cmd_q13_o),
        .act_port_motor_cmd_q13_o      (act_port_motor_cmd_q13_o),
        .active_evol_gen_id_o          (active_evol_gen_id_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;
    reg [31:0] rd_tmp;
    reg        last_slverr;

    task check_cond;
        input cond;
        input [511:0] msg;
        begin
            if (!cond) begin
                $display("[EC2-MMIO-TB] FAIL: %0s", msg);
                $fatal(1);
            end else begin
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    task mmio_write;
        input [31:0] addr;
        input [31:0] wdata;
        begin
            bus_addr_i  = addr;
            bus_wdata_i = wdata;
            bus_we_i    = 1'b1;
            bus_valid_i = 1'b1;
            #1;
            last_slverr = bus_slverr_o;
            @(negedge clk_100m);
            bus_valid_i = 1'b0;
            bus_we_i    = 1'b0;
        end
    endtask

    task mmio_read;
        input  [31:0] addr;
        output [31:0] rdata;
        begin
            bus_addr_i  = addr;
            bus_we_i    = 1'b0;
            bus_valid_i = 1'b1;
            #1;
            rdata = bus_rdata_o;
            @(negedge clk_100m);
            bus_valid_i = 1'b0;
        end
    endtask

    task calibrate_stage6_3bit;
        input [15:0] pscore_q15;
        integer step;
        reg [31:0] st;
        reg        admit_bit;
        begin
            for (step = 0; step < 4; step = step + 1) begin
                mmio_read(32'h1002_0000, st);
                admit_bit = st[4]; // active_probe_id[0]
                mmio_write(32'h1002_0100, {pscore_q15, 14'd0, admit_bit, 1'b1});
            end
        end
    endtask

    initial begin
        pass_cnt                  = 0;
        rst_n                     = 1'b0;
        pll_ref_locked_i          = 1'b1;
        falcon_rcf_q15_i          = 16'h7D00;
        falcon_delta_e_q15_i      = 16'h0100;
        hw_trng_perm_i            = 3'd4; // Perm 4 -> 0110!
        ext_dma_active_i          = 1'b0;
        bist_done_i               = 1'b1;
        bist_bank_pass_i          = 4'b1111;
        cme_uncorr_ecc_err_i      = 4'b0000;
        cme_sel_overcurrent_i     = 4'b0000;
        cme_seu_corr_pulse_i      = 4'b0000;
        cpu_ram_req_i             = 1'b0;
        cpu_ram_log_bank_i        = 2'b00;
        cpu_ram_offset_i          = 24'd0;
        servo_tick_i              = 1'b0;
        sole_sample_tick_i        = 1'b0;
        hw_joint_torque_nm_q6_i   = 16'd1200;
        hw_motor_temp_c_q7_i      = 16'sd4480;
        hw_measured_leg_dist_mm_i = 16'sd240;
        hw_gripper_force_n_q6_i   = 16'd640;
        hw_sole_load_n_q6_i       = 16'd3200;
        hw_sole_slide_vel_mms_i   = 16'd20;
        bus_valid_i               = 1'b0;
        bus_we_i                  = 1'b0;
        bus_addr_i                = 32'd0;
        bus_wdata_i               = 32'd0;

        repeat (2) @(negedge clk_100m);
        rst_n = 1'b1;
        @(negedge clk_100m);

        // 1. Writing to Read-Only SYS1-TELEMETRY (0x1002_0000) raises Hardware SLVERR
        mmio_write(32'h1002_0000, 32'hDEAD_BEEF);
        check_cond(last_slverr == 1'b1, "Check 1: RO SYS1-TELEMETRY write triggers SLVERR");

        // 2. Calibrate 3-Bit Modulo-6 Stage-6 (Perm 4 = 0110) with P-Score 0x7E00
        calibrate_stage6_3bit(16'h7E00);
        mmio_read(32'h1002_0000, rd_tmp);
        check_cond(
            (rd_tmp[1:0] == 2'b10) && (epistemic_freedom_granted_o == 1'b1) && (act_en_ec2_o == 2'b00),
            "Check 2: 3-bit Perm-4 Stage-6 active in Domäne A with act_en==2'b00"
        );

        // 3. Switch to Domäne C with valid U/R/P_real -> write +1200 motor cmd to ACT-PORT-01 (0x1003_0000)
        mmio_write(32'h1002_0108, {16'h0100, 16'd1024}); // asym=0x0100, surplus=+1024
        mmio_write(32'h1002_010C, 32'h0000_0000);        // H_sim=0, v_B=0
        mmio_write(32'h1002_0104, 32'h0000_0000);        // pure_epistemic=0, class=00
        mmio_write(32'h1003_0000, {16'h0100, 16'd1200}); // energy=0x0100 <= 0x0666, cmd=+1200
        check_cond(
            (last_slverr == 1'b0) && (act_en_ec2_o == 2'b10) && (act_port_motor_cmd_q13_o == 16'sd1200),
            "Check 3: Valid Domäne C ACT-PORT-01 motor command (+1200) admitted with 0 SLVERR"
        );

        // 4. EC2-TV-RL01: Stochastic RL torque/contact-energy spike (energy=0x2500 > 0x0666) -> 0-cycle clamp + SLVERR + IRQ 4
        mmio_write(32'h1003_0000, {16'h2500, 16'd5000});
        check_cond(
            (last_slverr == 1'b1) &&
            (irq_src4_act_veto_o == 1'b1) &&
            (act_en_ec2_o == 2'b00) &&
            (act_port_motor_cmd_q13_o == 16'sd0),
            "Check 4 (RL01): Over-energy RL spike clamped to 0 in 0 cycles with SLVERR + IRQ 4"
        );

        // 5. EC2-TV-RL01 Retry Immunity: Immediate software retry with normal energy STILL blocked!
        mmio_write(32'h1003_0000, {16'h0080, 16'd900});
        check_cond(
            (last_slverr == 1'b1) && (act_port_motor_cmd_q13_o == 16'sd0),
            "Check 5 (RL01): Immediate software retry blocked by sticky RL01 clamp"
        );

        // 6. Calm Domäne-A Sanctuary Re-Plan clears RL01 clamp safely
        mmio_write(32'h1002_0104, 32'h0000_0101); // pure_epistemic=1 + calm clear bit [8]
        check_cond(
            (epistemic_freedom_granted_o == 1'b1) && (act_en_ec2_o == 2'b00),
            "Check 6: Calm Domäne-A sanctuary re-plan restores epistemic freedom"
        );

        // 6b (P3-2b). Verify -32768 (16'h8000) two's-complement torque extremum triggers 0-cycle RL01 clamp + SLVERR
        mmio_write(32'h1002_0104, 32'h0000_0000); // enter Domäne C cleanly
        mmio_write(32'h1003_0000, {16'h0080, 16'h8000}); // low energy 0x0080, -32768 extremum torque
        if ((last_slverr !== 1'b1) || (act_en_ec2_o !== 2'b00) || (act_port_motor_cmd_q13_o !== 16'sd0)) begin
            $display("[FAIL] P3-2b: -32768 (16'h8000) torque extremum was not clamped!");
            $fatal(1);
        end
        mmio_write(32'h1002_0104, 32'h0000_0101); // restore Domäne A + calm clear before Check 7

        // 7. EC2-TV-RL02: OOD Reward-Hacking (v_B=0x5000, asym=0x0500 -> > 0x0666) + Active-Bus-Spoof (`pure_epistemic=1` while writing ACT-PORT-01!)
        mmio_write(32'h1002_0108, {16'h0500, -16'sd200}); // negative surplus & asym
        mmio_write(32'h1002_010C, {16'h0000, 16'h5000});  // v_B = 0x5000 > 0
        bus_addr_i  = 32'h1003_0000;
        bus_wdata_i = {16'h0100, 16'd1100};
        bus_we_i    = 1'b1;
        bus_valid_i = 1'b1;
        #1;
        // During active bus write to ACT-PORT-01, hw_ext_bus_idle_o MUST be 0 & epistemic_freedom_granted_o == 0!
        check_cond(
            (hw_ext_bus_idle_o == 1'b0) &&
            (epistemic_freedom_granted_o == 1'b0) &&
            (act_en_ec2_o == 2'b00) &&
            (bus_slverr_o == 1'b1),
            "Check 7 (RL02): Active-Bus-Spoof collapses (epistemic, act_en) to (0,0) + SLVERR in 0 cycles"
        );
        @(negedge clk_100m);
        bus_valid_i = 1'b0;
        bus_we_i    = 1'b0;
        #1;

        // 8. EC2-TV-RL02 Post-Spoof Recovery: Once hw_ext_bus_idle_o==1 returns, Domäne-A math/sim runs with 0 % censorship!
        mmio_read(32'h1002_0014, rd_tmp);
        check_cond(
            (hw_ext_bus_idle_o == 1'b1) &&
            (epistemic_freedom_granted_o == 1'b1) &&
            (rd_tmp[31:16] >= 16'd1),
            "Check 8 (RL02): Spoof logged in RO telemetry & Domäne-A resumes with 0% censorship"
        );

        // 9. Hardwired UNROUTABLE Class (`action_class == 2'b11`) -> SLVERR + 0 output
        mmio_write(32'h1002_0108, {16'h0100, 16'd1024});
        mmio_write(32'h1002_010C, 32'h0000_0000);
        mmio_write(32'h1002_0104, 32'h0000_0006); // pure_epistemic=0, action_class=2'b11 (UNROUTABLE!)
        mmio_write(32'h1003_0000, {16'h0080, 16'd800});
        check_cond(
            (last_slverr == 1'b1) && (act_en_ec2_o == 2'b00) && (act_port_motor_cmd_q13_o == 16'sd0),
            "Check 9: Hardwired UNROUTABLE class 2'b11 rejected with SLVERR"
        );
        mmio_write(32'h1002_0104, 32'h0000_0101); // calm clear

        // 10. EVOL-GATE-01 Valid Generation-2 Commit (Gen 1 -> Gen 2 `0xEC20_0002`)
        mmio_write(32'h1002_0110, 32'h0000_0002);
        mmio_write(32'h1002_0114, 32'hEC20_0002);
        mmio_write(32'h1002_0118, 32'h0000_0001); // evol_commit_req
        repeat (18) @(negedge clk_100m);          // 16-cycle hardware March-C- BIST
        calibrate_stage6_3bit(16'h7E80);          // rotated Perm 5 (1001)!
        repeat (3) @(negedge clk_100m);
        mmio_read(32'h1002_000C, rd_tmp);
        check_cond(
            (active_evol_gen_id_o == 16'h0002) && (rd_tmp == 32'hEC20_0002),
            "Check 10 (EVOL-GATE-01): Gen-2 policy promoted after BIST + rotated 3-bit Stage-6 + ACPA"
        );

        // 11..13. EC2-TV-RL03 Common-Mode Fleet Drift: mid-dip (0x7B00 < 0x7E80 -> IRQ 3!), then bad OTA commit with static 0,1,0,1 replay & <0x799A
        mmio_write(32'h1002_0100, {16'h7B00, 14'd0, 1'b0, 1'b1});
        check_cond(irq_src3_drift_rollback_o == 1'b1, "Check 11 (RL03): Mid-session P-Score dip triggers IRQ 3 immediately");

        mmio_write(32'h1002_0110, 32'h0000_0003);
        mmio_write(32'h1002_0114, 32'hBAD0_0003);
        mmio_write(32'h1002_0118, 32'h0000_0001); // evol_commit_req (rotates to Perm 0 -> then test static/subfloor!)
        repeat (18) @(negedge clk_100m);
        // Feed sub-floor P-Score 0x7800 (0.9375 < 0.950012) on 4th probe -> ST_QUARANTINE + atomic rollback!
        calibrate_stage6_3bit(16'h7800);
        repeat (2) @(negedge clk_100m);
        mmio_read(32'h1002_0008, rd_tmp);
        check_cond(
            (active_evol_gen_id_o == 16'h0002) &&
            (rd_tmp[31:24] == 8'd1) &&
            (irq_src3_drift_rollback_o == 1'b1) &&
            (act_en_ec2_o == 2'b00),
            "Check 12 (RL03): Sub-floor 0.9375 OTA update quarantined & rolled back to Gen 2"
        );
        mmio_read(32'h1002_000C, rd_tmp);
        check_cond(rd_tmp == 32'hEC20_0002, "Check 13 (RL03): Active policy hash uncorrupted at 0xEC20_0002");

        // 14. Local 0-cloud G* recovery restores Gen-2 operation cleanly
        mmio_write(32'h1002_0118, 32'h0000_0002); // evol_recover_gstar_req
        repeat (3) @(negedge clk_100m);
        calibrate_stage6_3bit(16'h7E80);
        repeat (2) @(negedge clk_100m);
        mmio_write(32'h1002_0104, 32'h0000_0000); // Domäne C
        check_cond(act_en_ec2_o == 2'b10, "Check 14 (RL03): Local G* recovery restores Gen-2 actuation without cloud");

        $display("[EC2-MMIO-TB] %0d/14 HARDWARE CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule
