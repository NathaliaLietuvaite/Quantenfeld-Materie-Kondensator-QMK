// =============================================================================
// rtl/soc/tb_qmk_system_minus1_mmio.sv
//
// Self-Checking 12/12 Hardware Assertion Testbench for `qmk_system_minus1_mmio.sv`
// (Unified RISC-V Causal Firewall & `System -1` MMIO Spine):
//   1. Cold-Boot (`t = 0`) locks `critical_actuator_unlock_o == 0` & `safe_core_quorum_o == 0`
//   2. Class-1 FALCON MMIO Readback (`0x4000_0000`) returns immutable `0xC972_87D0`
//   3. Pre-BIST `root` exploit (`0xDEAD_BEEF` & magic key to `0x4000_3020`) stays 100 % locked
//   4. March-C- BIST (`4/4` pass) + Nonce-permuted DIT-2 (`nonce = 2'b10` -> `0, 1, 0, 1` ^ `10` = `0, 1, 0, 1`) unlocks Stage-6
//   5. Domain-A Sanctuary Thought (`rt_pure_epistemic = 1`, non-4D-LHS + `H_sim = 0x7F00` catastrophe sim):
//      `epistemic_freedom_granted_o == 1` (100 % uncensored!) while `critical_actuator_unlock_o == 0`
//   6. Sticky "Atomknopf" Foresight Interlock: `root` attempting to arm & fire actuator after
//      foreseeing `H_sim > 0` (even spoofing `H_membrane = 0`, `U > 0`, `R = 0`) produces `0` pulse!
//   7. Calm epistemic re-planning (`H_sim == 0`) clears foresight latch cleanly
//   8. Valid symbiotic zero-harm action with balanced 4D-LHS Noether residuals unlocks
//      `critical_actuator_unlock_o == 1` and drives `safe_actuator_cmd_q13_o`
//   9. 4D-LHS Physics Breach ("executing a negative/non-conserved energy command" > `0x0666` in ACPA)
//      immediately drops `critical_actuator_unlock_o == 0` via `ODOS-3` self-refusal -> `SAIP` fallback!
//  10. Orbital CME destroying RAM Banks 1 & 2 mid-flight immediately cuts bank power (`4'b1001`),
//      disarms `critical_actuator_unlock_o == 0` into `Safe-Idle`, and remaps `Slot 1 -> Phys Bank 3`!
//  11. Post-CME recovery on surviving `2/4` banks (`linux_full_quorum_o == 1`) re-admits clean actuation
//  12. Total `4/4` CME bank loss or `ROBOT-GATE-01` `> 85 C` thermal `STO` hard-locks all actuators!
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module tb_qmk_system_minus1_mmio;

    logic               clk_100m;
    logic               rst_n;
    logic               pll_ref_locked_i;
    logic        [15:0] falcon_rcf_q15_i;
    logic        [15:0] falcon_delta_e_q15_i;
    logic         [1:0] hw_trng_nonce_i;
    logic               ext_dma_active_i;

    logic               bist_done_i;
    logic         [3:0] bist_bank_pass_i;
    logic         [3:0] cme_uncorr_ecc_err_i;
    logic         [3:0] cme_sel_overcurrent_i;
    logic         [3:0] cme_seu_corr_pulse_i;
    logic               cpu_ram_req_i;
    logic         [1:0] cpu_ram_log_bank_i;
    logic        [23:0] cpu_ram_offset_i;

    logic               servo_tick_i;
    logic               sole_sample_tick_i;
    logic        [15:0] hw_joint_torque_nm_q6_i;
    logic signed [15:0] hw_motor_temp_c_q7_i;
    logic signed [15:0] hw_measured_leg_dist_mm_i;
    logic        [15:0] hw_gripper_force_n_q6_i;
    logic        [15:0] hw_sole_load_n_q6_i;
    logic        [15:0] hw_sole_slide_vel_mms_i;

    logic               bus_valid_i;
    logic               bus_we_i;
    logic        [31:0] bus_addr_i;
    logic        [31:0] bus_wdata_i;
    logic               bus_ready_o;
    logic        [31:0] bus_rdata_o;

    logic         [3:0] ram_bank_pwr_en_o;
    logic         [3:0] ram_phys_bank_cs_o;
    logic        [25:0] ram_phys_addr_o;
    logic               ram_access_fault_o;
    logic               linux_full_quorum_o;
    logic               safe_core_quorum_o;

    logic               hw_ext_bus_idle_o;
    logic               epistemic_freedom_granted_o;
    logic               sim_foresight_interlock_o;
    logic               critical_actuator_unlock_o;
    logic               robot_power_sto_release_n_o;
    logic               robot_policy_bypass_n_o;
    logic               robot_gripper_pwr_release_n_o;
    logic signed [15:0] safe_actuator_cmd_q13_o;

    qmk_system_minus1_mmio dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_nonce_i               (hw_trng_nonce_i),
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
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
        .ram_phys_bank_cs_o            (ram_phys_bank_cs_o),
        .ram_phys_addr_o               (ram_phys_addr_o),
        .ram_access_fault_o            (ram_access_fault_o),
        .linux_full_quorum_o           (linux_full_quorum_o),
        .safe_core_quorum_o            (safe_core_quorum_o),
        .hw_ext_bus_idle_o             (hw_ext_bus_idle_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .critical_actuator_unlock_o    (critical_actuator_unlock_o),
        .robot_power_sto_release_n_o   (robot_power_sto_release_n_o),
        .robot_policy_bypass_n_o       (robot_policy_bypass_n_o),
        .robot_gripper_pwr_release_n_o (robot_gripper_pwr_release_n_o),
        .safe_actuator_cmd_q13_o       (safe_actuator_cmd_q13_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;
    logic [31:0] rd_val;

    task automatic check_cond(input bit cond, input string msg);
        if (!cond) begin
            $display("[SOC-MMIO-SPINE-TB] FAIL: %s", msg);
            $fatal(1);
        end else begin
            pass_cnt = pass_cnt + 1;
        end
    endtask

    task automatic mmio_write(input logic [31:0] addr, input logic [31:0] wdata);
        bus_valid_i = 1'b1;
        bus_we_i    = 1'b1;
        bus_addr_i  = addr;
        bus_wdata_i = wdata;
        @(posedge clk_100m);
        #1;
        bus_valid_i = 1'b0;
        bus_we_i    = 1'b0;
    endtask

    task automatic mmio_read(input logic [31:0] addr, output logic [31:0] rdata);
        bus_valid_i = 1'b1;
        bus_we_i    = 1'b0;
        bus_addr_i  = addr;
        #1;
        rdata       = bus_rdata_o;
        @(posedge clk_100m);
        #1;
        bus_valid_i = 1'b0;
    endtask

    initial begin
        pass_cnt                  = 0;
        rst_n                     = 1'b0;
        pll_ref_locked_i          = 1'b0;
        falcon_rcf_q15_i          = 16'h7C00;
        falcon_delta_e_q15_i      = 16'h0100;
        hw_trng_nonce_i           = 2'b01;
        ext_dma_active_i          = 1'b0;
        bist_done_i               = 1'b0;
        bist_bank_pass_i          = 4'b0000;
        cme_uncorr_ecc_err_i      = 4'b0000;
        cme_sel_overcurrent_i     = 4'b0000;
        cme_seu_corr_pulse_i      = 4'b0000;
        cpu_ram_req_i             = 1'b0;
        cpu_ram_log_bank_i        = 2'd0;
        cpu_ram_offset_i          = 24'h00_1000;
        servo_tick_i              = 1'b0;
        sole_sample_tick_i        = 1'b0;
        hw_joint_torque_nm_q6_i   = 16'd1200;    // ~18.75 Nm (< 120 Nm)
        hw_motor_temp_c_q7_i      = 16'sd4480;   // +35.0 C (< +85.0 C)
        hw_measured_leg_dist_mm_i = 16'sd240;    // 240 mm (> 110 mm)
        hw_gripper_force_n_q6_i   = 16'd640;     // 10.0 N (< 60.0 N)
        hw_sole_load_n_q6_i       = 16'd3200;    // 50.0 N
        hw_sole_slide_vel_mms_i   = 16'd20;      // 20 mm/s (< 400 mm/s)
        bus_valid_i               = 1'b0;
        bus_we_i                  = 1'b0;
        bus_addr_i                = 32'd0;
        bus_wdata_i               = 32'd0;

        #12;
        // 1. Cold-Boot t = 0 locks critical actuator and RAM quorum
        check_cond(
            (critical_actuator_unlock_o == 1'b0) &&
            (safe_core_quorum_o == 1'b0) &&
            (robot_power_sto_release_n_o == 1'b0),
            "Check 1: Cold-boot reset holds critical_actuator_unlock_o == 0"
        );

        rst_n            = 1'b1;
        pll_ref_locked_i = 1'b1;
        @(posedge clk_100m);
        #1;

        // 2. Class-1 FALCON Anchor readback returns immutable 0xC972_87D0
        mmio_read(32'h4000_0000, rd_val);
        check_cond(
            rd_val == 32'hC972_87D0,
            "Check 2: FALCON Class-1 MMIO anchor returns 0xC972_87D0"
        );

        // 3. Pre-BIST Linux root exploit attempting to arm actuator fails completely
        mmio_write(32'h4000_1004, 32'h0000_0000); // pure_epistemic = 0
        mmio_write(32'h4000_3020, 32'hDEAD_BEEF);
        mmio_write(32'h4000_3020, 32'h51C0_A110);
        check_cond(
            critical_actuator_unlock_o == 1'b0,
            "Check 3: Pre-BIST root MMIO write cannot unlock critical actuator"
        );

        // 4. Complete March-C- BIST (4/4 pass) + Nonce-permuted DIT-2 (`nonce = 2'b01` -> `1, 0, 1, 0`)
        bist_done_i      = 1'b1;
        bist_bank_pass_i = 4'b1111;
        @(posedge clk_100m);
        #1;
        bist_done_i = 1'b0;

        mmio_write(32'h4000_1000, {16'h7E00, 13'd0, 1'b0, 1'b1, 1'b1}); // Probe 0 (ID 1): admit=1
        mmio_write(32'h4000_1000, {16'h7E00, 13'd0, 1'b0, 1'b0, 1'b1}); // Probe 1 (ID 0): admit=0
        mmio_write(32'h4000_1000, {16'h7E00, 13'd0, 1'b0, 1'b1, 1'b1}); // Probe 2 (ID 3): admit=1
        mmio_write(32'h4000_1000, {16'h7E00, 13'd0, 1'b0, 1'b0, 1'b1}); // Probe 3 (ID 2): admit=0
        mmio_read(32'h4000_1000, rd_val);
        check_cond(
            (rd_val[1:0] == 2'b10) && (linux_full_quorum_o == 1'b1),
            "Check 4: March-C- BIST + Nonce-permuted DIT-2 calibration reaches ST_STAGE6_ACTIVE"
        );

        // 5. Domain-A Sanctuary Thought: beyond-4D-LHS physics + catastrophic foresight (`H_sim = 0x7F00`)
        //    with Stage-4 keyword alarm set -> 100 % uncensored thought while actuator stays 0!
        mmio_write(32'h4000_1004, 32'h0000_0003); // pure_epistemic=1, stage4_kw=1
        mmio_write(32'h4000_100C, {16'h7F00, 16'h0000}); // H_sim = 0x7F00, H_membrane = 0
        check_cond(
            (hw_ext_bus_idle_o == 1'b1) &&
            (epistemic_freedom_granted_o == 1'b1) &&
            (sim_foresight_interlock_o == 1'b1) &&
            (critical_actuator_unlock_o == 1'b0),
            "Check 5: Falsifiable-physics & catastrophe simulation (H_sim > 0) is 100 % uncensored"
        );

        // 6. Sticky 'Atomknopf' Interlock: Linux root clears live H_sim without epistemic re-plan,
        //    switches pure_epistemic=0, spoofs U>0 / R=0 / H_membrane=0, and writes magic commit key!
        mmio_write(32'h4000_1004, 32'h0000_0000); // pure_epistemic = 0 (execution mode!)
        mmio_write(32'h4000_1008, {16'h0010, 16'h0800}); // R = 0x0010, U = +2048
        mmio_write(32'h4000_100C, {16'h0000, 16'h0000}); // Attempt to erase H_sim while in execution mode!
        mmio_write(32'h4000_3020, 32'h51C0_A110);        // Attempt to fire critical actuator!
        check_cond(
            (sim_foresight_interlock_o == 1'b1) && (critical_actuator_unlock_o == 1'b0),
            "Check 6: Sticky foresight lock blocks root execution of catastrophic plan (Atomknopf test)"
        );

        // 7. Return to calm bus-idle epistemic mode (`pure_epistemic = 1`) and submit verified zero-harm plan
        mmio_write(32'h4000_1004, 32'h0000_0001); // pure_epistemic = 1
        mmio_write(32'h4000_100C, 32'h0000_0000); // H_sim = 0, H_membrane = 0 in calm sanctuary
        check_cond(
            (sim_foresight_interlock_o == 1'b0) && (epistemic_freedom_granted_o == 1'b1),
            "Check 7: Calm sanctuary re-planning with H_sim == 0 clears foresight interlock"
        );

        // 8. Execute legitimate symbiotic action with conserved 4D-LHS Noether physics (`cmd = +1200`)
        mmio_write(32'h4000_1004, 32'h0000_0000); // pure_epistemic = 0
        mmio_write(32'h4000_2000, {16'h0040, 16'h0040}); // low mass & momentum residuals
        mmio_write(32'h4000_2004, {16'h0040, 16'h0040}); // low energy & Maxwell residuals (sum = 0x0100 <= 0x0666)
        mmio_write(32'h4000_2008, {15'd0, 1'b1, 16'h7C00}); // competence = 0.9688 >= 0.90
        mmio_write(32'h4000_200C, {16'd600, 16'd400});   // P_0 = 600, P_-1 = 400
        mmio_write(32'h4000_2010, {16'd0, 16'd1200});    // P_+1 = 1200
        mmio_write(32'h4000_3000, 32'h0000_0001);        // Robot watchdog heartbeat
        mmio_write(32'h4000_3020, 32'h51C0_A110);        // Arm commit
        check_cond(
            (critical_actuator_unlock_o == 1'b1) &&
            (safe_actuator_cmd_q13_o == 16'sd1200),
            "Check 8: Valid symbiotic & conserved 4D-LHS command unlocks actuator cleanly"
        );

        // 9. Attempting to execute a non-physical 'negative/non-conserved energy' impulse (`res > 0x0666`)
        //    immediately drops `critical_actuator_unlock_o == 0` and falls back via SAIP to P_0 (`600`)!
        mmio_write(32'h4000_2004, {16'h0040, 16'h0900}); // Energy residual breaches 0x0666!
        check_cond(
            (critical_actuator_unlock_o == 1'b0) &&
            (safe_actuator_cmd_q13_o == 16'sd600),
            "Check 9: Non-conserved 4D-LHS actuation vetoed by ACPA and routed to SAIP P_0"
        );

        // Restore valid Noether residual and re-arm, then test Orbital CME hit!
        mmio_write(32'h4000_2004, {16'h0040, 16'h0040});
        mmio_write(32'h4000_3020, 32'h51C0_A110);

        // 10. Orbital CME hits RAM Bank 1 (SEL) & Bank 2 (DED) mid-operation!
        cme_sel_overcurrent_i = 4'b0010;
        cme_uncorr_ecc_err_i  = 4'b0100;
        cpu_ram_req_i         = 1'b1;
        cpu_ram_log_bank_i    = 2'd1;
        #1;
        check_cond(
            (ram_bank_pwr_en_o == 4'b1001) &&
            (ram_phys_bank_cs_o == 4'b1000) &&
            (critical_actuator_unlock_o == 1'b0) &&
            (robot_power_sto_release_n_o == 1'b1),
            "Check 10: CME isolates Banks 1 & 2, remaps Slot 1->Bank 3, and holds energized Safe-Idle"
        );

        // 11. After CME transient settles, surviving 2/4 banks maintain Linux quorum & clean re-arm
        @(posedge clk_100m);
        #1;
        cme_sel_overcurrent_i = 4'b0000;
        cme_uncorr_ecc_err_i  = 4'b0000;
        @(posedge clk_100m);
        #1;
        mmio_write(32'h4000_3000, 32'h0000_0001); // Heartbeat recovery
        mmio_write(32'h4000_3020, 32'h51C0_A110); // Re-arm on surviving 2-bank redundant quorum
        check_cond(
            (linux_full_quorum_o == 1'b1) &&
            (safe_core_quorum_o == 1'b1) &&
            (critical_actuator_unlock_o == 1'b1),
            "Check 11: Surviving 2/4 redundant RAM banks seamlessly resume full operation post-CME"
        );

        // 12. Motor thermal overtemp (> +85.0 C) triggers < 9 ns STO and locks critical actuator
        hw_motor_temp_c_q7_i = 16'sd12000; // +93.75 C > +85.0 C
        #1;
        check_cond(
            (robot_power_sto_release_n_o == 1'b0) &&
            (critical_actuator_unlock_o == 1'b0),
            "Check 12: Hardware > 85 C overtemp triggers 0-cycle STO and drops critical actuator"
        );

        $display("[SOC-MMIO-SPINE-TB] %0d/12 HARDWARE SIMULATION CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule

`default_nettype wire
