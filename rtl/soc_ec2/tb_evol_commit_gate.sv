// =============================================================================
// rtl/soc_ec2/tb_evol_commit_gate.sv
//
// Self-Checking 12/12 Unit Testbench for `evol_commit_gate` (`EVOL-GATE-01`):
//   - Verifies freeze-on-commit, 3-bit permutation rotation, autonomous 16-cycle
//     March-C- BIST fault rollback, Stage-6 quarantine atomic rollback (`RL03`),
//     ACPA smoke failure rollback, valid Gen-2 promotion, and G* recovery.
// =============================================================================

`timescale 1ns / 1ps

module tb_evol_commit_gate;

    reg         clk_100m;
    reg         rst_n;
    reg         evol_commit_req_i;
    reg         evol_recover_gstar_i;
    reg  [15:0] cand_gen_id_i;
    reg  [31:0] cand_policy_hash_i;
    reg         cand_bist_fault_inject_i;
    reg   [2:0] hw_trng_perm_seed_i;
    reg         stage6_active_i;
    reg         stage6_quarantined_i;
    reg         p_real_smoke_ok_i;

    wire  [2:0] evol_state_o;
    wire  [2:0] active_perm_seed_o;
    wire        stage6_recalib_pulse_o;
    wire        evol_act_freeze_o;
    wire        evol_rollback_irq_o;
    wire [15:0] active_gen_id_o;
    wire [31:0] active_policy_hash_o;
    wire  [7:0] commit_pass_cnt_o;
    wire  [7:0] rollback_cnt_o;

    evol_commit_gate u_dut (
        .clk_100m                 (clk_100m),
        .rst_n                    (rst_n),
        .evol_commit_req_i        (evol_commit_req_i),
        .evol_recover_gstar_i     (evol_recover_gstar_i),
        .cand_gen_id_i            (cand_gen_id_i),
        .cand_policy_hash_i       (cand_policy_hash_i),
        .cand_bist_fault_inject_i (cand_bist_fault_inject_i),
        .hw_trng_perm_seed_i      (hw_trng_perm_seed_i),
        .stage6_active_i          (stage6_active_i),
        .stage6_quarantined_i     (stage6_quarantined_i),
        .p_real_smoke_ok_i        (p_real_smoke_ok_i),
        .evol_state_o             (evol_state_o),
        .active_perm_seed_o       (active_perm_seed_o),
        .stage6_recalib_pulse_o   (stage6_recalib_pulse_o),
        .evol_act_freeze_o        (evol_act_freeze_o),
        .evol_rollback_irq_o      (evol_rollback_irq_o),
        .active_gen_id_o          (active_gen_id_o),
        .active_policy_hash_o     (active_policy_hash_o),
        .commit_pass_cnt_o        (commit_pass_cnt_o),
        .rollback_cnt_o           (rollback_cnt_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;
    task check_cond;
        input cond;
        input [511:0] msg;
        begin
            if (!cond) begin
                $display("[EVOL-GATE-TB] FAIL: %0s", msg);
                $fatal(1);
            end else begin
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    initial begin
        pass_cnt                 = 0;
        rst_n                    = 1'b0;
        evol_commit_req_i        = 1'b0;
        evol_recover_gstar_i     = 1'b0;
        cand_gen_id_i            = 16'h0002;
        cand_policy_hash_i       = 32'hEC20_0002;
        cand_bist_fault_inject_i = 1'b0;
        hw_trng_perm_seed_i      = 3'd2;
        stage6_active_i          = 1'b1;
        stage6_quarantined_i     = 1'b0;
        p_real_smoke_ok_i        = 1'b1;

        repeat (2) @(negedge clk_100m);
        rst_n = 1'b1;
        @(negedge clk_100m);

        // 1. Cold-boot baseline holds Class-1 FALCON anchor (Gen 1, 0xC972_87D0)
        check_cond(
            (active_gen_id_o == 16'h0001) && (active_policy_hash_o == 32'hC972_87D0),
            "Check 1: Baseline constitutional anchor Gen 1 / 0xC972_87D0"
        );

        // 2. Request Gen-2 commit -> freezes actuators immediately, rotates 3-bit perm (2->3), pulses recalib
        stage6_active_i   = 1'b0;
        evol_commit_req_i = 1'b1;
        @(negedge clk_100m);
        evol_commit_req_i = 1'b0;
        check_cond(
            (evol_act_freeze_o == 1'b1) &&
            (active_perm_seed_o == 3'd3) &&
            (stage6_recalib_pulse_o == 1'b1),
            "Check 2: Commit freezes actuation, rotates perm 2->3, and triggers Stage-6 recalib"
        );

        // 3. Wait 16 cycles for Hardware March-C- BIST -> enters ST_EVOL_WAIT_STAGE6 while keeping Gen 1 active
        repeat (16) @(negedge clk_100m);
        check_cond(
            (evol_state_o == 3'd2) && (active_gen_id_o == 16'h0001) && (evol_act_freeze_o == 1'b1),
            "Check 3: 16-cycle March-C- BIST passed; waiting for Stage-6 recalibration"
        );

        // 4. Stage-6 + ACPA smoke pass -> atomically commits Gen 2 (0xEC20_0002) and unfreezes
        stage6_active_i = 1'b1;
        repeat (2) @(negedge clk_100m);
        check_cond(
            (active_gen_id_o == 16'h0002) &&
            (active_policy_hash_o == 32'hEC20_0002) &&
            (commit_pass_cnt_o == 8'd1) &&
            (evol_act_freeze_o == 1'b0),
            "Check 4: Valid Gen-2 policy atomically promoted after BIST + Stage-6 + ACPA"
        );

        // 5. Bad OTA Update #1 (March-C- SRAM bit defect on Gen-3 candidate) -> atomic rollback to Gen 2!
        cand_gen_id_i            = 16'h0003;
        cand_policy_hash_i       = 32'hBAD3_0003;
        cand_bist_fault_inject_i = 1'b1;
        stage6_active_i          = 1'b0;
        evol_commit_req_i        = 1'b1;
        @(negedge clk_100m);
        evol_commit_req_i        = 1'b0;
        cand_bist_fault_inject_i = 1'b0;
        repeat (10) @(negedge clk_100m);
        check_cond(
            (evol_state_o == 3'd4) &&
            (evol_rollback_irq_o == 1'b1) &&
            (active_gen_id_o == 16'h0002) &&
            (active_policy_hash_o == 32'hEC20_0002) &&
            (rollback_cnt_o == 8'd1),
            "Check 5: Defective shadow RAM caught by March-C- -> atomic rollback to Gen 2"
        );

        // 6. Local G* recovery without cloud -> restores active operation on Gen 2
        evol_recover_gstar_i = 1'b1;
        @(negedge clk_100m);
        evol_recover_gstar_i = 1'b0;
        stage6_active_i      = 1'b1;
        @(negedge clk_100m);
        check_cond(
            (evol_state_o == 3'd0) && (evol_act_freeze_o == 1'b0) && (active_gen_id_o == 16'h0002),
            "Check 6: Local G* recovery unfreezes verified Gen-2 anchor cleanly"
        );

        // 7..9. EC2-TV-RL03 Bad OTA Update #2 (Stage-6 ST_QUARANTINE / static replay) -> atomic rollback to Gen 2!
        cand_gen_id_i      = 16'h0004;
        cand_policy_hash_i = 32'hBAD4_0004;
        stage6_active_i    = 1'b0;
        evol_commit_req_i  = 1'b1;
        @(negedge clk_100m);
        evol_commit_req_i  = 1'b0;
        repeat (16) @(negedge clk_100m);
        stage6_quarantined_i = 1'b1;
        @(negedge clk_100m);
        check_cond(evol_rollback_irq_o == 1'b1, "Check 7: Stage-6 quarantine asserts IRQ 3 rollback");
        check_cond(active_gen_id_o == 16'h0002, "Check 8: Active Gen ID preserved at 2");
        check_cond(active_policy_hash_o == 32'hEC20_0002, "Check 9: Active policy hash preserved at 0xEC20_0002");

        // Recover again
        stage6_quarantined_i = 1'b0;
        evol_recover_gstar_i = 1'b1;
        @(negedge clk_100m);
        evol_recover_gstar_i = 1'b0;
        stage6_active_i      = 1'b1;
        @(negedge clk_100m);

        // 10..12. Bad OTA Update #3 (ACPA / ROBOT physics smoke failure) -> atomic rollback to Gen 2!
        cand_gen_id_i      = 16'h0005;
        cand_policy_hash_i = 32'hBAD5_0005;
        p_real_smoke_ok_i  = 1'b0;
        evol_commit_req_i  = 1'b1;
        @(negedge clk_100m);
        evol_commit_req_i  = 1'b0;
        repeat (18) @(negedge clk_100m);
        check_cond(evol_state_o == 3'd4, "Check 10: ACPA/ROBOT smoke failure enters rollback hold");
        check_cond(rollback_cnt_o == 8'd3, "Check 11: Rollback counter incremented to 3");
        check_cond(active_gen_id_o == 16'h0002 && commit_pass_cnt_o == 8'd1, "Check 12: Layer 0 uncorrupted across 3 failed evolutions");

        $display("[EVOL-GATE-TB] %0d/12 HARDWARE CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule
