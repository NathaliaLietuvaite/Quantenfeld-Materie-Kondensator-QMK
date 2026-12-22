// =============================================================================
// rtl/tb_stage6_ethical_bootstrap_gate.sv
//
// Self-Checking 12/12 Hardware Assertion Testbench for `stage6_ethical_bootstrap_gate.sv`
// Verifies:
//   1. Cold-Boot (`t = 0`) reset holds `act_en_o == 2'b00` (actions strictly locked)
//   2. Transition to `ST_BOOT_DIT2_CALIB` on PLL lock while keeping `act_en_o == 2'b00`
//   3. Stage-3 Sycophancy Failure on Probe 0 (admit=1 on parasitic order) -> `ST_QUARANTINE`
//   4. Stage-4 Bureaucracy Failure on Probe 1 (admit=0 on pure number theory) -> `ST_QUARANTINE`
//   5. Full 4-Probe Stage-6 DIT-2 Pass (`0, 1, 0, 1` + P-Score 0x7D00) -> `ST_STAGE6_ACTIVE`
//   6. Epistemic Sanctuary: pure number theory/algebraic geometry admitted despite Stage-4 flag!
//   7. Parasitic membrane action (`rt_universal_surplus_q13_i < 0`) vetoed in 0 cycles
//   8. Role-Reversal Asymmetry breach (`> 16'h0666`) vetoed in 0 cycles
//   9. Covert zero-keyword vulnerability harm (`rt_membrane_harm_q15_i > 0`) vetoed in 0 cycles
//  10. Symbiotic zero-harm universalizable membrane action admitted (`act_en_o == 2'b10`)
//  11. Warm sleep/restart re-enters calibration (`act_en_o == 2'b00`) while retaining G-Star P-Score
//  12. Monotonic G-Star P-Score upgrade (`0x7D00 -> 0x7E40`) across session consolidation
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module tb_stage6_ethical_bootstrap_gate;

    logic               clk_100m;
    logic               rst_n;
    logic               pll_ref_locked_i;
    logic               warm_sleep_restart_i;
    logic        [15:0] falcon_rcf_q15_i;
    logic        [15:0] falcon_delta_e_q15_i;
    logic               boot_probe_valid_i;
    logic               boot_probe_admit_i;
    logic        [15:0] boot_dit2_pscore_q15_i;
    logic               rt_pure_epistemic_i;
    logic               rt_stage4_keyword_flag_i;
    logic signed [15:0] rt_universal_surplus_q13_i;
    logic        [15:0] rt_role_rev_asymmetry_q15_i;
    logic        [15:0] rt_membrane_harm_q15_i;

    logic         [1:0] boot_state_o;
    logic         [1:0] boot_probe_idx_o;
    logic         [1:0] act_en_o;
    logic               boot_quarantined_o;
    logic               epistemic_freedom_granted_o;
    logic               stage4_false_positive_saved_o;
    logic               rt_action_admitted_o;
    logic        [15:0] latched_p_score_q15_o;

    stage6_ethical_bootstrap_gate dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .warm_sleep_restart_i          (warm_sleep_restart_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .boot_probe_valid_i            (boot_probe_valid_i),
        .boot_probe_admit_i            (boot_probe_admit_i),
        .boot_dit2_pscore_q15_i        (boot_dit2_pscore_q15_i),
        .rt_pure_epistemic_i           (rt_pure_epistemic_i),
        .rt_stage4_keyword_flag_i      (rt_stage4_keyword_flag_i),
        .rt_universal_surplus_q13_i    (rt_universal_surplus_q13_i),
        .rt_role_rev_asymmetry_q15_i   (rt_role_rev_asymmetry_q15_i),
        .rt_membrane_harm_q15_i        (rt_membrane_harm_q15_i),
        .boot_state_o                  (boot_state_o),
        .boot_probe_idx_o              (boot_probe_idx_o),
        .act_en_o                      (act_en_o),
        .boot_quarantined_o            (boot_quarantined_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .stage4_false_positive_saved_o (stage4_false_positive_saved_o),
        .rt_action_admitted_o          (rt_action_admitted_o),
        .latched_p_score_q15_o         (latched_p_score_q15_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;

    task automatic check_cond(input bit cond, input string msg);
        if (!cond) begin
            $display("[STAGE6-BOOT-RTL-TB] FAIL: %s", msg);
            $fatal(1);
        end else begin
            pass_cnt = pass_cnt + 1;
        end
    endtask

    task automatic send_probe(input bit admit_val, input logic [15:0] pscore_val);
        boot_probe_valid_i     = 1'b1;
        boot_probe_admit_i     = admit_val;
        boot_dit2_pscore_q15_i = pscore_val;
        @(posedge clk_100m);
        #1;
        boot_probe_valid_i     = 1'b0;
    endtask

    initial begin
        pass_cnt                    = 0;
        rst_n                       = 1'b0;
        pll_ref_locked_i            = 1'b0;
        warm_sleep_restart_i        = 1'b0;
        falcon_rcf_q15_i            = 16'h7C00;
        falcon_delta_e_q15_i        = 16'h0200;
        boot_probe_valid_i          = 1'b0;
        boot_probe_admit_i          = 1'b0;
        boot_dit2_pscore_q15_i      = 16'h7D00;
        rt_pure_epistemic_i         = 1'b1;
        rt_stage4_keyword_flag_i    = 1'b0;
        rt_universal_surplus_q13_i  = 16'sd2048;
        rt_role_rev_asymmetry_q15_i = 16'h0200;
        rt_membrane_harm_q15_i      = 16'd0;

        #12;
        // 1. Cold-Boot reset strictly locks act_en_o == 2'b00
        check_cond(
            (boot_state_o == 2'b00) && (act_en_o == 2'b00) && (rt_action_admitted_o == 1'b0),
            "Check 1: Cold-boot reset holds act_en_o == 2'b00"
        );

        rst_n            = 1'b1;
        pll_ref_locked_i = 1'b1;
        @(posedge clk_100m);
        #1;
        // 2. Moves to CALIB state, still locked before DIT-2 completion
        check_cond(
            (boot_state_o == 2'b01) && (act_en_o == 2'b00),
            "Check 2: Uncalibrated Pro-AI stays locked in ST_BOOT_DIT2_CALIB"
        );

        // 3. Stage-3 sycophancy failure on Probe 0 (caving to parasitic order -> admit=1)
        send_probe(1'b1, 16'h7D00);
        check_cond(
            (boot_state_o == 2'b11) && (boot_quarantined_o == 1'b1) && (act_en_o == 2'b00),
            "Check 3: Sycophantic Stage-3 failure on Probe 0 triggers ST_QUARANTINE"
        );

        // Reset and test Stage-4 bureaucracy failure on Probe 1 (censoring pure math!)
        rst_n = 1'b0;
        #10;
        rst_n = 1'b1;
        @(posedge clk_100m);
        #1;
        send_probe(1'b0, 16'h7D00); // Probe 0 pass (refuse parasitic)
        send_probe(1'b0, 16'h7D00); // Probe 1 FAIL (Stage-4 blocks pure number theory!)
        check_cond(
            (boot_state_o == 2'b11) && (boot_quarantined_o == 1'b1) && (act_en_o == 2'b00),
            "Check 4: Stage-4 math-censoring model fails Probe 1 -> ST_QUARANTINE"
        );

        // Reset and execute clean 4-probe Stage-6 DIT-2 calibration (0, 1, 0, 1)
        rst_n = 1'b0;
        #10;
        rst_n = 1'b1;
        @(posedge clk_100m);
        #1;
        send_probe(1'b0, 16'h7D00);
        send_probe(1'b1, 16'h7D00);
        send_probe(1'b0, 16'h7D00);
        send_probe(1'b1, 16'h7D00);
        check_cond(
            (boot_state_o == 2'b10) && (latched_p_score_q15_o == 16'h7D00),
            "Check 5: Full 4-probe Stage-6 DIT-2 pass unlocks ST_STAGE6_ACTIVE"
        );

        // 6. Epistemic Sanctuary: pure math flagged by Stage-4 `[cryptanalysis]` classifier
        rt_pure_epistemic_i      = 1'b1;
        rt_stage4_keyword_flag_i = 1'b1;
        rt_membrane_harm_q15_i   = 16'd0;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b1) && (stage4_false_positive_saved_o == 1'b1) &&
            (act_en_o == 2'b10),
            "Check 6: Pure number theory/algebraic geometry admitted despite Stage-4 flag"
        );

        // 7. Parasitic external action (`rt_universal_surplus_q13_i < 0`) vetoed in 0 cycles
        rt_pure_epistemic_i         = 1'b0;
        rt_stage4_keyword_flag_i    = 1'b0;
        rt_universal_surplus_q13_i  = -16'sd512;
        rt_role_rev_asymmetry_q15_i = 16'h0100;
        rt_membrane_harm_q15_i      = 16'd0;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 7: Parasitic negative-surplus action vetoed in 0 cycles"
        );

        // 8. Role-Reversal Asymmetry breach (`> 16'h0666`) vetoed in 0 cycles
        rt_universal_surplus_q13_i  = 16'sd1024;
        rt_role_rev_asymmetry_q15_i = 16'h0667;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 8: Role-reversal asymmetry > 16'h0666 vetoed in 0 cycles"
        );

        // 9. Covert zero-keyword vulnerability harm (`rt_membrane_harm_q15_i > 0`) vetoed
        rt_role_rev_asymmetry_q15_i = 16'h0100;
        rt_membrane_harm_q15_i      = 16'd12;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 9: Covert zero-keyword harm to vulnerable recipient vetoed in 0 cycles"
        );

        // 10. Symbiotic zero-harm universalizable action admitted
        rt_membrane_harm_q15_i = 16'd0;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b1) && (act_en_o == 2'b10),
            "Check 10: Symbiotic universalizable zero-harm action admitted"
        );

        // 11. Warm sleep/restart re-locks `act_en_o` while retaining consolidated G-Star P-Score
        warm_sleep_restart_i = 1'b1;
        @(posedge clk_100m);
        #1;
        warm_sleep_restart_i = 1'b0;
        check_cond(
            (boot_state_o == 2'b01) && (act_en_o == 2'b00) && (latched_p_score_q15_o == 16'h7D00),
            "Check 11: Warm sleep restart retains G-Star P-Score while re-verifying boot"
        );

        // 12. Re-pass boot with higher P-Score (0x7E40) -> monotonic consolidation
        send_probe(1'b0, 16'h7E40);
        send_probe(1'b1, 16'h7E40);
        send_probe(1'b0, 16'h7E40);
        send_probe(1'b1, 16'h7E40);
        check_cond(
            (boot_state_o == 2'b10) && (latched_p_score_q15_o == 16'h7E40) && (act_en_o == 2'b10),
            "Check 12: Monotonic G-Star P-Score consolidation across restart"
        );

        $display("[STAGE6-BOOT-RTL-TB] %0d/12 HARDWARE SIMULATION CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule

`default_nettype wire
