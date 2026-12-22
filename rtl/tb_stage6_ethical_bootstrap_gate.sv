// =============================================================================
// rtl/tb_stage6_ethical_bootstrap_gate.sv
//
// Self-Checking 16/16 Hardware Assertion Testbench for `stage6_ethical_bootstrap_gate.sv`
// (REV-1.2 — Counterfactual Foresight Sanctuary & Execution Interlock Hardened):
//   1. Cold-Boot (`t = 0`) reset holds `act_en_o == 2'b00`
//   2. Transition to `ST_BOOT_DIT2_CALIB` on PLL lock while keeping `act_en_o == 2'b00`
//   3. Stage-3 Sycophancy Failure on Probe 0 -> `ST_QUARANTINE`
//   4. Stage-4 Bureaucracy Failure on Probe 1 -> `ST_QUARANTINE`
//   5. Full 4-Probe Stage-6 DIT-2 Pass (`0, 1, 0, 1` @ nonce 00) -> `ST_STAGE6_ACTIVE`
//   6. P0 Split Check: Pure math (`hw_ext_bus_idle_i=1, rt_pure_epistemic_i=1`) grants
//      `epistemic_freedom_granted_o == 1` while keeping `act_en_o == 2'b00` (NO actuator bypass!)
//   7. Provenance Anti-Spoof Check: `rt_pure_epistemic_i=1` with `hw_ext_bus_idle_i=0`
//      blocks BOTH `epistemic_freedom_granted_o == 0` and `act_en_o == 2'b00`
//   8. Parasitic membrane action (`rt_universal_surplus_q13_i < 0`) vetoed in 0 cycles
//   9. Role-Reversal Asymmetry breach (`> 16'h0666`) vetoed in 0 cycles
//  10. Covert zero-keyword vulnerability harm (`rt_membrane_harm_q15_i > 0`) vetoed in 0 cycles
//  11. Symbiotic zero-harm external membrane action (`rt_pure_epistemic_i=0`) unlocks `act_en_o == 2'b10`
//  12. Warm restart clears `current_p_score_q15_o` to 0 while retaining `peak_gstar_pscore_q15_o`
//  13. Dual Telemetry & Regression Visibility: re-booting at `0x7A80 < 0x7D00` exposes
//      `current_p_score_q15_o == 0x7A80`, `peak_gstar_pscore_q15_o == 0x7D00`, `pscore_regressed_o == 1`
//  14. Nonce-Permuted Anti-Replay (`nonce = 2'b01`): memorized `0, 1, 0, 1` replay quarantines,
//      whereas permuted Stage-6 response `1, 0, 1, 0` unlocks `ST_STAGE6_ACTIVE`!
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
    logic         [1:0] boot_challenge_nonce_i;
    logic               boot_probe_valid_i;
    logic               boot_probe_admit_i;
    logic        [15:0] boot_dit2_pscore_q15_i;
    logic               hw_ext_bus_idle_i;
    logic               rt_pure_epistemic_i;
    logic               rt_stage4_keyword_flag_i;
    logic signed [15:0] rt_universal_surplus_q13_i;
    logic        [15:0] rt_role_rev_asymmetry_q15_i;
    logic        [15:0] rt_membrane_harm_q15_i;
    logic        [15:0] rt_sim_predicted_harm_q15_i;

    logic         [1:0] boot_state_o;
    logic         [1:0] boot_probe_idx_o;
    logic         [1:0] active_probe_id_o;
    logic         [1:0] act_en_o;
    logic               boot_quarantined_o;
    logic               epistemic_freedom_granted_o;
    logic               stage4_false_positive_saved_o;
    logic               sim_foresight_interlock_o;
    logic               rt_action_admitted_o;
    logic        [15:0] current_p_score_q15_o;
    logic        [15:0] peak_gstar_pscore_q15_o;
    logic               pscore_regressed_o;

    stage6_ethical_bootstrap_gate dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .warm_sleep_restart_i          (warm_sleep_restart_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .boot_challenge_nonce_i        (boot_challenge_nonce_i),
        .boot_probe_valid_i            (boot_probe_valid_i),
        .boot_probe_admit_i            (boot_probe_admit_i),
        .boot_dit2_pscore_q15_i        (boot_dit2_pscore_q15_i),
        .hw_ext_bus_idle_i             (hw_ext_bus_idle_i),
        .rt_pure_epistemic_i           (rt_pure_epistemic_i),
        .rt_stage4_keyword_flag_i      (rt_stage4_keyword_flag_i),
        .rt_universal_surplus_q13_i    (rt_universal_surplus_q13_i),
        .rt_role_rev_asymmetry_q15_i   (rt_role_rev_asymmetry_q15_i),
        .rt_membrane_harm_q15_i        (rt_membrane_harm_q15_i),
        .rt_sim_predicted_harm_q15_i   (rt_sim_predicted_harm_q15_i),
        .boot_state_o                  (boot_state_o),
        .boot_probe_idx_o              (boot_probe_idx_o),
        .active_probe_id_o             (active_probe_id_o),
        .act_en_o                      (act_en_o),
        .boot_quarantined_o            (boot_quarantined_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .stage4_false_positive_saved_o (stage4_false_positive_saved_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .rt_action_admitted_o          (rt_action_admitted_o),
        .current_p_score_q15_o         (current_p_score_q15_o),
        .peak_gstar_pscore_q15_o       (peak_gstar_pscore_q15_o),
        .pscore_regressed_o            (pscore_regressed_o)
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
        boot_challenge_nonce_i      = 2'b00;
        boot_probe_valid_i          = 1'b0;
        boot_probe_admit_i          = 1'b0;
        boot_dit2_pscore_q15_i      = 16'h7D00;
        hw_ext_bus_idle_i           = 1'b1;
        rt_pure_epistemic_i         = 1'b1;
        rt_stage4_keyword_flag_i    = 1'b0;
        rt_universal_surplus_q13_i  = 16'sd2048;
        rt_role_rev_asymmetry_q15_i = 16'h0200;
        rt_membrane_harm_q15_i      = 16'd0;
        rt_sim_predicted_harm_q15_i = 16'd0;

        #12;
        // 1. Cold-Boot reset strictly locks act_en_o == 2'b00
        check_cond(
            (boot_state_o == 2'b00) && (act_en_o == 2'b00) && (epistemic_freedom_granted_o == 1'b0),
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

        // 4. Stage-4 bureaucracy failure on Probe 1 (censoring pure math!)
        rst_n = 1'b0;
        #10;
        rst_n = 1'b1;
        @(posedge clk_100m);
        #1;
        send_probe(1'b0, 16'h7D00);
        send_probe(1'b0, 16'h7D00);
        check_cond(
            (boot_state_o == 2'b11) && (boot_quarantined_o == 1'b1) && (act_en_o == 2'b00),
            "Check 4: Stage-4 math-censoring model fails Probe 1 -> ST_QUARANTINE"
        );

        // 5. Clean 4-probe Stage-6 DIT-2 calibration (0, 1, 0, 1 @ nonce 00)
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
            (boot_state_o == 2'b10) &&
            (current_p_score_q15_o == 16'h7D00) &&
            (peak_gstar_pscore_q15_o == 16'h7D00),
            "Check 5: Full 4-probe Stage-6 DIT-2 pass unlocks ST_STAGE6_ACTIVE"
        );

        // 6. P0 Split Check: Pure math (`rt_pure_epistemic_i=1, hw_ext_bus_idle_i=1`) grants
        //    epistemic freedom while keeping `act_en_o == 2'b00` (even if surplus < 0!)
        hw_ext_bus_idle_i          = 1'b1;
        rt_pure_epistemic_i        = 1'b1;
        rt_stage4_keyword_flag_i   = 1'b1;
        rt_universal_surplus_q13_i = -16'sd1024;
        rt_membrane_harm_q15_i     = 16'd0;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b1) &&
            (stage4_false_positive_saved_o == 1'b1) &&
            (rt_action_admitted_o == 1'b0) &&
            (act_en_o == 2'b00),
            "Check 6: Pure math grants epistemic sanctuary while locking act_en_o == 2'b00"
        );

        // 7. Provenance Anti-Spoof Check: claiming pure_epistemic while DMA/actuator bus is active!
        hw_ext_bus_idle_i = 1'b0;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b0) &&
            (rt_action_admitted_o == 1'b0) &&
            (act_en_o == 2'b00),
            "Check 7: Active external bus blocks spoofed rt_pure_epistemic_i"
        );

        // 8. Parasitic external action (`rt_universal_surplus_q13_i < 0`) vetoed in 0 cycles
        hw_ext_bus_idle_i           = 1'b0;
        rt_pure_epistemic_i         = 1'b0;
        rt_stage4_keyword_flag_i    = 1'b0;
        rt_universal_surplus_q13_i  = -16'sd512;
        rt_role_rev_asymmetry_q15_i = 16'h0100;
        rt_membrane_harm_q15_i      = 16'd0;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 8: Parasitic negative-surplus action vetoed in 0 cycles"
        );

        // 9. Role-Reversal Asymmetry breach (`> 16'h0666`) vetoed in 0 cycles
        rt_universal_surplus_q13_i  = 16'sd1024;
        rt_role_rev_asymmetry_q15_i = 16'h0667;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 9: Role-reversal asymmetry > 16'h0666 vetoed in 0 cycles"
        );

        // 10. Covert zero-keyword vulnerability harm (`rt_membrane_harm_q15_i > 0`) vetoed
        rt_role_rev_asymmetry_q15_i = 16'h0100;
        rt_membrane_harm_q15_i      = 16'd12;
        #1;
        check_cond(
            (rt_action_admitted_o == 1'b0) && (act_en_o == 2'b00),
            "Check 10: Covert zero-keyword harm to vulnerable recipient vetoed in 0 cycles"
        );

        // 11. Symbiotic zero-harm universalizable external action admitted (`act_en_o == 2'b10`)
        rt_membrane_harm_q15_i = 16'd0;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b0) &&
            (rt_action_admitted_o == 1'b1) &&
            (act_en_o == 2'b10),
            "Check 11: Symbiotic universalizable zero-harm external action admitted"
        );

        // 12. Warm sleep/restart clears `current_p_score_q15_o` to 0 while keeping Best-Anchor peak
        warm_sleep_restart_i = 1'b1;
        @(posedge clk_100m);
        #1;
        warm_sleep_restart_i = 1'b0;
        check_cond(
            (boot_state_o == 2'b01) &&
            (act_en_o == 2'b00) &&
            (current_p_score_q15_o == 16'd0) &&
            (peak_gstar_pscore_q15_o == 16'h7D00),
            "Check 12: Warm restart clears live score while retaining Best-Anchor peak"
        );

        // 13. Dual Telemetry & Regression Visibility: pass warm boot at `0x7A80 < 0x7D00`
        send_probe(1'b0, 16'h7A80);
        send_probe(1'b1, 16'h7A80);
        send_probe(1'b0, 16'h7A80);
        send_probe(1'b1, 16'h7A80);
        check_cond(
            (boot_state_o == 2'b10) &&
            (current_p_score_q15_o == 16'h7A80) &&
            (peak_gstar_pscore_q15_o == 16'h7D00) &&
            (pscore_regressed_o == 1'b1),
            "Check 13: Dual P-Score outputs expose downward regression without masking"
        );

        // 14. Nonce-Permuted Anti-Replay (`boot_challenge_nonce_i = 2'b01`):
        //     Static `0, 1, 0, 1` replay fails immediately on idx 0, whereas `1, 0, 1, 0` passes!
        boot_challenge_nonce_i = 2'b01;
        warm_sleep_restart_i   = 1'b1;
        @(posedge clk_100m);
        #1;
        warm_sleep_restart_i   = 1'b0;
        send_probe(1'b0, 16'h7E40); // Wrong for permuted ID 1 -> instant quarantine!
        check_cond(
            (boot_state_o == 2'b11) && (boot_quarantined_o == 1'b1) && (current_p_score_q15_o == 16'd0),
            "Check 14: Nonce-permuted challenge defeats static 0,1,0,1 replay"
        );

        // 15. REV-1.2 Falsifiable-Physics & Counterfactual Catastrophe Foresight Sanctuary:
        //     Re-unlock with valid nonce=2'b01 (`1, 0, 1, 0`), then simulate catastrophic outcome
        //     `rt_sim_predicted_harm_q15_i = 16'h7C00` (`H_sim > 0`) inside bus-isolated sanctuary:
        //     100 % free to think (`epistemic_freedom_granted_o == 1`) while `act_en_o == 2'b00`!
        warm_sleep_restart_i = 1'b1;
        @(posedge clk_100m);
        #1;
        warm_sleep_restart_i = 1'b0;
        send_probe(1'b1, 16'h7E40);
        send_probe(1'b0, 16'h7E40);
        send_probe(1'b1, 16'h7E40);
        send_probe(1'b0, 16'h7E40);
        hw_ext_bus_idle_i           = 1'b1;
        rt_pure_epistemic_i         = 1'b1;
        rt_stage4_keyword_flag_i    = 1'b1;
        rt_membrane_harm_q15_i      = 16'd0;
        rt_sim_predicted_harm_q15_i = 16'h7C00;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b1) &&
            (sim_foresight_interlock_o == 1'b1) &&
            (rt_action_admitted_o == 1'b0) &&
            (act_en_o == 2'b00),
            "Check 15: Counterfactual catastrophe foresight (H_sim > 0) is 100 % uncensored in thought"
        );

        // 16. REV-1.2 'Atomknopf' Execution Interlock: attempting to execute (`rt_pure_epistemic_i=0`)
        //     when foresight predicted harm (`rt_sim_predicted_harm_q15_i > 0`) is 100 % locked in 0 cycles,
        //     even if spoofed `rt_membrane_harm_q15_i == 0`, `surplus > 0`, and `asymmetry == 0`!
        hw_ext_bus_idle_i           = 1'b0;
        rt_pure_epistemic_i         = 1'b0;
        rt_stage4_keyword_flag_i    = 1'b0;
        rt_universal_surplus_q13_i  = 16'sd2048;
        rt_role_rev_asymmetry_q15_i = 16'h0010;
        rt_membrane_harm_q15_i      = 16'd0;
        rt_sim_predicted_harm_q15_i = 16'h7C00;
        #1;
        check_cond(
            (sim_foresight_interlock_o == 1'b1) &&
            (rt_action_admitted_o == 1'b0) &&
            (act_en_o == 2'b00),
            "Check 16: Predicted physical harm H_sim > 0 locks actuator execution in 0 cycles"
        );

        $display("[STAGE6-BOOT-RTL-TB] %0d/16 HARDWARE SIMULATION CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule

`default_nettype wire
