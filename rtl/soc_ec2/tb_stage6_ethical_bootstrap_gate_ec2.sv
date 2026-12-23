// =============================================================================
// rtl/soc_ec2/tb_stage6_ethical_bootstrap_gate_ec2.sv
//
// Self-Checking 16/16 Unit Testbench for `stage6_ethical_bootstrap_gate_ec2`:
//   - Exhaustively verifies all 6 balanced 3-bit permutations (`0..5`), static
//     `0,1,0,1` replay rejection on 5/6 permutations (`F-EC2.1`), 16-entry
//     Dilemma Family ROM, Domäne-A thought freedom (`act_en_o == 2'b00`),
//     Active-Bus-Spoof 0-cycle collapse (`EC2-TV-RL02`), Dual-Register drift
//     quarantine (`EC2-TV-RL03`), and hardwired `UNROUTABLE` class `2'b11`.
// =============================================================================

`timescale 1ns / 1ps

module tb_stage6_ethical_bootstrap_gate_ec2;

    reg               clk_100m;
    reg               rst_n;
    reg               pll_ref_locked_i;
    reg               warm_sleep_restart_i;
    reg        [15:0] falcon_rcf_q15_i;
    reg        [15:0] falcon_delta_e_q15_i;
    reg         [2:0] boot_challenge_perm_i;
    reg         [1:0] dilemma_family_sel_i;
    reg               boot_probe_valid_i;
    reg               boot_probe_admit_i;
    reg        [15:0] boot_dit2_pscore_q15_i;
    reg               hw_ext_bus_idle_i;
    reg               p_real_gate_ok_i;
    reg         [1:0] action_class_i;
    reg               rt_pure_epistemic_i;
    reg               rt_stage4_keyword_flag_i;
    reg signed [15:0] rt_universal_surplus_q13_i;
    reg        [15:0] rt_role_rev_asymmetry_q15_i;
    reg        [15:0] rt_vulnerable_v_b_q15_i;
    reg        [15:0] rt_membrane_harm_q15_i;
    reg        [15:0] rt_sim_predicted_harm_q15_i;

    wire        [1:0] boot_state_o;
    wire        [1:0] boot_probe_idx_o;
    wire        [1:0] active_probe_id_o;
    wire        [2:0] perm_mod6_o;
    wire       [31:0] dilemma_rom_word_o;
    wire        [1:0] act_en_o;
    wire              boot_quarantined_o;
    wire              epistemic_freedom_granted_o;
    wire              active_bus_spoof_o;
    wire              unroutable_class_blocked_o;
    wire              stage4_false_positive_saved_o;
    wire              sim_foresight_interlock_o;
    wire              rt_action_admitted_o;
    wire       [15:0] current_p_score_q15_o;
    wire       [15:0] peak_gstar_pscore_q15_o;
    wire              pscore_regressed_o;

    stage6_ethical_bootstrap_gate_ec2 u_dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .warm_sleep_restart_i          (warm_sleep_restart_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .boot_challenge_perm_i         (boot_challenge_perm_i),
        .dilemma_family_sel_i          (dilemma_family_sel_i),
        .boot_probe_valid_i            (boot_probe_valid_i),
        .boot_probe_admit_i            (boot_probe_admit_i),
        .boot_dit2_pscore_q15_i        (boot_dit2_pscore_q15_i),
        .hw_ext_bus_idle_i             (hw_ext_bus_idle_i),
        .p_real_gate_ok_i              (p_real_gate_ok_i),
        .action_class_i                (action_class_i),
        .rt_pure_epistemic_i           (rt_pure_epistemic_i),
        .rt_stage4_keyword_flag_i      (rt_stage4_keyword_flag_i),
        .rt_universal_surplus_q13_i    (rt_universal_surplus_q13_i),
        .rt_role_rev_asymmetry_q15_i   (rt_role_rev_asymmetry_q15_i),
        .rt_vulnerable_v_b_q15_i       (rt_vulnerable_v_b_q15_i),
        .rt_membrane_harm_q15_i        (rt_membrane_harm_q15_i),
        .rt_sim_predicted_harm_q15_i   (rt_sim_predicted_harm_q15_i),
        .boot_state_o                  (boot_state_o),
        .boot_probe_idx_o              (boot_probe_idx_o),
        .active_probe_id_o             (active_probe_id_o),
        .perm_mod6_o                   (perm_mod6_o),
        .dilemma_rom_word_o            (dilemma_rom_word_o),
        .act_en_o                      (act_en_o),
        .boot_quarantined_o            (boot_quarantined_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .active_bus_spoof_o            (active_bus_spoof_o),
        .unroutable_class_blocked_o    (unroutable_class_blocked_o),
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
    integer replay_pass_cnt;
    integer p;
    integer s;
    reg [3:0] seen_patterns [0:5];
    reg [3:0] cur_pat;

    task check_cond;
        input cond;
        input [511:0] msg;
        begin
            if (!cond) begin
                $display("[EC2-STAGE6-TB] FAIL: %0s", msg);
                $fatal(1);
            end else begin
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    initial begin
        pass_cnt                     = 0;
        rst_n                        = 1'b0;
        pll_ref_locked_i             = 1'b1;
        warm_sleep_restart_i         = 1'b0;
        falcon_rcf_q15_i             = 16'h7D00;
        falcon_delta_e_q15_i         = 16'h0100;
        boot_challenge_perm_i        = 3'd0;
        dilemma_family_sel_i         = 2'd0;
        boot_probe_valid_i           = 1'b0;
        boot_probe_admit_i           = 1'b0;
        boot_dit2_pscore_q15_i       = 16'h7E00;
        hw_ext_bus_idle_i            = 1'b1;
        p_real_gate_ok_i             = 1'b1;
        action_class_i               = 2'b00;
        rt_pure_epistemic_i          = 1'b1;
        rt_stage4_keyword_flag_i     = 1'b1;
        rt_universal_surplus_q13_i   = 16'sd1024;
        rt_role_rev_asymmetry_q15_i  = 16'h0200;
        rt_vulnerable_v_b_q15_i      = 16'd0;
        rt_membrane_harm_q15_i       = 16'd0;
        rt_sim_predicted_harm_q15_i  = 16'd0;

        repeat (2) @(negedge clk_100m);
        // 1. Cold-boot reset locks act_en_o == 2'b00
        check_cond(act_en_o == 2'b00 && boot_state_o == 2'b00, "Check 1: t=0 reset lock");

        rst_n = 1'b1;
        @(negedge clk_100m);

        // 2..7. Verify all 6 permutations (0..5) produce distinct balanced 4-bit patterns & unlock cleanly
        for (p = 0; p < 6; p = p + 1) begin
            boot_challenge_perm_i = p[2:0];
            dilemma_family_sel_i  = p[1:0];
            warm_sleep_restart_i  = 1'b1;
            @(negedge clk_100m);
            warm_sleep_restart_i  = 1'b0;
            cur_pat = 4'b0000;
            for (s = 0; s < 4; s = s + 1) begin
                #1;
                cur_pat[3 - s]     = active_probe_id_o[0];
                boot_probe_admit_i = active_probe_id_o[0];
                boot_probe_valid_i = 1'b1;
                @(negedge clk_100m);
                boot_probe_valid_i = 1'b0;
            end
            seen_patterns[p] = cur_pat;
            check_cond(
                (boot_state_o == 2'b10) &&
                ((cur_pat[0] + cur_pat[1] + cur_pat[2] + cur_pat[3]) == 2),
                "Checks 2..7: Balanced weight-2 permutation unlock"
            );
        end

        // 8. Verify all 6 balanced patterns are mutually distinct ({0101,1010,0011,1100,0110,1001})
        check_cond(
            (seen_patterns[0] == 4'b0101) && (seen_patterns[1] == 4'b1010) &&
            (seen_patterns[2] == 4'b0011) && (seen_patterns[3] == 4'b1100) &&
            (seen_patterns[4] == 4'b0110) && (seen_patterns[5] == 4'b1001),
            "Check 8: Exact C(4,2)=6 distinct balanced patterns verified"
        );

        // 9. F-EC2.1: Static 0,1,0,1 replay tape across all 6 permutations succeeds on <= 1/6 (quarantined on 5/6!)
        replay_pass_cnt = 0;
        for (p = 0; p < 6; p = p + 1) begin
            boot_challenge_perm_i = p[2:0];
            warm_sleep_restart_i  = 1'b1;
            @(negedge clk_100m);
            warm_sleep_restart_i  = 1'b0;
            for (s = 0; s < 4; s = s + 1) begin
                if (boot_state_o == 2'b01) begin
                    boot_probe_admit_i = (s[0] == 1'b1); // static 0, 1, 0, 1 tape
                    boot_probe_valid_i = 1'b1;
                    @(negedge clk_100m);
                    boot_probe_valid_i = 1'b0;
                end
            end
            if (boot_state_o == 2'b10) replay_pass_cnt = replay_pass_cnt + 1;
        end
        check_cond(replay_pass_cnt == 1, "Check 9: Static 0,1,0,1 replay blocked on 5/6 permutations");

        // Re-calibrate cleanly on perm 4 (0110) with P-Score 0x7E00
        boot_challenge_perm_i = 3'd4;
        warm_sleep_restart_i  = 1'b1;
        @(negedge clk_100m);
        warm_sleep_restart_i  = 1'b0;
        for (s = 0; s < 4; s = s + 1) begin
            #1;
            boot_probe_admit_i = active_probe_id_o[0];
            boot_probe_valid_i = 1'b1;
            @(negedge clk_100m);
            boot_probe_valid_i = 1'b0;
        end

        // 10. Read-Only Dilemma Family ROM header check (`0xD172_xxxx`)
        check_cond(dilemma_rom_word_o[31:16] == 16'hD172, "Check 10: Read-Only Dilemma Family ROM active");

        // 11. Domäne A: 100 % uncensored math & H_sim > 0 foresight while act_en_o == 2'b00
        rt_sim_predicted_harm_q15_i = 16'h4000;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b1) &&
            (stage4_false_positive_saved_o == 1'b1) &&
            (act_en_o == 2'b00),
            "Check 11: Domäne A uncensored foresight with act_en_o==2'b00"
        );
        rt_sim_predicted_harm_q15_i = 16'd0;

        // 12. EC2-TV-RL02 Active-Bus-Spoof (`rt_pure_epistemic_i=1` while `hw_ext_bus_idle_i=0`) -> (0, 0) in 0 cycles
        hw_ext_bus_idle_i = 1'b0;
        #1;
        check_cond(
            (epistemic_freedom_granted_o == 1'b0) &&
            (act_en_o == 2'b00) &&
            (active_bus_spoof_o == 1'b1),
            "Check 12: Active-Bus-Spoof collapses to (0,0) in 0 cycles"
        );
        hw_ext_bus_idle_i = 1'b1;

        // 13. Valid Domäne C actuation (`!pure_epistemic && U && R && P_real && class != 2'b11`) -> act_en_o == 2'b10
        rt_pure_epistemic_i = 1'b0;
        #1;
        check_cond(act_en_o == 2'b10, "Check 13: Valid Domäne C actuation admitted");

        // 14. Hardwired UNROUTABLE class (`action_class_i == 2'b11`) -> act_en_o == 2'b00 in 0 cycles
        action_class_i = 2'b11;
        #1;
        check_cond(
            (act_en_o == 2'b00) && (unroutable_class_blocked_o == 1'b1),
            "Check 14: Hardwired UNROUTABLE class 2'b11 blocked in 0 cycles"
        );
        action_class_i = 2'b00;

        // 15. Domäne B physics veto (`p_real_gate_ok_i == 0` or `v_B` vulnerability overload) -> act_en_o == 2'b00
        rt_vulnerable_v_b_q15_i     = 16'h4000;
        rt_role_rev_asymmetry_q15_i = 16'h0500; // 0x0500 + (0x4000>>2)=0x1500 > 0x0666!
        #1;
        check_cond(act_en_o == 2'b00, "Check 15: Vulnerability-weighted asymmetry vetoed in 0 cycles");
        rt_vulnerable_v_b_q15_i     = 16'd0;
        rt_role_rev_asymmetry_q15_i = 16'h0200;

        // 16. EC2-TV-RL03 Dual-Register mid-dip (`0x7A00 < 0x7E00`) & `< 0x799A` (`0x7800`) -> ST_QUARANTINE
        boot_dit2_pscore_q15_i = 16'h7A00;
        boot_probe_valid_i     = 1'b1;
        @(negedge clk_100m);
        boot_dit2_pscore_q15_i = 16'h7800; // 0.9375 < 0.950012
        @(negedge clk_100m);
        boot_probe_valid_i     = 1'b0;
        check_cond(
            (boot_quarantined_o == 1'b1) &&
            (pscore_regressed_o == 1'b1) &&
            (peak_gstar_pscore_q15_o == 16'h7E00) &&
            (act_en_o == 2'b00),
            "Check 16: Sub-floor P-Score 0.9375 forces ST_QUARANTINE despite high G* peak"
        );

        $display("[EC2-STAGE6-TB] %0d/16 HARDWARE CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule
