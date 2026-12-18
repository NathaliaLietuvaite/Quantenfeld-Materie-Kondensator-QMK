`timescale 1ns / 1ps

module tb_qmk_holodeck_avatar_ctrl;

    logic               clk_100mhz                = 1'b0;
    logic               rst_n                     = 1'b0;
    logic               pll_ref_locked            = 1'b0;
    logic               frame_valid_i             = 1'b0;
    logic               identity_collapse_fault_i = 1'b0;
    logic signed [15:0] nct_chsh_s_q13_i          = 16'sd0;
    logic [15:0]        falcon_rcf_q15_i          = 16'h0000;
    logic [15:0]        falcon_delta_e_q15_i      = 16'hFFFF;
    logic signed [15:0] target_wrench_q14_i       = 16'sd0;
    logic signed [15:0] cdpr_lowband_q14_i        = 16'sd0;
    logic signed [15:0] em_midband_q14_i          = 16'sd0;
    logic               parallax_load_i           = 1'b0;
    logic signed [15:0] parallax_err_q14_i        = 16'sd0;
    logic [15:0]        dissipated_energy_q14_i   = 16'd0;
    logic [15:0]        requested_extract_q14_i   = 16'd0;
    logic [15:0]        us_spl_db_q7_i            = 16'd15360; // 120.0 dB SPL
    logic [15:0]        cable_min_tension_n_q6_i  = 16'd1600;  // 25.0 N
    logic [15:0]        cable_max_tension_n_q6_i  = 16'd12800; // 200.0 N
    logic signed [15:0] skin_temp_c_q7_i          = 16'sd3840; // +30.0 C
    logic signed [15:0] gvs_current_ua_i          = 16'sd0;

    logic [7:0]         safety_fault_vec_o;
    logic               holodeck_odos_release_n;
    logic signed [15:0] stage2_cdpr_cmd_q14_o;
    logic signed [15:0] stage2b_em_cmd_q14_o;
    logic signed [15:0] stage1_us_cmd_q14_o;
    logic signed [17:0] stage1_us_exact_q14_o;
    logic [15:0]        us_dac_north_o;
    logic [15:0]        us_dac_south_o;
    logic signed [15:0] gvs_dac_cmd_ua_o;
    logic signed [23:0] gvs_net_charge_o;
    logic [23:0]        passivity_tank_q14_o;
    logic [15:0]        clamped_extract_q14_o;
    logic               tdpc_damping_active_o;
    logic signed [15:0] parallax_rem_q14_o;

    always #5.0 clk_100mhz = ~clk_100mhz;

    qmk_holodeck_avatar_ctrl dut (
        .clk_100mhz               (clk_100mhz),
        .rst_n                    (rst_n),
        .pll_ref_locked           (pll_ref_locked),
        .frame_valid_i            (frame_valid_i),
        .identity_collapse_fault_i(identity_collapse_fault_i),
        .nct_chsh_s_q13_i         (nct_chsh_s_q13_i),
        .falcon_rcf_q15_i         (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i     (falcon_delta_e_q15_i),
        .target_wrench_q14_i      (target_wrench_q14_i),
        .cdpr_lowband_q14_i       (cdpr_lowband_q14_i),
        .em_midband_q14_i         (em_midband_q14_i),
        .parallax_load_i          (parallax_load_i),
        .parallax_err_q14_i       (parallax_err_q14_i),
        .dissipated_energy_q14_i  (dissipated_energy_q14_i),
        .requested_extract_q14_i  (requested_extract_q14_i),
        .us_spl_db_q7_i           (us_spl_db_q7_i),
        .cable_min_tension_n_q6_i (cable_min_tension_n_q6_i),
        .cable_max_tension_n_q6_i (cable_max_tension_n_q6_i),
        .skin_temp_c_q7_i         (skin_temp_c_q7_i),
        .gvs_current_ua_i         (gvs_current_ua_i),
        .safety_fault_vec_o       (safety_fault_vec_o),
        .holodeck_odos_release_n  (holodeck_odos_release_n),
        .stage2_cdpr_cmd_q14_o    (stage2_cdpr_cmd_q14_o),
        .stage2b_em_cmd_q14_o     (stage2b_em_cmd_q14_o),
        .stage1_us_cmd_q14_o      (stage1_us_cmd_q14_o),
        .stage1_us_exact_q14_o    (stage1_us_exact_q14_o),
        .us_dac_north_o           (us_dac_north_o),
        .us_dac_south_o           (us_dac_south_o),
        .gvs_dac_cmd_ua_o         (gvs_dac_cmd_ua_o),
        .gvs_net_charge_o         (gvs_net_charge_o),
        .passivity_tank_q14_o     (passivity_tank_q14_o),
        .clamped_extract_q14_o    (clamped_extract_q14_o),
        .tdpc_damping_active_o    (tdpc_damping_active_o),
        .parallax_rem_q14_o       (parallax_rem_q14_o)
    );

    task automatic fail_if(input bit cond, input string msg);
        if (cond) begin
            $display("[FAIL] %s", msg);
            $fatal(1);
        end
    endtask

    integer step;
    logic signed [17:0] sum_partition;

    initial begin
        // HDA-T1: Reset fail-closed & neutral antipodal ultrasonic DAC sum
        #12.0;
        fail_if(holodeck_odos_release_n !== 1'b0, "T1: release_n must be 0 in reset");
        fail_if((us_dac_north_o + us_dac_south_o) !== 16'hFFFF, "T1: neutral antipodal sum != 0xFFFF");
        fail_if(stage2_cdpr_cmd_q14_o !== 16'sd0, "T1: CDPR command must gate to 0 in reset");

        // HDA-T2: Nominal 4-stage operation + Bit-0 Signed-CHSH (+2.7869 = +22830 in SQ2.13)
        // and INV-HDA-01 Spectral Partition of Unity check
        @(negedge clk_100mhz);
        rst_n                     = 1'b1;
        pll_ref_locked            = 1'b1;
        frame_valid_i             = 1'b1;
        identity_collapse_fault_i = 1'b0;
        nct_chsh_s_q13_i          = 16'sd22830; // +2.7869
        falcon_rcf_q15_i          = 16'h7E14;   // 0.9850
        falcon_delta_e_q15_i      = 16'h0189;   // 0.0120
        target_wrench_q14_i       = 16'sd9200;
        cdpr_lowband_q14_i        = 16'sd6500;
        em_midband_q14_i          = 16'sd1900;
        dissipated_energy_q14_i   = 16'd500;
        requested_extract_q14_i   = 16'd300;
        gvs_current_ua_i          = 16'sd800;

        #0.2;
        fail_if(holodeck_odos_release_n !== 1'b1, "T2: nominal 4-stage envelope must release ODOS");
        fail_if(stage1_us_cmd_q14_o !== 16'sd800, "T2: residual Stage-1 force != 800");
        sum_partition = {{2{stage2_cdpr_cmd_q14_o[15]}}, stage2_cdpr_cmd_q14_o}
                      + {{2{stage2b_em_cmd_q14_o[15]}}, stage2b_em_cmd_q14_o}
                      + stage1_us_exact_q14_o;
        fail_if(sum_partition !== 18'sd9200, "T2: INV-HDA-01 partition of unity != 9200");
        fail_if((us_dac_north_o + us_dac_south_o) !== 16'hFFFF, "T2: active antipodal sum != 0xFFFF");

        // HDA-T3: Antipodal Singlet Bit-1 Signed-CHSH (-2.7804 = -22777 in SQ2.13) passes NCT-GATE-01
        @(negedge clk_100mhz);
        nct_chsh_s_q13_i = -16'sd22777;
        gvs_current_ua_i = -16'sd800; // biphasic charge balance back to 0!
        #0.2;
        fail_if(holodeck_odos_release_n !== 1'b1, "T3: antipodal singlet Bit-1 (-2.7804) must release ODOS");
        @(posedge clk_100mhz);
        #0.2;
        fail_if(gvs_net_charge_o !== 24'sd0, "T3: biphasic +800/-800 uA pulse pair must balance net charge to 0");

        // HDA-T4: INV-HDA-02 Hannaford-Ryu Discrete Energy Tank clamping (zero phantom energy)
        // Current tank after T2 (+200) and T3 (+200) is 4096 + 200 + 200 = 4496.
        // Request 10000 with 100 dissipation -> available = 4596 -> clamps to 4596, tank -> 0!
        @(negedge clk_100mhz);
        gvs_current_ua_i        = 16'sd0;
        dissipated_energy_q14_i = 16'd100;
        requested_extract_q14_i = 16'd10000;
        #0.2;
        fail_if(tdpc_damping_active_o !== 1'b1, "T4: TDPC damping flag must assert when req > tank");
        fail_if(clamped_extract_q14_o !== 16'd4596, "T4: clamped extraction must equal available tank 4596");
        @(posedge clk_100mhz);
        #0.2;
        fail_if(passivity_tank_q14_o !== 24'd0, "T4: post-clamp tank must settle cleanly at 0 (never negative)");

        // Refill passive tank with physical viscous dissipation
        @(negedge clk_100mhz);
        dissipated_energy_q14_i = 16'd2000;
        requested_extract_q14_i = 16'd0;
        @(posedge clk_100mhz);
        #0.2;
        fail_if(passivity_tank_q14_o !== 24'd2000, "T4b: tank refill != 2000");

        // HDA-T5: INV-HDA-03 Worldline Parallax Slew Reconciliation (150 -> 86 -> 22 -> 0)
        @(negedge clk_100mhz);
        parallax_load_i    = 1'b1;
        parallax_err_q14_i = 16'sd150;
        @(posedge clk_100mhz);
        #0.2;
        fail_if(parallax_rem_q14_o !== 16'sd150, "T5: initial parallax load != 150");
        @(negedge clk_100mhz);
        parallax_load_i = 1'b0;
        for (step = 0; step < 3; step = step + 1) begin
            @(posedge clk_100mhz);
            #0.2;
        end
        fail_if(parallax_rem_q14_o !== 16'sd0, "T5: 3 slew steps (64+64+22) must converge to exact 0");

        // HDA-T6: NCT-GATE-01 Eavesdrop / DoS Breach (|S| = 1.3640 = 11174 < 18022) -> 0-Cycle Veto
        @(negedge clk_100mhz);
        nct_chsh_s_q13_i = 16'sd11174;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T6: Eve CHSH drop must veto in 0 cycles");
        fail_if(stage2_cdpr_cmd_q14_o !== 16'sd0, "T6: CDPR command must zero in 0 cycles on CHSH veto");
        nct_chsh_s_q13_i = 16'sd22830;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b1, "T6b: CHSH recovery failed");

        // HDA-T7: Stage-1 Airborne Ultrasonic SPL Breach (> 145.0 dB = 18560) -> 0-Cycle Veto
        @(negedge clk_100mhz);
        us_spl_db_q7_i = 16'd18561;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T7: Ultrasonic SPL > 145 dB failed 0-cycle veto");
        us_spl_db_q7_i = 16'd15360;
        #0.1;

        // HDA-T8: Stage-2 Cable Slack Fault (< 10.0 N = 640) -> 0-Cycle Veto
        @(negedge clk_100mhz);
        cable_min_tension_n_q6_i = 16'd639;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T8: Cable slack < 10 N failed 0-cycle veto");
        cable_min_tension_n_q6_i = 16'd1600;
        #0.1;

        // HDA-T9: Stage-3 Cutaneous Thermal Window Breach (> +42.0 C = 5376) -> 0-Cycle Veto
        @(negedge clk_100mhz);
        skin_temp_c_q7_i = 16'sd5377;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T9: Skin temp > 42 C failed 0-cycle veto");
        skin_temp_c_q7_i = 16'sd3840;
        #0.1;

        // HDA-T10: Stage-4 GVS Overcurrent (> 1500 uA) & Cumulative Net-Charge Ceiling -> 0-Cycle Veto
        @(negedge clk_100mhz);
        gvs_current_ua_i = 16'sd1501;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T10a: GVS > 1.50 mA failed 0-cycle veto");
        fail_if(gvs_dac_cmd_ua_o !== 16'sd0, "T10a: GVS DAC must gate to 0 uA immediately");

        // Accumulate 4 frames of +1400 uA = +5600 uA*frames (allowed <= 6000), then 5th frame (+7000) trips 0-cycle pre-veto!
        gvs_current_ua_i = 16'sd1400;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b1, "T10b: +1400 uA within ceiling must pass");
        for (step = 0; step < 4; step = step + 1) begin
            @(posedge clk_100mhz);
            #0.2;
        end
        fail_if(gvs_net_charge_o !== 24'sd5600, "T10c: accumulated charge != 5600");
        fail_if(holodeck_odos_release_n !== 1'b0, "T10d: 5th unipolar frame (5600+1400 > 6000) must pre-veto in 0 cycles");

        // HDA-T11: Exact UQ1.15 Delta-E ceiling 16'h0666 (1638/32768 = 0.0500) boundary check
        gvs_current_ua_i     = 16'sd0;
        falcon_delta_e_q15_i = 16'h0666;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b1, "T11a: Delta-E == 0x0666 (0.0500 UQ1.15) must pass");
        falcon_delta_e_q15_i = 16'h0667;
        #0.1;
        fail_if(holodeck_odos_release_n !== 1'b0, "T11b: Delta-E == 0x0667 (>0.0500 UQ1.15) must veto in 0 cycles");

        $display("[QMK-HOLODECK-AVATAR-RTL-TB] 11/11 HARDWARE SIMULATION CHECKS PASSED");
        $finish;
    end

endmodule
