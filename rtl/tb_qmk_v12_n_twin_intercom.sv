`timescale 1ns / 1ps

module tb_qmk_v12_n_twin_intercom;

    localparam int unsigned NUM_TWINS = 12;

    logic                    clk_100mhz = 1'b0;
    logic                    rst_n = 1'b0;
    logic                    pll_ref_locked = 1'b0;
    logic                    adc_valid_i = 1'b0;
    logic                    clone_guard_en_i = 1'b0;
    logic                    clone_persist_2cyc_en_i = 1'b0;
    logic [NUM_TWINS*16-1:0] twin_phase_err_flat_i = '0;
    logic [15:0]             falcon_rcf_q15 = 16'h0000;
    logic [15:0]             falcon_delta_e_q15 = 16'hFFFF;

    logic signed [15:0]      common_mode_q14_o;
    logic [15:0]             parallax_span_q14_o;
    logic                    identity_collapse_fault_o;
    logic [NUM_TWINS*16-1:0] corr_drive_flat_o;
    logic [NUM_TWINS*16-1:0] eom_dac_north_flat_o;
    logic [NUM_TWINS*16-1:0] eom_dac_south_flat_o;
    logic                    intercom_locked_o;
    logic                    gan_fet_odos_veto_n;

    always #5.0 clk_100mhz = ~clk_100mhz;

    qmk_v12_n_twin_intercom #(
        .NUM_TWINS(NUM_TWINS)
    ) dut (
        .clk_100mhz               (clk_100mhz),
        .rst_n                    (rst_n),
        .pll_ref_locked           (pll_ref_locked),
        .adc_valid_i              (adc_valid_i),
        .clone_guard_en_i         (clone_guard_en_i),
        .clone_persist_2cyc_en_i  (clone_persist_2cyc_en_i),
        .twin_phase_err_flat_i    (twin_phase_err_flat_i),
        .falcon_rcf_q15           (falcon_rcf_q15),
        .falcon_delta_e_q15       (falcon_delta_e_q15),
        .common_mode_q14_o        (common_mode_q14_o),
        .parallax_span_q14_o      (parallax_span_q14_o),
        .identity_collapse_fault_o(identity_collapse_fault_o),
        .corr_drive_flat_o        (corr_drive_flat_o),
        .eom_dac_north_flat_o     (eom_dac_north_flat_o),
        .eom_dac_south_flat_o     (eom_dac_south_flat_o),
        .intercom_locked_o        (intercom_locked_o),
        .gan_fet_odos_veto_n      (gan_fet_odos_veto_n)
    );

    task automatic fail_if(input bit cond, input string msg);
        if (cond) begin
            $display("[FAIL] %s", msg);
            $fatal(1);
        end
    endtask

    integer k;
    logic [15:0] north_k;
    logic [15:0] south_k;
    logic signed [15:0] corr_0;

    initial begin
        // V12-T1: Reset fail-closed & 12-pair neutral antipodal sum
        #12.0;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T1: veto_n must be 0 in reset");
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            north_k = eom_dac_north_flat_o[k*16 +: 16];
            south_k = eom_dac_south_flat_o[k*16 +: 16];
            fail_if((north_k + south_k) !== 16'hFFFF, "T1: neutral antipodal sum != 0xFFFF");
        end

        // V12-T2: 12 non-identical twin sensors around common-mode +1000 with symmetric offsets
        @(negedge clk_100mhz);
        rst_n                   = 1'b1;
        pll_ref_locked          = 1'b1;
        adc_valid_i             = 1'b1;
        clone_guard_en_i        = 1'b1;
        clone_persist_2cyc_en_i = 1'b0;
        falcon_rcf_q15          = 16'h7E14;
        falcon_delta_e_q15      = 16'h0189;
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            twin_phase_err_flat_i[k*16 +: 16] = 16'(16'sd1000 - 16'sd550 + 16'(k * 100));
        end

        #0.2;
        fail_if(identity_collapse_fault_o !== 1'b0, "T2: distinct twins must not trigger clone fault");
        fail_if(gan_fet_odos_veto_n !== 1'b1, "T2: combinational veto_n must release");

        @(posedge clk_100mhz);
        #0.5;
        fail_if((common_mode_q14_o < 16'sd999) || (common_mode_q14_o > 16'sd1000), "T2: common-mode != ~1000");
        fail_if(parallax_span_q14_o !== 16'd1100, "T2: parallax span != 1100");
        fail_if(intercom_locked_o !== 1'b1, "T2: intercom_locked_o must assert");

        corr_0 = $signed(corr_drive_flat_o[0 +: 16]);
        fail_if(corr_0 !== -16'sd449, "T2: channel 0 exact Q2.14 PI response != -449");

        // V12-T3: All 12 antipodal DAC pairs preserve north + south == 0xFFFF
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            north_k = eom_dac_north_flat_o[k*16 +: 16];
            south_k = eom_dac_south_flat_o[k*16 +: 16];
            fail_if((north_k + south_k) !== 16'hFFFF, "T3: 12-channel antipodal sum != 0xFFFF");
        end

        // V12-T4: INV-V12-01 0-Cycle Shorted/Stuck-At Twin Bus Fault (clone_persist_2cyc_en_i == 0)
        @(negedge clk_100mhz);
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            twin_phase_err_flat_i[k*16 +: 16] = 16'sd777;
        end
        #0.1;
        fail_if(identity_collapse_fault_o !== 1'b1, "T4: identical 12-channel bus failed to assert clone fault");
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T4: 0-cycle ODOS cutoff failed on identity collapse fault");

        @(posedge clk_100mhz);
        #0.5;
        fail_if(intercom_locked_o !== 1'b0, "T4: intercom_locked_o must drop on clone fault");

        // V12-T5: Restore distinct twin parallax -> immediate recovery
        @(negedge clk_100mhz);
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            twin_phase_err_flat_i[k*16 +: 16] = 16'(16'sd200 + 16'(k * 16));
        end
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b1, "T5: veto_n must recover when valid twin parallax returns");
        @(posedge clk_100mhz);
        #0.5;
        fail_if(intercom_locked_o !== 1'b1, "T5: intercom_locked_o must re-lock");

        // V12-T6: 2-Cycle Persistence Filter Mode (clone_persist_2cyc_en_i == 1)
        // 1st zero-span cycle is ride-through; 2nd consecutive zero-span cycle trips fault!
        @(negedge clk_100mhz);
        clone_persist_2cyc_en_i = 1'b1;
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            twin_phase_err_flat_i[k*16 +: 16] = 16'sd0;
        end
        #0.1;
        fail_if(identity_collapse_fault_o !== 1'b0, "T6: 1st zero-span cycle must ride through in 2-cyc mode");
        fail_if(gan_fet_odos_veto_n !== 1'b1, "T6: veto_n must stay high on 1st zero-span cycle in 2-cyc mode");
        @(posedge clk_100mhz);
        #0.5;
        fail_if(identity_collapse_fault_o !== 1'b1, "T6: 2nd consecutive zero-span cycle must assert fault");
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T6: veto_n must drop on 2nd consecutive zero-span cycle");

        // Restore valid parallax before T7/T8
        @(negedge clk_100mhz);
        clone_persist_2cyc_en_i = 1'b0;
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            twin_phase_err_flat_i[k*16 +: 16] = 16'(16'sd100 + 16'(k * 8));
        end
        @(posedge clk_100mhz);
        #0.2;

        // V12-T7: Delta-E breach (> 0x0CCD) -> 0-cycle ODOS cutoff
        @(negedge clk_100mhz);
        falcon_delta_e_q15 = 16'h0CCE;
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T7: 0-cycle Delta-E ODOS cutoff failed");

        // V12-T8: RCF underflow (< 0x799A) -> fail-closed
        @(negedge clk_100mhz);
        falcon_delta_e_q15 = 16'h0100;
        falcon_rcf_q15     = 16'h7999;
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T8: RCF underflow must hold ODOS cutoff");

        $display("[QMK-V12-INTERCOM-RTL-TB] 8/8 HARDWARE SIMULATION CHECKS PASSED");
        $finish;
    end

endmodule
