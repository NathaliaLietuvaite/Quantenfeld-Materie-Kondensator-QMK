`timescale 1ns / 1ps

module tb_qmk_v11_qnd_cavity_controller;

    logic               clk_100mhz = 1'b0;
    logic               rst_n = 1'b0;
    logic               pll_ref_locked = 1'b0;
    logic               adc_valid_i = 1'b0;
    logic signed [15:0] qnd_phase_err_q14 = 16'sd0;
    logic [15:0]        falcon_rcf_q15 = 16'h0000;
    logic [15:0]        falcon_delta_e_q15 = 16'hFFFF;

    logic signed [15:0] corr_drive_q14_o;
    logic [15:0]        eom_dac_north_o;
    logic [15:0]        eom_dac_south_o;
    logic               loop_locked_o;
    logic               gan_fet_odos_veto_n;

    always #5.0 clk_100mhz = ~clk_100mhz; // 100.0 MHz (10.0 ns period)

    qmk_v11_qnd_cavity_controller dut (
        .clk_100mhz         (clk_100mhz),
        .rst_n              (rst_n),
        .pll_ref_locked     (pll_ref_locked),
        .adc_valid_i        (adc_valid_i),
        .qnd_phase_err_q14  (qnd_phase_err_q14),
        .falcon_rcf_q15     (falcon_rcf_q15),
        .falcon_delta_e_q15 (falcon_delta_e_q15),
        .corr_drive_q14_o   (corr_drive_q14_o),
        .eom_dac_north_o    (eom_dac_north_o),
        .eom_dac_south_o    (eom_dac_south_o),
        .loop_locked_o      (loop_locked_o),
        .gan_fet_odos_veto_n(gan_fet_odos_veto_n)
    );

    task automatic fail_if(input bit cond, input string msg);
        if (cond) begin
            $display("[FAIL] %s", msg);
            $fatal(1);
        end
    endtask

    initial begin
        // C1: Cold reset fail-closed
        #12.0;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "C1: veto_n must be 0 in reset");
        fail_if((eom_dac_north_o + eom_dac_south_o) !== 16'hFFFF, "C1: neutral antipodal sum != 0xFFFF");

        // C2: Release reset with valid FALCON RCF=0.985 & Delta-E=0.012, positive phase error +4000
        @(negedge clk_100mhz);
        rst_n              = 1'b1;
        pll_ref_locked     = 1'b1;
        adc_valid_i        = 1'b1;
        falcon_rcf_q15     = 16'h7E14; // ~0.985
        falcon_delta_e_q15 = 16'h0189; // ~0.012 <= 0.050
        qnd_phase_err_q14  = 16'sd4000;

        #0.2;
        fail_if(gan_fet_odos_veto_n !== 1'b1, "C2: combinational veto_n must release");

        @(posedge clk_100mhz);
        #0.5;
        // prop = -(4000*3 >>> 2) = -3000; integ = -(4000 >>> 2) = -1000; sum = -4000
        fail_if(corr_drive_q14_o !== -16'sd4000, "C2: exact Q2.14 PI response != -4000");
        fail_if(loop_locked_o !== 1'b1, "C2: loop_locked_o must assert");
        fail_if((eom_dac_north_o + eom_dac_south_o) !== 16'hFFFF, "C2: antipodal DAC sum != 0xFFFF");

        // C3: Second step integral accumulation check (+4000 again -> integ=-2000, prop=-3000 -> -5000)
        @(posedge clk_100mhz);
        #0.5;
        fail_if(corr_drive_q14_o !== -16'sd5000, "C3: integral accumulation != -5000");

        // C4: Anti-windup saturation check (extreme negative error -16384)
        @(negedge clk_100mhz);
        qnd_phase_err_q14 = -16'sd16384;
        repeat (5) @(posedge clk_100mhz);
        #0.5;
        fail_if(corr_drive_q14_o !== 16'sd16383, "C4: positive anti-windup clamp != +16383");
        fail_if((eom_dac_north_o + eom_dac_south_o) !== 16'hFFFF, "C4: saturated antipodal sum != 0xFFFF");

        // C5: Delta-E breach (> 0x0CCD = 0.0500) -> 0-cycle combinational cutoff + state reset
        @(negedge clk_100mhz);
        falcon_delta_e_q15 = 16'h0CCE; // 1 LSB above 0.0500 ceiling
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "C5: 0-cycle Delta-E ODOS cutoff failed");
        @(posedge clk_100mhz);
        #0.5;
        fail_if(loop_locked_o !== 1'b0, "C5: loop_locked_o must drop on Delta-E fault");
        fail_if(corr_drive_q14_o !== 16'sd0, "C5: drive must zero on fault");

        // C6: RCF underflow (< 0x799A = 0.9500) -> fail-closed
        @(negedge clk_100mhz);
        falcon_delta_e_q15 = 16'h0100;
        falcon_rcf_q15     = 16'h7999;
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "C6: RCF underflow must keep ODOS cutoff asserted");

        $display("[QMK-V11-QND-RTL-TB] 6/6 HARDWARE SIMULATION CHECKS PASSED");
        $finish;
    end

endmodule
