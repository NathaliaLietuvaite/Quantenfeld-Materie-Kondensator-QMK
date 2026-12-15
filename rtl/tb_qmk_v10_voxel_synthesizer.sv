`timescale 1ns / 1ps

module tb_qmk_v10_voxel_synthesizer;

    logic        clk_500mhz = 1'b0;
    logic        rst_n = 1'b0;
    logic        cmb_160ghz_lock = 1'b0;
    logic        l2_dma_valid = 1'b0;
    logic [15:0] l2_rcf_core_q15 = 16'h0000;
    logic [15:0] l2_screened_pot = 16'h0000;
    logic [8:0]  focal_voxel_idx = 9'd0;
    logic [15:0] target_phase_rad = 16'h0000;
    logic [8:0]  read_voxel_idx = 9'd0;

    logic [15:0] dac_north_active_o;
    logic [15:0] dac_south_active_o;
    logic [15:0] read_north_q16_o;
    logic [15:0] read_south_q16_o;
    logic [15:0] clamped_amplitude_o;
    logic        scn_lattice_active_o;
    logic        gan_fet_odos_veto_n;

    always #1.0 clk_500mhz = ~clk_500mhz;

    qmk_v10_voxel_synthesizer dut (
        .clk_500mhz          (clk_500mhz),
        .rst_n               (rst_n),
        .cmb_160ghz_lock     (cmb_160ghz_lock),
        .l2_dma_valid        (l2_dma_valid),
        .l2_rcf_core_q15     (l2_rcf_core_q15),
        .l2_screened_pot     (l2_screened_pot),
        .focal_voxel_idx     (focal_voxel_idx),
        .target_phase_rad    (target_phase_rad),
        .read_voxel_idx      (read_voxel_idx),
        .dac_north_active_o  (dac_north_active_o),
        .dac_south_active_o  (dac_south_active_o),
        .read_north_q16_o    (read_north_q16_o),
        .read_south_q16_o    (read_south_q16_o),
        .clamped_amplitude_o (clamped_amplitude_o),
        .scn_lattice_active_o(scn_lattice_active_o),
        .gan_fet_odos_veto_n (gan_fet_odos_veto_n)
    );

    task automatic fail_if(input bit cond, input string msg);
        if (cond) begin
            $display("[FAIL] %s", msg);
            $fatal(1);
        end
    endtask

    initial begin
        // T1: Cold reset fail-closed state
        #5.0;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T1: veto_n must be 0 during reset");
        fail_if(scn_lattice_active_o !== 1'b0, "T1: scn_lattice_active must be 0 during reset");

        // T2: Coherent DMA write + antipodal phase conjugation + ceiling clamp
        @(negedge clk_500mhz);
        rst_n            = 1'b1;
        cmb_160ghz_lock  = 1'b1;
        l2_dma_valid     = 1'b1;
        l2_rcf_core_q15  = 16'hFFFF;
        l2_screened_pot  = 16'hC123; // Above 0x8000 ceiling -> must clamp to 0x8000
        focal_voxel_idx  = 9'd137;
        read_voxel_idx   = 9'd137;
        target_phase_rad = 16'h2A55;

        #0.2;
        fail_if(gan_fet_odos_veto_n !== 1'b1, "T2: combinational veto_n must release when coherent");

        @(posedge clk_500mhz);
        #0.5;
        fail_if(scn_lattice_active_o !== 1'b1, "T2: lattice must activate on coherent strobe");
        fail_if(clamped_amplitude_o !== 16'h8000, "T2: amplitude must clamp at PHI_CEILING_Q16 (0x8000)");
        fail_if((read_north_q16_o + read_south_q16_o) !== 16'hFFFF, "T2: antipodal complement north+south != 0xFFFF");

        // T3: Sub-ceiling linear amplitude pass-through on second pair
        @(negedge clk_500mhz);
        l2_screened_pot  = 16'h4321;
        focal_voxel_idx  = 9'd511;
        read_voxel_idx   = 9'd511;
        target_phase_rad = 16'h7F00;
        @(posedge clk_500mhz);
        #0.5;
        fail_if(clamped_amplitude_o !== 16'h4321, "T3: sub-ceiling amplitude distorted");
        fail_if((dac_north_active_o + dac_south_active_o) !== 16'hFFFF, "T3: active DAC antipodal sum != 0xFFFF");

        // T4: RCF drop below RCF_GAMMA_LOCK -> immediate 0-cycle combinational ODOS cutoff
        @(negedge clk_500mhz);
        l2_rcf_core_q15 = 16'hFFFD; // 1 LSB below 0xFFFE lock floor
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T4: 0-cycle combinational ODOS cutoff failed on RCF drop");
        @(posedge clk_500mhz);
        #0.5;
        fail_if(scn_lattice_active_o !== 1'b0, "T4: sequential lattice state did not drop on RCF fault");
        fail_if(clamped_amplitude_o !== 16'h0000, "T4: amplitude did not zero on RCF fault");

        // T5: PLL unlock fault even with high RCF -> fail-closed
        @(negedge clk_500mhz);
        l2_rcf_core_q15 = 16'hFFFF;
        cmb_160ghz_lock = 1'b0;
        #0.1;
        fail_if(gan_fet_odos_veto_n !== 1'b0, "T5: PLL unlock must hold ODOS veto asserted (0)");

        $display("[QMK-V10-RTL-TB] 5/5 HARDWARE SIMULATION CHECKS PASSED");
        $finish;
    end

endmodule
