// =============================================================================
// rtl/soc_ec3/tb_adapt_domain_morph_gate_ec3.sv
// =============================================================================

`timescale 1ns / 1ps

module tb_adapt_domain_morph_gate_ec3;

    reg         clk_100m;
    reg         rst_n;
    reg  [15:0] rcf_i;
    reg  [15:0] de_i;
    reg         stg6_act_i;
    reg         quiesc_i;
    reg         rl01_i;
    reg         hsim_i;
    reg         calm_clr_i;
    reg         morph_req_i;
    reg   [1:0] target_dom_i;
    reg  [31:0] auth_tok_i;

    wire        rej_comb_o;
    wire  [1:0] active_dom_o;
    wire  [1:0] adapt_st_o;
    wire        freeze_o;
    wire        veto_irq_o;
    wire        spoof_st_o;
    wire        demote_st_o;
    wire [15:0] e_ceil_o, t_ceil_o, rcf_fl_o, de_cl_o, ftb_cm_o;
    wire  [7:0] pass_cnt_o, veto_cnt_o;
    wire [31:0] chain_tag_o;

    adapt_domain_morph_gate_ec3 u_adapt (
        .clk_100m                  (clk_100m),
        .rst_n                     (rst_n),
        .falcon_rcf_q15_i          (rcf_i),
        .falcon_delta_e_q15_i      (de_i),
        .stage6_active_i           (stg6_act_i),
        .actuator_quiescent_i      (quiesc_i),
        .rl01_clamp_active_i       (rl01_i),
        .h_sim_locked_i            (hsim_i),
        .calm_clear_sticky_i       (calm_clr_i),
        .morph_req_i               (morph_req_i),
        .target_domain_i           (target_dom_i),
        .emerg_auth_token_i        (auth_tok_i),
        .morph_req_rejected_comb_o (rej_comb_o),
        .active_domain_o           (active_dom_o),
        .adapt_state_o             (adapt_st_o),
        .adapt_act_freeze_o        (freeze_o),
        .adapt_veto_irq_o          (veto_irq_o),
        .adapt_spoof_sticky_o      (spoof_st_o),
        .adapt_demoted_sticky_o    (demote_st_o),
        .active_energy_ceil_q14_o  (e_ceil_o),
        .active_torque_ceil_q13_o  (t_ceil_o),
        .active_rcf_floor_q15_o    (rcf_fl_o),
        .active_delta_e_ceil_q15_o (de_cl_o),
        .active_ftb_radius_cm_o    (ftb_cm_o),
        .handover_pass_cnt_o       (pass_cnt_o),
        .handover_veto_cnt_o       (veto_cnt_o),
        .cross_domain_chain_tag_o  (chain_tag_o)
    );

    reg         orb_50m_i, spi_en_i, auto_poll_i, poll_trig_i;
    wire        f_cs_no, f_sck_o, f_mosi_o;
    reg         f_miso_i;
    reg         f_act_p_i, f_act_n_i, f_hb_i, f_flt_ni;
    reg   [1:0] f_gear_i;
    wire        f_healthy_o, ch_a_o, ch_b_o, disc_o, spi_slow_o, spi_busy_o, v_valid_o;
    wire [31:0] stat0_o, rcf30_o;
    wire [15:0] q_rcf_o, q_de_o;
    wire  [7:0] fmask_o;

    falcon_coproc_master_ec3 u_fmaster (
        .clk_100m                (clk_100m),
        .rst_n                   (rst_n),
        .pll_locked_i            (1'b1),
        .ext_veto_ni             (1'b1),
        .orbital_50m_derate_i    (orb_50m_i),
        .spi_master_en_i         (spi_en_i),
        .auto_poll_en_i          (auto_poll_i),
        .poll_trig_i             (poll_trig_i),
        .host_delta_e_hint_q15_i (16'h0020),
        .falcon_dbg_cs_no        (f_cs_no),
        .falcon_dbg_sck_o        (f_sck_o),
        .falcon_dbg_mosi_o       (f_mosi_o),
        .falcon_dbg_miso_i       (f_miso_i),
        .falcon_act_en_p_i       (f_act_p_i),
        .falcon_act_en_n_i       (f_act_n_i),
        .falcon_tai_heartbeat_i  (f_hb_i),
        .falcon_fault_ni         (f_flt_ni),
        .falcon_gear_stat_i      (f_gear_i),
        .ec3_act_en_i            (2'b10),
        .ec3_critical_unlock_i   (1'b1),
        .ec3_sto_release_ni      (1'b1),
        .adapt_act_freeze_i      (freeze_o),
        .falcon_link_healthy_o   (f_healthy_o),
        .sto_ch_a_highside_en_o  (ch_a_o),
        .sto_ch_b_lowside_en_o   (ch_b_o),
        .sto_discrepancy_fault_o (disc_o),
        .spi_6p25m_active_o      (spi_slow_o),
        .spi_busy_o              (spi_busy_o),
        .verdict_valid_o         (v_valid_o),
        .latched_status0_o       (stat0_o),
        .latched_rcf_q30_o       (rcf30_o),
        .quant_rcf_q15_o         (q_rcf_o),
        .quant_delta_e_q15_o     (q_de_o),
        .fault_mask_o            (fmask_o)
    );

    reg [7:0]  slv_cmd_q;
    reg [31:0] slv_tx_q;
    reg [5:0]  slv_bit_q;

    always @(posedge f_cs_no or negedge f_cs_no or posedge f_sck_o or negedge f_sck_o) begin
        if (f_cs_no) begin
            slv_bit_q <= 6'd0;
            slv_cmd_q <= 8'd0;
            f_miso_i  <= 1'b0;
        end else if (f_sck_o) begin
            if (slv_bit_q < 6'd8) begin
                slv_cmd_q <= {slv_cmd_q[6:0], f_mosi_o};
                if (slv_bit_q == 6'd7) begin
                    slv_tx_q <= ({slv_cmd_q[6:0], f_mosi_o} == 8'h11) ? 32'h3FBF_0900 :
                                (({slv_cmd_q[6:0], f_mosi_o} == 8'h10) ? 32'h0017_0FFF : 32'hDEAD_0000);
                end
            end
            slv_bit_q <= slv_bit_q + 6'd1;
        end else begin
            if (slv_bit_q >= 6'd8 && slv_bit_q < 6'd40) begin
                f_miso_i <= slv_tx_q[39 - slv_bit_q];
            end
        end
    end

    always #5 clk_100m = ~clk_100m;
    always #40 f_hb_i  = ~f_hb_i;

    integer pass_cnt;
    task check(input cond, input [511:0] msg);
        begin
            if (cond) pass_cnt = pass_cnt + 1;
            else begin
                $display("FAIL: %0s", msg);
                $fatal(1);
            end
        end
    endtask

    task step(input integer n);
        integer i;
        begin
            for (i = 0; i < n; i = i + 1) @(posedge clk_100m);
            #1;
        end
    endtask

    initial begin
        clk_100m = 0; rst_n = 0; pass_cnt = 0;
        rcf_i = 16'h7E80; de_i = 16'h0100;
        stg6_act_i = 1; quiesc_i = 1; rl01_i = 0; hsim_i = 0; calm_clr_i = 0;
        morph_req_i = 0; target_dom_i = 2'd0; auth_tok_i = 32'd0;
        orb_50m_i = 0; spi_en_i = 1; auto_poll_i = 0; poll_trig_i = 0;
        f_miso_i = 0; f_act_p_i = 1; f_act_n_i = 0; f_hb_i = 0; f_flt_ni = 1; f_gear_i = 2'b00;

        step(4);
        rst_n = 1;
        step(4);

        check((active_dom_o == 2'd0) && (e_ceil_o == 16'h0380) && (t_ceil_o == 16'd1800), "Boot Sidewalk");

        quiesc_i = 0; target_dom_i = 2'd1; morph_req_i = 1;
        #1;
        check(rej_comb_o == 1'b1, "0-cycle comb SLVERR on mid-maneuver morph");
        step(1);
        morph_req_i = 0; quiesc_i = 1;
        #1;
        check((active_dom_o == 2'd0) && (spoof_st_o == 1'b1) && (veto_cnt_o == 8'd1), "Mid-maneuver morph blocked");

        target_dom_i = 2'd1; morph_req_i = 1;
        step(1);
        morph_req_i = 0;
        #1;
        check((adapt_st_o == 2'd1) && (freeze_o == 1'b1), "8-cycle SS1 dwell freeze active");
        step(9);
        check((active_dom_o == 2'd1) && (e_ceil_o == 16'h0666) && (t_ceil_o == 16'd3200) && (pass_cnt_o == 8'd1), "Morphed to Street");

        target_dom_i = 2'd2; morph_req_i = 1;
        step(1); morph_req_i = 0;
        step(9);
        check((active_dom_o == 2'd2) && (rcf_fl_o == 16'h7AE1) && (ftb_cm_o == 16'd15000), "Morphed to Airspace");

        target_dom_i = 2'd3; auth_tok_i = 32'hDEAD_BEEF; morph_req_i = 1;
        #1;
        check(rej_comb_o == 1'b1, "Bad auth token rejected combinationally");
        step(1); morph_req_i = 0;
        #1;
        check((active_dom_o == 2'd2) && (veto_cnt_o == 8'd2), "Stayed in Airspace on bad token");

        auth_tok_i = 32'hE338_C911; morph_req_i = 1;
        step(1); morph_req_i = 0;
        step(9);
        check((active_dom_o == 2'd3) && (rcf_fl_o == 16'h7C00) && (chain_tag_o != 32'h38C0_EC30), "Morphed to Emergency");

        rcf_i = 16'h7B00;
        step(2);
        check((active_dom_o == 2'd0) && (e_ceil_o == 16'h0380) && (demote_st_o == 1'b1), "Fail-safe demotion to Sidewalk");
        rcf_i = 16'h7E80;

        poll_trig_i = 1; step(1); poll_trig_i = 0;
        step(360);
        check((v_valid_o == 1'b1) && (stat0_o == 32'h0017_0FFF) && (q_rcf_o == 16'h7F7E), "On-Die FALCON SPI Typ /4");
        check((f_healthy_o == 1'b1) && (ch_a_o == 1'b1) && (ch_b_o == 1'b1), "Cat. 3 Dual-STO CH_A & CH_B active");

        orb_50m_i = 1;
        #1;
        check(spi_slow_o == 1'b1, "Orbital 50 MHz switches to /8 (6.25 MHz)");
        poll_trig_i = 1; step(1); poll_trig_i = 0;
        step(700);

        f_act_p_i = 0;
        step(4);
        check((ch_a_o == 1'b0) && (ch_b_o == 1'b0), "Single fault cuts STO immediately");
        step(18);
        check(disc_o == 1'b1, "16-cycle Cat. 3 discrepancy fault latched");

        $display("[EC3-UNIT-TB] %0d/15 ADAPT-GATE-01 & FALCON-LINK-01 CHECKS PASSED", pass_cnt);
        $finish;
    end
endmodule
