// =============================================================================
// rtl/soc_ec4/falcon_coproc_master_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// FALCON-LINK-02 + DUAL-STO-CAT3-02 (EC4-REQ-01, EC4-REQ-02, EC4-REQ-04)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module falcon_coproc_master_ec4 #(
    parameter logic [15:0] HB_WATCHDOG_MAX = 16'd4096
) (
    input  wire        clk_100m,
    input  wire        rst_n,
    input  wire        pll_locked_i,
    input  wire        ext_veto_ni,
    input  wire        orbital_50m_derate_i,
    input  wire        spi_master_en_i,
    input  wire        auto_poll_en_i,
    input  wire        poll_trig_i,
    input  wire [15:0] host_delta_e_hint_q15_i,

    output logic       falcon_dbg_cs_no,
    output logic       falcon_dbg_sck_o,
    output logic       falcon_dbg_mosi_o,
    input  wire        falcon_dbg_miso_i,
    input  wire        falcon_act_en_p_i,
    input  wire        falcon_act_en_n_i,
    input  wire        falcon_tai_heartbeat_i,
    input  wire        falcon_fault_ni,
    input  wire  [1:0] falcon_gear_stat_i,

    // EC4-REQ-04 Dual-STO Feedback & Diagnostic Dark Pulse Controls
    input  wire        sto_fb_a_i,
    input  wire        sto_fb_b_i,
    input  wire        diag_pulse_trig_i,
    input  wire        diag_auto_en_i,
    input  wire        ss1_ramp_sto_cut_i,

    input  wire  [1:0] ec3_act_en_i,
    input  wire        ec3_critical_unlock_i,
    input  wire        ec3_sto_release_ni,
    input  wire        adapt_act_freeze_i,
    input  wire        calm_clear_kelvin_dip_i,

    output wire        falcon_link_healthy_o,
    output wire        sto_ch_a_highside_en_o,
    output wire        sto_ch_b_lowside_en_o,
    output logic       sto_discrepancy_fault_o,
    output logic       sto_diag_pulse_active_o,
    output logic       sto_stuck_high_lockout_o,
    output logic [7:0] sto_diag_pass_cnt_o,
    output wire        spi_6p25m_active_o,
    output wire        spi_busy_o,
    output logic       verdict_valid_o,
    output logic [31:0] latched_status0_o,
    output logic [31:0] latched_rcf_q30_o,
    output logic [15:0] quant_rcf_q15_o,
    output logic [15:0] quant_delta_e_q15_o,
    output wire  [7:0] fault_mask_o,
    output logic       kelvin_transient_dip_sticky_o
);

    localparam logic [2:0] ST_IDLE   = 3'd0;
    localparam logic [2:0] ST_F_STAT = 3'd1;
    localparam logic [2:0] ST_F_GAP  = 3'd2;
    localparam logic [2:0] ST_F_RCF  = 3'd3;
    localparam logic [2:0] ST_F_END  = 3'd4;

    logic  [2:0] state_q;
    logic        slow_spi_q;
    logic  [2:0] sub_q;
    logic  [5:0] bit_q;
    logic [38:0] tx_sh_q;
    logic [30:0] rx_sh_q;
    logic  [3:0] gap_q;

    logic act_p_s1_q, act_p_s2_q;
    logic act_n_s1_q, act_n_s2_q;
    logic hb_s1_q, hb_s2_q, hb_prev_q;
    logic flt_n_s1_q, flt_n_s2_q;
    logic [1:0] gear_s1_q, gear_s2_q;
    logic fba_s1_q, fba_s2_q;
    logic fbb_s1_q, fbb_s2_q;

    logic [15:0] hb_wd_q;
    logic        hb_timeout_q;
    logic  [4:0] disc_cnt_q;
    logic        ec3_act_hi_q;
    logic        ec3_act_lo_n_q;
    logic        ec3_crit_q;
    logic        adapt_frz_q;
    logic        link_ok_q;
    logic [11:0] diag_period_cnt_q;
    logic  [2:0] diag_dark_cnt_q;

    wire slow_req_w = orbital_50m_derate_i || (gear_s2_q != 2'b00);
    assign spi_6p25m_active_o = (state_q == ST_IDLE) ? slow_req_w : slow_spi_q;
    assign spi_busy_o         = (state_q != ST_IDLE);

    wire [2:0] half_sub_w = slow_spi_q ? 3'd3 : 3'd1;
    wire [2:0] full_sub_w = slow_spi_q ? 3'd7 : 3'd3;

    // EC4-REQ-01: Bit-exact saturating >> 15 UQ1.15 ceiling quantizer
    wire [31:0] raw_rcf_q30_w = {rx_sh_q[30:0], falcon_dbg_miso_i};
    wire [15:0] fl_rcf_q15_w  = (raw_rcf_q30_w >= 32'h4000_0000)
                              ? 16'h7FFF
                              : {1'b0, raw_rcf_q30_w[29:15]};
    wire [30:0] one_minus_rcf_q30_w = (raw_rcf_q30_w >= 32'h4000_0000)
                                    ? 31'd0
                                    : (31'h4000_0000 - raw_rcf_q30_w[30:0]);
    wire [15:0] cl_de_base_w  = (one_minus_rcf_q30_w >= 31'h3FFF_8000)
                              ? 16'h7FFF
                              : ({1'b0, one_minus_rcf_q30_w[29:15]} + {15'd0, (|one_minus_rcf_q30_w[14:0])});
    wire [15:0] merged_de_w   = (cl_de_base_w > host_delta_e_hint_q15_i)
                              ? cl_de_base_w
                              : host_delta_e_hint_q15_i;

    wire stat_ok_w = (!spi_master_en_i) || (
        verdict_valid_o &&
        latched_status0_o[16] &&
        latched_status0_o[17] &&
        latched_status0_o[18] &&
        latched_status0_o[20] &&
        (!latched_status0_o[21]) &&
        (!latched_status0_o[22]) &&
        (!latched_status0_o[23]) &&
        (!latched_status0_o[25])
    );

    wire falcon_diff_ok_w = act_p_s2_q && (!act_n_s2_q);
    wire thermal_lock_w   = (gear_s2_q == 2'b11);

    assign fault_mask_o = {
        (sto_discrepancy_fault_o || sto_stuck_high_lockout_o || ss1_ramp_sto_cut_i),
        hb_timeout_q,
        thermal_lock_w,
        (!flt_n_s2_q),
        (!falcon_diff_ok_w),
        (!stat_ok_w),
        (!ext_veto_ni),
        (!pll_locked_i)
    };

    assign falcon_link_healthy_o = (fault_mask_o == 8'h00);

    // Channel A: Positive-Logic STO Path
    assign sto_ch_a_highside_en_o = pll_locked_i
                                 && ext_veto_ni
                                 && act_p_s2_q
                                 && ec3_sto_release_ni
                                 && ec3_act_hi_q
                                 && (!adapt_frz_q)
                                 && (!sto_discrepancy_fault_o)
                                 && (!sto_diag_pulse_active_o)
                                 && (!sto_stuck_high_lockout_o)
                                 && (!ss1_ramp_sto_cut_i);

    // Channel B: Diverse De-Morgan Inverted Sub-Module (keep_hierarchy / dont_touch)
    wire chb_fault_n_w  = pll_locked_i && ext_veto_ni && link_ok_q && (!ss1_ramp_sto_cut_i);
    wire chb_kelvin_n_w = act_n_s2_q || (!act_p_s2_q);
    wire chb_unlock_n_w = !(ec3_act_lo_n_q && ec3_crit_q && ec3_sto_release_ni && (!adapt_frz_q));

    sto_ch_b_demorgan_ec4 u_sto_ch_b (
        .clk_100m          (clk_100m),
        .rst_n             (rst_n),
        .fault_any_n_i     (chb_fault_n_w),
        .kelvin_ok_n_i     (chb_kelvin_n_w),
        .unlock_n_i        (chb_unlock_n_w),
        .diag_dark_pulse_i (sto_diag_pulse_active_o),
        .stuck_high_lock_i (sto_stuck_high_lockout_o || sto_discrepancy_fault_o),
        .sto_ch_b_en_o     (sto_ch_b_lowside_en_o)
    );

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            act_p_s1_q                    <= 1'b0;
            act_p_s2_q                    <= 1'b0;
            act_n_s1_q                    <= 1'b1;
            act_n_s2_q                    <= 1'b1;
            hb_s1_q                       <= 1'b0;
            hb_s2_q                       <= 1'b0;
            hb_prev_q                     <= 1'b0;
            flt_n_s1_q                    <= 1'b1;
            flt_n_s2_q                    <= 1'b1;
            gear_s1_q                     <= 2'b00;
            gear_s2_q                     <= 2'b00;
            fba_s1_q                      <= 1'b0;
            fba_s2_q                      <= 1'b0;
            fbb_s1_q                      <= 1'b0;
            fbb_s2_q                      <= 1'b0;
            hb_wd_q                       <= 16'd0;
            hb_timeout_q                  <= 1'b0;
            disc_cnt_q                    <= 5'd0;
            sto_discrepancy_fault_o       <= 1'b0;
            sto_diag_pulse_active_o       <= 1'b0;
            sto_stuck_high_lockout_o      <= 1'b0;
            sto_diag_pass_cnt_o           <= 8'd0;
            diag_period_cnt_q             <= 12'd0;
            diag_dark_cnt_q               <= 3'd0;
            kelvin_transient_dip_sticky_o <= 1'b0;
            ec3_act_hi_q                  <= 1'b0;
            ec3_act_lo_n_q                <= 1'b0;
            ec3_crit_q                    <= 1'b0;
            adapt_frz_q                   <= 1'b0;
            link_ok_q                     <= 1'b0;
            state_q                       <= ST_IDLE;
            slow_spi_q                    <= 1'b0;
            sub_q                         <= 3'd0;
            bit_q                         <= 6'd0;
            tx_sh_q                       <= 39'd0;
            rx_sh_q                       <= 31'd0;
            gap_q                         <= 4'd0;
            falcon_dbg_cs_no              <= 1'b1;
            falcon_dbg_sck_o              <= 1'b0;
            falcon_dbg_mosi_o             <= 1'b0;
            verdict_valid_o               <= 1'b0;
            latched_status0_o             <= 32'd0;
            latched_rcf_q30_o             <= 32'd0;
            quant_rcf_q15_o               <= 16'h7D00;
            quant_delta_e_q15_o           <= 16'h0100;
        end else begin
            act_p_s1_q     <= falcon_act_en_p_i;
            act_p_s2_q     <= act_p_s1_q;
            act_n_s1_q     <= falcon_act_en_n_i;
            act_n_s2_q     <= act_n_s1_q;
            hb_s1_q        <= falcon_tai_heartbeat_i;
            hb_s2_q        <= hb_s1_q;
            hb_prev_q      <= hb_s2_q;
            flt_n_s1_q     <= falcon_fault_ni;
            flt_n_s2_q     <= flt_n_s1_q;
            gear_s1_q      <= falcon_gear_stat_i;
            gear_s2_q      <= gear_s1_q;
            fba_s1_q       <= sto_fb_a_i;
            fba_s2_q       <= fba_s1_q;
            fbb_s1_q       <= sto_fb_b_i;
            fbb_s2_q       <= fbb_s1_q;
            ec3_act_hi_q   <= ec3_act_en_i[1];
            ec3_act_lo_n_q <= (!ec3_act_en_i[0]);
            ec3_crit_q     <= ec3_critical_unlock_i;
            adapt_frz_q    <= adapt_act_freeze_i;
            link_ok_q      <= falcon_link_healthy_o;

            if (!spi_master_en_i) begin
                hb_wd_q      <= 16'd0;
                hb_timeout_q <= 1'b0;
            end else if (hb_s2_q ^ hb_prev_q) begin
                hb_wd_q      <= 16'd0;
                hb_timeout_q <= 1'b0;
            end else if (hb_wd_q >= HB_WATCHDOG_MAX) begin
                hb_timeout_q <= 1'b1;
            end else begin
                hb_wd_q <= hb_wd_q + 16'd1;
            end

            if (!falcon_diff_ok_w) begin
                kelvin_transient_dip_sticky_o <= 1'b1;
            end else if (calm_clear_kelvin_dip_i) begin
                kelvin_transient_dip_sticky_o <= 1'b0;
            end

            if (act_p_s2_q == act_n_s2_q) begin
                if (disc_cnt_q == 5'd15) begin
                    sto_discrepancy_fault_o <= 1'b1;
                end else begin
                    disc_cnt_q <= disc_cnt_q + 5'd1;
                end
            end else begin
                disc_cnt_q <= 5'd0;
                if (calm_clear_kelvin_dip_i) begin
                    sto_discrepancy_fault_o <= 1'b0;
                end
            end

            // EC4-REQ-04: STO_DIAG_PULSE Dark Test Pulse & Stuck-High Feedback Monitor
            if (calm_clear_kelvin_dip_i && (!fba_s2_q) && (!fbb_s2_q)) begin
                sto_stuck_high_lockout_o <= 1'b0;
            end

            if (sto_diag_pulse_active_o) begin
                if (diag_dark_cnt_q >= 3'd3) begin
                    if (fba_s2_q || fbb_s2_q) begin
                        sto_stuck_high_lockout_o <= 1'b1;
                    end
                end
                if (diag_dark_cnt_q == 3'd5) begin
                    sto_diag_pulse_active_o <= 1'b0;
                    diag_dark_cnt_q         <= 3'd0;
                    if ((!fba_s2_q) && (!fbb_s2_q) && (!sto_stuck_high_lockout_o)) begin
                        sto_diag_pass_cnt_o <= sto_diag_pass_cnt_o + 8'd1;
                    end
                end else begin
                    diag_dark_cnt_q <= diag_dark_cnt_q + 3'd1;
                end
            end else if (diag_pulse_trig_i || (diag_auto_en_i && (diag_period_cnt_q == 12'd2047))) begin
                sto_diag_pulse_active_o <= 1'b1;
                diag_dark_cnt_q         <= 3'd0;
                diag_period_cnt_q       <= 12'd0;
            end else if (diag_auto_en_i) begin
                diag_period_cnt_q <= diag_period_cnt_q + 12'd1;
            end

            case (state_q)
                ST_IDLE: begin
                    falcon_dbg_cs_no  <= 1'b1;
                    falcon_dbg_sck_o  <= 1'b0;
                    falcon_dbg_mosi_o <= 1'b0;
                    if (spi_master_en_i && (auto_poll_en_i || poll_trig_i)) begin
                        slow_spi_q        <= slow_req_w;
                        falcon_dbg_cs_no  <= 1'b0;
                        falcon_dbg_mosi_o <= 1'b0;
                        tx_sh_q           <= {7'h10, 32'd0};
                        rx_sh_q           <= 31'd0;
                        bit_q             <= 6'd0;
                        sub_q             <= 3'd0;
                        state_q           <= ST_F_STAT;
                    end
                end

                ST_F_STAT: begin
                    if (sub_q == half_sub_w) begin
                        falcon_dbg_sck_o <= 1'b1;
                        if (bit_q >= 6'd8) begin
                            rx_sh_q <= {rx_sh_q[29:0], falcon_dbg_miso_i};
                        end
                        if (bit_q == 6'd39) begin
                            latched_status0_o <= {rx_sh_q[30:0], falcon_dbg_miso_i};
                        end
                        sub_q <= sub_q + 3'd1;
                    end else if (sub_q == full_sub_w) begin
                        falcon_dbg_sck_o <= 1'b0;
                        sub_q            <= 3'd0;
                        if (bit_q == 6'd39) begin
                            falcon_dbg_cs_no <= 1'b1;
                            gap_q            <= slow_spi_q ? 4'd7 : 4'd3;
                            state_q          <= ST_F_GAP;
                        end else begin
                            falcon_dbg_mosi_o <= tx_sh_q[38];
                            tx_sh_q           <= {tx_sh_q[37:0], 1'b0};
                            bit_q             <= bit_q + 6'd1;
                        end
                    end else begin
                        sub_q <= sub_q + 3'd1;
                    end
                end

                ST_F_GAP: begin
                    if (gap_q == 4'd0) begin
                        falcon_dbg_cs_no  <= 1'b0;
                        falcon_dbg_mosi_o <= 1'b0;
                        tx_sh_q           <= {7'h11, 32'd0};
                        rx_sh_q           <= 31'd0;
                        bit_q             <= 6'd0;
                        sub_q             <= 3'd0;
                        state_q           <= ST_F_RCF;
                    end else begin
                        gap_q <= gap_q - 4'd1;
                    end
                end

                ST_F_RCF: begin
                    if (sub_q == half_sub_w) begin
                        falcon_dbg_sck_o <= 1'b1;
                        if (bit_q >= 6'd8) begin
                            rx_sh_q <= {rx_sh_q[29:0], falcon_dbg_miso_i};
                        end
                        if (bit_q == 6'd39) begin
                            latched_rcf_q30_o   <= raw_rcf_q30_w;
                            quant_rcf_q15_o     <= fl_rcf_q15_w;
                            quant_delta_e_q15_o <= merged_de_w;
                            verdict_valid_o     <= 1'b1;
                        end
                        sub_q <= sub_q + 3'd1;
                    end else if (sub_q == full_sub_w) begin
                        falcon_dbg_sck_o <= 1'b0;
                        sub_q            <= 3'd0;
                        if (bit_q == 6'd39) begin
                            falcon_dbg_cs_no <= 1'b1;
                            gap_q            <= slow_spi_q ? 4'd7 : 4'd3;
                            state_q          <= ST_F_END;
                        end else begin
                            falcon_dbg_mosi_o <= tx_sh_q[38];
                            tx_sh_q           <= {tx_sh_q[37:0], 1'b0};
                            bit_q             <= bit_q + 6'd1;
                        end
                    end else begin
                        sub_q <= sub_q + 3'd1;
                    end
                end

                ST_F_END: begin
                    if (gap_q == 4'd0) begin
                        state_q <= ST_IDLE;
                    end else begin
                        gap_q <= gap_q - 4'd1;
                    end
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
