// =============================================================================
// rtl/soc_ec4/rosc_anti_freeze_watchdog_ec4.sv
// Gate 40 — Chip EC4: ROSC-ANTI-FREEZE-02 with 2-FF CDC (Q5 / P2-1)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module rosc_anti_freeze_watchdog_ec4 #(
    parameter logic [23:0] DEFAULT_FREEZE_WINDOW_EDGES = 24'd500000
) (
    input  wire        clk_100m,
    input  wire        rst_n,

    input  wire        watchdog_en_i,
    input  wire        ext_sec_tick_i,
    input  wire        cfg_window_we_i,
    input  wire [23:0] cfg_window_edges_i,
    input  wire        tamper_ack_clear_i,
    input  wire        sim_rosc_step_i,

    output wire        rosc_sync_bit_o,
    output logic       tai_freeze_tamper_sticky_o,
    output logic       zeroize_trigger_pulse_o,
    output logic [23:0] rosc_edge_cnt_o,
    output logic  [7:0] zeroize_event_cnt_o
);

    logic sim_tog_q;
    wire  rosc_raw_w;

    ec4_rosc_ring5_cell u_rosc_ring (
        .en_i             (watchdog_en_i),
        .sim_osc_toggle_i (sim_tog_q),
        .rosc_raw_o       (rosc_raw_w)
    );

    // 2-FF CDC Synchronizer (Q5 mandate)
    (* ASYNC_REG = "TRUE" *) logic rosc_cdc_s1_q, rosc_cdc_s2_q, rosc_cdc_prev_q;
    assign rosc_sync_bit_o = rosc_cdc_s2_q;

    wire rosc_edge_w = (rosc_cdc_s2_q ^ rosc_cdc_prev_q) || (watchdog_en_i && sim_rosc_step_i);
    logic [23:0] window_limit_q;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            sim_tog_q                  <= 1'b0;
            rosc_cdc_s1_q              <= 1'b0;
            rosc_cdc_s2_q              <= 1'b0;
            rosc_cdc_prev_q            <= 1'b0;
            window_limit_q             <= DEFAULT_FREEZE_WINDOW_EDGES;
            rosc_edge_cnt_o            <= 24'd0;
            tai_freeze_tamper_sticky_o <= 1'b0;
            zeroize_trigger_pulse_o    <= 1'b0;
            zeroize_event_cnt_o        <= 8'd0;
        end else begin
            sim_tog_q       <= ~sim_tog_q;
            rosc_cdc_s1_q   <= rosc_raw_w;
            rosc_cdc_s2_q   <= rosc_cdc_s1_q;
            rosc_cdc_prev_q <= rosc_cdc_s2_q;

            zeroize_trigger_pulse_o <= 1'b0;

            if (cfg_window_we_i && (cfg_window_edges_i >= 24'd16)) begin
                window_limit_q <= cfg_window_edges_i;
            end

            if (tamper_ack_clear_i) begin
                tai_freeze_tamper_sticky_o <= 1'b0;
                rosc_edge_cnt_o            <= 24'd0;
            end else if (ext_sec_tick_i) begin
                rosc_edge_cnt_o <= 24'd0;
            end else if (watchdog_en_i && rosc_edge_w) begin
                if (rosc_edge_cnt_o + 24'd1 >= window_limit_q) begin
                    rosc_edge_cnt_o <= 24'd0;
                    if (!tai_freeze_tamper_sticky_o) begin
                        tai_freeze_tamper_sticky_o <= 1'b1;
                        zeroize_trigger_pulse_o    <= 1'b1;
                        zeroize_event_cnt_o        <= zeroize_event_cnt_o + 8'd1;
                    end
                end else begin
                    rosc_edge_cnt_o <= rosc_edge_cnt_o + 24'd1;
                end
            end
        end
    end

endmodule

`default_nettype wire
