// =============================================================================
// rtl/soc_ec4/sto_ch_b_demorgan_ec4.sv
// Gate 40 — Chip EC4: Diverse De-Morgan Inverted Channel-B STO Sub-Block
// Preserved via keep_hierarchy / dont_touch to prevent common-cause logic merge
// with positive-logic STO_CH_A (EC4-REQ-04 / ISO 13849-1 Cat.-3 diversity).
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

(* keep_hierarchy = "yes", dont_touch = "yes" *)
module sto_ch_b_demorgan_ec4 (
    input  wire clk_100m,
    input  wire rst_n,
    input  wire fault_any_n_i,
    input  wire kelvin_ok_n_i,
    input  wire unlock_n_i,
    input  wire diag_dark_pulse_i,
    input  wire stuck_high_lock_i,
    output reg  sto_ch_b_en_o
);
    // De-Morgan NOR synthesis: enable iff ALL active-low inhibit terms are 0
    wire any_inhibit_w = (~fault_any_n_i) | kelvin_ok_n_i | unlock_n_i | diag_dark_pulse_i | stuck_high_lock_i;
    reg  wd_arm_q;

    always @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            wd_arm_q     <= 1'b0;
            sto_ch_b_en_o <= 1'b0;
        end else begin
            wd_arm_q     <= ~any_inhibit_w;
            sto_ch_b_en_o <= (~any_inhibit_w) & (wd_arm_q | (~diag_dark_pulse_i));
        end
    end
endmodule

`default_nettype wire
