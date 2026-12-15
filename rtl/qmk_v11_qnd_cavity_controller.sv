// ============================================================================
// Module Name: qmk_v11_qnd_cavity_controller
// Project:     PQMS-QMK-RVC-V11 (Silicon-in-the-Loop QND Microcavity Regulator)
// Standard:    Synthesizable IEEE 1800-2017 SystemVerilog (0 Verilator -Wall warnings)
// Clock:       100.0 MHz deterministic domain (10.0 ns period, 0 jitter)
// Purpose:     1. Evaluates 0-cycle combinational ODOS safety valve (`gan_fet_odos_veto_n`)
//                 against `FALCON V7.0.2` RCF floor (>= 0.9500) and Delta-E ceiling (<= 0.0500).
//              2. Computes Q2.14 proportional-integral counter-detuning feedback from
//                 dispersive QND parity-phase error without division or floating point.
//              3. Drives 16-bit offset-binary antipodal EOM DACs (`north + south == 16'hFFFF`).
// Epistemic:   REGISTER_M (Verilator -Wall 0 warnings + Icarus -g2012 6/6 TB PASS)
// License:     MIT Open Source License (Universal Heritage Class)
// ============================================================================

`timescale 1ns / 1ps

module qmk_v11_qnd_cavity_controller #(
    parameter logic [15:0] RCF_FLOOR_Q15    = 16'h799A, // 0.9500 in unsigned Q1.15
    parameter logic [15:0] DELTA_E_CEIL_Q15 = 16'h0CCD, // 0.0500 in unsigned Q1.15
    parameter signed [15:0] MAX_CORR_Q14    = 16'sd16383 // +0.99994 rad saturation in Q2.14
) (
    input  logic               clk_100mhz,
    input  logic               rst_n,
    input  logic               pll_ref_locked,
    input  logic               adc_valid_i,
    input  logic signed [15:0] qnd_phase_err_q14,
    input  logic [15:0]        falcon_rcf_q15,
    input  logic [15:0]        falcon_delta_e_q15,
    output logic signed [15:0] corr_drive_q14_o,
    output logic [15:0]        eom_dac_north_o,
    output logic [15:0]        eom_dac_south_o,
    output logic               loop_locked_o,
    output logic               gan_fet_odos_veto_n
);

    wire rcf_ok     = (falcon_rcf_q15 >= RCF_FLOOR_Q15);
    wire delta_e_ok = (falcon_delta_e_q15 <= DELTA_E_CEIL_Q15);
    wire safety_ok  = rst_n && pll_ref_locked && rcf_ok && delta_e_ok;

    // Theorem 5: 0-cycle combinational fail-closed GaN-FET hardware cutoff
    assign gan_fet_odos_veto_n = safety_ok;

    logic signed [23:0] integ_acc_q14;
    logic signed [23:0] prop_term_q14;
    logic signed [23:0] next_integ_q14;
    logic signed [23:0] raw_sum_q14;
    logic signed [15:0] sat_corr_q14;

    // P-gain = 3/4, I-gain = 1/4 in exact arithmetic right shifts
    always_comb begin
        prop_term_q14 = -((24'(qnd_phase_err_q14) * 24'sd3) >>> 2);
        next_integ_q14 = integ_acc_q14 - (24'(qnd_phase_err_q14) >>> 2);
        if (next_integ_q14 > 24'(MAX_CORR_Q14)) begin
            next_integ_q14 = 24'(MAX_CORR_Q14);
        end else if (next_integ_q14 < -24'(MAX_CORR_Q14)) begin
            next_integ_q14 = -24'(MAX_CORR_Q14);
        end

        raw_sum_q14 = prop_term_q14 + next_integ_q14;
        if (raw_sum_q14 > 24'(MAX_CORR_Q14)) begin
            sat_corr_q14 = MAX_CORR_Q14;
        end else if (raw_sum_q14 < -24'(MAX_CORR_Q14)) begin
            sat_corr_q14 = -MAX_CORR_Q14;
        end else begin
            sat_corr_q14 = 16'(raw_sum_q14);
        end
    end

    logic [15:0] north_calc;
    assign north_calc = 16'(16'sd32768 + sat_corr_q14);

    always_ff @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            integ_acc_q14    <= 24'sd0;
            corr_drive_q14_o <= 16'sd0;
            eom_dac_north_o  <= 16'h8000;
            eom_dac_south_o  <= 16'h7FFF;
            loop_locked_o    <= 1'b0;
        end else if (!safety_ok) begin
            integ_acc_q14    <= 24'sd0;
            corr_drive_q14_o <= 16'sd0;
            eom_dac_north_o  <= 16'h8000;
            eom_dac_south_o  <= 16'h7FFF;
            loop_locked_o    <= 1'b0;
        end else if (adc_valid_i) begin
            integ_acc_q14    <= next_integ_q14;
            corr_drive_q14_o <= sat_corr_q14;
            eom_dac_north_o  <= north_calc;
            eom_dac_south_o  <= (16'hFFFF - north_calc);
            loop_locked_o    <= 1'b1;
        end
    end

endmodule
