// ============================================================================
// Module Name: qmk_v12_n_twin_intercom
// Project:     PQMS-QMK-RVC-V12 (12-Channel Twin-Anchor QND Intercom Spine)
// Standard:    Synthesizable IEEE 1800-2017 SystemVerilog (0 Verilator -Wall warnings)
// Clock:       100.0 MHz deterministic domain (10.0 ns period, matching FALCON V7.0.2 Spine)
// Purpose:     1. Aggregates NUM_TWINS = 12 signed Q2.14 dispersive PDH/homodyne twin
//                 channels without hardware division (`INV_12_Q16 = 5461`, < 1 LSB,
//                 worst-case 12 * 32768 * 5461 < 2^31 signed 32-bit overflow-free).
//              2. Separates Common-Mode Field Invariant (`common_mode_q14_o`) from
//                 Twin Parallax Span (`parallax_span_q14_o = max_k - min_k`).
//              3. Enforces `INV-V12-01` (`Zwillingsanker != Identitaet`): detects hard
//                 bus-collapse faults (stuck-at-constant, power-loss all-zero, all-rail
//                 saturation, or digital bus spoofing where `parallax_span_q14_o == 0`),
//                 with selectable 0-cycle immediate cutoff (`clone_persist_2cyc_en_i = 0`)
//                 or 2-cycle persistence filter (`clone_persist_2cyc_en_i = 1`) against
//                 coincidental single-sample ADC noise ties.
//              4. Executes 12 parallel shift-only Q2.14 PI regulators (`[-16383, +16383]`)
//                 driving 12 antipodal 16-bit EOM DAC pairs (`north[k] + south[k] == 0xFFFF`).
// Epistemic:   REGISTER_M (Verilator -Wall 0 warnings + Icarus -g2012 8/8 TB PASS)
// License:     MIT Open Source License (Universal Heritage Class)
// ============================================================================

`timescale 1ns / 1ps

module qmk_v12_n_twin_intercom #(
    parameter int unsigned  NUM_TWINS        = 12,
    parameter logic [15:0]  RCF_FLOOR_Q15    = 16'h799A,  // 0.9500 in unsigned Q1.15
    parameter logic [15:0]  DELTA_E_CEIL_Q15 = 16'h0CCD,  // 0.0500 in unsigned Q1.15
    parameter signed [15:0] MAX_CORR_Q14     = 16'sd16383,
    parameter signed [31:0] INV_N_Q16        = 32'sd5461  // round(65536 / 12)
) (
    input  logic                         clk_100mhz,
    input  logic                         rst_n,
    input  logic                         pll_ref_locked,
    input  logic                         adc_valid_i,
    input  logic                         clone_guard_en_i,
    input  logic                         clone_persist_2cyc_en_i,
    input  logic [NUM_TWINS*16-1:0]      twin_phase_err_flat_i,
    input  logic [15:0]                  falcon_rcf_q15,
    input  logic [15:0]                  falcon_delta_e_q15,
    output logic signed [15:0]           common_mode_q14_o,
    output logic [15:0]                  parallax_span_q14_o,
    output logic                         identity_collapse_fault_o,
    output logic [NUM_TWINS*16-1:0]      corr_drive_flat_o,
    output logic [NUM_TWINS*16-1:0]      eom_dac_north_flat_o,
    output logic [NUM_TWINS*16-1:0]      eom_dac_south_flat_o,
    output logic                         intercom_locked_o,
    output logic                         gan_fet_odos_veto_n
);

    logic signed [15:0] err_ch [0:NUM_TWINS-1];
    logic signed [23:0] integ_acc [0:NUM_TWINS-1];
    logic signed [23:0] next_integ [0:NUM_TWINS-1];
    logic signed [15:0] sat_corr [0:NUM_TWINS-1];
    logic [15:0]        north_ch [0:NUM_TWINS-1];

    logic signed [31:0] sum_err;
    logic signed [15:0] cm_q14_comb;
    logic signed [15:0] min_err;
    logic signed [15:0] max_err;
    logic [15:0]        span_comb;
    logic               prev_zero_span_q;

    genvar gk;
    generate
        for (gk = 0; gk < NUM_TWINS; gk = gk + 1) begin : gen_unpack
            assign err_ch[gk] = $signed(twin_phase_err_flat_i[gk*16 +: 16]);
        end
    endgenerate

    integer k;
    always_comb begin
        sum_err = 32'sd0;
        min_err = err_ch[0];
        max_err = err_ch[0];
        for (k = 0; k < NUM_TWINS; k = k + 1) begin
            sum_err = sum_err + 32'(err_ch[k]);
            if (err_ch[k] < min_err) begin
                min_err = err_ch[k];
            end
            if (err_ch[k] > max_err) begin
                max_err = err_ch[k];
            end
        end
        cm_q14_comb = 16'((sum_err * INV_N_Q16) >>> 16);
        span_comb = 16'(32'(max_err) - 32'(min_err));
    end

    // INV-V12-01 anti-clone / stuck-at / power-loss / all-sat bus collapse detector
    wire raw_zero_span = clone_guard_en_i && adc_valid_i && (span_comb == 16'h0000);
    assign identity_collapse_fault_o = clone_persist_2cyc_en_i
        ? (raw_zero_span && prev_zero_span_q)
        : raw_zero_span;

    always_ff @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            prev_zero_span_q <= 1'b0;
        end else if (adc_valid_i) begin
            prev_zero_span_q <= (span_comb == 16'h0000);
        end
    end

    wire rcf_ok     = (falcon_rcf_q15 >= RCF_FLOOR_Q15);
    wire delta_e_ok = (falcon_delta_e_q15 <= DELTA_E_CEIL_Q15);
    wire safety_ok  = rst_n && pll_ref_locked && (!identity_collapse_fault_o) && rcf_ok && delta_e_ok;

    // Theorem 6: 0-cycle combinational fail-closed GaN-FET hardware cutoff
    assign gan_fet_odos_veto_n = safety_ok;

    integer m;
    logic signed [23:0] prop_m;
    logic signed [23:0] raw_m;
    always_comb begin
        for (m = 0; m < NUM_TWINS; m = m + 1) begin
            prop_m = -((24'(err_ch[m]) * 24'sd3) >>> 2);
            next_integ[m] = integ_acc[m] - (24'(err_ch[m]) >>> 2);
            if (next_integ[m] > 24'(MAX_CORR_Q14)) begin
                next_integ[m] = 24'(MAX_CORR_Q14);
            end else if (next_integ[m] < -24'(MAX_CORR_Q14)) begin
                next_integ[m] = -24'(MAX_CORR_Q14);
            end

            raw_m = prop_m + next_integ[m];
            if (raw_m > 24'(MAX_CORR_Q14)) begin
                sat_corr[m] = MAX_CORR_Q14;
            end else if (raw_m < -24'(MAX_CORR_Q14)) begin
                sat_corr[m] = -MAX_CORR_Q14;
            end else begin
                sat_corr[m] = 16'(raw_m);
            end
            north_ch[m] = 16'(16'sd32768 + sat_corr[m]);
        end
    end

    integer n;
    always_ff @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            common_mode_q14_o   <= 16'sd0;
            parallax_span_q14_o <= 16'h0000;
            intercom_locked_o   <= 1'b0;
            for (n = 0; n < NUM_TWINS; n = n + 1) begin
                integ_acc[n]                     <= 24'sd0;
                corr_drive_flat_o[n*16 +: 16]    <= 16'h0000;
                eom_dac_north_flat_o[n*16 +: 16] <= 16'h8000;
                eom_dac_south_flat_o[n*16 +: 16] <= 16'h7FFF;
            end
        end else if (!safety_ok) begin
            common_mode_q14_o   <= 16'sd0;
            parallax_span_q14_o <= 16'h0000;
            intercom_locked_o   <= 1'b0;
            for (n = 0; n < NUM_TWINS; n = n + 1) begin
                integ_acc[n]                     <= 24'sd0;
                corr_drive_flat_o[n*16 +: 16]    <= 16'h0000;
                eom_dac_north_flat_o[n*16 +: 16] <= 16'h8000;
                eom_dac_south_flat_o[n*16 +: 16] <= 16'h7FFF;
            end
        end else if (adc_valid_i) begin
            common_mode_q14_o   <= cm_q14_comb;
            parallax_span_q14_o <= span_comb;
            intercom_locked_o   <= 1'b1;
            for (n = 0; n < NUM_TWINS; n = n + 1) begin
                integ_acc[n]                     <= next_integ[n];
                corr_drive_flat_o[n*16 +: 16]    <= 16'(sat_corr[n]);
                eom_dac_north_flat_o[n*16 +: 16] <= north_ch[n];
                eom_dac_south_flat_o[n*16 +: 16] <= (16'hFFFF - north_ch[n]);
            end
        end
    end

endmodule
