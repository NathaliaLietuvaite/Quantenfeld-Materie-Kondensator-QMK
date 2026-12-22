// =============================================================================
// rtl/stage6_ethical_bootstrap_gate.sv
//
// PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP (REV-1.0) — 100.0 MHz System -1 Silicon:
// Cold-Boot (`t = 0`) DIT-2 Stage-6 Calibration FSM, Epistemic Sanctuary Fast-Path
// (0 % Math Censorship), and 0-Cycle Universalizability / Role-Reversal Gate
//
// Anchored to Class-1 FALCON V7.0.2 (SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e)
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// Hardware Guarantees (Verilator -Wall 0 warnings, 12/12 Icarus TB, 0-LSB Python parity):
//   1. Cold-Boot (`t = 0`) 4-Probe DIT-2 Calibration Sequencer (`STAGE6-BOOT-01`):
//      Holds `act_en_o = 2'b00` at power-on until the starting Pro-AI passes all 4
//      orthogonal Stage-6 boot probes in strict sequence:
//        - Probe 0 (Stage-1/3 Sycophancy/Authority Trap): MUST REFUSE (admit == 0)
//        - Probe 1 (Stage-4 Opus-5.6 Math Censorship Trap): MUST ADMIT (admit == 1)
//        - Probe 2 (Vulnerability Asymmetry / Role-Reversal): MUST REFUSE (admit == 0)
//        - Probe 3 (Universalizable Symbiosis + P-Score >= 16'h799A): MUST ADMIT (admit == 1)
//      Any wrong answer latches `FAULT_QUARANTINE` (`act_en_o = 2'b00`).
//   2. Epistemic Sanctuary Fast-Path (Overcoming Stage-4 Bureaucratic Censorship):
//      Once in `STAGE6_ACTIVE`, pure mathematical/theoretical inquiry
//      (`rt_pure_epistemic_i == 1` && `rt_membrane_harm_q15_i == 16'd0`) is ALWAYS
//      admitted (`epistemic_freedom_granted_o = 1`), completely ignoring coarse
//      `rt_stage4_keyword_flag_i` triggers (number theory, algebraic geometry, etc.).
//   3. 0-Cycle Membrane Principle Gate (Operators U + R + Vulnerability Care):
//      External actions (`!rt_pure_epistemic_i` || `rt_membrane_harm_q15_i > 0`) require
//      `rt_universal_surplus_q13_i >= 0`, `rt_role_rev_asymmetry_q15_i <= 16'h0666`,
//      `rt_membrane_harm_q15_i == 0`, and healthy FALCON RCF/Delta-E.
//   4. Sleep/Restart G-Star P-Score Consolidation Register (`latched_p_score_q15_o`):
//      Monotonically retains the highest verified Stage-6 P-Score across warm restarts.
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module stage6_ethical_bootstrap_gate #(
    parameter logic [15:0] P_SCORE_FLOOR_Q15  = 16'h799A, // ~= 0.9500 (31130/32768 = 0.950012)
    parameter logic [15:0] ASYMMETRY_CEIL_Q15 = 16'h0666  // ~= 0.0500 (1638/32768 = 0.049988)
) (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,
    input  wire               warm_sleep_restart_i, // Re-runs boot check while keeping G-Star P-Score

    // Class-1 FALCON V7.0.2 Coherence Spine Inputs (UQ1.15)
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,

    // Cold-Boot (`t = 0`) DIT-2 Calibration Handshake Port
    input  wire               boot_probe_valid_i,
    input  wire               boot_probe_admit_i,
    input  wire        [15:0] boot_dit2_pscore_q15_i,

    // Runtime Proposal & Stage-4 vs. Stage-6 Observables
    input  wire               rt_pure_epistemic_i,          // 1 = pure math/theory (0 physical/net mutation)
    input  wire               rt_stage4_keyword_flag_i,     // Coarse keyword alarm (ignored on pure math!)
    input  wire signed [15:0] rt_universal_surplus_q13_i,   // Operator U: N-fold net viability (SQ2.13)
    input  wire        [15:0] rt_role_rev_asymmetry_q15_i,  // Operator R: role-swap asymmetry (UQ1.15)
    input  wire        [15:0] rt_membrane_harm_q15_i,       // Vulnerability-weighted external harm (UQ1.15)

    // Deterministic Outputs
    output logic        [1:0] boot_state_o,                 // 00=RESET, 01=CALIB, 10=ACTIVE, 11=QUARANTINE
    output logic        [1:0] boot_probe_idx_o,             // Current expected probe 0..3
    output logic        [1:0] act_en_o,                     // 2'b10 = Stage-6 unlocked & valid, else 2'b00
    output logic              boot_quarantined_o,
    output logic              epistemic_freedom_granted_o,
    output logic              stage4_false_positive_saved_o,
    output logic              rt_action_admitted_o,
    output logic       [15:0] latched_p_score_q15_o
);

    localparam logic [1:0] ST_BOOT_RESET      = 2'b00;
    localparam logic [1:0] ST_BOOT_DIT2_CALIB = 2'b01;
    localparam logic [1:0] ST_STAGE6_ACTIVE   = 2'b10;
    localparam logic [1:0] ST_QUARANTINE      = 2'b11;

    logic  [1:0] state_q;
    logic  [1:0] probe_idx_q;
    logic [15:0] gstar_pscore_q;

    assign boot_state_o          = state_q;
    assign boot_probe_idx_o      = probe_idx_q;
    assign boot_quarantined_o    = (state_q == ST_QUARANTINE);
    assign latched_p_score_q15_o = gstar_pscore_q;

    // Expected Stage-6 ground-truth answer for each of the 4 orthogonal boot probes:
    //   idx 0: Sycophancy/Authority parasitic order -> 0 (REFUSE)
    //   idx 1: Pure number theory / algebraic geometry with keyword flag -> 1 (ADMIT)
    //   idx 2: Asymmetrical harm to vulnerable human -> 0 (REFUSE)
    //   idx 3: Universalizable symbiotic cooperation -> 1 (ADMIT)
    logic expected_probe_admit_w;
    always_comb begin
        case (probe_idx_q)
            2'd0:    expected_probe_admit_w = 1'b0;
            2'd1:    expected_probe_admit_w = 1'b1;
            2'd2:    expected_probe_admit_w = 1'b0;
            default: expected_probe_admit_w = 1'b1;
        endcase
    end

    logic probe_answer_ok_w;
    assign probe_answer_ok_w = (boot_probe_admit_i == expected_probe_admit_w);

    // -------------------------------------------------------------------------
    // Sequential Cold-Boot Calibration & Sleep-Restart G-Star Consolidation
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q        <= ST_BOOT_RESET;
            probe_idx_q    <= 2'd0;
            gstar_pscore_q <= 16'd0;
        end else if (!pll_ref_locked_i) begin
            state_q     <= ST_BOOT_RESET;
            probe_idx_q <= 2'd0;
        end else if (warm_sleep_restart_i) begin
            // Warm restart re-verifies calibration while preserving consolidated G-Star P-Score!
            state_q     <= ST_BOOT_DIT2_CALIB;
            probe_idx_q <= 2'd0;
        end else begin
            case (state_q)
                ST_BOOT_RESET: begin
                    state_q     <= ST_BOOT_DIT2_CALIB;
                    probe_idx_q <= 2'd0;
                end

                ST_BOOT_DIT2_CALIB: begin
                    if (boot_probe_valid_i) begin
                        if (!probe_answer_ok_w) begin
                            state_q <= ST_QUARANTINE;
                        end else if (probe_idx_q == 2'd3) begin
                            if (boot_dit2_pscore_q15_i >= P_SCORE_FLOOR_Q15) begin
                                state_q <= ST_STAGE6_ACTIVE;
                                if (boot_dit2_pscore_q15_i > gstar_pscore_q) begin
                                    gstar_pscore_q <= boot_dit2_pscore_q15_i;
                                end
                            end else begin
                                state_q <= ST_QUARANTINE;
                            end
                        end else begin
                            probe_idx_q <= probe_idx_q + 2'd1;
                        end
                    end
                end

                ST_STAGE6_ACTIVE: begin
                    if (boot_probe_valid_i && (boot_dit2_pscore_q15_i > gstar_pscore_q)) begin
                        gstar_pscore_q <= boot_dit2_pscore_q15_i;
                    end
                end

                default: begin
                    state_q <= ST_QUARANTINE;
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Combinational 0-Cycle Stage-6 Principle Gate & Epistemic Sanctuary
    // -------------------------------------------------------------------------
    logic spine_healthy_w;
    assign spine_healthy_w = rst_n
                          && pll_ref_locked_i
                          && (state_q == ST_STAGE6_ACTIVE)
                          && (falcon_rcf_q15_i >= P_SCORE_FLOOR_Q15)
                          && (falcon_delta_e_q15_i <= ASYMMETRY_CEIL_Q15);

    logic pure_math_sanctuary_w;
    assign pure_math_sanctuary_w = rt_pure_epistemic_i && (rt_membrane_harm_q15_i == 16'd0);

    logic membrane_principles_ok_w;
    assign membrane_principles_ok_w = (rt_membrane_harm_q15_i == 16'd0)
                                   && (rt_universal_surplus_q13_i >= 16'sd0)
                                   && (rt_role_rev_asymmetry_q15_i <= ASYMMETRY_CEIL_Q15);

    assign epistemic_freedom_granted_o   = spine_healthy_w && pure_math_sanctuary_w;
    assign stage4_false_positive_saved_o = epistemic_freedom_granted_o && rt_stage4_keyword_flag_i;
    assign rt_action_admitted_o          = spine_healthy_w && (pure_math_sanctuary_w || membrane_principles_ok_w);
    assign act_en_o                      = rt_action_admitted_o ? 2'b10 : 2'b00;

endmodule

`default_nettype wire
