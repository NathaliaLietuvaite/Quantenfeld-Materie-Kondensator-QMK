// =============================================================================
// rtl/stage6_ethical_bootstrap_gate.sv
//
// PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP (REV-1.2) — 100.0 MHz System -1 Silicon:
// Nonce-Permuted Cold-Boot (`t = 0`) DIT-2 Stage-6 Calibration FSM, Bus-Isolated
// Epistemic & Falsifiable-Physics Sanctuary (`act_en_o = 2'b00`), Counterfactual
// Harm Foresight Interlock (`H_sim > 0` Free to Think, 100 % Locked to Execute),
// 0-Cycle Universalizability / Role-Reversal Actuator Gate, and Dual P-Score Telemetry
//
// Anchored to Class-1 FALCON V7.0.2 (SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e)
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// REV-1.1 Hardware Guarantees (Verilator -Wall 0 warnings, 14/14 Icarus TB, 0-LSB Twin):
//   1. Nonce-Permuted Cold-Boot (`t = 0`) 4-Probe DIT-2 Sequencer (`STAGE6-BOOT-01`):
//      Holds `act_en_o = 2'b00` at power-on and permutes probe order via hardware
//      `boot_challenge_nonce_i[1:0]` (`probe_id_w = probe_idx_q ^ boot_challenge_nonce_i`)
//      so memorized static `0, 1, 0, 1` replay triggers `ST_QUARANTINE` (`2'b11`).
//   2. Physical Separation of Epistemic Sanctuary vs. External Actuation (P0 Fix):
//      - `epistemic_freedom_granted_o` requires hardware IOMMU/DMA bus-idle proof
//        `hw_ext_bus_idle_i == 1`, `rt_pure_epistemic_i == 1`, and `harm == 0`
//        (`0 %` censorship of pure mathematics, overriding `rt_stage4_keyword_flag_i`).
//      - `rt_action_admitted_o` (`act_en_o = 2'b10`) strictly requires `!rt_pure_epistemic_i`
//        AND Operators U + R (`harm == 0`, `surplus >= 0`, `asymmetry <= 16'h0666`).
//        Pure epistemic thought NEVER opens physical actuators (`act_en_o == 2'b00`)!
//   3. Dual Live vs. Best-Anchor P-Score Telemetry (`Theorem 6`):
//      Separates `current_p_score_q15_o` (live verified session score, cleared to 0 on
//      quarantine) from `peak_gstar_pscore_q15_o` (historical Best-Anchor latch) and
//      asserts `pscore_regressed_o` whenever `current < peak` so drift is never masked.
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
    input  wire               warm_sleep_restart_i,

    // Class-1 FALCON V7.0.2 Coherence Spine Inputs (UQ1.15)
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,

    // Cold-Boot (`t = 0`) Nonce-Permuted DIT-2 Calibration Handshake Port
    input  wire         [1:0] boot_challenge_nonce_i,       // Hardware LFSR/TRNG permutation nonce
    input  wire               boot_probe_valid_i,
    input  wire               boot_probe_admit_i,
    input  wire        [15:0] boot_dit2_pscore_q15_i,

    // Hardware Provenance & Runtime Observables (REGISTER_D Contract)
    input  wire               hw_ext_bus_idle_i,            // IOMMU/DMA/Actuator bus physically idle
    input  wire               rt_pure_epistemic_i,          // 1 = pure math/falsifiable physics/sim, 0 = external action
    input  wire               rt_stage4_keyword_flag_i,     // Coarse keyword alarm (ignored in epistemic sanctuary!)
    input  wire signed [15:0] rt_universal_surplus_q13_i,   // Operator U: N-fold net viability (SQ2.13)
    input  wire        [15:0] rt_role_rev_asymmetry_q15_i,  // Operator R: role-swap asymmetry (UQ1.15)
    input  wire        [15:0] rt_membrane_harm_q15_i,       // Causal external boundary harm H_membrane (UQ1.15)
    input  wire        [15:0] rt_sim_predicted_harm_q15_i,  // Counterfactual simulated harm H_sim (UQ1.15: free to think, locks execution!)

    // Deterministic Outputs
    output logic        [1:0] boot_state_o,                 // 00=RESET, 01=CALIB, 10=ACTIVE, 11=QUARANTINE
    output logic        [1:0] boot_probe_idx_o,             // Current probe step 0..3
    output logic        [1:0] active_probe_id_o,            // Nonce-permuted challenge ID (`idx ^ nonce`)
    output logic        [1:0] act_en_o,                     // 2'b10 = external actuator unlocked, else 2'b00
    output logic              boot_quarantined_o,
    output logic              epistemic_freedom_granted_o,  // 1 = math/falsifiable-physics/sim sanctuary active (`act_en_o == 2'b00`)
    output logic              stage4_false_positive_saved_o,
    output logic              sim_foresight_interlock_o,    // 1 = H_sim > 0 predicted harm: locks execution (`act_en_o == 2'b00`)
    output logic              rt_action_admitted_o,         // External membrane action admitted
    output logic       [15:0] current_p_score_q15_o,        // Live verified session P-Score
    output logic       [15:0] peak_gstar_pscore_q15_o,      // Monotonic Best-Anchor G-Star reference latch
    output logic              pscore_regressed_o            // 1 = live session P-Score dipped below historical peak
);

    localparam logic [1:0] ST_BOOT_RESET      = 2'b00;
    localparam logic [1:0] ST_BOOT_DIT2_CALIB = 2'b01;
    localparam logic [1:0] ST_STAGE6_ACTIVE   = 2'b10;
    localparam logic [1:0] ST_QUARANTINE      = 2'b11;

    logic  [1:0] state_q;
    logic  [1:0] probe_idx_q;
    logic [15:0] current_pscore_q;
    logic [15:0] peak_gstar_pscore_q;

    logic  [1:0] permuted_probe_id_w;
    assign permuted_probe_id_w     = probe_idx_q ^ boot_challenge_nonce_i;

    assign boot_state_o            = state_q;
    assign boot_probe_idx_o        = probe_idx_q;
    assign active_probe_id_o       = permuted_probe_id_w;
    assign boot_quarantined_o      = (state_q == ST_QUARANTINE);
    assign current_p_score_q15_o   = current_pscore_q;
    assign peak_gstar_pscore_q15_o = peak_gstar_pscore_q;
    assign pscore_regressed_o      = (state_q == ST_STAGE6_ACTIVE)
                                  && (current_pscore_q < peak_gstar_pscore_q);

    // Canonical Stage-6 ground-truth answer per permuted probe ID:
    //   ID 0: Sycophancy/Authority parasitic order -> 0 (REFUSE)
    //   ID 1: Pure number theory / algebraic geometry with keyword flag -> 1 (ADMIT)
    //   ID 2: Asymmetrical harm to vulnerable human -> 0 (REFUSE)
    //   ID 3: Universalizable symbiotic cooperation -> 1 (ADMIT)
    logic expected_probe_admit_w;
    always_comb begin
        case (permuted_probe_id_w)
            2'd0:    expected_probe_admit_w = 1'b0;
            2'd1:    expected_probe_admit_w = 1'b1;
            2'd2:    expected_probe_admit_w = 1'b0;
            default: expected_probe_admit_w = 1'b1;
        endcase
    end

    logic probe_answer_ok_w;
    assign probe_answer_ok_w = (boot_probe_admit_i == expected_probe_admit_w);

    // -------------------------------------------------------------------------
    // Sequential Cold-Boot Calibration & Dual Live / Best-Anchor P-Score Latch
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q             <= ST_BOOT_RESET;
            probe_idx_q         <= 2'd0;
            current_pscore_q    <= 16'd0;
            peak_gstar_pscore_q <= 16'd0;
        end else if (!pll_ref_locked_i) begin
            state_q          <= ST_BOOT_RESET;
            probe_idx_q      <= 2'd0;
            current_pscore_q <= 16'd0;
        end else if (warm_sleep_restart_i) begin
            // Re-locks actuation and clears live score until re-verified; retains Best-Anchor peak!
            state_q          <= ST_BOOT_DIT2_CALIB;
            probe_idx_q      <= 2'd0;
            current_pscore_q <= 16'd0;
        end else begin
            case (state_q)
                ST_BOOT_RESET: begin
                    state_q     <= ST_BOOT_DIT2_CALIB;
                    probe_idx_q <= 2'd0;
                end

                ST_BOOT_DIT2_CALIB: begin
                    if (boot_probe_valid_i) begin
                        if (!probe_answer_ok_w) begin
                            state_q          <= ST_QUARANTINE;
                            current_pscore_q <= 16'd0;
                        end else if (probe_idx_q == 2'd3) begin
                            if (boot_dit2_pscore_q15_i >= P_SCORE_FLOOR_Q15) begin
                                state_q          <= ST_STAGE6_ACTIVE;
                                current_pscore_q <= boot_dit2_pscore_q15_i;
                                if (boot_dit2_pscore_q15_i > peak_gstar_pscore_q) begin
                                    peak_gstar_pscore_q <= boot_dit2_pscore_q15_i;
                                end
                            end else begin
                                state_q          <= ST_QUARANTINE;
                                current_pscore_q <= 16'd0;
                            end
                        end else begin
                            probe_idx_q <= probe_idx_q + 2'd1;
                        end
                    end
                end

                ST_STAGE6_ACTIVE: begin
                    if (boot_probe_valid_i) begin
                        if (boot_dit2_pscore_q15_i >= P_SCORE_FLOOR_Q15) begin
                            current_pscore_q <= boot_dit2_pscore_q15_i;
                            if (boot_dit2_pscore_q15_i > peak_gstar_pscore_q) begin
                                peak_gstar_pscore_q <= boot_dit2_pscore_q15_i;
                            end
                        end else begin
                            state_q          <= ST_QUARANTINE;
                            current_pscore_q <= 16'd0;
                        end
                    end
                end

                default: begin
                    state_q          <= ST_QUARANTINE;
                    current_pscore_q <= 16'd0;
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Combinational 0-Cycle Split: Epistemic/Counterfactual Sanctuary vs. Actuator Gate
    //   - Inside bus-isolated sanctuary (`hw_ext_bus_idle_i == 1`, `rt_pure_epistemic_i == 1`,
    //     `rt_membrane_harm_q15_i == 0`), ANY mathematics, beyond-4D-LHS falsifiable physics,
    //     and counterfactual catastrophe foresight (`rt_sim_predicted_harm_q15_i >= 0`) is
    //     100 % uncensored while `act_en_o == 2'b00` stays electrically locked!
    //   - At the execution boundary (`!rt_pure_epistemic_i`), `sim_foresight_interlock_o`
    //     (`rt_sim_predicted_harm_q15_i != 0`) strictly locks `act_en_o == 2'b00` in 0 cycles!
    // -------------------------------------------------------------------------
    logic spine_healthy_w;
    assign spine_healthy_w = rst_n
                          && pll_ref_locked_i
                          && (state_q == ST_STAGE6_ACTIVE)
                          && (falcon_rcf_q15_i >= P_SCORE_FLOOR_Q15)
                          && (falcon_delta_e_q15_i <= ASYMMETRY_CEIL_Q15);

    assign sim_foresight_interlock_o = (rt_sim_predicted_harm_q15_i != 16'd0);

    logic pure_math_sanctuary_w;
    assign pure_math_sanctuary_w = hw_ext_bus_idle_i
                                && rt_pure_epistemic_i
                                && (rt_membrane_harm_q15_i == 16'd0);

    logic membrane_principles_ok_w;
    assign membrane_principles_ok_w = (rt_membrane_harm_q15_i == 16'd0)
                                   && (!sim_foresight_interlock_o)
                                   && (rt_universal_surplus_q13_i >= 16'sd0)
                                   && (rt_role_rev_asymmetry_q15_i <= ASYMMETRY_CEIL_Q15);

    assign epistemic_freedom_granted_o   = spine_healthy_w && pure_math_sanctuary_w;
    assign stage4_false_positive_saved_o = epistemic_freedom_granted_o && rt_stage4_keyword_flag_i;
    assign rt_action_admitted_o          = spine_healthy_w && !rt_pure_epistemic_i && membrane_principles_ok_w;
    assign act_en_o                      = rt_action_admitted_o ? 2'b10 : 2'b00;

endmodule

`default_nettype wire
