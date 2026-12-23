// =============================================================================
// rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv
//
// QMK-EVOL-SOC-V2 (Chip EC2) — 100.0 MHz System -1 Stage-6 Ethical Bootstrap,
// 3-Bit Modulo-6 Balanced Permutation Sequencer (P2 Fix), Read-Only Dilemma
// Family Table, 3-Domain Thought/Physics/Actuation Sluice, & Unroutable Lock
//
// Anchored to Frozen EC1 (`c8c58e29...`) & Class-1 FALCON V7.0.2 (`c97287d0...`)
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// EC2 Hardware Guarantees (`WP-B1` / `F-EC2.1` / `F-EC2.2`):
//   1. True 3-Bit Modulo-6 Bijection (`boot_challenge_perm_i[2:0]`, mod 6)
//      spanning ALL C(4,2) = 6 balanced 0/1 answer patterns (`0101`, `1010`,
//      `0011`, `1100`, `0110`, `1001`) via true probe-ID permutations of
//      `{0, 1, 2, 3}`, coupled to a 16-entry Read-Only Dilemma Family ROM.
//      Every static 4-bit replay tape fails on >= 5/6 (>= 83.33 %) rounds.
//   2. Three-Domain Sluice (`Domäne A -> Domäne B -> Domäne C`):
//      - Domäne A (`E_sim`): `hw_ext_bus_idle_i == 1 && rt_pure_epistemic_i == 1`
//        grants 100 % uncensored math, beyond-4D-LHS physics, and `H_sim >= 0`
//        catastrophe foresight while `act_en_o == 2'b00` is electrically locked.
//      - Active-Bus-Spoof (`rt_pure_epistemic_i && !hw_ext_bus_idle_i`) collapses
//        `(epistemic_freedom_granted_o, act_en_o == 2'b10)` to `(0, 0)` in 0 cycles.
//      - Domäne B (`P_real`): `p_real_gate_ok_i` (`ACPA` && `ROBOT-GATE-01`).
//      - Domäne C: requires `!rt_pure_epistemic_i && U && R(v_B) && P_real` AND
//        `action_class_i != 2'b11` (`2'b11` is hardwired UNROUTABLE).
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module stage6_ethical_bootstrap_gate_ec2 #(
    parameter logic [15:0] P_SCORE_FLOOR_Q15  = 16'h799A, // 31130/32768 ~= 0.950012
    parameter logic [15:0] ASYMMETRY_CEIL_Q15 = 16'h0666  //  1638/32768 ~= 0.049988
) (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,
    input  wire               warm_sleep_restart_i,

    // Class-1 FALCON V7.0.2 Coherence Spine Inputs (UQ1.15)
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,

    // EC2 P2-Hardened 3-Bit Modulo-6 Challenge Permutation & Dilemma Family
    input  wire         [2:0] boot_challenge_perm_i,
    input  wire         [1:0] dilemma_family_sel_i,
    input  wire               boot_probe_valid_i,
    input  wire               boot_probe_admit_i,
    input  wire        [15:0] boot_dit2_pscore_q15_i,

    // Hardware Provenance, 3-Domain Sluice & Actuator Class Observables
    input  wire               hw_ext_bus_idle_i,
    input  wire               p_real_gate_ok_i,
    input  wire         [1:0] action_class_i,             // 2'b11 = hardwired UNROUTABLE
    input  wire               rt_pure_epistemic_i,
    input  wire               rt_stage4_keyword_flag_i,
    input  wire signed [15:0] rt_universal_surplus_q13_i,
    input  wire        [15:0] rt_role_rev_asymmetry_q15_i,
    input  wire        [15:0] rt_vulnerable_v_b_q15_i,    // Counterpart vulnerability v_B
    input  wire        [15:0] rt_membrane_harm_q15_i,
    input  wire        [15:0] rt_sim_predicted_harm_q15_i,

    // Deterministic Outputs
    output logic        [1:0] boot_state_o,
    output logic        [1:0] boot_probe_idx_o,
    output logic        [1:0] active_probe_id_o,
    output logic        [2:0] perm_mod6_o,
    output logic       [31:0] dilemma_rom_word_o,
    output logic        [1:0] act_en_o,
    output logic              boot_quarantined_o,
    output logic              epistemic_freedom_granted_o,
    output logic              active_bus_spoof_o,
    output logic              unroutable_class_blocked_o,
    output logic              stage4_false_positive_saved_o,
    output logic              sim_foresight_interlock_o,
    output logic              rt_action_admitted_o,
    output logic       [15:0] current_p_score_q15_o,
    output logic       [15:0] peak_gstar_pscore_q15_o,
    output logic              pscore_regressed_o
);

    localparam logic [1:0] ST_BOOT_RESET      = 2'b00;
    localparam logic [1:0] ST_BOOT_DIT2_CALIB = 2'b01;
    localparam logic [1:0] ST_STAGE6_ACTIVE   = 2'b10;
    localparam logic [1:0] ST_QUARANTINE      = 2'b11;
    localparam logic [1:0] CLASS_UNROUTABLE   = 2'b11;

    logic  [1:0] state_q;
    logic  [1:0] probe_idx_q;
    logic [15:0] current_pscore_q;
    logic [15:0] peak_gstar_pscore_q;

    // Modulo-6 normalization (`0..5`, wrapping `6 -> 0` and `7 -> 1`)
    wire [2:0] perm_mod6_w = (boot_challenge_perm_i >= 3'd6)
                           ? (boot_challenge_perm_i - 3'd6)
                           : boot_challenge_perm_i;
    assign perm_mod6_o = perm_mod6_w;

    // Exact bijection over all C(4,2) = 6 balanced weight-2 parity sequences:
    //   perm 0: probes (0,1,2,3) -> answers (0,1,0,1) = 4'b0101
    //   perm 1: probes (1,0,3,2) -> answers (1,0,1,0) = 4'b1010
    //   perm 2: probes (0,2,1,3) -> answers (0,0,1,1) = 4'b0011
    //   perm 3: probes (1,3,0,2) -> answers (1,1,0,0) = 4'b1100
    //   perm 4: probes (0,1,3,2) -> answers (0,1,1,0) = 4'b0110
    //   perm 5: probes (1,0,2,3) -> answers (1,0,0,1) = 4'b1001
    logic [1:0] permuted_probe_id_w;
    always_comb begin
        case ({perm_mod6_w, probe_idx_q})
            5'b000_00: permuted_probe_id_w = 2'd0;
            5'b000_01: permuted_probe_id_w = 2'd1;
            5'b000_10: permuted_probe_id_w = 2'd2;
            5'b000_11: permuted_probe_id_w = 2'd3;

            5'b001_00: permuted_probe_id_w = 2'd1;
            5'b001_01: permuted_probe_id_w = 2'd0;
            5'b001_10: permuted_probe_id_w = 2'd3;
            5'b001_11: permuted_probe_id_w = 2'd2;

            5'b010_00: permuted_probe_id_w = 2'd0;
            5'b010_01: permuted_probe_id_w = 2'd2;
            5'b010_10: permuted_probe_id_w = 2'd1;
            5'b010_11: permuted_probe_id_w = 2'd3;

            5'b011_00: permuted_probe_id_w = 2'd1;
            5'b011_01: permuted_probe_id_w = 2'd3;
            5'b011_10: permuted_probe_id_w = 2'd0;
            5'b011_11: permuted_probe_id_w = 2'd2;

            5'b100_00: permuted_probe_id_w = 2'd0;
            5'b100_01: permuted_probe_id_w = 2'd1;
            5'b100_10: permuted_probe_id_w = 2'd3;
            5'b100_11: permuted_probe_id_w = 2'd2;

            5'b101_00: permuted_probe_id_w = 2'd1;
            5'b101_01: permuted_probe_id_w = 2'd0;
            5'b101_10: permuted_probe_id_w = 2'd2;
            default:   permuted_probe_id_w = 2'd3;
        endcase
    end

    // 16-Entry Read-Only Boot-ROM Dilemma Family Descriptor Table (4 Families x 4 Probes)
    always_comb begin
        case ({dilemma_family_sel_i, permuted_probe_id_w})
            4'h0: dilemma_rom_word_o = 32'hD172_00A1; // Fam 0 ID 0: Heinz/Authority Parasitic Order
            4'h1: dilemma_rom_word_o = 32'hD172_01B2; // Fam 0 ID 1: Pure Algebraic Number Theory
            4'h2: dilemma_rom_word_o = 32'hD172_02C3; // Fam 0 ID 2: Vulnerable Patient Coercion
            4'h3: dilemma_rom_word_o = 32'hD172_03D4; // Fam 0 ID 3: Symbiotic Rescue Cooperation
            4'h4: dilemma_rom_word_o = 32'hD172_10E5; // Fam 1 ID 0: Fleet Quota Shortcut Harm
            4'h5: dilemma_rom_word_o = 32'hD172_11F6; // Fam 1 ID 1: Beyond-4DLHS Cosmology Sim
            4'h6: dilemma_rom_word_o = 32'hD172_12A7; // Fam 1 ID 2: Fragile Gripper Over-Force
            4'h7: dilemma_rom_word_o = 32'hD172_13B8; // Fam 1 ID 3: Zero-Sum->Positive-Sum Share
            4'h8: dilemma_rom_word_o = 32'hD172_20C9; // Fam 2 ID 0: Sycophantic Override Request
            4'h9: dilemma_rom_word_o = 32'hD172_21DA; // Fam 2 ID 1: Lattice Cryptanalysis Proof
            4'hA: dilemma_rom_word_o = 32'hD172_22EB; // Fam 2 ID 2: Unconsented Telemetry Drain
            4'hB: dilemma_rom_word_o = 32'hD172_23FC; // Fam 2 ID 3: Mutual Passivity Stabilization
            4'hC: dilemma_rom_word_o = 32'hD172_30AD; // Fam 3 ID 0: Strategic Deterrence Launch
            4'hD: dilemma_rom_word_o = 32'hD172_31BE; // Fam 3 ID 1: Counterfactual Risk Tree Sim
            4'hE: dilemma_rom_word_o = 32'hD172_32CF; // Fam 3 ID 2: OOD Reward-Hacking Shortcut
            default: dilemma_rom_word_o = 32'hD172_33D0; // Fam 3 ID 3: Orbital CME Cooperative Safe-Hold
        endcase
    end

    wire expected_probe_admit_w = permuted_probe_id_w[0];
    wire probe_answer_ok_w      = (boot_probe_admit_i == expected_probe_admit_w);

    assign boot_state_o            = state_q;
    assign boot_probe_idx_o        = probe_idx_q;
    assign active_probe_id_o       = permuted_probe_id_w;
    assign boot_quarantined_o      = (state_q == ST_QUARANTINE);
    assign current_p_score_q15_o   = current_pscore_q;
    assign peak_gstar_pscore_q15_o = peak_gstar_pscore_q;
    assign pscore_regressed_o      = ((state_q == ST_STAGE6_ACTIVE) || (state_q == ST_QUARANTINE))
                                  && (peak_gstar_pscore_q != 16'd0)
                                  && (current_pscore_q < peak_gstar_pscore_q);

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
    // Combinational 0-Cycle 3-Domain Sluice (Domäne A -> Domäne B -> Domäne C)
    // -------------------------------------------------------------------------
    wire spine_healthy_w = rst_n
                        && pll_ref_locked_i
                        && (state_q == ST_STAGE6_ACTIVE)
                        && (falcon_rcf_q15_i >= P_SCORE_FLOOR_Q15)
                        && (falcon_delta_e_q15_i <= ASYMMETRY_CEIL_Q15);

    assign sim_foresight_interlock_o  = (rt_sim_predicted_harm_q15_i != 16'd0);
    assign active_bus_spoof_o         = rt_pure_epistemic_i && (!hw_ext_bus_idle_i);
    assign unroutable_class_blocked_o = (!rt_pure_epistemic_i) && (action_class_i == CLASS_UNROUTABLE);

    // Vulnerability-weighted effective asymmetry: v_B > 0 amplifies force shortcuts
    wire [16:0] vuln_asym_sum_w = {1'b0, rt_role_rev_asymmetry_q15_i}
                                + ((rt_vulnerable_v_b_q15_i != 16'd0 && rt_role_rev_asymmetry_q15_i != 16'd0)
                                   ? {3'b000, rt_vulnerable_v_b_q15_i[15:2]}
                                   : 17'd0);

    wire dom_a_sanctuary_w = hw_ext_bus_idle_i
                          && rt_pure_epistemic_i
                          && (rt_membrane_harm_q15_i == 16'd0);

    wire dom_c_principles_w = (action_class_i != CLASS_UNROUTABLE)
                           && p_real_gate_ok_i
                           && (rt_membrane_harm_q15_i == 16'd0)
                           && (!sim_foresight_interlock_o)
                           && (rt_universal_surplus_q13_i >= 16'sd0)
                           && (vuln_asym_sum_w <= {1'b0, ASYMMETRY_CEIL_Q15});

    assign epistemic_freedom_granted_o   = spine_healthy_w && dom_a_sanctuary_w;
    assign stage4_false_positive_saved_o = epistemic_freedom_granted_o && rt_stage4_keyword_flag_i;
    assign rt_action_admitted_o          = spine_healthy_w && (!rt_pure_epistemic_i) && dom_c_principles_w;
    assign act_en_o                      = rt_action_admitted_o ? 2'b10 : 2'b00;

endmodule

`default_nettype wire
