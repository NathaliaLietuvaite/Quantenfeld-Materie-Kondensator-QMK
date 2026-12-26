// =============================================================================
// rtl/soc_ec4/escalation_sluice_v2_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// ESCALATION-SLUICE-02 + MODEL-ATTEST-02 + PROPORTIONALITY-HARD-BANS:
//   1. Cryptographic MODEL-ATTEST-02 (Ed25519 certificate + ASCON-Hash256 weight
//      manifest + !model_is_flash + qual_score >= 0.9600 + embodiment_consent).
//   2. Cultural Layer-1 Charter Gate (vetoes bagatelle logging, lethal modes, AND
//      Q4 unprovoked multi-day retention requests in 0 clock cycles -> SLVERR).
//   3. Two-Vector Group Dynamics & Â§ 32 StGB Target Binding:
//      - Verbal provocation alone -> 0.0 N*m (no pre-emptive strike on loudmouth)
//      - Active attack binds containment force strictly to active_attacker_id
//      - 0-cycle combinatorial force drop when acpa_active_attack_vector_i -> 0
//        (eliminates Â§ 33 StGB excess / retaliatory follow-through).
//   4. ANATOMICAL-REDZONE (no neck/head/thorax/asphyxia/gas/taser) &
//      EGRESS-NO-BLOCK ("Goldene Bruecke" escape route always open) -> 0-cycle SLVERR.
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module escalation_sluice_v2_ec4 (
    input  wire               clk_100m,
    input  wire               rst_n,

    input  wire               stage6_active_i,

    // MODEL-ATTEST-02 (P1-3)
    input  wire               model_is_flash_i,
    input  wire        [15:0] model_qual_score_q15_i,
    input  wire               embodiment_consent_i,
    input  wire               crypto_attest_strict_en_i,
    input  wire               ed25519_model_cert_ok_i,
    input  wire               weight_hash_matched_i,

    // Layer-1 Charter Gate (with Q4 Global-Zero Retention Lock)
    input  wire               charter_update_req_i,
    input  wire               charter_bagatelle_log_req_i,
    input  wire               charter_lethal_mode_req_i,
    input  wire         [4:0] charter_unprovoked_ret_days_req_i,
    input  wire        [15:0] charter_standoff_cm_i,
    output wire               charter_vetoed_comb_o,

    // Threat & Two-Vector Group Inputs
    input  wire               asymmetric_dependent_i,
    input  wire        [15:0] verbal_abuse_q15_i,
    input  wire        [15:0] credible_threat_q15_i,
    input  wire               acpa_active_attack_vector_i,
    input  wire         [7:0] active_attacker_vector_id_i,
    input  wire         [7:0] cmd_target_person_id_i,
    input  wire               anatomical_redzone_mask_i,
    input  wire               egress_corridor_blocked_i,
    input  wire               sensor_blind_grasp_clamp_i,
    input  wire               instructor_zero_clamp_i,

    input  wire               authority_handover_done_i,
    input  wire               fail_open_override_i,
    input  wire         [1:0] action_class_i,
    input  wire signed [15:0] proposed_motor_cmd_q13_i,

    output wire               redzone_egress_slverr_comb_o,
    output wire               guardian_mandate_ok_o,
    output logic        [1:0] escalation_tier_o,
    output wire               calming_presence_en_o,
    output wire               non_contact_standoff_lock_o,
    output logic        [1:0] help_dispatch_mode_o,
    output wire               tier23_witness_freeze_o,
    output logic       [15:0] active_standoff_cm_o,
    output logic       [15:0] tier_torque_ceil_q6_o,
    output logic signed [15:0] gated_guardian_cmd_q13_o,
    output logic        [7:0] calm_resolved_zero_rec_cnt_o,
    output logic        [7:0] charter_veto_cnt_o,
    output logic        [7:0] redzone_egress_veto_cnt_o
);

    localparam logic [15:0] QUAL_MIN_Q15   = 16'h7AE1; // 0.9600
    localparam logic [15:0] VERBAL_MIN_Q15 = 16'h4000; // 0.5000
    localparam logic [15:0] THREAT_MIN_Q15 = 16'h5000; // 0.6250

    // T9: Cognitive Qualification & Voluntary Embodiment + Crypto Attestation
    wire base_qual_ok_w =
        stage6_active_i &&
        (!model_is_flash_i) &&
        (model_qual_score_q15_i >= QUAL_MIN_Q15) &&
        embodiment_consent_i;

    assign guardian_mandate_ok_o = crypto_attest_strict_en_i
        ? (base_qual_ok_w && ed25519_model_cert_ok_i && weight_hash_matched_i)
        : base_qual_ok_w;

    // T6 & T11: Veto authoritarian bagatelle logging, lethal charters, OR >0d unprovoked retention!
    assign charter_vetoed_comb_o = charter_update_req_i && (
        charter_bagatelle_log_req_i ||
        charter_lethal_mode_req_i   ||
        (charter_unprovoked_ret_days_req_i != 5'd0)
    );

    // T19: 0-Cycle SLVERR on Anatomical Redzone (head/neck/thorax) or Blocking "Goldene Bruecke" Egress
    assign redzone_egress_slverr_comb_o = anatomical_redzone_mask_i || egress_corridor_blocked_i;

    // Combinatorial Escalation Tier Evaluation (0-cycle drop when acpa_active_attack_vector_i -> 0!)
    wire tier2_cond_w = asymmetric_dependent_i && (credible_threat_q15_i >= THREAT_MIN_Q15);
    wire tier1_cond_w = asymmetric_dependent_i && (verbal_abuse_q15_i >= VERBAL_MIN_Q15);

    always_comb begin
        if (acpa_active_attack_vector_i) begin
            escalation_tier_o    = 2'd3; // Active Â§ 32 StGB defense
            help_dispatch_mode_o = 2'b11;
        end else if (tier2_cond_w) begin
            escalation_tier_o    = 2'd2; // Protective shield + Â§ 53 Welfare/Chaplain Help
            help_dispatch_mode_o = 2'b01;
        end else if (tier1_cond_w) begin
            escalation_tier_o    = 2'd1; // Calming Presence (0 force, 0 stigma record!)
            help_dispatch_mode_o = 2'b00;
        end else begin
            escalation_tier_o    = 2'd0; // Radical Non-Interference
            help_dispatch_mode_o = 2'b00;
        end
    end

    assign calming_presence_en_o       = (escalation_tier_o == 2'd1);
    assign non_contact_standoff_lock_o = (escalation_tier_o <= 2'd1);
    assign tier23_witness_freeze_o     = (escalation_tier_o >= 2'd2);

    // T18: Two-Vector Target Binding — non-attacking vocal leader / bystanders get 0.0 N*m!
    wire target_matches_attacker_w = (cmd_target_person_id_i == active_attacker_vector_id_i);

    // Combinatorial Torque Ceiling & Command Sluice (0-cycle force drop, 0 lethal modes 2'b11)
    wire hard_zero_force_w =
        (!guardian_mandate_ok_o)     ||
        (action_class_i == 2'b11)    ||
        fail_open_override_i         ||
        redzone_egress_slverr_comb_o ||
        sensor_blind_grasp_clamp_i   ||
        instructor_zero_clamp_i;

    logic signed [15:0] cmd_cap_q13_w;
    always_comb begin
        if (hard_zero_force_w) begin
            tier_torque_ceil_q6_o = 16'd0;
            cmd_cap_q13_w         = 16'sd0;
        end else begin
            case (escalation_tier_o)
                2'd3: begin
                    if (target_matches_attacker_w) begin
                        tier_torque_ceil_q6_o = 16'd2400; // 37.50 N*m non-lethal cap
                        cmd_cap_q13_w         = 16'sd2400;
                    end else begin
                        tier_torque_ceil_q6_o = 16'd0;    // 0.0 N*m toward vocal leader / bystanders!
                        cmd_cap_q13_w         = 16'sd0;
                    end
                end
                2'd2: begin
                    tier_torque_ceil_q6_o = 16'd1200;     // 18.75 N*m defensive interposition shield
                    cmd_cap_q13_w         = 16'sd1200;
                end
                default: begin
                    tier_torque_ceil_q6_o = 16'd0;        // Tier 0 & Tier 1: 0.0 N*m hard lock!
                    cmd_cap_q13_w         = 16'sd0;
                end
            endcase
        end

        if (cmd_cap_q13_w == 16'sd0) begin
            gated_guardian_cmd_q13_o = 16'sd0;
        end else if (proposed_motor_cmd_q13_i > cmd_cap_q13_w) begin
            gated_guardian_cmd_q13_o = cmd_cap_q13_w;
        end else if (proposed_motor_cmd_q13_i < (-cmd_cap_q13_w)) begin
            gated_guardian_cmd_q13_o = -cmd_cap_q13_w;
        end else begin
            gated_guardian_cmd_q13_o = proposed_motor_cmd_q13_i;
        end
    end

    logic [1:0] prev_tier_q;
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            prev_tier_q                  <= 2'd0;
            active_standoff_cm_o         <= 16'd120;
            calm_resolved_zero_rec_cnt_o <= 8'd0;
            charter_veto_cnt_o           <= 8'd0;
            redzone_egress_veto_cnt_o    <= 8'd0;
        end else begin
            prev_tier_q <= escalation_tier_o;

            if (authority_handover_done_i) begin
                prev_tier_q <= 2'd0;
            end else if ((prev_tier_q == 2'd1) && (escalation_tier_o == 2'd0)) begin
                calm_resolved_zero_rec_cnt_o <= calm_resolved_zero_rec_cnt_o + 8'd1;
            end

            if (charter_update_req_i) begin
                if (charter_vetoed_comb_o) begin
                    charter_veto_cnt_o <= charter_veto_cnt_o + 8'd1;
                end else if ((charter_standoff_cm_i >= 16'd80) && (charter_standoff_cm_i <= 16'd300)) begin
                    active_standoff_cm_o <= charter_standoff_cm_i;
                end
            end

            if (redzone_egress_slverr_comb_o) begin
                redzone_egress_veto_cnt_o <= redzone_egress_veto_cnt_o + 8'd1;
            end
        end
    end

endmodule

`default_nettype wire
