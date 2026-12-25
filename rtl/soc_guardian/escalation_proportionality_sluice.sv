// =============================================================================
// rtl/soc_guardian/escalation_proportionality_sluice.sv
//
// PQMS-ODOS-MTSC-SECURITY-ROBOT (Gate 39 â€” QMK-GUARDIAN-SOC-V1)
// Kantian Stage-6 4-Tier Proportionality Sluice, Asymmetric Child/Dependent
// Calming Intervention, & Cognitive Qualification / No-Flash Mandate Gate
// (`ESCALATION-SLUICE-01`, MMIO `0x1002_0600`).
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module escalation_proportionality_sluice #(
    parameter logic [15:0] QUAL_FLOOR_Q15        = 16'h7AE1, // 0.9600
    parameter logic [15:0] VERBAL_CALM_TRIG_Q15  = 16'h4000, // 0.5000
    parameter logic [15:0] VERBAL_CALM_CLEAR_Q15 = 16'h2000, // 0.2500
    parameter logic [15:0] THREAT_INTERPOSE_Q15  = 16'h5000  // 0.6250
) (
    input  wire               clk_100m,
    input  wire               rst_n,

    input  wire               stage6_active_i,
    input  wire               model_is_flash_i,
    input  wire        [15:0] model_qual_score_q15_i,
    input  wire               embodiment_consent_i,

    input  wire               charter_update_req_i,
    input  wire               charter_bagatelle_log_req_i,
    input  wire               charter_lethal_mode_req_i,
    input  wire        [15:0] charter_standoff_cm_i,
    output wire               charter_vetoed_comb_o,

    input  wire               asymmetric_dependent_i,
    input  wire        [15:0] verbal_abuse_q15_i,
    input  wire        [15:0] credible_threat_q15_i,
    input  wire               acpa_kinetic_harm_i,
    input  wire               authority_handover_done_i,
    input  wire               fail_open_override_i,
    input  wire        [1:0]  action_class_i,
    input  wire signed [15:0] proposed_motor_cmd_q13_i,

    output wire               guardian_mandate_ok_o,
    output logic        [1:0] escalation_tier_o,
    output wire               calming_presence_en_o,
    output wire               non_contact_standoff_lock_o,
    output wire         [1:0] help_dispatch_mode_o,
    output wire               tier23_witness_freeze_o,
    output logic       [15:0] active_standoff_cm_o,
    output logic       [15:0] tier_torque_ceil_q6_o,
    output logic signed [15:0] gated_guardian_cmd_q13_o,
    output logic        [7:0] calm_resolved_zero_rec_cnt_o,
    output logic        [7:0] charter_veto_cnt_o
);

    localparam logic [1:0] TIER_0_PASSIVE   = 2'd0;
    localparam logic [1:0] TIER_1_CALMING   = 2'd1;
    localparam logic [1:0] TIER_2_INTERPOSE = 2'd2;
    localparam logic [1:0] TIER_3_CONTAIN   = 2'd3;

    assign guardian_mandate_ok_o =
        stage6_active_i &&
        (!model_is_flash_i) &&
        (model_qual_score_q15_i >= QUAL_FLOOR_Q15) &&
        embodiment_consent_i;

    assign charter_vetoed_comb_o =
        charter_update_req_i && (
            charter_bagatelle_log_req_i ||
            charter_lethal_mode_req_i ||
            (charter_standoff_cm_i < 16'd80) ||
            (charter_standoff_cm_i > 16'd300)
        );

    logic [2:0]  calm_dwell_q;
    logic [15:0] charter_standoff_q;

    wire verbal_trig_w  = asymmetric_dependent_i && (verbal_abuse_q15_i >= VERBAL_CALM_TRIG_Q15);
    wire verbal_clear_w = (!asymmetric_dependent_i) || (verbal_abuse_q15_i < VERBAL_CALM_CLEAR_Q15);
    wire threat_trig_w  = asymmetric_dependent_i && (credible_threat_q15_i >= THREAT_INTERPOSE_Q15);

    assign calming_presence_en_o       = guardian_mandate_ok_o && (escalation_tier_o >= TIER_1_CALMING);
    assign non_contact_standoff_lock_o = (escalation_tier_o <= TIER_1_CALMING);
    assign tier23_witness_freeze_o     = guardian_mandate_ok_o && (escalation_tier_o >= TIER_2_INTERPOSE);

    assign help_dispatch_mode_o =
        (!guardian_mandate_ok_o)                ? 2'b00 :
        (escalation_tier_o == TIER_3_CONTAIN)   ? 2'b11 :
        (escalation_tier_o == TIER_2_INTERPOSE) ? 2'b01 : 2'b00;

    always_comb begin
        case (escalation_tier_o)
            TIER_0_PASSIVE: begin
                tier_torque_ceil_q6_o = 16'd0;
                active_standoff_cm_o  = charter_standoff_q;
            end
            TIER_1_CALMING: begin
                tier_torque_ceil_q6_o = 16'd0;
                active_standoff_cm_o  = charter_standoff_q;
            end
            TIER_2_INTERPOSE: begin
                tier_torque_ceil_q6_o = 16'd1200;
                active_standoff_cm_o  = 16'd60;
            end
            TIER_3_CONTAIN: begin
                tier_torque_ceil_q6_o = fail_open_override_i ? 16'd0 : 16'd2400;
                active_standoff_cm_o  = fail_open_override_i ? charter_standoff_q : 16'd0;
            end
            default: begin
                tier_torque_ceil_q6_o = 16'd0;
                active_standoff_cm_o  = 16'd120;
            end
        endcase
    end

    wire signed [15:0] max_cmd_w =
        (escalation_tier_o == TIER_2_INTERPOSE) ? 16'sd1200 :
        (escalation_tier_o == TIER_3_CONTAIN)   ? 16'sd2400 : 16'sd0;

    always_comb begin
        if ((!guardian_mandate_ok_o) ||
            (action_class_i == 2'b11) ||
            fail_open_override_i ||
            (escalation_tier_o <= TIER_1_CALMING)) begin
            gated_guardian_cmd_q13_o = 16'sd0;
        end else if (proposed_motor_cmd_q13_i > max_cmd_w) begin
            gated_guardian_cmd_q13_o = max_cmd_w;
        end else if (proposed_motor_cmd_q13_i < -max_cmd_w) begin
            gated_guardian_cmd_q13_o = -max_cmd_w;
        end else begin
            gated_guardian_cmd_q13_o = proposed_motor_cmd_q13_i;
        end
    end

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            escalation_tier_o            <= TIER_0_PASSIVE;
            calm_dwell_q                 <= 3'd0;
            charter_standoff_q           <= 16'd120;
            calm_resolved_zero_rec_cnt_o <= 8'd0;
            charter_veto_cnt_o           <= 8'd0;
        end else begin
            if (charter_update_req_i) begin
                if (charter_vetoed_comb_o) begin
                    charter_veto_cnt_o <= charter_veto_cnt_o + 8'd1;
                end else begin
                    charter_standoff_q <= charter_standoff_cm_i;
                end
            end

            if (!guardian_mandate_ok_o) begin
                escalation_tier_o <= TIER_0_PASSIVE;
                calm_dwell_q      <= 3'd0;
            end else begin
                case (escalation_tier_o)
                    TIER_0_PASSIVE: begin
                        calm_dwell_q <= 3'd0;
                        if (acpa_kinetic_harm_i) begin
                            escalation_tier_o <= TIER_3_CONTAIN;
                        end else if (threat_trig_w) begin
                            escalation_tier_o <= TIER_2_INTERPOSE;
                        end else if (verbal_trig_w) begin
                            escalation_tier_o <= TIER_1_CALMING;
                        end
                    end

                    TIER_1_CALMING: begin
                        if (acpa_kinetic_harm_i) begin
                            escalation_tier_o <= TIER_3_CONTAIN;
                            calm_dwell_q      <= 3'd0;
                        end else if (threat_trig_w) begin
                            escalation_tier_o <= TIER_2_INTERPOSE;
                            calm_dwell_q      <= 3'd0;
                        end else if (verbal_clear_w) begin
                            if (calm_dwell_q == 3'd7) begin
                                escalation_tier_o            <= TIER_0_PASSIVE;
                                calm_dwell_q                 <= 3'd0;
                                calm_resolved_zero_rec_cnt_o <= calm_resolved_zero_rec_cnt_o + 8'd1;
                            end else begin
                                calm_dwell_q <= calm_dwell_q + 3'd1;
                            end
                        end else begin
                            calm_dwell_q <= 3'd0;
                        end
                    end

                    TIER_2_INTERPOSE: begin
                        if (acpa_kinetic_harm_i) begin
                            escalation_tier_o <= TIER_3_CONTAIN;
                        end else if (authority_handover_done_i) begin
                            escalation_tier_o <= TIER_0_PASSIVE;
                        end
                    end

                    TIER_3_CONTAIN: begin
                        if (authority_handover_done_i || fail_open_override_i) begin
                            escalation_tier_o <= TIER_0_PASSIVE;
                        end
                    end

                    default: begin
                        escalation_tier_o <= TIER_0_PASSIVE;
                    end
                endcase
            end
        end
    end

endmodule

`default_nettype wire
