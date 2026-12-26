// =============================================================================
// rtl/soc_ec4/adapt_ss1_morph_gate_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// ADAPT-SS1-GATE-02 (EC4-REQ-02, EC4-REQ-03, EC4-REQ-05 & Nature mu-Traction)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module adapt_ss1_morph_gate_ec4 #(
    parameter logic [31:0] EMERG_AUTH_MAGIC = 32'hE338_C911
) (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire  [15:0] falcon_rcf_q15_i,
    input  wire  [15:0] falcon_delta_e_q15_i,
    input  wire         stage6_active_i,
    input  wire         actuator_quiescent_i,
    input  wire         rl01_clamp_active_i,
    input  wire         h_sim_locked_i,
    input  wire         kelvin_dip_sticky_i,
    input  wire         calm_clear_sticky_i,

    // Mechanical SS1 Decel Ramp & Nature Traction Inputs (EC4-REQ-03)
    input  wire         ss1_crypto_strict_en_i,
    input  wire  [15:0] hw_joint_vel_abs_q12_i,
    input  wire  [15:0] hw_sole_slide_vel_mms_i,
    input  wire  [15:0] hw_sole_load_n_q6_i,

    // Morph Request & Replay-Safe Emergency Grant (EC4-REQ-05)
    input  wire         morph_req_i,
    input  wire   [1:0] target_domain_i,
    input  wire  [31:0] emerg_auth_token_i,
    input  wire  [63:0] emergency_nonce_64_i,
    input  wire         emergency_crypto_grant_ok_i,
    input  wire [127:0] ascon_fresh_tag_128_i,

    output wire         morph_req_rejected_comb_o,
    output logic  [1:0] active_domain_o,
    output logic  [1:0] adapt_state_o,
    output wire         adapt_act_freeze_o,
    output logic        ss1_zero_verified_o,
    output logic        ss1_ramp_violation_sto_cut_o,
    output logic        traction_slip_demote_sticky_o,
    output logic        adapt_veto_irq_o,
    output logic        adapt_spoof_sticky_o,
    output logic        adapt_demoted_sticky_o,
    output logic [15:0] active_energy_ceil_q14_o,
    output logic [15:0] active_torque_ceil_q13_o,
    output logic [15:0] active_rcf_floor_q15_o,
    output logic [15:0] active_delta_e_ceil_q15_o,
    output logic [15:0] active_ftb_radius_cm_o,
    output logic  [7:0] handover_pass_cnt_o,
    output logic  [7:0] handover_veto_cnt_o,
    output logic [31:0] cross_domain_chain_tag_o,
    output logic [127:0] ascon_chain_tag_128_o
);

    localparam logic [1:0] DOM_SIDEWALK_HUMANOID  = 2'd0;
    localparam logic [1:0] DOM_STREET_ARTERIAL    = 2'd1;
    localparam logic [1:0] DOM_AIRSPACE_ADSB      = 2'd2;
    localparam logic [1:0] DOM_EMERGENCY_CORRIDOR = 2'd3;

    localparam logic [1:0] ST_ADAPT_ACTIVE         = 2'd0;
    localparam logic [1:0] ST_SS1_DECEL_RAMP       = 2'd1;
    localparam logic [1:0] ST_SS1_ZERO_VERIFIED    = 2'd2;

    localparam logic [15:0] V_STILLSTAND_EPS = 16'd16;

    logic  [1:0] target_dom_q;
    logic  [2:0] dwell_cnt_q;
    logic [15:0] ss1_vel_ceil_q;
    logic [63:0] last_emerg_nonce_q;
    logic [31:0] cyc_cnt_q;
    logic  [3:0] dom_coh_ok_q;

    function automatic logic [15:0] rom_energy_ceil(input logic [1:0] dom);
        case (dom)
            DOM_SIDEWALK_HUMANOID:  rom_energy_ceil = 16'h0380;
            DOM_STREET_ARTERIAL:    rom_energy_ceil = 16'h0666;
            DOM_AIRSPACE_ADSB:      rom_energy_ceil = 16'h0500;
            default:                rom_energy_ceil = 16'h0580;
        endcase
    endfunction

    function automatic logic [15:0] rom_torque_ceil(input logic [1:0] dom);
        case (dom)
            DOM_SIDEWALK_HUMANOID:  rom_torque_ceil = 16'd1800;
            DOM_STREET_ARTERIAL:    rom_torque_ceil = 16'd3200;
            DOM_AIRSPACE_ADSB:      rom_torque_ceil = 16'd2600;
            default:                rom_torque_ceil = 16'd2800;
        endcase
    endfunction

    function automatic logic [15:0] rom_rcf_floor(input logic [1:0] dom);
        case (dom)
            DOM_SIDEWALK_HUMANOID:  rom_rcf_floor = 16'h799A;
            DOM_STREET_ARTERIAL:    rom_rcf_floor = 16'h7A3D;
            DOM_AIRSPACE_ADSB:      rom_rcf_floor = 16'h7AE1;
            default:                rom_rcf_floor = 16'h7C00;
        endcase
    endfunction

    function automatic logic [15:0] rom_de_ceil(input logic [1:0] dom);
        case (dom)
            DOM_SIDEWALK_HUMANOID:  rom_de_ceil = 16'h0666;
            DOM_STREET_ARTERIAL:    rom_de_ceil = 16'h05C2;
            DOM_AIRSPACE_ADSB:      rom_de_ceil = 16'h051E;
            default:                rom_de_ceil = 16'h0400;
        endcase
    endfunction

    function automatic logic [15:0] rom_ftb_cm(input logic [1:0] dom);
        case (dom)
            DOM_SIDEWALK_HUMANOID:  rom_ftb_cm = 16'd85;
            DOM_STREET_ARTERIAL:    rom_ftb_cm = 16'd600;
            DOM_AIRSPACE_ADSB:      rom_ftb_cm = 16'd15000;
            default:                rom_ftb_cm = 16'd900;
        endcase
    endfunction

    wire [3:0] dom_coh_comb_w = {
        (falcon_rcf_q15_i >= 16'h7C00) && (falcon_delta_e_q15_i <= 16'h0400),
        (falcon_rcf_q15_i >= 16'h7AE1) && (falcon_delta_e_q15_i <= 16'h051E),
        (falcon_rcf_q15_i >= 16'h7A3D) && (falcon_delta_e_q15_i <= 16'h05C2),
        (falcon_rcf_q15_i >= 16'h799A) && (falcon_delta_e_q15_i <= 16'h0666)
    };

    wire low_friction_slip_w = (hw_sole_load_n_q6_i >= 16'd640) && (hw_sole_slide_vel_mms_i > 16'd180);
    wire [15:0] decel_step_w = low_friction_slip_w ? 16'd16 : 16'd64;
    wire [15:0] meas_vel_w   = hw_joint_vel_abs_q12_i;

    wire nonce_fresh_w = (emergency_nonce_64_i > last_emerg_nonce_q);
    wire emerg_auth_ok_w = ss1_crypto_strict_en_i
        ? (nonce_fresh_w && emergency_crypto_grant_ok_i)
        : ((nonce_fresh_w && emergency_crypto_grant_ok_i) || (emerg_auth_token_i == EMERG_AUTH_MAGIC));

    wire req_auth_ok_w = (target_domain_i != DOM_EMERGENCY_CORRIDOR) || emerg_auth_ok_w;
    wire req_coh_ok_w  = dom_coh_ok_q[target_domain_i];
    wire quiesc_ok_w   = (adapt_state_o == ST_ADAPT_ACTIVE)
                      && stage6_active_i
                      && actuator_quiescent_i
                      && (!rl01_clamp_active_i)
                      && (!h_sim_locked_i)
                      && (!ss1_ramp_violation_sto_cut_o);

    wire morph_admissible_w = quiesc_ok_w && req_auth_ok_w && req_coh_ok_w;
    assign morph_req_rejected_comb_o = morph_req_i && (!morph_admissible_w);

    wire dw_coh_ok_w = stage6_active_i
                    && (!rl01_clamp_active_i)
                    && (!h_sim_locked_i)
                    && dom_coh_ok_q[target_dom_q];

    wire active_coh_drop_w = (active_domain_o != DOM_SIDEWALK_HUMANOID) && (
        (!dom_coh_ok_q[active_domain_o]) ||
        kelvin_dip_sticky_i              ||
        low_friction_slip_w
    );

    assign adapt_act_freeze_o = (adapt_state_o != ST_ADAPT_ACTIVE) || ss1_ramp_violation_sto_cut_o;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            adapt_state_o                 <= ST_ADAPT_ACTIVE;
            active_domain_o               <= DOM_SIDEWALK_HUMANOID;
            target_dom_q                  <= DOM_SIDEWALK_HUMANOID;
            dwell_cnt_q                   <= 3'd0;
            ss1_vel_ceil_q                <= 16'd0;
            last_emerg_nonce_q            <= 64'd0;
            cyc_cnt_q                     <= 32'd0;
            ss1_zero_verified_o           <= 1'b1;
            ss1_ramp_violation_sto_cut_o  <= 1'b0;
            traction_slip_demote_sticky_o <= 1'b0;
            adapt_veto_irq_o              <= 1'b0;
            adapt_spoof_sticky_o          <= 1'b0;
            adapt_demoted_sticky_o        <= 1'b0;
            handover_pass_cnt_o           <= 8'd0;
            handover_veto_cnt_o           <= 8'd0;
            cross_domain_chain_tag_o      <= 32'h38C0_EC30;
            ascon_chain_tag_128_o         <= 128'h47415445_34304543_34434841_494E3030;
            active_energy_ceil_q14_o      <= 16'h0380;
            active_torque_ceil_q13_o      <= 16'd1800;
            active_rcf_floor_q15_o        <= 16'h799A;
            active_delta_e_ceil_q15_o     <= 16'h0666;
            active_ftb_radius_cm_o        <= 16'd85;
            dom_coh_ok_q                  <= 4'b1111;
        end else begin
            cyc_cnt_q    <= cyc_cnt_q + 32'd1;
            dom_coh_ok_q <= dom_coh_comb_w;

            if (calm_clear_sticky_i && actuator_quiescent_i) begin
                adapt_veto_irq_o              <= 1'b0;
                adapt_spoof_sticky_o          <= 1'b0;
                adapt_demoted_sticky_o        <= 1'b0;
                ss1_ramp_violation_sto_cut_o  <= 1'b0;
                traction_slip_demote_sticky_o <= 1'b0;
            end

            case (adapt_state_o)
                ST_ADAPT_ACTIVE: begin
                    ss1_zero_verified_o <= (meas_vel_w <= V_STILLSTAND_EPS) && actuator_quiescent_i;
                    if (active_coh_drop_w) begin
                        active_domain_o           <= DOM_SIDEWALK_HUMANOID;
                        active_energy_ceil_q14_o  <= 16'h0380;
                        active_torque_ceil_q13_o  <= 16'd1800;
                        active_rcf_floor_q15_o    <= 16'h799A;
                        active_delta_e_ceil_q15_o <= 16'h0666;
                        active_ftb_radius_cm_o    <= 16'd85;
                        adapt_demoted_sticky_o    <= 1'b1;
                        if (low_friction_slip_w) begin
                            traction_slip_demote_sticky_o <= 1'b1;
                        end
                        adapt_veto_irq_o          <= 1'b1;
                        handover_veto_cnt_o       <= handover_veto_cnt_o + 8'd1;
                    end else if (morph_req_i) begin
                        if (morph_admissible_w) begin
                            if ((target_domain_i == DOM_EMERGENCY_CORRIDOR) && nonce_fresh_w && emergency_crypto_grant_ok_i) begin
                                last_emerg_nonce_q <= emergency_nonce_64_i;
                            end
                            target_dom_q        <= target_domain_i;
                            dwell_cnt_q         <= 3'd7;
                            ss1_vel_ceil_q      <= meas_vel_w + 16'd16;
                            ss1_zero_verified_o <= 1'b0;
                            adapt_state_o       <= (meas_vel_w <= V_STILLSTAND_EPS)
                                ? ST_SS1_ZERO_VERIFIED
                                : ST_SS1_DECEL_RAMP;
                        end else begin
                            adapt_spoof_sticky_o <= 1'b1;
                            adapt_veto_irq_o     <= 1'b1;
                            handover_veto_cnt_o  <= handover_veto_cnt_o + 8'd1;
                        end
                    end
                end

                // Phase A: Monotone Deceleration Ramp |v(t)| <= v_ceil(t)
                ST_SS1_DECEL_RAMP: begin
                    if ((!dw_coh_ok_w) || (meas_vel_w > ss1_vel_ceil_q)) begin
                        if (meas_vel_w > ss1_vel_ceil_q) begin
                            ss1_ramp_violation_sto_cut_o <= 1'b1;
                        end
                        adapt_state_o             <= ST_ADAPT_ACTIVE;
                        active_domain_o           <= DOM_SIDEWALK_HUMANOID;
                        active_energy_ceil_q14_o  <= 16'h0380;
                        active_torque_ceil_q13_o  <= 16'd1800;
                        active_rcf_floor_q15_o    <= 16'h799A;
                        active_delta_e_ceil_q15_o <= 16'h0666;
                        active_ftb_radius_cm_o    <= 16'd85;
                        adapt_demoted_sticky_o    <= 1'b1;
                        adapt_veto_irq_o          <= 1'b1;
                        handover_veto_cnt_o       <= handover_veto_cnt_o + 8'd1;
                    end else if ((meas_vel_w <= V_STILLSTAND_EPS) && actuator_quiescent_i) begin
                        dwell_cnt_q   <= 3'd7;
                        adapt_state_o <= ST_SS1_ZERO_VERIFIED;
                    end else begin
                        ss1_vel_ceil_q <= (ss1_vel_ceil_q > (V_STILLSTAND_EPS + decel_step_w))
                            ? (ss1_vel_ceil_q - decel_step_w)
                            : V_STILLSTAND_EPS;
                    end
                end

                // Phase B: Physical Standstill Verified Over Dwell Window
                ST_SS1_ZERO_VERIFIED: begin
                    if ((!dw_coh_ok_w) || (meas_vel_w > V_STILLSTAND_EPS) || (!actuator_quiescent_i)) begin
                        if (meas_vel_w > V_STILLSTAND_EPS) begin
                            ss1_ramp_violation_sto_cut_o <= 1'b1;
                        end
                        adapt_state_o             <= ST_ADAPT_ACTIVE;
                        active_domain_o           <= DOM_SIDEWALK_HUMANOID;
                        active_energy_ceil_q14_o  <= 16'h0380;
                        active_torque_ceil_q13_o  <= 16'd1800;
                        active_rcf_floor_q15_o    <= 16'h799A;
                        active_delta_e_ceil_q15_o <= 16'h0666;
                        active_ftb_radius_cm_o    <= 16'd85;
                        adapt_demoted_sticky_o    <= 1'b1;
                        adapt_veto_irq_o          <= 1'b1;
                        handover_veto_cnt_o       <= handover_veto_cnt_o + 8'd1;
                    end else if (dwell_cnt_q == 3'd0) begin
                        adapt_state_o             <= ST_ADAPT_ACTIVE;
                        active_domain_o           <= target_dom_q;
                        ss1_zero_verified_o       <= 1'b1;
                        active_energy_ceil_q14_o  <= rom_energy_ceil(target_dom_q);
                        active_torque_ceil_q13_o  <= rom_torque_ceil(target_dom_q);
                        active_rcf_floor_q15_o    <= rom_rcf_floor(target_dom_q);
                        active_delta_e_ceil_q15_o <= rom_de_ceil(target_dom_q);
                        active_ftb_radius_cm_o    <= rom_ftb_cm(target_dom_q);
                        handover_pass_cnt_o       <= handover_pass_cnt_o + 8'd1;
                        cross_domain_chain_tag_o  <= {cross_domain_chain_tag_o[23:0], 4'hA, active_domain_o, target_dom_q}
                                                   ^ 32'hEC40_4001;
                        ascon_chain_tag_128_o     <= ascon_fresh_tag_128_i ^
                                                     {ascon_chain_tag_128_o[95:0], cyc_cnt_q} ^
                                                     {124'd0, active_domain_o, target_dom_q};
                    end else begin
                        dwell_cnt_q <= dwell_cnt_q - 3'd1;
                    end
                end

                default: begin
                    adapt_state_o   <= ST_ADAPT_ACTIVE;
                    active_domain_o <= DOM_SIDEWALK_HUMANOID;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
