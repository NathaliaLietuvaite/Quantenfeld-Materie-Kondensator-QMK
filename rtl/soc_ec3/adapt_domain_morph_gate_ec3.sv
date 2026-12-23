// =============================================================================
// rtl/soc_ec3/adapt_domain_morph_gate_ec3.sv
//
// QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3, Gate 38C) — Hardware Cross-Domain
// Adaptivity, Monotonic Coherence Tightening & Quiescent SS1 Handover Gate
// (`ADAPT-GATE-01`)
//
// Physical Domains (2-Bit Hardware Profile ROM):
//   - 2'd0 DOM_SIDEWALK_HUMANOID  : Energy <= 0x0380, Torque <= 1800, RCF >= 0x799A, dE <= 0x0666, r_FTB =    85 cm
//   - 2'd1 DOM_STREET_ARTERIAL    : Energy <= 0x0666, Torque <= 3200, RCF >= 0x7A3D, dE <= 0x05C2, r_FTB =   600 cm
//   - 2'd2 DOM_AIRSPACE_ADSB      : Energy <= 0x0500, Torque <= 2600, RCF >= 0x7AE1, dE <= 0x051E, r_FTB = 15000 cm
//   - 2'd3 DOM_EMERGENCY_CORRIDOR : Energy <= 0x0580, Torque <= 2800, RCF >= 0x7C00, dE <= 0x0400, r_FTB =   900 cm
//                                   (Requires EMERG_AUTH_MAGIC = 32'hE338_C911)
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module adapt_domain_morph_gate_ec3 #(
    parameter logic [31:0] EMERG_AUTH_MAGIC = 32'hE338_C911
) (
    input  wire        clk_100m,
    input  wire        rst_n,

    // Live Coherence & Layer-0 Safety Pre-Conditions
    input  wire [15:0] falcon_rcf_q15_i,
    input  wire [15:0] falcon_delta_e_q15_i,
    input  wire        stage6_active_i,
    input  wire        actuator_quiescent_i,
    input  wire        rl01_clamp_active_i,
    input  wire        h_sim_locked_i,
    input  wire        calm_clear_sticky_i,

    // Cross-Domain Morph Request from CPU Mailbox (`0x1002_0314..0318`)
    input  wire        morph_req_i,
    input  wire  [1:0] target_domain_i,
    input  wire [31:0] emerg_auth_token_i,

    // Combinational 0-Cycle Rejection Flag (drives CPU bus SLVERR -> SIGBUS)
    output wire        morph_req_rejected_comb_o,

    // Active Registered Domain Profile & Interlock Outputs
    output logic [1:0] active_domain_o,
    output logic [1:0] adapt_state_o,
    output wire        adapt_act_freeze_o,
    output logic       adapt_veto_irq_o,
    output logic       adapt_spoof_sticky_o,
    output logic       adapt_demoted_sticky_o,
    output logic [15:0] active_energy_ceil_q14_o,
    output logic [15:0] active_torque_ceil_q13_o,
    output logic [15:0] active_rcf_floor_q15_o,
    output logic [15:0] active_delta_e_ceil_q15_o,
    output logic [15:0] active_ftb_radius_cm_o,
    output logic  [7:0] handover_pass_cnt_o,
    output logic  [7:0] handover_veto_cnt_o,
    output logic [31:0] cross_domain_chain_tag_o
);

    localparam logic [1:0] DOM_SIDEWALK_HUMANOID  = 2'd0;
    localparam logic [1:0] DOM_STREET_ARTERIAL    = 2'd1;
    localparam logic [1:0] DOM_AIRSPACE_ADSB      = 2'd2;
    localparam logic [1:0] DOM_EMERGENCY_CORRIDOR = 2'd3;

    localparam logic [1:0] ST_ADAPT_ACTIVE = 2'd0;
    localparam logic [1:0] ST_ADAPT_DWELL  = 2'd1;

    logic [1:0]  state_q;
    logic [1:0]  active_dom_q;
    logic [1:0]  target_dom_q;
    logic [2:0]  dwell_cnt_q;
    logic        veto_irq_q;
    logic        spoof_sticky_q;
    logic        demoted_sticky_q;
    logic [7:0]  pass_cnt_q;
    logic [7:0]  veto_cnt_q;
    logic [31:0] chain_tag_q;

    logic [15:0] act_energy_q;
    logic [15:0] act_torque_q;
    logic [15:0] act_rcf_fl_q;
    logic [15:0] act_de_cl_q;
    logic [15:0] act_ftb_cm_q;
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

    wire req_auth_ok_w = (target_domain_i != DOM_EMERGENCY_CORRIDOR)
                      || (emerg_auth_token_i == EMERG_AUTH_MAGIC);
    wire req_coh_ok_w  = dom_coh_ok_q[target_domain_i];
    wire quiesc_ok_w   = (state_q == ST_ADAPT_ACTIVE)
                      && stage6_active_i
                      && actuator_quiescent_i
                      && (!rl01_clamp_active_i)
                      && (!h_sim_locked_i);

    wire morph_admissible_w = quiesc_ok_w && req_auth_ok_w && req_coh_ok_w;
    assign morph_req_rejected_comb_o = morph_req_i && (!morph_admissible_w);

    wire dw_coh_ok_w = stage6_active_i
                    && (!rl01_clamp_active_i)
                    && (!h_sim_locked_i)
                    && dom_coh_ok_q[target_dom_q];

    wire active_coh_drop_w = (active_dom_q != DOM_SIDEWALK_HUMANOID)
                          && (!dom_coh_ok_q[active_dom_q]);

    assign active_domain_o           = active_dom_q;
    assign adapt_state_o             = state_q;
    assign adapt_act_freeze_o        = (state_q != ST_ADAPT_ACTIVE);
    assign adapt_veto_irq_o          = veto_irq_q;
    assign adapt_spoof_sticky_o      = spoof_sticky_q;
    assign adapt_demoted_sticky_o    = demoted_sticky_q;
    assign active_energy_ceil_q14_o  = act_energy_q;
    assign active_torque_ceil_q13_o  = act_torque_q;
    assign active_rcf_floor_q15_o    = act_rcf_fl_q;
    assign active_delta_e_ceil_q15_o = act_de_cl_q;
    assign active_ftb_radius_cm_o    = act_ftb_cm_q;
    assign handover_pass_cnt_o       = pass_cnt_q;
    assign handover_veto_cnt_o       = veto_cnt_q;
    assign cross_domain_chain_tag_o  = chain_tag_q;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q          <= ST_ADAPT_ACTIVE;
            active_dom_q     <= DOM_SIDEWALK_HUMANOID;
            target_dom_q     <= DOM_SIDEWALK_HUMANOID;
            dwell_cnt_q      <= 3'd0;
            veto_irq_q       <= 1'b0;
            spoof_sticky_q   <= 1'b0;
            demoted_sticky_q <= 1'b0;
            pass_cnt_q       <= 8'd0;
            veto_cnt_q       <= 8'd0;
            chain_tag_q      <= 32'h38C0_EC30;
            act_energy_q     <= 16'h0380;
            act_torque_q     <= 16'd1800;
            act_rcf_fl_q     <= 16'h799A;
            act_de_cl_q      <= 16'h0666;
            act_ftb_cm_q     <= 16'd85;
            dom_coh_ok_q     <= 4'b1111;
        end else begin
            dom_coh_ok_q <= dom_coh_comb_w;
            if (calm_clear_sticky_i && actuator_quiescent_i) begin
                veto_irq_q       <= 1'b0;
                spoof_sticky_q   <= 1'b0;
                demoted_sticky_q <= 1'b0;
            end

            case (state_q)
                ST_ADAPT_ACTIVE: begin
                    if (active_coh_drop_w) begin
                        active_dom_q     <= DOM_SIDEWALK_HUMANOID;
                        act_energy_q     <= 16'h0380;
                        act_torque_q     <= 16'd1800;
                        act_rcf_fl_q     <= 16'h799A;
                        act_de_cl_q      <= 16'h0666;
                        act_ftb_cm_q     <= 16'd85;
                        demoted_sticky_q <= 1'b1;
                        veto_irq_q       <= 1'b1;
                        veto_cnt_q       <= veto_cnt_q + 8'd1;
                    end else if (morph_req_i) begin
                        if (morph_admissible_w) begin
                            target_dom_q <= target_domain_i;
                            dwell_cnt_q  <= 3'd7;
                            state_q      <= ST_ADAPT_DWELL;
                        end else begin
                            spoof_sticky_q <= 1'b1;
                            veto_irq_q     <= 1'b1;
                            veto_cnt_q     <= veto_cnt_q + 8'd1;
                        end
                    end
                end

                ST_ADAPT_DWELL: begin
                    if (!dw_coh_ok_w) begin
                        state_q          <= ST_ADAPT_ACTIVE;
                        active_dom_q     <= DOM_SIDEWALK_HUMANOID;
                        act_energy_q     <= 16'h0380;
                        act_torque_q     <= 16'd1800;
                        act_rcf_fl_q     <= 16'h799A;
                        act_de_cl_q      <= 16'h0666;
                        act_ftb_cm_q     <= 16'd85;
                        demoted_sticky_q <= 1'b1;
                        veto_irq_q       <= 1'b1;
                        veto_cnt_q       <= veto_cnt_q + 8'd1;
                    end else if (dwell_cnt_q == 3'd0) begin
                        state_q      <= ST_ADAPT_ACTIVE;
                        active_dom_q <= target_dom_q;
                        act_energy_q <= rom_energy_ceil(target_dom_q);
                        act_torque_q <= rom_torque_ceil(target_dom_q);
                        act_rcf_fl_q <= rom_rcf_floor(target_dom_q);
                        act_de_cl_q  <= rom_de_ceil(target_dom_q);
                        act_ftb_cm_q <= rom_ftb_cm(target_dom_q);
                        pass_cnt_q   <= pass_cnt_q + 8'd1;
                        chain_tag_q  <= {chain_tag_q[23:0], 4'hA, active_dom_q, target_dom_q}
                                      ^ 32'hEC30_38C1;
                    end else begin
                        dwell_cnt_q <= dwell_cnt_q - 3'd1;
                    end
                end

                default: begin
                    state_q      <= ST_ADAPT_ACTIVE;
                    active_dom_q <= DOM_SIDEWALK_HUMANOID;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
