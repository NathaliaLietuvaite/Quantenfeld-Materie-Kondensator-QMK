// =============================================================================
// rtl/soc_guardian/fail_open_anti_decoy_mesh_gate.sv
//
// PQMS-ODOS-MTSC-SECURITY-ROBOT (Gate 39 â€” QMK-GUARDIAN-SOC-V1)
// Physical Custody Fail-Open Lifeguard (`25.0 ns @ 80 MHz` 2-FF Direct Path)
// & Quantum City Brain Anti-Decoy Sector Coverage Graph Invariant
// (`LIFEGUARD-MESH-01`, MMIO `0x1002_0700`).
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module fail_open_anti_decoy_mesh_gate #(
    parameter logic [23:0] DEFAULT_MAX_CUSTODY_TICKS = 24'd1024
) (
    input  wire        clk_100m,
    input  wire        rst_n,

    input  wire        hw_fire_smoke_ni,
    input  wire        hw_medical_distress_i,
    input  wire        hw_ballistic_impact_i,

    input  wire        tier3_containment_active_i,
    input  wire        custody_tick_i,
    input  wire        authority_ack_clear_i,
    input  wire        cfg_max_ticks_we_i,
    input  wire [23:0] cfg_max_ticks_i,

    input  wire  [7:0] sector_units_present_i,
    input  wire        cfg_min_quota_we_i,
    input  wire  [7:0] cfg_min_quota_i,
    input  wire        mesh_pull_req_i,
    input  wire        decoy_pattern_corr_i,

    output wire        custody_fail_open_o,
    output logic       emergency_fire_med_alert_o,
    output logic       custody_timeout_sticky_o,
    output logic [7:0] sector_min_quota_o,
    output wire        mesh_pull_vetoed_comb_o,
    output logic       mesh_pull_approved_o,
    output logic       perimeter_high_alert_o,
    output logic       drone_swarm_summon_o,
    output logic [7:0] decoy_veto_cnt_o,
    output logic [23:0] custody_elapsed_ticks_o
);

    logic fire_n_s1_q, fire_n_s2_q;
    logic med_s1_q,    med_s2_q;
    logic bal_s1_q,    bal_s2_q;
    logic [23:0] max_custody_ticks_q;

    wire fire_hazard_w = (!fire_n_s2_q);
    wire med_hazard_w  = med_s2_q;
    wire bal_impact_w  = bal_s2_q;

    assign custody_fail_open_o =
        fire_hazard_w ||
        med_hazard_w  ||
        custody_timeout_sticky_o;

    wire surplus_available_w       = (sector_units_present_i > sector_min_quota_o);
    assign mesh_pull_vetoed_comb_o = mesh_pull_req_i && (!surplus_available_w);

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            fire_n_s1_q                <= 1'b1;
            fire_n_s2_q                <= 1'b1;
            med_s1_q                   <= 1'b0;
            med_s2_q                   <= 1'b0;
            bal_s1_q                   <= 1'b0;
            bal_s2_q                   <= 1'b0;
            max_custody_ticks_q        <= DEFAULT_MAX_CUSTODY_TICKS;
            custody_elapsed_ticks_o    <= 24'd0;
            custody_timeout_sticky_o   <= 1'b0;
            emergency_fire_med_alert_o <= 1'b0;
            sector_min_quota_o         <= 8'd2;
            mesh_pull_approved_o       <= 1'b0;
            perimeter_high_alert_o     <= 1'b0;
            drone_swarm_summon_o       <= 1'b0;
            decoy_veto_cnt_o           <= 8'd0;
        end else begin
            fire_n_s1_q <= hw_fire_smoke_ni;
            fire_n_s2_q <= fire_n_s1_q;
            med_s1_q    <= hw_medical_distress_i;
            med_s2_q    <= med_s1_q;
            bal_s1_q    <= hw_ballistic_impact_i;
            bal_s2_q    <= bal_s1_q;

            if (cfg_max_ticks_we_i && (cfg_max_ticks_i >= 24'd8)) begin
                max_custody_ticks_q <= cfg_max_ticks_i;
            end

            if (cfg_min_quota_we_i) begin
                sector_min_quota_o <= (cfg_min_quota_i == 8'd0) ? 8'd1 : cfg_min_quota_i;
            end

            if (fire_hazard_w || med_hazard_w) begin
                emergency_fire_med_alert_o <= 1'b1;
            end else if (authority_ack_clear_i) begin
                emergency_fire_med_alert_o <= 1'b0;
                custody_timeout_sticky_o   <= 1'b0;
                perimeter_high_alert_o     <= 1'b0;
                drone_swarm_summon_o       <= 1'b0;
            end

            if (!tier3_containment_active_i) begin
                custody_elapsed_ticks_o <= 24'd0;
            end else if (custody_tick_i) begin
                if (custody_elapsed_ticks_o + 24'd1 >= max_custody_ticks_q) begin
                    custody_timeout_sticky_o   <= 1'b1;
                    emergency_fire_med_alert_o <= 1'b1;
                end else begin
                    custody_elapsed_ticks_o <= custody_elapsed_ticks_o + 24'd1;
                end
            end

            if (bal_impact_w) begin
                perimeter_high_alert_o <= 1'b1;
                drone_swarm_summon_o   <= 1'b1;
            end

            if (mesh_pull_req_i) begin
                if (surplus_available_w && (!decoy_pattern_corr_i)) begin
                    mesh_pull_approved_o <= 1'b1;
                end else begin
                    mesh_pull_approved_o   <= 1'b0;
                    decoy_veto_cnt_o       <= decoy_veto_cnt_o + 8'd1;
                    perimeter_high_alert_o <= 1'b1;
                    if (decoy_pattern_corr_i) begin
                        drone_swarm_summon_o <= 1'b1;
                    end
                end
            end
        end
    end

endmodule

`default_nettype wire
