// =============================================================================
// rtl/soc_ec4/lifeguard_mesh_v2_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// LIFEGUARD-MESH-02 + DISPATCH-MATRIX-02 (Q3 & WERKSTATT 01 Hint #1):
//   1. 25.0 ns (2-FF @ 80 MHz) Custody Fail-Open on FOUR hazard triggers:
//        (a) !hw_fire_smoke_ni (Fire / Smoke / CO)
//        (b) hw_medical_distress_i (Subject Medical Decompensation)
//        (c) !hw_flood_hv_fault_ni (Water / Flood / Submersion / HV Fault)
//        (d) custody_timeout_sticky_o (Â§ 127 StPO Handover Watchdog)
//      Releases gripper containment power while keeping stance legs energized!
//      (REGISTER_M: 25.0 ns digital pin cutoff; REGISTER_I: 5-50 ms brake mechanics)
//   2. ANTI-DECOY-QUOTA-01: N_present > N_min >= 1 (0-cycle SLVERR on sub-quota pull)
//   3. DISPATCH-MATRIX-02 (4-Echelon Differentiated Reinforcement Bitmask):
//        Bit 0: Surplus Peer Guardians / Drones
//        Bit 1: EMS / Paramedics / Fire Rescue
//        Bit 2: Chaplain / Crisis Intervention / Youth Welfare (Â§ 53 StPO)
//        Bit 3: Law Enforcement / Civil Authorities (Â§ 127 StPO)
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module lifeguard_mesh_v2_ec4 #(
    parameter logic [23:0] DEFAULT_MAX_CUSTODY_TICKS = 24'd1024
) (
    input  wire        clk_100m,
    input  wire        rst_n,

    input  wire        hw_fire_smoke_ni,
    input  wire        hw_medical_distress_i,
    input  wire        hw_flood_hv_fault_ni,
    input  wire        hw_ballistic_impact_i,

    input  wire  [1:0] escalation_tier_i,
    input  wire        sensor_sabotage_active_i,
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
    output logic       flood_hv_alert_sticky_o,
    output logic       emergency_fire_med_alert_o,
    output logic       custody_timeout_sticky_o,
    output logic [7:0] sector_min_quota_o,
    output wire        mesh_pull_vetoed_comb_o,
    output logic       mesh_pull_approved_o,
    output logic       perimeter_high_alert_o,
    output logic       drone_swarm_summon_o,
    output wire  [3:0] dispatch_echelon_mask_o,
    output logic [7:0] decoy_veto_cnt_o,
    output logic [23:0] custody_elapsed_ticks_o
);

    logic fire_n_s1_q,  fire_n_s2_q;
    logic med_s1_q,     med_s2_q;
    logic flood_n_s1_q, flood_n_s2_q;
    logic bal_s1_q,     bal_s2_q;
    logic [23:0] max_custody_ticks_q;

    wire fire_hazard_w  = (!fire_n_s2_q);
    wire med_hazard_w   = med_s2_q;
    wire flood_hazard_w = (!flood_n_s2_q);
    wire bal_impact_w   = bal_s2_q;

    assign custody_fail_open_o =
        fire_hazard_w            ||
        med_hazard_w             ||
        flood_hazard_w           ||
        custody_timeout_sticky_o;

    wire surplus_available_w       = (sector_units_present_i > sector_min_quota_o);
    assign mesh_pull_vetoed_comb_o = mesh_pull_req_i && (!surplus_available_w);

    // DISPATCH-MATRIX-02: 4-Echelon Differentiated Human & Machine Reinforcement
    wire ech0_peer_guardians_w = (escalation_tier_i >= 2'd2) || sensor_sabotage_active_i || drone_swarm_summon_o || perimeter_high_alert_o;
    wire ech1_ems_fire_w       = fire_hazard_w || med_hazard_w || flood_hazard_w || emergency_fire_med_alert_o;
    wire ech2_chaplain_welf_w  = (escalation_tier_i == 2'd2);
    wire ech3_law_enforce_w    = (escalation_tier_i == 2'd3) || bal_impact_w || sensor_sabotage_active_i || perimeter_high_alert_o;
    assign dispatch_echelon_mask_o = {ech3_law_enforce_w, ech2_chaplain_welf_w, ech1_ems_fire_w, ech0_peer_guardians_w};

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            fire_n_s1_q                <= 1'b1;
            fire_n_s2_q                <= 1'b1;
            med_s1_q                   <= 1'b0;
            med_s2_q                   <= 1'b0;
            flood_n_s1_q               <= 1'b1;
            flood_n_s2_q               <= 1'b1;
            bal_s1_q                   <= 1'b0;
            bal_s2_q                   <= 1'b0;
            max_custody_ticks_q        <= DEFAULT_MAX_CUSTODY_TICKS;
            custody_elapsed_ticks_o    <= 24'd0;
            custody_timeout_sticky_o   <= 1'b0;
            flood_hv_alert_sticky_o    <= 1'b0;
            emergency_fire_med_alert_o <= 1'b0;
            sector_min_quota_o         <= 8'd2;
            mesh_pull_approved_o       <= 1'b0;
            perimeter_high_alert_o     <= 1'b0;
            drone_swarm_summon_o       <= 1'b0;
            decoy_veto_cnt_o           <= 8'd0;
        end else begin
            fire_n_s1_q  <= hw_fire_smoke_ni;
            fire_n_s2_q  <= fire_n_s1_q;
            med_s1_q     <= hw_medical_distress_i;
            med_s2_q     <= med_s1_q;
            flood_n_s1_q <= hw_flood_hv_fault_ni;
            flood_n_s2_q <= flood_n_s1_q;
            bal_s1_q     <= hw_ballistic_impact_i;
            bal_s2_q     <= bal_s1_q;

            if (cfg_max_ticks_we_i && (cfg_max_ticks_i >= 24'd8)) begin
                max_custody_ticks_q <= cfg_max_ticks_i;
            end

            if (cfg_min_quota_we_i) begin
                sector_min_quota_o <= (cfg_min_quota_i == 8'd0) ? 8'd1 : cfg_min_quota_i;
            end

            if (flood_hazard_w) begin
                flood_hv_alert_sticky_o    <= 1'b1;
                emergency_fire_med_alert_o <= 1'b1;
            end

            if (fire_hazard_w || med_hazard_w) begin
                emergency_fire_med_alert_o <= 1'b1;
            end else if (authority_ack_clear_i && (!flood_hazard_w)) begin
                emergency_fire_med_alert_o <= 1'b0;
                flood_hv_alert_sticky_o    <= 1'b0;
                custody_timeout_sticky_o   <= 1'b0;
                perimeter_high_alert_o     <= 1'b0;
                drone_swarm_summon_o       <= 1'b0;
            end

            if (escalation_tier_i != 2'd3) begin
                custody_elapsed_ticks_o <= 24'd0;
            end else if (custody_tick_i) begin
                if (custody_elapsed_ticks_o + 24'd1 >= max_custody_ticks_q) begin
                    custody_timeout_sticky_o   <= 1'b1;
                    emergency_fire_med_alert_o <= 1'b1;
                end else begin
                    custody_elapsed_ticks_o <= custody_elapsed_ticks_o + 24'd1;
                end
            end

            if (bal_impact_w || sensor_sabotage_active_i) begin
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
