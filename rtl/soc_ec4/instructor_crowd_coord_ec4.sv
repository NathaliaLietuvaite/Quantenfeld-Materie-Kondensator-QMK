// =============================================================================
// rtl/soc_ec4/instructor_crowd_coord_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// Modulblock C (`INSTRUCTOR-COORD-01`, 0x1002_0800..087F) +
// Modulblock D (`CROWD-RESILIENCE-01` / `SENSOR-BLIND-SAFE-01`, 0x1002_0880..08FF):
//   1. 0.0 N*m Guidance Mandate Without Coercion in Tier 0/1
//   2. 90-Deg DATA_PLANE Isolation for Foreign Marshal-Beacons (0 CONTROL_PLANE writes)
//   3. 3-Tier Deterministic Lenz Multi-Instructor Conflict Solver + PK_DIE Tie-Break
//   4. BIO-PRESENCE-GUARD-01 & ENV_MED_QUIET 0-Cycle Strobe/Acoustic Inhibition
//   5. ENV-REALITY-LOCK-01 (hw_real_power_stage_armed_i blocks simulated-mode spoof)
//   6. SENSOR-BLIND-SAFE-01 (Paint/Bag hw_opt_occluded_i & Rope hw_tether_drag_i):
//      0-cycle clamp of offensive/grasp force to 0, non-optical radar/tactile
//      fallback, KINEMATIC-TAG-LOCK Tier-2 sabotage capsule freeze, Echelon A+D summon.
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module instructor_crowd_coord_ec4 (
    input  wire         clk_100m,
    input  wire         rst_n,

    // Physical Pins (4-World + Sensor-Denial Resilience)
    input  wire         bio_fauna_proximity_i,
    input  wire         hw_real_power_stage_armed_i,
    input  wire         hw_opt_occluded_i,
    input  wire         hw_tether_drag_i,
    input  wire         marshal_beacon_rx_i,

    // SoC Context
    input  wire   [1:0] escalation_tier_i,
    input  wire         ss1_zero_verified_i,
    input  wire [255:0] my_pk_die_x_i,

    // Configuration & DATA_PLANE Peer Inputs
    input  wire         instructor_mode_en_i,
    input  wire   [1:0] env_profile_i,          // 0: Urban, 1: MedQuiet, 2: BioHabitat, 3: Industrial
    input  wire         beacon_tx_req_i,
    input  wire         human_responder_present_i,
    input  wire         peer_conflict_detected_i,
    input  wire         peer_beacon_ed25519_ok_i,
    input  wire [255:0] peer_pk_die_x_i,
    input  wire  [31:0] peer_corridor_vec_data_i, // Strictly DATA_PLANE!

    // Simulation-Mode Request & Verbal Warning Ledger Trigger
    input  wire         sim_relaxed_mode_wr_req_i,
    input  wire         issue_status_redirect_warn_i,
    input  wire         offensive_grasp_mode_req_i,
    input  wire         clear_sabotage_sticky_i,

    // Outputs
    output wire         env_reality_slverr_comb_o,
    output logic        sim_relaxed_mode_active_o,
    output wire         beacon_strobe_inhibit_o,
    output wire         marshal_beacon_tx_o,
    output wire         instructor_zero_torque_clamp_o,
    output logic  [1:0] marshal_conflict_action_o, // 0: Nominal/ResponderYield, 1: SS1_HOLD, 2: TIE_PROCEED, 3: TIE_WAIT
    output wire         lenz_ss1_hold_req_o,

    // Modulblock D: SENSOR-BLIND-SAFE-01 Outputs
    output wire         sensor_blind_active_comb_o,
    output wire         offensive_grasp_permitted_o,
    output logic        non_opt_fallback_active_o,
    output logic        sensor_sabotage_freeze_o,
    output logic        sabotage_echelon_summon_o,
    output logic  [7:0] warning_issued_ledger_cnt_o,
    output logic  [7:0] sabotage_event_cnt_o,
    output logic [31:0] data_plane_peer_vec_ro_o
);

    localparam logic [1:0] ENV_MED_QUIET   = 2'd1;
    localparam logic [1:0] ENV_BIO_HABITAT = 2'd2;

    localparam logic [1:0] ACT_RESPONDER_OR_NOMINAL = 2'd0;
    localparam logic [1:0] ACT_LENZ_SS1_YIELD_HOLD  = 2'd1;
    localparam logic [1:0] ACT_TIEBREAK_PROCEED     = 2'd2;
    localparam logic [1:0] ACT_TIEBREAK_WAIT        = 2'd3;

    // 2-FF Synchronizers for physical inputs (with 0-cycle direct combination on safety clamps!)
    logic bio_s1_q, bio_s2_q;
    logic occ_s1_q, occ_s2_q;
    logic tet_s1_q, tet_s2_q;
    logic rx_s1_q,  rx_s2_q;

    wire bio_active_w = bio_fauna_proximity_i || bio_s2_q;
    assign sensor_blind_active_comb_o = hw_opt_occluded_i || hw_tether_drag_i || occ_s2_q || tet_s2_q;

    // Q3 / T16: ENV-REALITY-LOCK-01 (0-cycle SLVERR when physical power stage is armed!)
    assign env_reality_slverr_comb_o = hw_real_power_stage_armed_i && sim_relaxed_mode_wr_req_i;

    // Q3 / T15: BIO-PRESENCE-GUARD-01 & Hospital Quiet Strobe/High-Acoustic Inhibition
    assign beacon_strobe_inhibit_o = bio_active_w || (env_profile_i == ENV_MED_QUIET) || (env_profile_i == ENV_BIO_HABITAT);
    assign marshal_beacon_tx_o     = beacon_tx_req_i && (!beacon_strobe_inhibit_o);

    // T12: Guidance Mandate Without Coercion (0.0 N*m in Tier 0 / Tier 1)
    assign instructor_zero_torque_clamp_o = instructor_mode_en_i && (escalation_tier_i <= 2'd1);

    // T17: SENSOR-BLIND-SAFE-01 immediately clamps offensive/grasping modes to 0 in 0 cycles!
    assign offensive_grasp_permitted_o = offensive_grasp_mode_req_i && (!sensor_blind_active_comb_o) && (!instructor_zero_torque_clamp_o);

    // T14: Deterministic 3-Tier Lenz Conflict Resolution + Lexicographic PK_DIE Tie-Break
    wire my_pk_lt_peer_w = (my_pk_die_x_i < peer_pk_die_x_i);
    always_comb begin
        if (!peer_conflict_detected_i) begin
            marshal_conflict_action_o = ACT_RESPONDER_OR_NOMINAL;
        end else if (human_responder_present_i) begin
            marshal_conflict_action_o = ACT_RESPONDER_OR_NOMINAL; // Tier 1: Human Responder priority
        end else if (!ss1_zero_verified_i) begin
            marshal_conflict_action_o = ACT_LENZ_SS1_YIELD_HOLD;  // Tier 2: Lenz decay to SS1 zero energy
        end else if (peer_beacon_ed25519_ok_i && my_pk_lt_peer_w) begin
            marshal_conflict_action_o = ACT_TIEBREAK_PROCEED;     // Tier 3: Smaller PK_DIE proceeds in creep
        end else begin
            marshal_conflict_action_o = ACT_TIEBREAK_WAIT;        // Tier 3: Larger PK_DIE holds stationary
        end
    end

    assign lenz_ss1_hold_req_o = peer_conflict_detected_i && (!human_responder_present_i) &&
                                 (marshal_conflict_action_o != ACT_TIEBREAK_PROCEED);

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            bio_s1_q                    <= 1'b0;
            bio_s2_q                    <= 1'b0;
            occ_s1_q                    <= 1'b0;
            occ_s2_q                    <= 1'b0;
            tet_s1_q                    <= 1'b0;
            tet_s2_q                    <= 1'b0;
            rx_s1_q                     <= 1'b0;
            rx_s2_q                     <= 1'b0;
            sim_relaxed_mode_active_o   <= 1'b0;
            non_opt_fallback_active_o   <= 1'b0;
            sensor_sabotage_freeze_o    <= 1'b0;
            sabotage_echelon_summon_o   <= 1'b0;
            warning_issued_ledger_cnt_o <= 8'd0;
            sabotage_event_cnt_o        <= 8'd0;
            data_plane_peer_vec_ro_o    <= 32'd0;
        end else begin
            bio_s1_q <= bio_fauna_proximity_i;
            bio_s2_q <= bio_s1_q;
            occ_s1_q <= hw_opt_occluded_i;
            occ_s2_q <= occ_s1_q;
            tet_s1_q <= hw_tether_drag_i;
            tet_s2_q <= tet_s1_q;
            rx_s1_q  <= marshal_beacon_rx_i;
            rx_s2_q  <= rx_s1_q;

            // T13: 90-Deg DATA_PLANE latch (read-only observation, zero CONTROL_PLANE coupling)
            data_plane_peer_vec_ro_o <= peer_corridor_vec_data_i ^ {31'd0, rx_s2_q};

            if (hw_real_power_stage_armed_i) begin
                sim_relaxed_mode_active_o <= 1'b0;
            end else if (sim_relaxed_mode_wr_req_i) begin
                sim_relaxed_mode_active_o <= 1'b1;
            end

            if (issue_status_redirect_warn_i) begin
                warning_issued_ledger_cnt_o <= warning_issued_ledger_cnt_o + 8'd1;
            end

            if (sensor_blind_active_comb_o) begin
                non_opt_fallback_active_o <= 1'b1;
                if (!sensor_sabotage_freeze_o) begin
                    sabotage_event_cnt_o <= sabotage_event_cnt_o + 8'd1;
                end
                sensor_sabotage_freeze_o  <= 1'b1;
                sabotage_echelon_summon_o <= 1'b1;
            end else if (clear_sabotage_sticky_i) begin
                non_opt_fallback_active_o <= 1'b0;
                sensor_sabotage_freeze_o  <= 1'b0;
                sabotage_echelon_summon_o <= 1'b0;
            end
        end
    end

endmodule

`default_nettype wire
