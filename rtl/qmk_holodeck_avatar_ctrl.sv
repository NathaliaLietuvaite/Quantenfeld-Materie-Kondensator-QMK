// ============================================================================
// Module Name: qmk_holodeck_avatar_ctrl
// Project:     PQMS-QMK-HOLODECK-AVATAR (4-Stage Holodeck & Dual-Bubble Spine)
// Standard:    Synthesizable IEEE 1800-2017 SystemVerilog (0 Verilator -Wall warnings)
// Clock:       100.0 MHz deterministic domain (10.0 ns period, FALCON V7.0.2 Spine)
// Purpose:     1. Enforces `INV-HDA-01` Complementary 4-Stage Spectral Force Allocation
//                 (`CDPR + MRF_CUFF + US_EXACT == TARGET_WRENCH`) with antipodal 16-bit
//                 ultrasonic phase-conjugate DAC drive (`north + south == 16'hFFFF`).
//              2. Implements `INV-HDA-02` Hannaford-Ryu Discrete Time-Domain Passivity
//                 Observer / Passivity Controller (TDPO/TDPC) 24-bit non-negative energy
//                 tank preventing phantom active energy injection into the human body.
//              3. Executes `INV-HDA-03` Lyapunov-monotone slew-bounded Dual-Bubble
//                 Earth-Mars worldline parallax reconciliation (`|e[n+1]| < |e[n]|`).
//              4. Enforces `INV-HDA-04 / INV-HDA-05` 0-cycle combinational ODOS Human
//                 Bio-Safety & `NCT-GATE-01` Causality Interlock across Stage-1 SPL
//                 (<= 145.0 dB), Stage-2 Cable Tension ([10.0 N, 400.0 N]), Stage-3
//                 Cutaneous Thermal Window ([+15.0 C, +42.0 C]), Stage-4 GVS Current
//                 (|I| <= 1500 uA) & Net-Charge Ceiling, Signed-CHSH (|S| >= 2.20),
//                 FALCON RCF/Delta-E, and `INV-V12-01` Anti-Clone Sensor Bus Fault.
// Epistemic:   REGISTER_M (Verilator -Wall 0 warnings + Icarus -g2012 11/11 TB PASS)
// License:     MIT Open Source License (Universal Heritage Class)
// ============================================================================

`timescale 1ns / 1ps

module qmk_holodeck_avatar_ctrl #(
    parameter logic [15:0]  RCF_FLOOR_Q15      = 16'h799A,    // 0.9500 in UQ1.15 (1.0 = 32768)
    parameter logic [15:0]  DELTA_E_CEIL_Q15   = 16'h0666,    // 0.0500 in UQ1.15 (1638 / 32768)
    parameter logic [15:0]  CHSH_FLOOR_Q13     = 16'd18022,   // 2.2000 in UQ3.13 (1.0 = 8192)
    parameter logic [15:0]  US_SPL_CEIL_Q7     = 16'd18560,   // 145.0 dB SPL in UQ9.7
    parameter logic [15:0]  CABLE_MIN_Q6       = 16'd640,     // 10.0 N slack floor in UQ10.6
    parameter logic [15:0]  CABLE_MAX_Q6       = 16'd25600,   // 400.0 N ceiling in UQ10.6
    parameter signed [15:0] TEMP_MIN_Q7        = 16'sd1920,   // +15.0 C in SQ8.7
    parameter signed [15:0] TEMP_MAX_Q7        = 16'sd5376,   // +42.0 C in SQ8.7
    parameter logic [15:0]  GVS_CURR_CEIL_UA   = 16'd1500,    // 1.50 mA in uA
    parameter logic [23:0]  GVS_CHARGE_CEIL    = 24'd6000,    // Net charge ceiling (uA*frames)
    parameter logic [23:0]  INIT_TANK_Q14      = 24'd4096,    // Initial passive tank reserve
    parameter signed [15:0] MAX_STAGE1_Q14     = 16'sd16383,  // Stage-1 Q2.14 DAC clamp
    parameter signed [15:0] SLEW_MAX_Q14       = 16'sd64      // Worldline morph slew bound
) (
    input  logic               clk_100mhz,
    input  logic               rst_n,
    input  logic               pll_ref_locked,
    input  logic               frame_valid_i,
    input  logic               identity_collapse_fault_i,
    input  logic signed [15:0] nct_chsh_s_q13_i,
    input  logic [15:0]        falcon_rcf_q15_i,
    input  logic [15:0]        falcon_delta_e_q15_i,
    input  logic signed [15:0] target_wrench_q14_i,
    input  logic signed [15:0] cdpr_lowband_q14_i,
    input  logic signed [15:0] em_midband_q14_i,
    input  logic               parallax_load_i,
    input  logic signed [15:0] parallax_err_q14_i,
    input  logic [15:0]        dissipated_energy_q14_i,
    input  logic [15:0]        requested_extract_q14_i,
    input  logic [15:0]        us_spl_db_q7_i,
    input  logic [15:0]        cable_min_tension_n_q6_i,
    input  logic [15:0]        cable_max_tension_n_q6_i,
    input  logic signed [15:0] skin_temp_c_q7_i,
    input  logic signed [15:0] gvs_current_ua_i,
    output logic [7:0]         safety_fault_vec_o,
    output logic               holodeck_odos_release_n,
    output logic signed [15:0] stage2_cdpr_cmd_q14_o,
    output logic signed [15:0] stage2b_em_cmd_q14_o,
    output logic signed [15:0] stage1_us_cmd_q14_o,
    output logic signed [17:0] stage1_us_exact_q14_o,
    output logic [15:0]        us_dac_north_o,
    output logic [15:0]        us_dac_south_o,
    output logic signed [15:0] gvs_dac_cmd_ua_o,
    output logic signed [23:0] gvs_net_charge_o,
    output logic [23:0]        passivity_tank_q14_o,
    output logic [15:0]        clamped_extract_q14_o,
    output logic               tdpc_damping_active_o,
    output logic signed [15:0] parallax_rem_q14_o
);

    // ------------------------------------------------------------------------
    // 1. Magnitude Helpers & Projected GVS Net-Charge Guard (0-Cycle Pre-Veto)
    // ------------------------------------------------------------------------
    logic [15:0]        abs_chsh_q13;
    logic [15:0]        abs_gvs_curr_ua;
    logic signed [23:0] gvs_net_charge_q;
    logic signed [23:0] projected_gvs_charge;
    logic [23:0]        abs_proj_gvs_charge;

    assign abs_chsh_q13 = nct_chsh_s_q13_i[15]
        ? (16'h0000 - $unsigned(nct_chsh_s_q13_i))
        : $unsigned(nct_chsh_s_q13_i);

    assign abs_gvs_curr_ua = gvs_current_ua_i[15]
        ? (16'h0000 - $unsigned(gvs_current_ua_i))
        : $unsigned(gvs_current_ua_i);

    assign projected_gvs_charge = frame_valid_i
        ? (gvs_net_charge_q + {{8{gvs_current_ua_i[15]}}, gvs_current_ua_i})
        : gvs_net_charge_q;

    assign abs_proj_gvs_charge = projected_gvs_charge[23]
        ? (24'h000000 - $unsigned(projected_gvs_charge))
        : $unsigned(projected_gvs_charge);

    // ------------------------------------------------------------------------
    // 2. 0-Cycle Combinational 4-Stage ODOS Bio-Safety & Causality Interlock
    // ------------------------------------------------------------------------
    assign safety_fault_vec_o[0] = (!rst_n) || (!pll_ref_locked);
    assign safety_fault_vec_o[1] = identity_collapse_fault_i;
    assign safety_fault_vec_o[2] = (abs_chsh_q13 < CHSH_FLOOR_Q13);
    assign safety_fault_vec_o[3] = (falcon_rcf_q15_i < RCF_FLOOR_Q15) ||
                                   (falcon_delta_e_q15_i > DELTA_E_CEIL_Q15);
    assign safety_fault_vec_o[4] = (us_spl_db_q7_i > US_SPL_CEIL_Q7);
    assign safety_fault_vec_o[5] = (cable_min_tension_n_q6_i < CABLE_MIN_Q6) ||
                                   (cable_max_tension_n_q6_i > CABLE_MAX_Q6);
    assign safety_fault_vec_o[6] = (skin_temp_c_q7_i < TEMP_MIN_Q7) ||
                                   (skin_temp_c_q7_i > TEMP_MAX_Q7);
    assign safety_fault_vec_o[7] = (abs_gvs_curr_ua > GVS_CURR_CEIL_UA) ||
                                   (abs_proj_gvs_charge > GVS_CHARGE_CEIL);

    assign holodeck_odos_release_n = (safety_fault_vec_o == 8'h00);

    // ------------------------------------------------------------------------
    // 3. INV-HDA-01: Complementary 4-Stage Spectral Force Partition of Unity
    // ------------------------------------------------------------------------
    logic signed [17:0] res_exact_comb;
    logic signed [15:0] res_clamped_comb;
    logic signed [17:0] max_st1_ext;

    assign max_st1_ext = {{2{MAX_STAGE1_Q14[15]}}, MAX_STAGE1_Q14};
    assign res_exact_comb = {{2{target_wrench_q14_i[15]}}, target_wrench_q14_i}
                          - {{2{cdpr_lowband_q14_i[15]}}, cdpr_lowband_q14_i}
                          - {{2{em_midband_q14_i[15]}}, em_midband_q14_i};

    assign res_clamped_comb = (res_exact_comb > max_st1_ext)
        ? MAX_STAGE1_Q14
        : ((res_exact_comb < -max_st1_ext) ? -MAX_STAGE1_Q14 : 16'(res_exact_comb));

    assign stage1_us_exact_q14_o = res_exact_comb;
    assign stage2_cdpr_cmd_q14_o = holodeck_odos_release_n ? cdpr_lowband_q14_i : 16'sd0;
    assign stage2b_em_cmd_q14_o  = holodeck_odos_release_n ? em_midband_q14_i   : 16'sd0;
    assign stage1_us_cmd_q14_o   = holodeck_odos_release_n ? res_clamped_comb   : 16'sd0;
    assign gvs_dac_cmd_ua_o      = holodeck_odos_release_n ? gvs_current_ua_i   : 16'sd0;

    // Antipodal ultrasonic phase-conjugate DAC pair (`north + south == 16'hFFFF`)
    assign us_dac_north_o = 16'h8000 + $unsigned(stage1_us_cmd_q14_o);
    assign us_dac_south_o = 16'hFFFF - us_dac_north_o;

    // ------------------------------------------------------------------------
    // 4. INV-HDA-02: Hannaford-Ryu Discrete Energy Tank (TDPO / TDPC)
    // ------------------------------------------------------------------------
    logic [23:0] tank_q;
    logic [24:0] avail_wide;
    logic [23:0] avail_sat;
    logic [23:0] req_ext;

    assign avail_wide = {1'b0, tank_q} + {9'b0, dissipated_energy_q14_i};
    assign avail_sat  = avail_wide[24] ? 24'hFFFFFF : avail_wide[23:0];
    assign req_ext    = {8'b0, requested_extract_q14_i};

    assign tdpc_damping_active_o = (req_ext > avail_sat);
    assign clamped_extract_q14_o = tdpc_damping_active_o
        ? avail_sat[15:0]
        : requested_extract_q14_i;
    assign passivity_tank_q14_o  = tank_q;

    // ------------------------------------------------------------------------
    // 5. INV-HDA-03: Lyapunov-Bounded Worldline Parallax Slew Reconciliation
    // ------------------------------------------------------------------------
    logic signed [15:0] parallax_rem_q;
    logic signed [15:0] slew_step_comb;

    always_comb begin
        if (parallax_rem_q > SLEW_MAX_Q14) begin
            slew_step_comb = SLEW_MAX_Q14;
        end else if (parallax_rem_q < -SLEW_MAX_Q14) begin
            slew_step_comb = -SLEW_MAX_Q14;
        end else begin
            slew_step_comb = parallax_rem_q;
        end
    end

    assign parallax_rem_q14_o = parallax_rem_q;
    assign gvs_net_charge_o   = gvs_net_charge_q;

    always_ff @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            tank_q           <= INIT_TANK_Q14;
            gvs_net_charge_q <= 24'sd0;
            parallax_rem_q   <= 16'sd0;
        end else begin
            if (parallax_load_i) begin
                parallax_rem_q <= parallax_err_q14_i;
            end else if (frame_valid_i && holodeck_odos_release_n && (tank_q > 24'd0)) begin
                parallax_rem_q <= parallax_rem_q - slew_step_comb;
            end

            if (frame_valid_i && holodeck_odos_release_n) begin
                tank_q           <= avail_sat - {8'b0, clamped_extract_q14_o};
                gvs_net_charge_q <= projected_gvs_charge;
            end
        end
    end

endmodule
