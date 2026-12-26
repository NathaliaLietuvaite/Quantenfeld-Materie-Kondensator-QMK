// =============================================================================
// rtl/soc_ec4/qmk_ec4_mpw_padframe.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// Monolithic `QFN-88` (`10x10 mm`, `0.40 mm` pitch) / `IHP SG13G2 130 nm MPW`
// Padring Wrapper (`64` Signal Pads + `24` Power/GND Pads = `88` Pins, `0` CPLD)
//
// WERKSTATT 01 Hint #2 Compliance:
//   Joint & sole encoder velocities for ADAPT-SS1-GATE-02 enter serially over
//   the 20-bit Plant Sensor-SPI/QEI ingress (`spi_regs_q[0..8]`), keeping all
//   critical safety, witness, 4-world, and sensor-blind pins 100 % unmultiplexed
//   within `4 + 4 + 5 + 8 + 8 + 13 + 13 + 9 = 64` signal pads!
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_ec4_mpw_padframe (
    // 1. Clock, Reset, PLL Lock & Orbital 50 MHz Derate Strap (4 Signal Pads)
    input  wire        pad_clk_100m_i,
    input  wire        pad_rst_ni,
    input  wire        pad_pll_locked_i,
    input  wire        pad_orbital_50m_derate_i,

    // 2. Hardware TRNG 3-Bit & External DMA Activity (4 Signal Pads)
    input  wire  [2:0] pad_hw_trng_perm_i,
    input  wire        pad_ext_dma_active_i,

    // 3. Orbital CME Direct 0-Cycle Faults & External Veto (5 Signal Pads)
    input  wire  [3:0] pad_cme_bank_fault_i,
    input  wire        pad_ext_veto_ni,

    // 4. Direct Monolithic FALCON V7.0.2 DBG_SPI Master & Kelvin Link (8 Signal Pads)
    output logic       pad_falcon_dbg_cs_no,
    output logic       pad_falcon_dbg_sck_o,
    output logic       pad_falcon_dbg_mosi_o,
    input  wire        pad_falcon_dbg_miso_i,
    input  wire        pad_falcon_act_en_p_i,
    input  wire        pad_falcon_act_en_n_i,
    input  wire        pad_falcon_tai_hb_i,
    input  wire        pad_falcon_fault_ni,

    // 5. Serial Plant Sensor-SPI/QEI Velocity Ingress, Strobes & UART0 (8 Signal Pads)
    input  wire        pad_sens_spi_sck_i,
    input  wire        pad_sens_spi_cs_ni,
    input  wire        pad_sens_spi_mosi_i,
    output logic       pad_sens_spi_miso_o,
    input  wire        pad_servo_tick_i,
    input  wire        pad_sole_tick_i,
    input  wire        pad_uart0_rx_i,
    output logic       pad_uart0_tx_o,

    // 6. Unmultiplexed Cat. 3 Dual-STO + Feedback, Domain & CME Power (13 Signal Pads)
    output wire        pad_sto_ch_a_highside_en_o,
    output wire        pad_sto_ch_b_lowside_en_o,
    input  wire        pad_sto_fb_a_i,
    input  wire        pad_sto_fb_b_i,
    output logic [1:0] pad_act_en_ec3_o,
    output logic [1:0] pad_active_domain_ec3_o,
    output logic [3:0] pad_ram_bank_pwr_en_o,
    output logic       pad_epistemic_freedom_o,

    // 7. Direct 25 ns Lifeguard (incl. Flood/HV), Ballistic & Witness Pins (13 Signal Pads)
    input  wire        pad_hw_fire_smoke_ni,
    input  wire        pad_hw_medical_distress_i,
    input  wire        pad_hw_flood_hv_fault_ni,
    input  wire        pad_hw_ballistic_impact_i,
    input  wire        pad_hw_sec_tick_i,
    output wire        pad_custody_fail_open_o,
    output wire        pad_calming_presence_en_o,
    output wire        pad_perimeter_high_alert_o,
    output wire        pad_drone_swarm_summon_o,
    output wire        pad_quorum_3of3_active_o,
    output wire        pad_neg_attest_valid_o,
    output wire  [1:0] pad_escalation_tier_o,

    // 8. 4-World AI-INSTRUCTOR & SENSOR-BLIND-SAFE Resilience Pins (9 Signal Pads -> Total = 64!)
    input  wire        pad_bio_fauna_proximity_i,
    input  wire        pad_hw_real_power_stage_armed_i,
    input  wire        pad_hw_opt_occluded_i,
    input  wire        pad_hw_tether_drag_i,
    input  wire        pad_marshal_beacon_rx_i,
    output wire        pad_marshal_beacon_tx_o,
    output wire        pad_non_opt_fallback_o,
    output wire  [1:0] pad_dispatch_echelon_top_o
);

    // 16-entry serial SPI/QEI register bank (reg 8 = hw_joint_vel_abs_q12 for ADAPT-SS1-GATE-02)
    logic [15:0] spi_regs_q [0:15];
    logic [19:0] spi_shreg_q;
    logic  [4:0] spi_bit_cnt_q;
    logic        sck_d1_q, sck_d2_q;

    logic [15:0] active_evol_gen_w;
    logic signed [15:0] safe_cmd_q13_w;
    logic signed [15:0] act_port_cmd_q13_w;
    logic  [1:0] cpu_priv_w;
    logic [31:0] cpu_pc_w;
    logic        linux_quorum_w;
    logic        safe_quorum_w;
    logic        bus_idle_w;
    logic        sim_interlock_w;
    logic        crit_unlock_w;
    logic        rbt_sto_rel_nw;
    logic        rbt_pol_byp_nw;
    logic        rbt_grip_rel_nw;
    logic        irq3_w, irq4_w;
    logic        uart_tx_valid_w;
    logic  [7:0] uart_tx_byte_w;
    wire   [3:0] disp_ech_w;

    assign pad_dispatch_echelon_top_o = {disp_ech_w[3], (disp_ech_w[2] | disp_ech_w[1])};

    integer ri;
    always_ff @(posedge pad_clk_100m_i or negedge pad_rst_ni) begin
        if (!pad_rst_ni) begin
            for (ri = 0; ri < 16; ri = ri + 1) spi_regs_q[ri] <= 16'd0;
            spi_regs_q[0] <= 16'h7D00;
            spi_regs_q[1] <= 16'h0100;
            spi_regs_q[2] <= 16'd1200;
            spi_regs_q[3] <= 16'd4480;
            spi_regs_q[4] <= 16'd240;
            spi_regs_q[5] <= 16'd640;
            spi_regs_q[6] <= 16'd3200;
            spi_regs_q[7] <= 16'd20;
            spi_regs_q[8] <= 16'd0;    // Serial QEI joint velocity abs (UQ4.12)
            spi_shreg_q   <= 20'd0;
            spi_bit_cnt_q <= 5'd0;
            sck_d1_q      <= 1'b0;
            sck_d2_q      <= 1'b0;
        end else begin
            sck_d1_q <= pad_sens_spi_sck_i;
            sck_d2_q <= sck_d1_q;
            if (pad_sens_spi_cs_ni) begin
                spi_bit_cnt_q <= 5'd0;
            end else if (sck_d1_q && (!sck_d2_q)) begin
                if (spi_bit_cnt_q == 5'd20) begin
                    spi_regs_q[spi_shreg_q[19:16]] <= {spi_shreg_q[14:0], pad_sens_spi_mosi_i};
                    spi_bit_cnt_q                  <= 5'd0;
                end else begin
                    spi_shreg_q   <= {spi_shreg_q[18:0], pad_sens_spi_mosi_i};
                    spi_bit_cnt_q <= spi_bit_cnt_q + 5'd1;
                end
            end
        end
    end

    wire [15:0] miso_frame_w = active_evol_gen_w ^ {12'd0, disp_ech_w};
    assign pad_sens_spi_miso_o = miso_frame_w[spi_bit_cnt_q[3:0]];

    wire unused_obs_ok_w = &{
        1'b0, safe_cmd_q13_w, act_port_cmd_q13_w, cpu_priv_w, cpu_pc_w,
        linux_quorum_w, safe_quorum_w, bus_idle_w, sim_interlock_w,
        crit_unlock_w, rbt_sto_rel_nw, rbt_pol_byp_nw, rbt_grip_rel_nw,
        irq3_w, irq4_w, uart_tx_valid_w, uart_tx_byte_w, spi_shreg_q[15]
    };

    qmk_ec4_soc_v4_sg13g2_asic u_core_macro (
        .clk_100m                      (pad_clk_100m_i),
        .rst_n                         (pad_rst_ni),
        .pll_ref_locked_i              (pad_pll_locked_i),
        .falcon_rcf_q15_i              (spi_regs_q[0]),
        .falcon_delta_e_q15_i          (spi_regs_q[1]),
        .hw_trng_perm_i                (pad_hw_trng_perm_i),
        .ext_dma_active_i              (pad_ext_dma_active_i),
        .ext_veto_ni                   (pad_ext_veto_ni),
        .orbital_50m_derate_i          (pad_orbital_50m_derate_i),
        .falcon_dbg_cs_no              (pad_falcon_dbg_cs_no),
        .falcon_dbg_sck_o              (pad_falcon_dbg_sck_o),
        .falcon_dbg_mosi_o             (pad_falcon_dbg_mosi_o),
        .falcon_dbg_miso_i             (pad_falcon_dbg_miso_i),
        .falcon_act_en_p_i             (pad_falcon_act_en_p_i),
        .falcon_act_en_n_i             (pad_falcon_act_en_n_i),
        .falcon_tai_heartbeat_i        (pad_falcon_tai_hb_i),
        .falcon_fault_ni               (pad_falcon_fault_ni),
        .falcon_gear_stat_i            (2'b00),
        .cme_uncorr_ecc_err_i          (pad_cme_bank_fault_i),
        .cme_sel_overcurrent_i         (4'b0000),
        .cme_seu_corr_pulse_i          (4'b0000),
        .ram_stuck_bit_fault_en_i      (4'b0000),
        .servo_tick_i                  (pad_servo_tick_i),
        .sole_sample_tick_i            (pad_sole_tick_i),
        .hw_joint_torque_nm_q6_i       (spi_regs_q[2]),
        .hw_motor_temp_c_q7_i          ($signed(spi_regs_q[3])),
        .hw_measured_leg_dist_mm_i     ($signed(spi_regs_q[4])),
        .hw_gripper_force_n_q6_i       (spi_regs_q[5]),
        .hw_sole_load_n_q6_i           (spi_regs_q[6]),
        .hw_sole_slide_vel_mms_i       (spi_regs_q[7]),
        .hw_joint_vel_abs_q12_i        (spi_regs_q[8]),
        .sto_fb_a_i                    (pad_sto_fb_a_i),
        .sto_fb_b_i                    (pad_sto_fb_b_i),
        .uart_rx_push_i                (1'b0),
        .uart_rx_byte_i                ({7'd0, pad_uart0_rx_i}),
        .uart_tx_valid_o               (uart_tx_valid_w),
        .uart_tx_byte_o                (uart_tx_byte_w),
        .uart_tx_pin_o                 (pad_uart0_tx_o),
        .cpu_priv_mode_o               (cpu_priv_w),
        .cpu_pc_o                      (cpu_pc_w),
        .ram_bank_pwr_en_o             (pad_ram_bank_pwr_en_o),
        .linux_full_quorum_o           (linux_quorum_w),
        .safe_core_quorum_o            (safe_quorum_w),
        .hw_ext_bus_idle_o             (bus_idle_w),
        .epistemic_freedom_granted_o   (pad_epistemic_freedom_o),
        .sim_foresight_interlock_o     (sim_interlock_w),
        .act_en_ec3_o                  (pad_act_en_ec3_o),
        .active_domain_ec3_o           (pad_active_domain_ec3_o),
        .sto_ch_a_highside_en_o        (pad_sto_ch_a_highside_en_o),
        .sto_ch_b_lowside_en_o         (pad_sto_ch_b_lowside_en_o),
        .critical_actuator_unlock_o    (crit_unlock_w),
        .robot_power_sto_release_n_o   (rbt_sto_rel_nw),
        .robot_policy_bypass_n_o       (rbt_pol_byp_nw),
        .robot_gripper_pwr_release_n_o (rbt_grip_rel_nw),
        .safe_actuator_cmd_q13_o       (safe_cmd_q13_w),
        .act_port_motor_cmd_q13_o      (act_port_cmd_q13_w),
        .active_evol_gen_id_o          (active_evol_gen_w),
        .irq_src3_drift_rollback_o     (irq3_w),
        .irq_src4_act_veto_o           (irq4_w),
        .hw_fire_smoke_ni              (pad_hw_fire_smoke_ni),
        .hw_medical_distress_i         (pad_hw_medical_distress_i),
        .hw_ballistic_impact_i         (pad_hw_ballistic_impact_i),
        .hw_sec_tick_i                 (pad_hw_sec_tick_i),
        .custody_fail_open_o           (pad_custody_fail_open_o),
        .calming_presence_en_o         (pad_calming_presence_en_o),
        .perimeter_high_alert_o        (pad_perimeter_high_alert_o),
        .drone_swarm_summon_o          (pad_drone_swarm_summon_o),
        .quorum_3of3_active_o          (pad_quorum_3of3_active_o),
        .neg_attest_valid_o            (pad_neg_attest_valid_o),
        .escalation_tier_o             (pad_escalation_tier_o),
        .hw_flood_hv_fault_ni          (pad_hw_flood_hv_fault_ni),
        .bio_fauna_proximity_i         (pad_bio_fauna_proximity_i),
        .hw_real_power_stage_armed_i   (pad_hw_real_power_stage_armed_i),
        .hw_opt_occluded_i             (pad_hw_opt_occluded_i),
        .hw_tether_drag_i              (pad_hw_tether_drag_i),
        .marshal_beacon_rx_i           (pad_marshal_beacon_rx_i),
        .dispatch_echelon_mask_o       (disp_ech_w),
        .marshal_beacon_tx_o           (pad_marshal_beacon_tx_o),
        .non_opt_fallback_active_o     (pad_non_opt_fallback_o)
    );

endmodule

`default_nettype wire
