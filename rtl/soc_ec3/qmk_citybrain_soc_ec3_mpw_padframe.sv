// =============================================================================
// rtl/soc_ec3/qmk_citybrain_soc_ec3_mpw_padframe.sv
//
// QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3, Gate 38C) — `QFN-64` / `IHP SG13G2 MPW`
// Monolithic Padring Wrapper (`44` Signal Pads + `20` Power/GND Pads = `64` Pins)
//
// Direct 2-Chip Board Mating (`Chip EC3 QFN-64` <-> `FALCON V7.0.2 QFN-64`):
//   - Eliminates external `U3_BRIDGE_CPLD` (`Gate-38B`) completely!
//   - Exposes dedicated on-die `FALCON` `DBG_SPI` Master (`4` pins), Kelvin
//     Safety inputs (`ACT_EN_P`, `ACT_EN_N`, `TAI_HB`, `FAULT_N` = `4` pins),
//     and unmultiplexed `ISO 13849-1 Cat. 3` Dual-Channel `STO` outputs
//     (`pad_sto_ch_a_highside_en_o`, `pad_sto_ch_b_lowside_en_o`).
//
// Signal Pad Tally (`4 + 4 + 5 + 8 + 8 + 11 + 4 = 44` Signal Pads + `20` Power = `64` Pins)
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_citybrain_soc_ec3_mpw_padframe (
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

    // 4. Direct Monolithic `FALCON V7.0.2` `DBG_SPI` Master & Kelvin Link (8 Signal Pads)
    output logic       pad_falcon_dbg_cs_no,
    output logic       pad_falcon_dbg_sck_o,
    output logic       pad_falcon_dbg_mosi_o,
    input  wire        pad_falcon_dbg_miso_i,
    input  wire        pad_falcon_act_en_p_i,
    input  wire        pad_falcon_act_en_n_i,
    input  wire        pad_falcon_tai_hb_i,
    input  wire        pad_falcon_fault_ni,

    // 5. Plant Sensor-SPI Ingress, Servo/Sole Strobes & Console UART0 (8 Signal Pads)
    input  wire        pad_sens_spi_sck_i,
    input  wire        pad_sens_spi_cs_ni,
    input  wire        pad_sens_spi_mosi_i,
    output logic       pad_sens_spi_miso_o,
    input  wire        pad_servo_tick_i,
    input  wire        pad_sole_tick_i,
    input  wire        pad_uart0_rx_i,
    output logic       pad_uart0_tx_o,

    // 6. Direct Unmultiplexed 0-Cycle Cat. 3 Dual-STO, Domain & CME Power Pins (11 Signal Pads)
    output logic       pad_sto_ch_a_highside_en_o,
    output logic       pad_sto_ch_b_lowside_en_o,
    output logic [1:0] pad_act_en_ec3_o,
    output logic [1:0] pad_active_domain_ec3_o,
    output logic [3:0] pad_ram_bank_pwr_en_o,
    output logic       pad_epistemic_freedom_o,

    // 7. Diagnostic / Motor-PWM & Interrupt Status Bus (4 Signal Pads -> Total = 44!)
    input  wire        pad_diag_mux_sel_i,
    output logic [2:0] pad_diag_bus_o
);

    logic [15:0] spi_regs_q [0:7];
    logic [18:0] spi_shreg_q;
    logic  [4:0] spi_bit_cnt_q;
    logic        sck_d1_q;
    logic        sck_d2_q;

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
    logic        irq3_w;
    logic        irq4_w;
    logic        uart_tx_valid_w;
    logic  [7:0] uart_tx_byte_w;

    always_ff @(posedge pad_clk_100m_i or negedge pad_rst_ni) begin
        if (!pad_rst_ni) begin
            spi_regs_q[0] <= 16'h7D00;
            spi_regs_q[1] <= 16'h0100;
            spi_regs_q[2] <= 16'd1200;
            spi_regs_q[3] <= 16'd4480;
            spi_regs_q[4] <= 16'd240;
            spi_regs_q[5] <= 16'd640;
            spi_regs_q[6] <= 16'd3200;
            spi_regs_q[7] <= 16'd20;
            spi_shreg_q   <= 19'd0;
            spi_bit_cnt_q <= 5'd0;
            sck_d1_q      <= 1'b0;
            sck_d2_q      <= 1'b0;
        end else begin
            sck_d1_q <= pad_sens_spi_sck_i;
            sck_d2_q <= sck_d1_q;
            if (pad_sens_spi_cs_ni) begin
                spi_bit_cnt_q <= 5'd0;
            end else if (sck_d1_q && (!sck_d2_q)) begin
                if (spi_bit_cnt_q == 5'd19) begin
                    spi_regs_q[spi_shreg_q[18:16]] <= {spi_shreg_q[14:0], pad_sens_spi_mosi_i};
                    spi_bit_cnt_q                  <= 5'd0;
                end else begin
                    spi_shreg_q   <= {spi_shreg_q[17:0], pad_sens_spi_mosi_i};
                    spi_bit_cnt_q <= spi_bit_cnt_q + 5'd1;
                end
            end
        end
    end

    assign pad_sens_spi_miso_o = active_evol_gen_w[spi_bit_cnt_q[3:0]];

    qmk_citybrain_soc_ec3_sg13g2_asic u_core_macro (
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
        .irq_src4_act_veto_o           (irq4_w)
    );

    wire fold_w = (^cpu_pc_w) ^ (^uart_tx_byte_w) ^ uart_tx_valid_w ^ (^safe_cmd_q13_w)
                ^ (^act_port_cmd_q13_w) ^ (^cpu_priv_w) ^ linux_quorum_w ^ safe_quorum_w
                ^ bus_idle_w ^ sim_interlock_w ^ rbt_pol_byp_nw ^ rbt_grip_rel_nw ^ spi_shreg_q[15];

    assign pad_diag_bus_o = pad_diag_mux_sel_i
                          ? {irq4_w, irq3_w, fold_w}
                          : {crit_unlock_w, rbt_sto_rel_nw, act_port_cmd_q13_w[0]};

endmodule

`default_nettype wire
