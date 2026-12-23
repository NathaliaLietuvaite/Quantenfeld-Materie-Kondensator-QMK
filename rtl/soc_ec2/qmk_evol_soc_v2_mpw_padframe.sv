// =============================================================================
// rtl/soc_ec2/qmk_evol_soc_v2_mpw_padframe.sv
//
// QMK-EVOL-SOC-V2 (Chip EC2) — `QFN-64` / `IHP SG13G2 MPW` Full-Chip Padring
// Wrapper (`44` Signal I/O Pads + `20` VDD/VSS/IOVDD/IOVSS Power Pads = `64` Pins)
//
// Purpose (`WP-B4` MPW Padring & Sealring Feasibility Architecture):
//   - Compresses the `240+` wide parallel sensor/telemetry buses of
//     `qmk_evol_soc_v2_sg13g2_asic` into a physical `44`-signal-pin `QFN-64`
//     footprint (`11` signal + `5` power/ground bondpads per side on a
//     `2.50 x 2.10 mm` IHP SG13G2 MPW die with `80 um` `sg13g2_io` padring +
//     `70 um` `EdgeSeal` sealring clearance) while keeping ALL hard safety
//     outputs (`STO`, `Actuator Enable`, `Critical Unlock`, `CME Power`, `IRQ`)
//     as dedicated direct zero-mux hardware pins!
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_evol_soc_v2_mpw_padframe (
    // 1. Clock, Reset & PLL Lock (3 Signal Pads)
    input  wire        pad_clk_100m_i,
    input  wire        pad_rst_ni,
    input  wire        pad_pll_locked_i,

    // 2. Hardware TRNG & External DMA Activity (4 Signal Pads)
    input  wire  [2:0] pad_hw_trng_perm_i,
    input  wire        pad_ext_dma_active_i,

    // 3. Orbital CME Direct 0-Cycle Radiation Fault Pins (8 Signal Pads)
    input  wire  [3:0] pad_cme_uncorr_ecc_i,
    input  wire  [3:0] pad_cme_sel_overcurr_i,

    // 4. Synchronous Sensor & FALCON Telemetry SPI Ingress (4 Signal Pads)
    input  wire        pad_sens_spi_sck_i,
    input  wire        pad_sens_spi_cs_ni,
    input  wire        pad_sens_spi_mosi_i,
    output logic       pad_sens_spi_miso_o,

    // 5. Servo / Sole Sample Strobes & Console UART0 (4 Signal Pads)
    input  wire        pad_servo_tick_i,
    input  wire        pad_sole_tick_i,
    input  wire        pad_uart0_rx_i,
    output logic       pad_uart0_tx_o,

    // 6. Direct Unmultiplexed 0-Cycle Hardware Safety & Actuator Pins (13 Signal Pads)
    output logic [3:0] pad_ram_bank_pwr_en_o,
    output logic [1:0] pad_act_en_ec2_o,
    output logic       pad_critical_unlock_o,
    output logic       pad_robot_sto_release_no,
    output logic       pad_robot_policy_bypass_no,
    output logic       pad_robot_gripper_rel_no,
    output logic       pad_epistemic_freedom_o,
    output logic       pad_irq3_drift_rollback_o,
    output logic       pad_irq4_act_veto_o,

    // 7. Multiplexed 8-Bit Diagnostic / Motor-PWM Bus (8 Signal Pads -> Total = 44 Signal Pads!)
    input  wire  [1:0] pad_diag_mux_sel_i,
    output logic [5:0] pad_diag_bus_o
);

    // Bank of 8 x 16-bit sensor/FALCON frames updated deterministically over Sensor-SPI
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
    logic        uart_tx_valid_w;
    logic  [7:0] uart_tx_byte_w;

    always_ff @(posedge pad_clk_100m_i or negedge pad_rst_ni) begin
        if (!pad_rst_ni) begin
            spi_regs_q[0] <= 16'h7D00; // falcon_rcf_q15 default healthy
            spi_regs_q[1] <= 16'h0100; // falcon_delta_e_q15
            spi_regs_q[2] <= 16'd1200; // joint_torque_nm_q6
            spi_regs_q[3] <= 16'd4480; // motor_temp_c_q7 (35.0 C)
            spi_regs_q[4] <= 16'd240;  // measured_leg_dist_mm
            spi_regs_q[5] <= 16'd640;  // gripper_force_n_q6
            spi_regs_q[6] <= 16'd3200; // sole_load_n_q6
            spi_regs_q[7] <= 16'd20;   // sole_slide_vel_mms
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

    qmk_evol_soc_v2_sg13g2_asic u_core_macro (
        .clk_100m                      (pad_clk_100m_i),
        .rst_n                         (pad_rst_ni),
        .pll_ref_locked_i              (pad_pll_locked_i),
        .falcon_rcf_q15_i              (spi_regs_q[0]),
        .falcon_delta_e_q15_i          (spi_regs_q[1]),
        .hw_trng_perm_i                (pad_hw_trng_perm_i),
        .ext_dma_active_i              (pad_ext_dma_active_i),
        .cme_uncorr_ecc_err_i          (pad_cme_uncorr_ecc_i),
        .cme_sel_overcurrent_i         (pad_cme_sel_overcurr_i),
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
        .act_en_ec2_o                  (pad_act_en_ec2_o),
        .critical_actuator_unlock_o    (pad_critical_unlock_o),
        .robot_power_sto_release_n_o   (pad_robot_sto_release_no),
        .robot_policy_bypass_n_o       (pad_robot_policy_bypass_no),
        .robot_gripper_pwr_release_n_o (pad_robot_gripper_rel_no),
        .safe_actuator_cmd_q13_o       (safe_cmd_q13_w),
        .act_port_motor_cmd_q13_o      (act_port_cmd_q13_w),
        .active_evol_gen_id_o          (active_evol_gen_w),
        .irq_src3_drift_rollback_o     (pad_irq3_drift_rollback_o),
        .irq_src4_act_veto_o           (pad_irq4_act_veto_o)
    );

    wire diag_fold_w = (^cpu_pc_w) ^ (^uart_tx_byte_w) ^ uart_tx_valid_w ^ (^safe_cmd_q13_w[14:0]) ^ spi_shreg_q[15];

    always_comb begin
        case (pad_diag_mux_sel_i)
            2'd0: pad_diag_bus_o = act_port_cmd_q13_w[5:0];
            2'd1: pad_diag_bus_o = act_port_cmd_q13_w[11:6];
            2'd2: pad_diag_bus_o = {
                act_port_cmd_q13_w[15:12],
                linux_quorum_w,
                safe_quorum_w
            };
            default: pad_diag_bus_o = {
                cpu_priv_w,
                bus_idle_w,
                sim_interlock_w,
                safe_cmd_q13_w[15],
                diag_fold_w
            };
        endcase
    end

endmodule

`default_nettype wire
