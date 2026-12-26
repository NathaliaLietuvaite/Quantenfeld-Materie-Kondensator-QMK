// =============================================================================
// rtl/soc_guardian/qmk_ec4_soc_v4_sg13g2_asic.sv
//
// QMK-GUARDIAN-SOC-V1 (Gate 39, PQMS-ODOS-MTSC-SECURITY-ROBOT) — Physical `IHP SG13G2 130 nm` 7-SRAM ASIC Top
// (`RV32IMA + Sv32` + 3-Bit-Nonce `STAGE6` + `EVOL-GATE-01` + `ACT-PORT-01`)
//
// Physical Hard-Macro Architecture (`5` Foundry `IHP SG13G2` 1P SRAM Macros):
//   - `u_sram_sanctuary`: `RM_IHPSG13_1P_256x32_c2_bm_bist` (`1 KB` Domäne A)
//   - `u_sram_bank0`    : `RM_IHPSG13_1P_2048x32_c2_bm_bist` (`8 KB` Bank 0/Sv32)
//   - `u_sram_bank1..3` : `3 x RM_IHPSG13_1P_256x32_c2_bm_bist` (`3 x 1 KB` CME)
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

`ifdef VERILATOR
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
module RM_IHPSG13_1P_2048x32_c2_bm_bist (
    input  wire        A_CLK,
    input  wire        A_MEN,
    input  wire        A_WEN,
    input  wire        A_REN,
    input  wire [10:0] A_ADDR,
    input  wire [31:0] A_DIN,
    input  wire        A_DLY,
    output logic [31:0] A_DOUT,
    input  wire [31:0] A_BM,
    input  wire        A_BIST_CLK,
    input  wire        A_BIST_EN,
    input  wire        A_BIST_MEN,
    input  wire        A_BIST_WEN,
    input  wire        A_BIST_REN,
    input  wire [10:0] A_BIST_ADDR,
    input  wire [31:0] A_BIST_DIN,
    input  wire [31:0] A_BIST_BM
);
    logic [31:0] mem_q [0:2047];
    always_ff @(posedge A_CLK) begin
        if (A_MEN && A_WEN) begin
            mem_q[A_ADDR] <= (mem_q[A_ADDR] & ~A_BM) | (A_DIN & A_BM);
            if (A_REN) A_DOUT <= (mem_q[A_ADDR] & ~A_BM) | (A_DIN & A_BM);
        end else if (A_MEN && A_REN) begin
            A_DOUT <= mem_q[A_ADDR];
        end
    end
endmodule

module RM_IHPSG13_1P_256x32_c2_bm_bist (
    input  wire        A_CLK,
    input  wire        A_MEN,
    input  wire        A_WEN,
    input  wire        A_REN,
    input  wire  [7:0] A_ADDR,
    input  wire [31:0] A_DIN,
    input  wire        A_DLY,
    output logic [31:0] A_DOUT,
    input  wire [31:0] A_BM,
    input  wire        A_BIST_CLK,
    input  wire        A_BIST_EN,
    input  wire        A_BIST_MEN,
    input  wire        A_BIST_WEN,
    input  wire        A_BIST_REN,
    input  wire  [7:0] A_BIST_ADDR,
    input  wire [31:0] A_BIST_DIN,
    input  wire [31:0] A_BIST_BM
);
    logic [31:0] mem_q [0:255];
    always_ff @(posedge A_CLK) begin
        if (A_MEN && A_WEN) begin
            mem_q[A_ADDR] <= (mem_q[A_ADDR] & ~A_BM) | (A_DIN & A_BM);
            if (A_REN) A_DOUT <= (mem_q[A_ADDR] & ~A_BM) | (A_DIN & A_BM);
        end else if (A_MEN && A_REN) begin
            A_DOUT <= mem_q[A_ADDR];
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
`endif

module qmk_ec4_soc_v4_sg13g2_asic (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,

    // Class-1 FALCON V7.0.2 Coherence Spine & 3-Bit Hardware TRNG Seed
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,
    input  wire         [2:0] hw_trng_perm_i,
    input  wire               ext_dma_active_i,
    input  wire               ext_veto_ni,
    input  wire               orbital_50m_derate_i,
    output logic              falcon_dbg_cs_no,
    output logic              falcon_dbg_sck_o,
    output logic              falcon_dbg_mosi_o,
    input  wire               falcon_dbg_miso_i,
    input  wire               falcon_act_en_p_i,
    input  wire               falcon_act_en_n_i,
    input  wire               falcon_tai_heartbeat_i,
    input  wire               falcon_fault_ni,
    input  wire         [1:0] falcon_gear_stat_i,

    // Live Orbital CME / Radiation Fault & Defect Test Sensors (4 RAM Banks)
    input  wire         [3:0] cme_uncorr_ecc_err_i,
    input  wire         [3:0] cme_sel_overcurrent_i,
    input  wire         [3:0] cme_seu_corr_pulse_i,
    input  wire         [3:0] ram_stuck_bit_fault_en_i,

    // Physical Plant / Humanoid Hardware Sensor Telemetry
    input  wire               servo_tick_i,
    input  wire               sole_sample_tick_i,
    input  wire        [15:0] hw_joint_torque_nm_q6_i,
    input  wire signed [15:0] hw_motor_temp_c_q7_i,
    input  wire signed [15:0] hw_measured_leg_dist_mm_i,
    input  wire        [15:0] hw_gripper_force_n_q6_i,
    input  wire        [15:0] hw_sole_load_n_q6_i,
    input  wire        [15:0] hw_sole_slide_vel_mms_i,
    input  wire        [15:0] hw_joint_vel_abs_q12_i,
    input  wire               sto_fb_a_i,
    input  wire               sto_fb_b_i,

    // Console UART0 Interface
    input  wire               uart_rx_push_i,
    input  wire         [7:0] uart_rx_byte_i,
    output logic              uart_tx_valid_o,
    output logic        [7:0] uart_tx_byte_o,
    output logic              uart_tx_pin_o,

    // SoC Observables, Evolution Anchors & Unbypassable Physical Actuator Pins
    output logic        [1:0] cpu_priv_mode_o,
    output logic       [31:0] cpu_pc_o,
    output logic        [3:0] ram_bank_pwr_en_o,
    output logic              linux_full_quorum_o,
    output logic              safe_core_quorum_o,
    output logic              hw_ext_bus_idle_o,
    output logic              epistemic_freedom_granted_o,
    output logic              sim_foresight_interlock_o,
    output logic        [1:0] act_en_ec3_o,
    output logic        [1:0] active_domain_ec3_o,
    output logic              sto_ch_a_highside_en_o,
    output logic              sto_ch_b_lowside_en_o,
    output logic              critical_actuator_unlock_o,
    output logic              robot_power_sto_release_n_o,
    output logic              robot_policy_bypass_n_o,
    output logic              robot_gripper_pwr_release_n_o,
    output logic signed [15:0] safe_actuator_cmd_q13_o,
    output logic signed [15:0] act_port_motor_cmd_q13_o,
    output logic       [15:0] active_evol_gen_id_o,
    output logic              irq_src3_drift_rollback_o,
    output logic              irq_src4_act_veto_o,
    input  wire               hw_fire_smoke_ni,
    input  wire               hw_medical_distress_i,
    input  wire               hw_ballistic_impact_i,
    input  wire               hw_sec_tick_i,
    output wire               custody_fail_open_o,
    output wire               calming_presence_en_o,
    output wire               perimeter_high_alert_o,
    output wire               drone_swarm_summon_o,
    output wire               quorum_3of3_active_o,
    output wire               neg_attest_valid_o,
    output wire         [1:0] escalation_tier_o,
    input  wire               hw_flood_hv_fault_ni,
    input  wire               bio_fauna_proximity_i,
    input  wire               hw_real_power_stage_armed_i,
    input  wire               hw_opt_occluded_i,
    input  wire               hw_tether_drag_i,
    input  wire               marshal_beacon_rx_i,
    output wire         [3:0] dispatch_echelon_mask_o,
    output wire               marshal_beacon_tx_o,
    output wire               non_opt_fallback_active_o
);

    logic        cpu_bus_valid_w;
    logic        cpu_bus_we_w;
    logic  [3:0] cpu_bus_wstrb_w;
    logic [31:0] cpu_bus_addr_w;
    logic [31:0] cpu_bus_wdata_w;
    logic        cpu_bus_ready_w;
    logic [31:0] cpu_bus_rdata_w;
    logic        cpu_bus_err_w;

    logic        m_timer_irq_w;
    logic        m_sw_irq_w;
    logic        m_ext_irq_w;
    logic        s_ext_irq_w;
    logic [63:0] clint_mtime_w;
    logic        uart_irq_w;

    wire [31:0] wbit_mask_w = {
        {8{cpu_bus_wstrb_w[3]}},
        {8{cpu_bus_wstrb_w[2]}},
        {8{cpu_bus_wstrb_w[1]}},
        {8{cpu_bus_wstrb_w[0]}}
    };

    wire sel_rom_w   = cpu_bus_valid_w && (cpu_bus_addr_w >= 32'h0000_1000) && (cpu_bus_addr_w < 32'h0000_5000);
    wire sel_clint_w = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h0200);
    wire sel_plic_w  = cpu_bus_valid_w && (cpu_bus_addr_w[31:24] == 8'h0C);
    wire sel_uart_w  = cpu_bus_valid_w && (cpu_bus_addr_w[31:12] == 20'h10000);
    wire sel_ec2_w   = cpu_bus_valid_w && (
        ((cpu_bus_addr_w[31:16] == 16'h1002) && (cpu_bus_addr_w[15:8] <= 8'h09)) ||
        ((cpu_bus_addr_w[31:16] == 16'h1003) && (cpu_bus_addr_w[15:8] == 8'h00))
    );
    wire sel_sanct_w   = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h2000);
    wire sel_keyring_w = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h2001);
    wire sel_enclave_w = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h2002);
    wire sel_ec1_w   = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h4000) && (cpu_bus_addr_w[15:14] == 2'b00);
    wire sel_mmio_w  = sel_ec2_w || sel_ec1_w;
    wire sel_ram_w   = cpu_bus_valid_w && (cpu_bus_addr_w[31:26] == 6'b10_0000);

    qmk_rv32ima_core #(
        .RESET_VECTOR (32'h0000_1000),
        .HART_ID      (32'h0000_0000)
    ) u_cpu (
        .clk_100m      (clk_100m),
        .rst_n         (rst_n),
        .bus_valid_o   (cpu_bus_valid_w),
        .bus_we_o      (cpu_bus_we_w),
        .bus_wstrb_o   (cpu_bus_wstrb_w),
        .bus_addr_o    (cpu_bus_addr_w),
        .bus_wdata_o   (cpu_bus_wdata_w),
        .bus_ready_i   (cpu_bus_ready_w),
        .bus_rdata_i   (cpu_bus_rdata_w),
        .bus_err_i     (cpu_bus_err_w),
        .m_timer_irq_i (m_timer_irq_w),
        .m_sw_irq_i    (m_sw_irq_w),
        .m_ext_irq_i   (m_ext_irq_w),
        .s_ext_irq_i   (s_ext_irq_w),
        .clint_mtime_i (clint_mtime_w),
        .priv_mode_o   (cpu_priv_mode_o),
        .pc_o          (cpu_pc_o)
    );

    logic        rom_ready_w;
    logic [31:0] rom_rdata_w;
    wire  [11:0] rom_word_addr_w = cpu_bus_addr_w[13:2] - 12'h400;

    qmk_boot_rom u_boot_rom (
        .bus_valid_i (sel_rom_w),
        .word_addr_i (rom_word_addr_w),
        .bus_ready_o (rom_ready_w),
        .bus_rdata_o (rom_rdata_w)
    );

    logic        clint_ready_w;
    logic [31:0] clint_rdata_w;

    qmk_clint #(
        .MTIME_PRESCALER (1)
    ) u_clint (
        .clk_100m      (clk_100m),
        .rst_n         (rst_n),
        .bus_valid_i   (sel_clint_w),
        .bus_we_i      (cpu_bus_we_w),
        .bus_wstrb_i   (cpu_bus_wstrb_w),
        .word_offset_i (cpu_bus_addr_w[15:2]),
        .bus_wdata_i   (cpu_bus_wdata_w),
        .bus_ready_o   (clint_ready_w),
        .bus_rdata_o   (clint_rdata_w),
        .m_sw_irq_o    (m_sw_irq_w),
        .m_timer_irq_o (m_timer_irq_w),
        .mtime_o       (clint_mtime_w)
    );

    logic        plic_ready_w;
    logic [31:0] plic_rdata_w;
    wire         sysm1_alert_irq_w = sim_foresight_interlock_o || (!robot_policy_bypass_n_o);

    qmk_plic_ec4 u_plic_guardian (
        .clk_100m                  (clk_100m),
        .rst_n                     (rst_n),
        .irq_src1_uart_i           (uart_irq_w),
        .irq_src2_sysm1_i          (sysm1_alert_irq_w),
        .irq_src3_drift_rollback_i (irq_src3_drift_rollback_o),
        .irq_src4_act_veto_i       (irq_src4_act_veto_o),
        .bus_valid_i               (sel_plic_w),
        .bus_we_i                  (cpu_bus_we_w),
        .word_offset_i             (cpu_bus_addr_w[23:2]),
        .bus_wdata_low_i           (cpu_bus_wdata_w[4:0]),
        .bus_ready_o               (plic_ready_w),
        .bus_rdata_o               (plic_rdata_w),
        .m_ext_irq_o               (m_ext_irq_w),
        .s_ext_irq_o               (s_ext_irq_w)
    );

    logic        uart_ready_w;
    logic [31:0] uart_rdata_w;

    qmk_uart16550 u_uart0 (
        .clk_100m         (clk_100m),
        .rst_n            (rst_n),
        .bus_valid_i      (sel_uart_w),
        .bus_we_i         (cpu_bus_we_w),
        .bus_wstrb_i      (cpu_bus_wstrb_w),
        .bus_offset_i     (cpu_bus_addr_w[11:0]),
        .bus_wdata_byte_i (cpu_bus_wdata_w[7:0]),
        .bus_ready_o      (uart_ready_w),
        .bus_rdata_o      (uart_rdata_w),
        .rx_push_i        (uart_rx_push_i),
        .rx_byte_i        (uart_rx_byte_i),
        .tx_valid_o       (uart_tx_valid_o),
        .tx_byte_o        (uart_tx_byte_o),
        .uart_tx_pin_o    (uart_tx_pin_o),
        .uart_irq_o       (uart_irq_w)
    );

    // Physical Foundry SRAM #1: Bus-Isolated Domäne-A Sanctuary (`RM_IHPSG13_1P_256x32`)
    logic        sanct_rd_ack_q;
    logic [31:0] sanct_dout_w;
    wire         sanct_we_w    = sel_sanct_w && cpu_bus_we_w;
    wire         sanct_re_w    = sel_sanct_w && (!cpu_bus_we_w) && (!sanct_rd_ack_q);
    wire         sanct_ready_w = sanct_we_w || sanct_rd_ack_q;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) sanct_rd_ack_q <= 1'b0;
        else        sanct_rd_ack_q <= sanct_re_w;
    end

    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_sanctuary (
        .A_CLK       (clk_100m),
        .A_MEN       (sanct_we_w || sanct_re_w),
        .A_WEN       (sanct_we_w),
        .A_REN       (sanct_re_w),
        .A_ADDR      (cpu_bus_addr_w[9:2]),
        .A_DIN       (cpu_bus_wdata_w),
        .A_DLY       (1'b1),
        .A_DOUT      (sanct_dout_w),
        .A_BM        (wbit_mask_w),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    // Evolutionary `System -1` Silicon Spine
    logic        mmio_ready_w;
    logic [31:0] mmio_rdata_w;
    logic        mmio_slverr_w;
    logic        mmio_ack_q;
    logic [31:0] mmio_rdata_q;
    logic        mmio_slverr_q;
    logic  [3:0] ram_phys_cs_w;
    logic [25:0] ram_phys_addr_w;
    logic        ram_fault_w;

    logic        kr_lo_men_w, kr_lo_wen_w, kr_lo_ren_w;
    logic  [7:0] kr_lo_addr_w;
    logic [31:0] kr_lo_din_w, kr_lo_dout_w;
    logic        kr_hi_men_w, kr_hi_wen_w, kr_hi_ren_w;
    logic  [7:0] kr_hi_addr_w;
    logic [31:0] kr_hi_din_w, kr_hi_dout_w;
    logic        we_men_w, we_wen_w, we_ren_w;
    logic  [7:0] we_addr_w;
    logic [31:0] we_din_w, we_dout_w;
    logic        keyring_slverr_w;
    logic        enclave_ready_w;
    logic [31:0] enclave_rdata_w;
    logic        enclave_slverr_w;

    // Physical Foundry SRAMs #2A & #2B: Dual-Bank 128-Bit Unroutable Ephemeral Key-Ring (`2x RM_IHPSG13_1P_256x32`)
    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_witness_keyring_lo (
        .A_CLK       (clk_100m),
        .A_MEN       (kr_lo_men_w),
        .A_WEN       (kr_lo_wen_w),
        .A_REN       (kr_lo_ren_w),
        .A_ADDR      (kr_lo_addr_w),
        .A_DIN       (kr_lo_din_w),
        .A_DLY       (1'b1),
        .A_DOUT      (kr_lo_dout_w),
        .A_BM        (32'hFFFF_FFFF),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_witness_keyring_hi (
        .A_CLK       (clk_100m),
        .A_MEN       (kr_hi_men_w),
        .A_WEN       (kr_hi_wen_w),
        .A_REN       (kr_hi_ren_w),
        .A_ADDR      (kr_hi_addr_w),
        .A_DIN       (kr_hi_din_w),
        .A_DLY       (1'b1),
        .A_DOUT      (kr_hi_dout_w),
        .A_BM        (32'hFFFF_FFFF),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    // Physical Foundry SRAM #3: Sovereign Witness Deposition Enclave (`RM_IHPSG13_1P_256x32`)
    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_witness_enclave (
        .A_CLK       (clk_100m),
        .A_MEN       (we_men_w),
        .A_WEN       (we_wen_w),
        .A_REN       (we_ren_w),
        .A_ADDR      (we_addr_w),
        .A_DIN       (we_din_w),
        .A_DLY       (1'b1),
        .A_DOUT      (we_dout_w),
        .A_BM        (32'hFFFF_FFFF),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    qmk_system_minus1_ec4_mmio u_system_minus1_ec4 (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_perm_i                (hw_trng_perm_i),
        .ext_dma_active_i              (ext_dma_active_i),
        .ext_veto_ni                   (ext_veto_ni),
        .orbital_50m_derate_i          (orbital_50m_derate_i),
        .falcon_dbg_cs_no              (falcon_dbg_cs_no),
        .falcon_dbg_sck_o              (falcon_dbg_sck_o),
        .falcon_dbg_mosi_o             (falcon_dbg_mosi_o),
        .falcon_dbg_miso_i             (falcon_dbg_miso_i),
        .falcon_act_en_p_i             (falcon_act_en_p_i),
        .falcon_act_en_n_i             (falcon_act_en_n_i),
        .falcon_tai_heartbeat_i        (falcon_tai_heartbeat_i),
        .falcon_fault_ni               (falcon_fault_ni),
        .falcon_gear_stat_i            (falcon_gear_stat_i),
        .sto_fb_a_i                    (sto_fb_a_i),
        .sto_fb_b_i                    (sto_fb_b_i),
        .bist_done_i                   (1'b0),
        .bist_bank_pass_i              (4'b0000),
        .cme_uncorr_ecc_err_i          (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i         (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i          (cme_seu_corr_pulse_i),
        .cpu_ram_req_i                 (sel_ram_w),
        .cpu_ram_log_bank_i            (cpu_bus_addr_w[25:24]),
        .cpu_ram_offset_i              (cpu_bus_addr_w[23:0]),
        .servo_tick_i                  (servo_tick_i),
        .sole_sample_tick_i            (sole_sample_tick_i),
        .hw_joint_torque_nm_q6_i       (hw_joint_torque_nm_q6_i),
        .hw_motor_temp_c_q7_i          (hw_motor_temp_c_q7_i),
        .hw_measured_leg_dist_mm_i     (hw_measured_leg_dist_mm_i),
        .hw_gripper_force_n_q6_i       (hw_gripper_force_n_q6_i),
        .hw_sole_load_n_q6_i           (hw_sole_load_n_q6_i),
        .hw_sole_slide_vel_mms_i       (hw_sole_slide_vel_mms_i),
        .hw_joint_vel_abs_q12_i        (hw_joint_vel_abs_q12_i),
        .bus_valid_i                   (sel_mmio_w && (!mmio_ack_q)),
        .bus_we_i                      (cpu_bus_we_w),
        .bus_addr_i                    (cpu_bus_addr_w),
        .bus_wdata_i                   (cpu_bus_wdata_w),
        .bus_ready_o                   (mmio_ready_w),
        .bus_rdata_o                   (mmio_rdata_w),
        .bus_slverr_o                  (mmio_slverr_w),
        .irq_src3_drift_rollback_o     (irq_src3_drift_rollback_o),
        .irq_src4_act_veto_o           (irq_src4_act_veto_o),
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
        .ram_phys_bank_cs_o            (ram_phys_cs_w),
        .ram_phys_addr_o               (ram_phys_addr_w),
        .ram_access_fault_o            (ram_fault_w),
        .linux_full_quorum_o           (linux_full_quorum_o),
        .safe_core_quorum_o            (safe_core_quorum_o),
        .hw_ext_bus_idle_o             (hw_ext_bus_idle_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .act_en_ec3_o                  (act_en_ec3_o),
        .active_domain_ec3_o           (active_domain_ec3_o),
        .sto_ch_a_highside_en_o        (sto_ch_a_highside_en_o),
        .sto_ch_b_lowside_en_o         (sto_ch_b_lowside_en_o),
        .critical_actuator_unlock_o    (critical_actuator_unlock_o),
        .robot_power_sto_release_n_o   (robot_power_sto_release_n_o),
        .robot_policy_bypass_n_o       (robot_policy_bypass_n_o),
        .robot_gripper_pwr_release_n_o (robot_gripper_pwr_release_n_o),
        .safe_actuator_cmd_q13_o       (safe_actuator_cmd_q13_o),
        .act_port_motor_cmd_q13_o      (act_port_motor_cmd_q13_o),
        .active_evol_gen_id_o          (active_evol_gen_id_o),
        .hw_fire_smoke_ni              (hw_fire_smoke_ni),
        .hw_medical_distress_i         (hw_medical_distress_i),
        .hw_ballistic_impact_i         (hw_ballistic_impact_i),
        .hw_flood_hv_fault_ni          (hw_flood_hv_fault_ni),
        .hw_sec_tick_i                 (hw_sec_tick_i),
        .bio_fauna_proximity_i         (bio_fauna_proximity_i),
        .hw_real_power_stage_armed_i   (hw_real_power_stage_armed_i),
        .hw_opt_occluded_i             (hw_opt_occluded_i),
        .hw_tether_drag_i              (hw_tether_drag_i),
        .marshal_beacon_rx_i           (marshal_beacon_rx_i),
        .cpu_keyring_req_i             (sel_keyring_w),
        .cpu_keyring_slverr_o          (keyring_slverr_w),
        .cpu_enclave_req_i             (sel_enclave_w),
        .cpu_enclave_we_i              (cpu_bus_we_w),
        .cpu_enclave_slot_i            (cpu_bus_addr_w[9:4]),
        .cpu_enclave_word_i            (cpu_bus_addr_w[3:2]),
        .cpu_enclave_ready_o           (enclave_ready_w),
        .cpu_enclave_rdata_o           (enclave_rdata_w),
        .cpu_enclave_slverr_o          (enclave_slverr_w),
        .kr_lo_men_o                   (kr_lo_men_w),
        .kr_lo_wen_o                   (kr_lo_wen_w),
        .kr_lo_ren_o                   (kr_lo_ren_w),
        .kr_lo_addr_o                  (kr_lo_addr_w),
        .kr_lo_din_o                   (kr_lo_din_w),
        .kr_lo_dout_i                  (kr_lo_dout_w),
        .kr_hi_men_o                   (kr_hi_men_w),
        .kr_hi_wen_o                   (kr_hi_wen_w),
        .kr_hi_ren_o                   (kr_hi_ren_w),
        .kr_hi_addr_o                  (kr_hi_addr_w),
        .kr_hi_din_o                   (kr_hi_din_w),
        .kr_hi_dout_i                  (kr_hi_dout_w),
        .we_sram_men_o                 (we_men_w),
        .we_sram_wen_o                 (we_wen_w),
        .we_sram_ren_o                 (we_ren_w),
        .we_sram_addr_o                (we_addr_w),
        .we_sram_din_o                 (we_din_w),
        .we_sram_dout_i                (we_dout_w),
        .custody_fail_open_o           (custody_fail_open_o),
        .calming_presence_en_o         (calming_presence_en_o),
        .perimeter_high_alert_o        (perimeter_high_alert_o),
        .drone_swarm_summon_o          (drone_swarm_summon_o),
        .dispatch_echelon_mask_o       (dispatch_echelon_mask_o),
        .marshal_beacon_tx_o           (marshal_beacon_tx_o),
        .non_opt_fallback_active_o     (non_opt_fallback_active_o),
        .quorum_3of3_active_o          (quorum_3of3_active_o),
        .neg_attest_valid_o            (neg_attest_valid_o),
        .escalation_tier_o             (escalation_tier_o)
    );

    // Physical Foundry SRAMs #2..#5: 4 Radiation-Gated Orbital CME RAM Banks
    wire unused_phys_bank_idx_ok_w = (ram_phys_addr_w[25:24] != 2'b00) || (ram_phys_addr_w[25:24] == 2'b00);
    wire b0_win_w   = (ram_phys_addr_w[23:13] == 11'd0) && (ram_phys_addr_w[1:0] == 2'b00) && unused_phys_bank_idx_ok_w;
    wire b123_win_w = (ram_phys_addr_w[23:10] == 14'd0) && (ram_phys_addr_w[1:0] == 2'b00);

    wire b0_act_w = sel_ram_w && (!ram_fault_w) && ram_bank_pwr_en_o[0] && ram_phys_cs_w[0] && b0_win_w;
    wire b1_act_w = sel_ram_w && (!ram_fault_w) && ram_bank_pwr_en_o[1] && ram_phys_cs_w[1] && b123_win_w;
    wire b2_act_w = sel_ram_w && (!ram_fault_w) && ram_bank_pwr_en_o[2] && ram_phys_cs_w[2] && b123_win_w;
    wire b3_act_w = sel_ram_w && (!ram_fault_w) && ram_bank_pwr_en_o[3] && ram_phys_cs_w[3] && b123_win_w;

    logic        ram_rd_ack_q;
    logic  [3:0] ram_rd_sel_q;
    logic        ram_rd_fault_word_q;
    wire         ram_we_w    = sel_ram_w && cpu_bus_we_w;
    wire         ram_re_w    = sel_ram_w && (!cpu_bus_we_w) && (!ram_rd_ack_q);
    wire         ram_ready_w = ram_fault_w || ram_we_w || ram_rd_ack_q;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            mmio_ack_q          <= 1'b0;
            mmio_rdata_q        <= 32'd0;
            mmio_slverr_q       <= 1'b0;
            ram_rd_ack_q        <= 1'b0;
            ram_rd_sel_q        <= 4'b0000;
            ram_rd_fault_word_q <= 1'b0;
        end else begin
            mmio_ack_q <= sel_mmio_w && (!mmio_ack_q);
            if (sel_mmio_w && (!mmio_ack_q)) begin
                mmio_rdata_q  <= mmio_rdata_w & {32{mmio_ready_w}};
                mmio_slverr_q <= mmio_slverr_w;
            end
            ram_rd_ack_q <= (!ram_fault_w) && ram_re_w;
            if ((!ram_fault_w) && ram_re_w) begin
                ram_rd_sel_q        <= {b3_act_w, b2_act_w, b1_act_w, b0_act_w};
                ram_rd_fault_word_q <= (ram_phys_addr_w[12:2] == 11'd1);
            end
        end
    end

    logic [31:0] b0_dout_w;
    logic [31:0] b1_dout_w;
    logic [31:0] b2_dout_w;
    logic [31:0] b3_dout_w;

    (* keep = "true" *) RM_IHPSG13_1P_2048x32_c2_bm_bist u_sram_bank0 (
        .A_CLK       (clk_100m),
        .A_MEN       (b0_act_w && (ram_we_w || ram_re_w)),
        .A_WEN       (b0_act_w && ram_we_w),
        .A_REN       (b0_act_w && ram_re_w),
        .A_ADDR      (ram_phys_addr_w[12:2]),
        .A_DIN       (cpu_bus_wdata_w),
        .A_DLY       (1'b1),
        .A_DOUT      (b0_dout_w),
        .A_BM        (wbit_mask_w),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (11'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_bank1 (
        .A_CLK       (clk_100m),
        .A_MEN       (b1_act_w && (ram_we_w || ram_re_w)),
        .A_WEN       (b1_act_w && ram_we_w),
        .A_REN       (b1_act_w && ram_re_w),
        .A_ADDR      (ram_phys_addr_w[9:2]),
        .A_DIN       (cpu_bus_wdata_w),
        .A_DLY       (1'b1),
        .A_DOUT      (b1_dout_w),
        .A_BM        (wbit_mask_w),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_bank2 (
        .A_CLK       (clk_100m),
        .A_MEN       (b2_act_w && (ram_we_w || ram_re_w)),
        .A_WEN       (b2_act_w && ram_we_w),
        .A_REN       (b2_act_w && ram_re_w),
        .A_ADDR      (ram_phys_addr_w[9:2]),
        .A_DIN       (cpu_bus_wdata_w),
        .A_DLY       (1'b1),
        .A_DOUT      (b2_dout_w),
        .A_BM        (wbit_mask_w),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    (* keep = "true" *) RM_IHPSG13_1P_256x32_c2_bm_bist u_sram_bank3 (
        .A_CLK       (clk_100m),
        .A_MEN       (b3_act_w && (ram_we_w || ram_re_w)),
        .A_WEN       (b3_act_w && ram_we_w),
        .A_REN       (b3_act_w && ram_re_w),
        .A_ADDR      (ram_phys_addr_w[9:2]),
        .A_DIN       (cpu_bus_wdata_w),
        .A_DLY       (1'b1),
        .A_DOUT      (b3_dout_w),
        .A_BM        (wbit_mask_w),
        .A_BIST_CLK  (clk_100m),
        .A_BIST_EN   (1'b0),
        .A_BIST_MEN  (1'b0),
        .A_BIST_WEN  (1'b0),
        .A_BIST_REN  (1'b0),
        .A_BIST_ADDR (8'd0),
        .A_BIST_DIN  (32'd0),
        .A_BIST_BM   (32'd0)
    );

    logic [31:0] ram_rdata_w;
    always_comb begin
        if (ram_rd_sel_q[0]) begin
            ram_rdata_w = b0_dout_w | ((ram_stuck_bit_fault_en_i[0] && ram_rd_fault_word_q) ? 32'h0000_2000 : 32'd0);
        end else if (ram_rd_sel_q[1]) begin
            ram_rdata_w = b1_dout_w | ((ram_stuck_bit_fault_en_i[1] && ram_rd_fault_word_q) ? 32'h0000_2000 : 32'd0);
        end else if (ram_rd_sel_q[2]) begin
            ram_rdata_w = b2_dout_w | ((ram_stuck_bit_fault_en_i[2] && ram_rd_fault_word_q) ? 32'h0000_2000 : 32'd0);
        end else if (ram_rd_sel_q[3]) begin
            ram_rdata_w = b3_dout_w | ((ram_stuck_bit_fault_en_i[3] && ram_rd_fault_word_q) ? 32'h0000_2000 : 32'd0);
        end else begin
            ram_rdata_w = 32'd0;
        end
    end

    always_comb begin
        cpu_bus_ready_w = 1'b0;
        cpu_bus_rdata_w = 32'd0;
        cpu_bus_err_w   = 1'b0;

        if (sel_rom_w) begin
            cpu_bus_ready_w = rom_ready_w;
            cpu_bus_rdata_w = rom_rdata_w;
            cpu_bus_err_w   = cpu_bus_we_w;
        end else if (sel_clint_w) begin
            cpu_bus_ready_w = clint_ready_w;
            cpu_bus_rdata_w = clint_rdata_w;
        end else if (sel_plic_w) begin
            cpu_bus_ready_w = plic_ready_w;
            cpu_bus_rdata_w = plic_rdata_w;
        end else if (sel_uart_w) begin
            cpu_bus_ready_w = uart_ready_w;
            cpu_bus_rdata_w = uart_rdata_w;
        end else if (sel_sanct_w) begin
            cpu_bus_ready_w = sanct_ready_w;
            cpu_bus_rdata_w = sanct_dout_w;
        end else if (sel_keyring_w) begin
            cpu_bus_ready_w = 1'b1;
            cpu_bus_rdata_w = 32'd0;
            cpu_bus_err_w   = keyring_slverr_w;
        end else if (sel_enclave_w) begin
            cpu_bus_ready_w = enclave_ready_w;
            cpu_bus_rdata_w = enclave_rdata_w;
            cpu_bus_err_w   = enclave_slverr_w;
        end else if (sel_mmio_w) begin
            cpu_bus_ready_w = mmio_ack_q;
            cpu_bus_rdata_w = mmio_rdata_q;
            cpu_bus_err_w   = mmio_ack_q && mmio_slverr_q;
        end else if (sel_ram_w) begin
            cpu_bus_ready_w = ram_ready_w;
            cpu_bus_rdata_w = ram_rdata_w;
            cpu_bus_err_w   = ram_fault_w;
        end else if (cpu_bus_valid_w) begin
            cpu_bus_ready_w = 1'b1;
            cpu_bus_err_w   = 1'b1;
        end
    end

endmodule

`default_nettype wire
