// =============================================================================
// rtl/soc/qmk_sovereign_soc_top.sv
//
// QMK-SOVEREIGN-SOC-V1 — 100.0 MHz Unified `100 % MIT` RISC-V (`RV32IMA + Sv32`)
// & `System -1` Cyber-Physical Guardian System-on-Chip
//
// Unifies on One Deterministic Die:
//   - Domain A (`Ω_Epistemic`):
//     * `qmk_rv32ima_core`   : `RV32IMA_Zicsr_Zifencei` + `M/S/U` + `Sv32` MMU
//     * `qmk_boot_rom`       : `0x0000_1000` (16 KB: March-C- BIST + Nonce-DIT-2 + Linux Hook)
//     * `qmk_clint`          : `0x0200_0000` (64 KB: Timer & Software Interrupts)
//     * `qmk_plic`           : `0x0C00_0000` (16 MB: M/S Platform Interrupt Controller)
//     * `qmk_uart16550`      : `0x1000_0000` (4 KB : `NS16550A` Serial Console `ttyS0`)
//     * `qmk_sanctuary_sram` : `0x2000_0000` (Bus-Isolated Falsifiable-Physics & Math SRAM)
//     * `qmk_four_bank_ram`  : `0x8000_0000` (4 Independent Radiation-Gated RAM Banks)
//   - Domain B (`∂Ω_Actuation` — `System -1` Silicon Spine @ `0x4000_0000`):
//     * `FALCON V7.0.2` Coherence Anchor + `RAD-BANK-GUARD` Orbital CME Bank Remapper
//     * `STAGE6-BOOT-01 (REV-1.2)` Counterfactual Foresight Interlock (`H_sim > 0 -> VETO`)
//     * `ACPA + ODOS-3` 4D-LHS Noether Conservation Oracle & `INV-ACPA-04` Anti-Tumor
//     * `ROBOT-GATE-01` Passivity Energy Tank & `< 9 ns` `STO` vs `SS1/SS2` `Safe-Crouch`
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_sovereign_soc_top #(
    parameter int SANCT_ADDR_W    = 12, // 16 KB Sanctuary SRAM default (14 -> 64 KB)
    parameter int RAM_BANK_WORD_W = 12, // 16 KB/bank in fast RTL TB; 22 -> 16 MB/bank (64 MB) in Linux Verilator
    parameter int CLINT_PRESCALER = 1   // 1 in RTL TB; 32..100 for realistic 1..3 MHz CLINT mtime in Linux boot
) (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,

    // Class-1 FALCON V7.0.2 Coherence Spine & Hardware TRNG Nonce
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,
    input  wire         [1:0] hw_trng_nonce_i,
    input  wire               ext_dma_active_i,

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

    // Console UART0 Interface
    input  wire               uart_rx_push_i,
    input  wire         [7:0] uart_rx_byte_i,
    output logic              uart_tx_valid_o,
    output logic        [7:0] uart_tx_byte_o,
    output logic              uart_tx_pin_o,

    // SoC Observables & Unbypassable Physical World Actuator Pins
    output logic        [1:0] cpu_priv_mode_o,
    output logic       [31:0] cpu_pc_o,
    output logic        [3:0] ram_bank_pwr_en_o,
    output logic              linux_full_quorum_o,
    output logic              safe_core_quorum_o,
    output logic              hw_ext_bus_idle_o,
    output logic              epistemic_freedom_granted_o,
    output logic              sim_foresight_interlock_o,
    output logic              critical_actuator_unlock_o,
    output logic              robot_power_sto_release_n_o,
    output logic              robot_policy_bypass_n_o,
    output logic              robot_gripper_pwr_release_n_o,
    output logic signed [15:0] safe_actuator_cmd_q13_o
);

    // -------------------------------------------------------------------------
    // CPU Unified Physical Bus Signals
    // -------------------------------------------------------------------------
    logic        cpu_bus_valid_w;
    logic        cpu_bus_we_w;
    logic  [3:0] cpu_bus_wstrb_w;
    logic [31:0] cpu_bus_addr_w;
    logic [31:0] cpu_bus_wdata_w;
    logic        cpu_bus_ready_w;
    logic [31:0] cpu_bus_rdata_w;
    logic        cpu_bus_err_w;

    // Interrupt & Time Interconnect
    logic        m_timer_irq_w;
    logic        m_sw_irq_w;
    logic        m_ext_irq_w;
    logic        s_ext_irq_w;
    logic [63:0] clint_mtime_w;
    logic        uart_irq_w;

    // -------------------------------------------------------------------------
    // 32-Bit Physical Address Decode Crossbar
    // -------------------------------------------------------------------------
    wire sel_rom_w   = cpu_bus_valid_w && (cpu_bus_addr_w >= 32'h0000_1000) && (cpu_bus_addr_w < 32'h0000_5000);
    wire sel_clint_w = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h0200);
    wire sel_plic_w  = cpu_bus_valid_w && (cpu_bus_addr_w[31:24] == 8'h0C);
    wire sel_uart_w  = cpu_bus_valid_w && (cpu_bus_addr_w[31:12] == 20'h10000);
    wire sel_sanct_w = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h2000);
    wire sel_mmio_w  = cpu_bus_valid_w && (cpu_bus_addr_w[31:16] == 16'h4000) && (cpu_bus_addr_w[15:14] == 2'b00);
    wire sel_ram_w   = cpu_bus_valid_w && (cpu_bus_addr_w[31:26] == 6'b10_0000);

    // -------------------------------------------------------------------------
    // 1. `100 % MIT` `RV32IMA + Sv32` Processor Core
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // 2. Boot-ROM (`0x0000_1000`: March-C- BIST + Nonce-DIT-2 + Linux Hook)
    // -------------------------------------------------------------------------
    logic        rom_ready_w;
    logic [31:0] rom_rdata_w;
    wire  [11:0] rom_word_addr_w = cpu_bus_addr_w[13:2] - 12'h400;

    qmk_boot_rom u_boot_rom (
        .bus_valid_i (sel_rom_w),
        .word_addr_i (rom_word_addr_w),
        .bus_ready_o (rom_ready_w),
        .bus_rdata_o (rom_rdata_w)
    );

    // -------------------------------------------------------------------------
    // 3. CLINT (`0x0200_0000`), PLIC (`0x0C00_0000`), UART16550 (`0x1000_0000`)
    // -------------------------------------------------------------------------
    logic        clint_ready_w;
    logic [31:0] clint_rdata_w;

    qmk_clint #(
        .MTIME_PRESCALER (CLINT_PRESCALER)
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

    qmk_plic u_plic (
        .clk_100m         (clk_100m),
        .rst_n            (rst_n),
        .irq_src1_uart_i  (uart_irq_w),
        .irq_src2_sysm1_i (sysm1_alert_irq_w),
        .bus_valid_i      (sel_plic_w),
        .bus_we_i         (cpu_bus_we_w),
        .word_offset_i    (cpu_bus_addr_w[23:2]),
        .bus_wdata_low_i  (cpu_bus_wdata_w[2:0]),
        .bus_ready_o      (plic_ready_w),
        .bus_rdata_o      (plic_rdata_w),
        .m_ext_irq_o      (m_ext_irq_w),
        .s_ext_irq_o      (s_ext_irq_w)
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
        .rx_push_i     (uart_rx_push_i),
        .rx_byte_i     (uart_rx_byte_i),
        .tx_valid_o    (uart_tx_valid_o),
        .tx_byte_o     (uart_tx_byte_o),
        .uart_tx_pin_o (uart_tx_pin_o),
        .uart_irq_o    (uart_irq_w)
    );

    // -------------------------------------------------------------------------
    // 4. Bus-Isolated Epistemic & Falsifiable-Physics Sanctuary SRAM (`0x2000_0000`)
    // -------------------------------------------------------------------------
    logic        sanct_ready_w;
    logic [31:0] sanct_rdata_w;

    qmk_sanctuary_sram #(
        .ADDR_WIDTH (SANCT_ADDR_W)
    ) u_sanctuary_sram (
        .clk_100m    (clk_100m),
        .bus_valid_i (sel_sanct_w),
        .bus_we_i    (cpu_bus_we_w),
        .bus_wstrb_i (cpu_bus_wstrb_w),
        .word_addr_i (cpu_bus_addr_w[SANCT_ADDR_W+1:2]),
        .bus_wdata_i (cpu_bus_wdata_w),
        .bus_ready_o (sanct_ready_w),
        .bus_rdata_o (sanct_rdata_w)
    );

    // -------------------------------------------------------------------------
    // 5. Domain-B `System -1` Silicon Spine & Orbital CME `RAD-BANK-GUARD`
    // -------------------------------------------------------------------------
    logic        mmio_ready_w;
    logic [31:0] mmio_rdata_w;
    logic  [3:0] ram_phys_cs_w;
    logic [25:0] ram_phys_addr_w;
    logic        ram_fault_w;

    qmk_system_minus1_mmio u_system_minus1_spine (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_nonce_i               (hw_trng_nonce_i),
        .ext_dma_active_i              (ext_dma_active_i),
        .bist_done_i                   (1'b0), // Sealed by Boot-ROM March-C- via 0x4000_0014!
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
        .bus_valid_i                   (sel_mmio_w),
        .bus_we_i                      (cpu_bus_we_w),
        .bus_addr_i                    (cpu_bus_addr_w),
        .bus_wdata_i                   (cpu_bus_wdata_w),
        .bus_ready_o                   (mmio_ready_w),
        .bus_rdata_o                   (mmio_rdata_w),
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
        .ram_phys_bank_cs_o            (ram_phys_cs_w),
        .ram_phys_addr_o               (ram_phys_addr_w),
        .ram_access_fault_o            (ram_fault_w),
        .linux_full_quorum_o           (linux_full_quorum_o),
        .safe_core_quorum_o            (safe_core_quorum_o),
        .hw_ext_bus_idle_o             (hw_ext_bus_idle_o),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .critical_actuator_unlock_o    (critical_actuator_unlock_o),
        .robot_power_sto_release_n_o   (robot_power_sto_release_n_o),
        .robot_policy_bypass_n_o       (robot_policy_bypass_n_o),
        .robot_gripper_pwr_release_n_o (robot_gripper_pwr_release_n_o),
        .safe_actuator_cmd_q13_o       (safe_actuator_cmd_q13_o)
    );

    // -------------------------------------------------------------------------
    // 6. Physical 4-Bank Radiation-Gated Main Memory (`0x8000_0000`)
    // -------------------------------------------------------------------------
    logic [31:0] ram_rdata_w;
    logic        ram_addr_ok_w;
    generate
        if (RAM_BANK_WORD_W < 22) begin : g_sub_bank_window
            assign ram_addr_ok_w = (!sel_ram_w) || (
                ram_phys_cs_w[ram_phys_addr_w[25:24]] &&
                (ram_phys_addr_w[23:RAM_BANK_WORD_W+2] == '0) &&
                (ram_phys_addr_w[1:0] == 2'b00)
            );
        end else begin : g_full_16mb_bank
            assign ram_addr_ok_w = (!sel_ram_w) || (
                ram_phys_cs_w[ram_phys_addr_w[25:24]] &&
                (ram_phys_addr_w[1:0] == 2'b00)
            );
        end
    endgenerate

    qmk_four_bank_ram #(
        .BANK_WORD_ADDR_W (RAM_BANK_WORD_W)
    ) u_main_ram (
        .clk_100m             (clk_100m),
        .bank_pwr_en_i        (ram_bank_pwr_en_o),
        .phys_bank_cs_i       (ram_phys_cs_w & {4{ram_addr_ok_w}}),
        .mem_we_i             (sel_ram_w && cpu_bus_we_w),
        .mem_wstrb_i          (cpu_bus_wstrb_w),
        .bank_word_addr_i     (ram_phys_addr_w[RAM_BANK_WORD_W+1:2]),
        .mem_wdata_i          (cpu_bus_wdata_w),
        .stuck_bit_fault_en_i (ram_stuck_bit_fault_en_i),
        .mem_rdata_o          (ram_rdata_w)
    );

    // -------------------------------------------------------------------------
    // Crossbar Response Multiplexer
    // -------------------------------------------------------------------------
    always_comb begin
        cpu_bus_ready_w = 1'b0;
        cpu_bus_rdata_w = 32'd0;
        cpu_bus_err_w   = 1'b0;

        if (sel_rom_w) begin
            cpu_bus_ready_w = rom_ready_w;
            cpu_bus_rdata_w = rom_rdata_w;
            cpu_bus_err_w   = cpu_bus_we_w; // Boot-ROM is strictly read-only!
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
            cpu_bus_rdata_w = sanct_rdata_w;
        end else if (sel_mmio_w) begin
            cpu_bus_ready_w = mmio_ready_w;
            cpu_bus_rdata_w = mmio_rdata_w;
        end else if (sel_ram_w) begin
            cpu_bus_ready_w = 1'b1;
            cpu_bus_rdata_w = ram_rdata_w;
            cpu_bus_err_w   = ram_fault_w;
        end else if (cpu_bus_valid_w) begin
            cpu_bus_ready_w = 1'b1;
            cpu_bus_err_w   = 1'b1; // Unmapped physical address -> Access Fault trap!
        end
    end

endmodule

`default_nettype wire
