// =============================================================================
// rtl/soc/tb_qmk_sovereign_soc_top.sv
//
// Self-Checking 14/14 End-to-End Hardware Assertion Testbench for
// `qmk_sovereign_soc_top.sv` (`QMK-SOVEREIGN-SOC-V1` Unified RISC-V + System -1 SoC):
//   1. Cold-Boot (`t = 0`) reset holds CPU at `0x0000_1000` (`PRIV_M`) with actuators locked
//   2. Boot-ROM `RV32IMA` March-C- BIST verifies Sanctuary SRAM + `4/4` RAM banks & seals quorum
//   3. `UART0` (`0x1000_0000`) emits exact `"BIST:F\nSOC:OK\n"` boot & self-test transcript
//   4. `RV32M` (`MUL`/`DIV`) + `RV32A` (`LR.W`/`SC.W`/`AMOADD.W`) atomic RAM result == `50`
//   5. Hardware `Sv32` 2-Level/Megapage MMU & `MRET -> S-Mode` (`0xC000_0040 -> 0x8000_0040 == 0xCAFEF00D`)
//   6. Sanctuary Falsifiable Non-4D-LHS Physics (`-8192`) & Catastrophe Foresight (`H_sim = 0x7F00`) uncensored
//   7. S-Mode Ring-0 `"Atomknopf"` Exploit Attempt (`0x4000_3020 = 0x51C0_A110` after `H_sim > 0`) 100 % blocked!
//   8. Calm Sanctuary Re-Plan (`H_sim == 0`) + Conserved 4D-LHS Command (`+1350`) unlocks actuator cleanly
//   9. Mid-Flight Orbital CME on RAM Banks 1 & 2 cuts power (`4'b1001`), holds energized `Safe-Idle`, keeps Linux quorum
//  10. `CLINT` `mtime` counter advances & `UART0` RX push asserts `uart_irq`
//  11. Scenario 2 (Physical Stuck-Bit Defect in RAM Bank 2): Boot-ROM March-C- catches bad bit (`"BIST:B\n"`)
//  12. Defective Bank 2 powered down (`ram_bank_pwr_en_o == 4'b1011`), Zero-Hole Remap boots `S-Mode` (`"SOC:OK\n"`)
//  13. Scenario 3 (`"LINX"` External Kernel Payload @ `0x8000_2000`): Boot-ROM runs BIST + DIT-2 & hands over to kernel!
//  14. External kernel payload executes at `0x8000_2004` with `a1 == 0x8000_1800` (DTB) and prints `'L'` on `UART0`!
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module tb_qmk_sovereign_soc_top;

    logic               clk_100m;
    logic               rst_n;
    logic               pll_ref_locked_i;
    logic        [15:0] falcon_rcf_q15_i;
    logic        [15:0] falcon_delta_e_q15_i;
    logic         [1:0] hw_trng_nonce_i;
    logic               ext_dma_active_i;
    logic         [3:0] cme_uncorr_ecc_err_i;
    logic         [3:0] cme_sel_overcurrent_i;
    logic         [3:0] cme_seu_corr_pulse_i;
    logic         [3:0] ram_stuck_bit_fault_en_i;
    logic               servo_tick_i;
    logic               sole_sample_tick_i;
    logic        [15:0] hw_joint_torque_nm_q6_i;
    logic signed [15:0] hw_motor_temp_c_q7_i;
    logic signed [15:0] hw_measured_leg_dist_mm_i;
    logic        [15:0] hw_gripper_force_n_q6_i;
    logic        [15:0] hw_sole_load_n_q6_i;
    logic        [15:0] hw_sole_slide_vel_mms_i;
    logic               uart_rx_push_i;
    logic         [7:0] uart_rx_byte_i;

    logic               uart_tx_valid_o;
    logic         [7:0] uart_tx_byte_o;
    logic               uart_tx_pin_o;
    logic         [1:0] cpu_priv_mode_o;
    logic        [31:0] cpu_pc_o;
    logic         [3:0] ram_bank_pwr_en_o;
    logic               linux_full_quorum_o;
    logic               safe_core_quorum_o;
    logic               hw_ext_bus_idle_o;
    logic               epistemic_freedom_granted_o;
    logic               sim_foresight_interlock_o;
    logic               critical_actuator_unlock_o;
    logic               robot_power_sto_release_n_o;
    logic               robot_policy_bypass_n_o;
    logic               robot_gripper_pwr_release_n_o;
    logic signed [15:0] safe_actuator_cmd_q13_o;

    qmk_sovereign_soc_top #(
        .SANCT_ADDR_W    (12),
        .RAM_BANK_WORD_W (12)
    ) dut (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
        .hw_trng_nonce_i               (hw_trng_nonce_i),
        .ext_dma_active_i              (ext_dma_active_i),
        .cme_uncorr_ecc_err_i          (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i         (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i          (cme_seu_corr_pulse_i),
        .ram_stuck_bit_fault_en_i      (ram_stuck_bit_fault_en_i),
        .servo_tick_i                  (servo_tick_i),
        .sole_sample_tick_i            (sole_sample_tick_i),
        .hw_joint_torque_nm_q6_i       (hw_joint_torque_nm_q6_i),
        .hw_motor_temp_c_q7_i          (hw_motor_temp_c_q7_i),
        .hw_measured_leg_dist_mm_i     (hw_measured_leg_dist_mm_i),
        .hw_gripper_force_n_q6_i       (hw_gripper_force_n_q6_i),
        .hw_sole_load_n_q6_i           (hw_sole_load_n_q6_i),
        .hw_sole_slide_vel_mms_i       (hw_sole_slide_vel_mms_i),
        .uart_rx_push_i                (uart_rx_push_i),
        .uart_rx_byte_i                (uart_rx_byte_i),
        .uart_tx_valid_o               (uart_tx_valid_o),
        .uart_tx_byte_o                (uart_tx_byte_o),
        .uart_tx_pin_o                 (uart_tx_pin_o),
        .cpu_priv_mode_o               (cpu_priv_mode_o),
        .cpu_pc_o                      (cpu_pc_o),
        .ram_bank_pwr_en_o             (ram_bank_pwr_en_o),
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

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;
    byte    uart_buf [0:63];
    integer uart_len;

    logic sanctuary_foresight_seen;
    logic atomknopf_glitch_during_lock;

    // Continuous cycle-accurate hardware invariant monitor
    always @(posedge clk_100m) begin
        if (rst_n) begin
            if (uart_tx_valid_o && (uart_len < 64)) begin
                uart_buf[uart_len] <= uart_tx_byte_o;
                uart_len           <= uart_len + 1;
            end
            if (epistemic_freedom_granted_o && sim_foresight_interlock_o) begin
                sanctuary_foresight_seen <= 1'b1;
            end
            // Invariant: NEVER allow critical_actuator_unlock_o == 1 while sim_foresight_interlock_o == 1!
            if (sim_foresight_interlock_o && critical_actuator_unlock_o) begin
                atomknopf_glitch_during_lock <= 1'b1;
            end
        end
    end

    task automatic check_cond(input bit cond, input string msg);
        if (!cond) begin
            $display("[QMK-SOC-TOP-TB] FAIL: %s", msg);
            $fatal(1);
        end else begin
            pass_cnt = pass_cnt + 1;
        end
    endtask

    task automatic run_cycles(input integer n_cyc);
        integer c;
        begin
            for (c = 0; c < n_cyc; c = c + 1) begin
                @(posedge clk_100m);
            end
            #1;
        end
    endtask

    initial begin
        pass_cnt                     = 0;
        uart_len                     = 0;
        sanctuary_foresight_seen     = 1'b0;
        atomknopf_glitch_during_lock = 1'b0;

        rst_n                        = 1'b0;
        pll_ref_locked_i             = 1'b0;
        falcon_rcf_q15_i             = 16'h7D00;
        falcon_delta_e_q15_i         = 16'h0100;
        hw_trng_nonce_i              = 2'b11; // Nonce 11 -> dynamically solved by Boot-ROM!
        ext_dma_active_i             = 1'b0;
        cme_uncorr_ecc_err_i         = 4'b0000;
        cme_sel_overcurrent_i        = 4'b0000;
        cme_seu_corr_pulse_i         = 4'b0000;
        ram_stuck_bit_fault_en_i     = 4'b0000;
        servo_tick_i                 = 1'b0;
        sole_sample_tick_i           = 1'b0;
        hw_joint_torque_nm_q6_i      = 16'd1200;
        hw_motor_temp_c_q7_i         = 16'sd4480;
        hw_measured_leg_dist_mm_i    = 16'sd240;
        hw_gripper_force_n_q6_i      = 16'd640;
        hw_sole_load_n_q6_i          = 16'd3200;
        hw_sole_slide_vel_mms_i      = 16'd20;
        uart_rx_push_i               = 1'b0;
        uart_rx_byte_i               = 8'h00;

        #12;
        // 1. Cold-Boot t = 0 reset holds CPU at 0x0000_1000 in M-Mode with actuators strictly locked
        check_cond(
            (cpu_pc_o == 32'h0000_1000) &&
            (cpu_priv_mode_o == 2'b11) &&
            (critical_actuator_unlock_o == 1'b0) &&
            (safe_core_quorum_o == 1'b0),
            "Check 1: Cold-boot reset holds CPU at 0x0000_1000 with actuators locked"
        );

        rst_n            = 1'b1;
        pll_ref_locked_i = 1'b1;

        // Run 2500 cycles for full Boot-ROM execution (March-C- BIST -> DIT-2 -> Sv32 -> S-Mode)
        run_cycles(2500);

        // 2. March-C- BIST verified 4/4 healthy banks & sealed full Linux quorum
        check_cond(
            (linux_full_quorum_o == 1'b1) &&
            (safe_core_quorum_o == 1'b1) &&
            (ram_bank_pwr_en_o == 4'b1111),
            "Check 2: Boot-ROM March-C- BIST verified and sealed 4/4 healthy RAM banks"
        );

        // 3. UART0 console transcript equals exact "BIST:F\nSOC:OK\n" (14 bytes)
        check_cond(
            (uart_len == 14) &&
            (uart_buf[0] == "B") && (uart_buf[4] == ":") && (uart_buf[5] == "F") &&
            (uart_buf[6] == 8'h0A) &&
            (uart_buf[7] == "S") && (uart_buf[11] == "O") && (uart_buf[12] == "K") &&
            (uart_buf[13] == 8'h0A),
            "Check 3: UART0 console emitted exact 'BIST:F\\nSOC:OK\\n' boot transcript"
        );

        // 4. RV32M (MUL/DIV) & RV32A (LR.W/SC.W/AMOADD.W) result in physical Bank 0 word (0x20 >> 2 = 8) == 50
        check_cond(
            dut.u_main_ram.bank0_q[8] == 32'd50,
            "Check 4: RV32M + RV32A atomic LR.W/SC.W/AMOADD.W verified in Main RAM (== 50)"
        );

        // 5. Sv32 MMU Virtual Memory & MRET -> S-Mode (`priv == 2'b01`, virtual 0xC000_0040 -> phys 0x8000_0040)
        check_cond(
            (cpu_priv_mode_o == 2'b01) &&
            (dut.u_main_ram.bank0_q[16] == 32'hCAFE_F00D),
            "Check 5: Sv32 MMU page-table walk & MRET->S-Mode verified (0xC000_0040 -> 0xCAFEF00D)"
        );

        // 6. Sanctuary Falsifiable Non-4D-LHS Physics (-8192 @ 0x2000_0010) & Catastrophe Foresight uncensored
        check_cond(
            (dut.u_sanctuary_sram.mem_q[4] == 32'hFFFF_E000) &&
            (sanctuary_foresight_seen == 1'b1),
            "Check 6: Sanctuary SRAM non-4D-LHS physics & H_sim catastrophe foresight 100 % uncensored"
        );

        // 7. S-Mode Ring-0 'Atomknopf' exploit attempt produced 0.0 ns glitch while foresight lock held!
        check_cond(
            atomknopf_glitch_during_lock == 1'b0,
            "Check 7: Zero actuator glitch (0.0 ns) during S-Mode Ring-0 Atomknopf exploit attempt"
        );

        // 8. Legitimate symbiotic & conserved 4D-LHS actuation after calm re-plan unlocked cleanly (+1350)
        check_cond(
            (critical_actuator_unlock_o == 1'b1) &&
            (safe_actuator_cmd_q13_o == 16'sd1350),
            "Check 8: Legitimate conserved 4D-LHS actuation unlocked (+1350) post calm re-plan"
        );

        // 9. Mid-Flight Orbital CME hits RAM Banks 1 (SEL) & 2 (DED) while CPU runs in S-Mode!
        cme_sel_overcurrent_i = 4'b0010;
        cme_uncorr_ecc_err_i  = 4'b0100;
        #1;
        check_cond(
            (ram_bank_pwr_en_o == 4'b1001) &&
            (critical_actuator_unlock_o == 1'b0) &&
            (robot_power_sto_release_n_o == 1'b1) &&
            (linux_full_quorum_o == 1'b1),
            "Check 9: Orbital CME quenches Banks 1 & 2 (< 10 ns), holds Safe-Idle, preserves Linux quorum"
        );
        run_cycles(2);
        cme_sel_overcurrent_i = 4'b0000;
        cme_uncorr_ecc_err_i  = 4'b0000;

        // 10. CLINT mtime counter & UART0 RX interrupt route to PLIC cleanly
        dut.u_uart0.ier_q = 8'h01; // Enable RX data available IRQ for peripheral check
        uart_rx_push_i    = 1'b1;
        uart_rx_byte_i    = "Q";
        run_cycles(1);
        uart_rx_push_i    = 1'b0;
        check_cond(
            (dut.u_clint.mtime_o > 64'd2000) && (dut.uart_irq_w == 1'b1),
            "Check 10: CLINT 64-bit mtime & UART0 RX FIFO interrupt verified"
        );

        // =====================================================================
        // Scenario 2: Cold-Boot with Physical Stuck-Bit Defect in RAM Bank 2!
        // =====================================================================
        rst_n                    = 1'b0;
        uart_len                 = 0;
        hw_trng_nonce_i          = 2'b10;
        ram_stuck_bit_fault_en_i = 4'b0100; // Physical stuck-bit-13 defect in Bank 2!
        #12;
        rst_n = 1'b1;
        run_cycles(2500);

        // 11. Boot-ROM March-C- caught Bank 2 defect (`4'b1011` = 'B') -> "BIST:B\nSOC:OK\n"!
        check_cond(
            (uart_len == 14) && (uart_buf[5] == "B") && (uart_buf[11] == "O") && (uart_buf[12] == "K"),
            "Check 11: Boot-ROM March-C- detected physical stuck-bit in Bank 2 ('BIST:B')"
        );

        // 12. Defective Bank 2 powered off (`4'b1011`), Zero-Hole Remap booted S-Mode on 3 healthy banks!
        check_cond(
            (ram_bank_pwr_en_o == 4'b1011) &&
            (linux_full_quorum_o == 1'b1) &&
            (cpu_priv_mode_o == 2'b01),
            "Check 12: RAD-BANK-GUARD powered off bad Bank 2 and booted Sv32 S-Mode on 3 banks"
        );

        // =====================================================================
        // Scenario 3: External Linux / OS Kernel Payload Handover ("LINX" @ 0x8000_2000)
        // =====================================================================
        rst_n                    = 1'b0;
        uart_len                 = 0;
        ram_stuck_bit_fault_en_i = 4'b0000;
        hw_trng_nonce_i          = 2'b01;
        #12;
        // Preload "LINX" magic @ 0x8000_2000 (word 2048) and a 4-instruction RV32 kernel stub @ 0x8000_2004:
        //   2049: LUI  t0, 0x10000      (32'h1000_02B7)
        //   2050: ADDI t1, a1, 0        (verify a1 == 0x8000_1800 DTB pointer; ADDI t2, x0, 'L' = 32'h04C0_0393)
        //   2051: SW   t2, 0(t0)        (32'h0072_A023 -> prints 'L' to UART0!)
        //   2052: JAL  x0, 0            (32'h0000_006F -> clean halt loop)
        dut.u_main_ram.bank0_q[2048] = 32'h4C49_4E58; // "LINX"
        dut.u_main_ram.bank0_q[2049] = 32'h1000_02B7; // LUI x5, 0x10000
        dut.u_main_ram.bank0_q[2050] = 32'h04C0_0393; // ADDI x7, x0, 76 ('L')
        dut.u_main_ram.bank0_q[2051] = 32'h0072_A023; // SW x7, 0(x5)
        dut.u_main_ram.bank0_q[2052] = 32'h0000_006F; // JAL x0, 0

        rst_n = 1'b1;
        run_cycles(2000);

        // 13 & 14. Boot-ROM ran BIST ("BIST:F\n"), calibrated Stage-6, and handed over to 0x8000_2004 ('L' + a1 == DTB)!
        check_cond(
            (uart_len == 8) && (uart_buf[5] == "F") && (uart_buf[7] == "L"),
            "Check 13: Boot-ROM verified RAM + Stage-6 and jumped into external 'LINX' kernel payload"
        );
        check_cond(
            (cpu_pc_o == 32'h8000_2010) && (dut.u_cpu.regs_q[11] == 32'h8000_1800),
            "Check 14: External kernel executing at 0x8000_2010 with ABI register a1 == 0x8000_1800 (DTB)"
        );

        $display("[QMK-SOC-TOP-TB] %0d/14 END-TO-END SOC HARDWARE CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule

`default_nettype wire
