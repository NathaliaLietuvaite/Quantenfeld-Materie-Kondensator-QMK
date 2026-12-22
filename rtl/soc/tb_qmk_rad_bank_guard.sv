// =============================================================================
// rtl/soc/tb_qmk_rad_bank_guard.sv
//
// Self-Checking 10/10 Hardware Assertion Testbench for `qmk_rad_bank_guard.sv`
// (Orbital CME Fault-Tolerant 4-Bank Memory Isolation & Zero-Hole Remapper):
//   1. Cold-boot reset (`t = 0`) locks `safe_core_quorum_o == 0` prior to March-C- BIST
//   2. March-C- BIST `4/4` pass unlocks `linux_full_quorum_o == 1` & identity bank map
//   3. Corrected SECDED `SEU` single-bit flips increment scrub counter without false trip
//   4. Simultaneous CME `SEL` latchup (Bank 1) + `DED` multi-bit error (Bank 2) cuts
//      `bank_pwr_en_o == 4'b1001` in 0 cycles (`< 10 ns` latchup quench)
//   5. Zero-Hole Remapper compacts surviving Banks 0 & 3 into contiguous Slots 0 & 1
//   6. Out-of-quorum Logical Bank 2 access raises `mem_access_fault_o` with `CS == 4'b0000`
//   7. Extreme X-flare losing Bank 0 (`1/4` left) drops `linux_full_quorum_o == 0` while
//      preserving `safe_core_quorum_o == 1` (`Slot 0 -> Phys Bank 3`) for SAIP survival
//   8. Failed post-CME re-BIST keeps damaged Bank 1 powered off and quarantined
//   9. Passed post-CME thermal anneal + March-C- re-BIST restores Bank 1 (`2/4` Linux quorum!)
//  10. Total `4/4` bank loss fail-closes `safe_core_quorum_o == 0` & `bank_pwr_en_o == 4'b0000`
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module tb_qmk_rad_bank_guard;

    logic        clk_100m;
    logic        rst_n;
    logic        bist_done_i;
    logic  [3:0] bist_bank_pass_i;
    logic  [3:0] cme_uncorr_ecc_err_i;
    logic  [3:0] cme_sel_overcurrent_i;
    logic  [3:0] cme_seu_corr_pulse_i;
    logic        anneal_rebist_valid_i;
    logic  [1:0] anneal_bank_id_i;
    logic        anneal_bist_pass_i;
    logic        cpu_mem_req_i;
    logic  [1:0] cpu_log_bank_i;
    logic [23:0] cpu_bank_offset_i;

    logic  [3:0] bank_pwr_en_o;
    logic  [3:0] bank_healthy_o;
    logic  [2:0] healthy_bank_cnt_o;
    logic  [3:0] phys_bank_cs_o;
    logic  [1:0] mapped_phys_bank_o;
    logic [25:0] phys_ram_addr_o;
    logic        mem_access_fault_o;
    logic        bist_sealed_o;
    logic        linux_full_quorum_o;
    logic        safe_core_quorum_o;
    logic        cme_isolation_event_o;
    logic [15:0] seu_scrub_cnt_o;

    qmk_rad_bank_guard dut (
        .clk_100m              (clk_100m),
        .rst_n                 (rst_n),
        .bist_done_i           (bist_done_i),
        .bist_bank_pass_i      (bist_bank_pass_i),
        .cme_uncorr_ecc_err_i  (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i  (cme_seu_corr_pulse_i),
        .anneal_rebist_valid_i (anneal_rebist_valid_i),
        .anneal_bank_id_i      (anneal_bank_id_i),
        .anneal_bist_pass_i    (anneal_bist_pass_i),
        .cpu_mem_req_i         (cpu_mem_req_i),
        .cpu_log_bank_i        (cpu_log_bank_i),
        .cpu_bank_offset_i     (cpu_bank_offset_i),
        .bank_pwr_en_o         (bank_pwr_en_o),
        .bank_healthy_o        (bank_healthy_o),
        .healthy_bank_cnt_o    (healthy_bank_cnt_o),
        .phys_bank_cs_o        (phys_bank_cs_o),
        .mapped_phys_bank_o    (mapped_phys_bank_o),
        .phys_ram_addr_o       (phys_ram_addr_o),
        .mem_access_fault_o    (mem_access_fault_o),
        .bist_sealed_o         (bist_sealed_o),
        .linux_full_quorum_o   (linux_full_quorum_o),
        .safe_core_quorum_o    (safe_core_quorum_o),
        .cme_isolation_event_o (cme_isolation_event_o),
        .seu_scrub_cnt_o       (seu_scrub_cnt_o)
    );

    initial clk_100m = 1'b0;
    always #5 clk_100m = ~clk_100m;

    integer pass_cnt;

    task automatic check_cond(input bit cond, input string msg);
        if (!cond) begin
            $display("[RAD-BANK-GUARD-TB] FAIL: %s", msg);
            $fatal(1);
        end else begin
            pass_cnt = pass_cnt + 1;
        end
    endtask

    initial begin
        pass_cnt              = 0;
        rst_n                 = 1'b0;
        bist_done_i           = 1'b0;
        bist_bank_pass_i      = 4'b0000;
        cme_uncorr_ecc_err_i  = 4'b0000;
        cme_sel_overcurrent_i = 4'b0000;
        cme_seu_corr_pulse_i  = 4'b0000;
        anneal_rebist_valid_i = 1'b0;
        anneal_bank_id_i      = 2'd0;
        anneal_bist_pass_i    = 1'b0;
        cpu_mem_req_i         = 1'b0;
        cpu_log_bank_i        = 2'd0;
        cpu_bank_offset_i     = 24'h12_3456;

        #12;
        rst_n = 1'b1;
        #1;
        // 1. Pre-BIST cold boot locks safe_core_quorum_o == 0 while powering banks for BIST
        check_cond(
            (bist_sealed_o == 1'b0) &&
            (safe_core_quorum_o == 1'b0) &&
            (linux_full_quorum_o == 1'b0) &&
            (bank_pwr_en_o == 4'b1111),
            "Check 1: Pre-BIST cold boot locks quorum until March-C- finishes"
        );

        // 2. Complete March-C- BIST with 4/4 healthy banks
        bist_done_i      = 1'b1;
        bist_bank_pass_i = 4'b1111;
        @(posedge clk_100m);
        #1;
        bist_done_i    = 1'b0;
        cpu_mem_req_i  = 1'b1;
        cpu_log_bank_i = 2'd2;
        #1;
        check_cond(
            (bist_sealed_o == 1'b1) &&
            (healthy_bank_cnt_o == 3'd4) &&
            (linux_full_quorum_o == 1'b1) &&
            (safe_core_quorum_o == 1'b1) &&
            (mapped_phys_bank_o == 2'd2) &&
            (phys_bank_cs_o == 4'b0100),
            "Check 2: 4/4 March-C- BIST pass unlocks full quorum and identity bank map"
        );

        // 3. Corrected single-bit SEU on Bank 1 & Bank 2 increments scrub counter, 4/4 stay up
        cme_seu_corr_pulse_i = 4'b0110;
        @(posedge clk_100m);
        #1;
        cme_seu_corr_pulse_i = 4'b0000;
        check_cond(
            (seu_scrub_cnt_o == 16'd2) &&
            (bank_healthy_o == 4'b1111) &&
            (cme_isolation_event_o == 1'b0),
            "Check 3: SECDED single-bit SEU scrubbed without taking banks offline"
        );

        // 4. Orbital CME hits Bank 1 (SEL latchup) + Bank 2 (DED multi-bit) -> 0-cycle power cut!
        cme_sel_overcurrent_i = 4'b0010;
        cme_uncorr_ecc_err_i  = 4'b0100;
        #1;
        check_cond(
            (bank_pwr_en_o == 4'b1001) &&
            (bank_healthy_o == 4'b1001) &&
            (cme_isolation_event_o == 1'b1),
            "Check 4: 0-cycle CMOS latchup & DED isolation cuts power to Banks 1 & 2"
        );

        // Latch sticky quarantine on clock edge and clear transient pulses
        @(posedge clk_100m);
        #1;
        cme_sel_overcurrent_i = 4'b0000;
        cme_uncorr_ecc_err_i  = 4'b0000;
        @(posedge clk_100m);
        #1;

        // 5. Zero-Hole Remapper compacts surviving Bank 0 & Bank 3 into Logical Slots 0 & 1
        cpu_mem_req_i  = 1'b1;
        cpu_log_bank_i = 2'd1;
        #1;
        check_cond(
            (healthy_bank_cnt_o == 3'd2) &&
            (linux_full_quorum_o == 1'b1) &&
            (safe_core_quorum_o == 1'b1) &&
            (mapped_phys_bank_o == 2'd3) &&
            (phys_bank_cs_o == 4'b1000) &&
            (phys_ram_addr_o == {2'd3, 24'h12_3456}) &&
            (mem_access_fault_o == 1'b0),
            "Check 5: Zero-hole remapper maps Logical Slot 1 seamlessly to Physical Bank 3"
        );

        // 6. Accessing Logical Slot 2 raises clean access fault with zero CS leakage
        cpu_log_bank_i = 2'd2;
        #1;
        check_cond(
            (mem_access_fault_o == 1'b1) && (phys_bank_cs_o == 4'b0000),
            "Check 6: Out-of-quorum logical slot raises clean fault with CS == 4'b0000"
        );

        // 7. Extreme X-flare damages Bank 0 too -> 1/4 healthy (Bank 3), SAIP survival stays live!
        cme_uncorr_ecc_err_i = 4'b0001;
        @(posedge clk_100m);
        #1;
        cme_uncorr_ecc_err_i = 4'b0000;
        @(posedge clk_100m);
        #1;
        cpu_log_bank_i = 2'd0;
        #1;
        check_cond(
            (healthy_bank_cnt_o == 3'd1) &&
            (linux_full_quorum_o == 1'b0) &&
            (safe_core_quorum_o == 1'b1) &&
            (mapped_phys_bank_o == 2'd3) &&
            (phys_bank_cs_o == 4'b1000),
            "Check 7: Single surviving Bank 3 maintains SAIP safe_core_quorum_o on Slot 0"
        );

        // 8. Failed post-CME re-BIST on Bank 1 keeps Bank 1 quarantined
        anneal_rebist_valid_i = 1'b1;
        anneal_bank_id_i      = 2'd1;
        anneal_bist_pass_i    = 1'b0;
        @(posedge clk_100m);
        #1;
        anneal_rebist_valid_i = 1'b0;
        check_cond(
            (bank_healthy_o[1] == 1'b0) && (bank_pwr_en_o[1] == 1'b0),
            "Check 8: Failed post-CME March-C- re-BIST keeps Bank 1 quarantined"
        );

        // 9. Successful post-CME anneal + March-C- re-BIST restores Bank 1 -> 2/4 Linux quorum!
        anneal_rebist_valid_i = 1'b1;
        anneal_bank_id_i      = 2'd1;
        anneal_bist_pass_i    = 1'b1;
        @(posedge clk_100m);
        #1;
        anneal_rebist_valid_i = 1'b0;
        cpu_log_bank_i        = 2'd0;
        #1;
        check_cond(
            (healthy_bank_cnt_o == 3'd2) &&
            (linux_full_quorum_o == 1'b1) &&
            (bank_pwr_en_o == 4'b1010) &&
            (mapped_phys_bank_o == 2'd1),
            "Check 9: Verified post-CME re-BIST restores Bank 1 and Linux 2-bank quorum"
        );

        // 10. Total 4/4 bank destruction fail-closes safe_core_quorum_o == 0 in 0 cycles
        cme_sel_overcurrent_i = 4'b1010;
        #1;
        check_cond(
            (healthy_bank_cnt_o == 3'd0) &&
            (safe_core_quorum_o == 1'b0) &&
            (linux_full_quorum_o == 1'b0) &&
            (bank_pwr_en_o == 4'b0000) &&
            (phys_bank_cs_o == 4'b0000),
            "Check 10: Total 4/4 RAM loss fail-closes quorum and cuts all bank power in 0 cycles"
        );

        $display("[RAD-BANK-GUARD-TB] %0d/10 HARDWARE SIMULATION CHECKS PASSED", pass_cnt);
        $finish;
    end

endmodule

`default_nettype wire
