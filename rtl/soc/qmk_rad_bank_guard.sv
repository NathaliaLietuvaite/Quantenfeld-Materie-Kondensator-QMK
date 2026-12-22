// =============================================================================
// rtl/soc/qmk_rad_bank_guard.sv
//
// QMK-SOVEREIGN-SOC-V1 — 100.0 MHz Orbital / CME Fault-Tolerant 4-Bank Memory
// Isolation, Latchup Power Quench, and Zero-Hole Logical-to-Physical Remapper
// (`RAD-BANK-GUARD`, 100 % MIT Universal Heritage Commons)
//
// Aerospace & Radiation Resilience Guarantees (LEO / GEO / Deep-Space CME):
//   1. Cold-Boot March-C- BIST Lock (`t = 0`):
//      Holds `safe_core_quorum_o = 0` and `linux_full_quorum_o = 0` until
//      `bist_done_i` seals verified per-bank March-C- results. Unverified RAM
//      can NEVER unlock physical actuators.
//   2. < 10 ns (0-Cycle) CMOS Latchup & Multi-Bit Corruption Fence:
//      On Single-Event Latchup (`cme_sel_overcurrent_i[b]`) or uncorrectable
//      SECDED Double-Bit Error (`cme_uncorr_ecc_err_i[b]`), immediately drops
//      `bank_pwr_en_o[b] = 0` and `phys_bank_cs_o[b] = 0` in 0 clock cycles
//      to quench CMOS well burnout and quarantine corrupted bits.
//   3. SECDED Single-Event Upset (`SEU`) Scrubbing Immunity:
//      Corrected single-bit upsets (`cme_seu_corr_pulse_i`) increment
//      `seu_scrub_cnt_o` without dropping healthy banks offline.
//   4. Zero-Hole Priority Address Compaction (`64 MB = 4 x 16 MB`):
//      Dynamically compacts surviving healthy physical banks (`0..3`) into a
//      contiguous logical address window starting at Slot 0 (`0x8000_0000`)
//      with `linux_full_quorum_o` (`>= 2` healthy banks = 32+ MB for Linux)
//      and `safe_core_quorum_o` (`>= 1` healthy bank = 16+ MB for SAIP survival),
//      fail-closing actuators iff `healthy_bank_cnt_o == 0`.
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_rad_bank_guard (
    input  wire        clk_100m,
    input  wire        rst_n,

    // Cold-Boot March-C- Memory BIST Interface
    input  wire        bist_done_i,
    input  wire  [3:0] bist_bank_pass_i,

    // Live Orbital CME / Radiation Fault Monitors (4 Independent 16 MB Banks)
    input  wire  [3:0] cme_uncorr_ecc_err_i,   // Uncorrectable DED multi-bit error
    input  wire  [3:0] cme_sel_overcurrent_i,  // Single-Event Latchup overcurrent
    input  wire  [3:0] cme_seu_corr_pulse_i,   // Corrected single-bit SEU scrub pulse

    // Post-CME Thermal Anneal + Isolated Re-BIST Recovery Port
    input  wire        anneal_rebist_valid_i,
    input  wire  [1:0] anneal_bank_id_i,
    input  wire        anneal_bist_pass_i,

    // CPU / MMU Logical RAM Access Port (64 MB Window = 4 x 16 MB)
    input  wire        cpu_mem_req_i,
    input  wire  [1:0] cpu_log_bank_i,
    input  wire [23:0] cpu_bank_offset_i,

    // Isolated Physical RAM Bank Controls & Remapped Address
    output logic [3:0] bank_pwr_en_o,          // 0-cycle CMOS power/rail enable per bank
    output logic [3:0] bank_healthy_o,         // Live verified health vector
    output logic [2:0] healthy_bank_cnt_o,     // Number of surviving healthy banks (0..4)
    output logic [3:0] phys_bank_cs_o,         // One-hot physical bank chip-select
    output logic [1:0] mapped_phys_bank_o,     // Remapped physical bank index (0..3)
    output logic [25:0] phys_ram_addr_o,       // Remapped 64 MB physical byte offset
    output logic       mem_access_fault_o,     // 1 = requested logical bank exceeds quorum

    // SoC Quorum & Actuator Interlock Signals
    output logic       bist_sealed_o,
    output logic       linux_full_quorum_o,    // 1 = >= 2 healthy banks (full Linux OS)
    output logic       safe_core_quorum_o,     // 1 = >= 1 healthy bank (SAIP / actuator gate)
    output logic       cme_isolation_event_o,  // 1 = active/transient CME bank drop -> Safe-Hold
    output logic [15:0] seu_scrub_cnt_o        // Cumulative corrected single-bit SEU counter
);

    logic        bist_sealed_q;
    logic  [3:0] bank_alive_q;
    logic [15:0] seu_scrub_cnt_q;
    logic        cme_transient_q;

    wire [3:0] cme_hard_fault_w;
    assign cme_hard_fault_w = cme_uncorr_ecc_err_i | cme_sel_overcurrent_i;

    wire [2:0] seu_step_inc_w;
    assign seu_step_inc_w = {2'b00, cme_seu_corr_pulse_i[0]}
                          + {2'b00, cme_seu_corr_pulse_i[1]}
                          + {2'b00, cme_seu_corr_pulse_i[2]}
                          + {2'b00, cme_seu_corr_pulse_i[3]};

    wire [3:0] live_fault_hit_w;
    assign live_fault_hit_w = bist_sealed_q ? (bank_alive_q & cme_hard_fault_w) : 4'b0000;

    // -------------------------------------------------------------------------
    // Sequential BIST Seal, Sticky CME Quarantine, Anneal Re-BIST & SEU Counter
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            bist_sealed_q   <= 1'b0;
            bank_alive_q    <= 4'b0000;
            seu_scrub_cnt_q <= 16'd0;
            cme_transient_q <= 1'b0;
        end else begin
            cme_transient_q <= (|live_fault_hit_w);

            if (|cme_seu_corr_pulse_i) begin
                if (seu_scrub_cnt_q <= (16'hFFFF - {13'd0, seu_step_inc_w})) begin
                    seu_scrub_cnt_q <= seu_scrub_cnt_q + {13'd0, seu_step_inc_w};
                end else begin
                    seu_scrub_cnt_q <= 16'hFFFF;
                end
            end

            if (!bist_sealed_q) begin
                if (bist_done_i) begin
                    bist_sealed_q <= 1'b1;
                    bank_alive_q  <= bist_bank_pass_i & (~cme_hard_fault_w);
                end
            end else begin
                // Immediate sticky quarantine of any bank hit by DED or SEL
                bank_alive_q <= bank_alive_q & (~cme_hard_fault_w);

                // Controlled post-CME anneal recovery ONLY if isolated March-C- passes
                if (anneal_rebist_valid_i && anneal_bist_pass_i && !cme_hard_fault_w[anneal_bank_id_i]) begin
                    bank_alive_q[anneal_bank_id_i] <= 1'b1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 0-Cycle Combinational Health, Power Quench, and Quorum Evaluation
    // -------------------------------------------------------------------------
    logic [3:0] bank_healthy_w;
    assign bank_healthy_w = (rst_n && bist_sealed_q)
                          ? (bank_alive_q & (~cme_hard_fault_w))
                          : 4'b0000;

    // During cold-boot BIST (before bist_sealed_q), power all non-latched banks so BIST runs;
    // after BIST seal, power ONLY verified healthy banks (0-cycle cut on SEL/DED!).
    assign bank_pwr_en_o = rst_n
                         ? ((bist_sealed_q ? bank_alive_q : 4'b1111) & (~cme_hard_fault_w))
                         : 4'b0000;

    assign bank_healthy_o     = bank_healthy_w;
    assign bist_sealed_o      = bist_sealed_q;
    assign seu_scrub_cnt_o    = seu_scrub_cnt_q;
    assign healthy_bank_cnt_o = {2'b00, bank_healthy_w[0]}
                              + {2'b00, bank_healthy_w[1]}
                              + {2'b00, bank_healthy_w[2]}
                              + {2'b00, bank_healthy_w[3]};

    assign linux_full_quorum_o   = (healthy_bank_cnt_o >= 3'd2);
    assign safe_core_quorum_o    = (healthy_bank_cnt_o >= 3'd1);
    assign cme_isolation_event_o = (|live_fault_hit_w) || cme_transient_q;

    // -------------------------------------------------------------------------
    // Zero-Hole Logical-to-Physical Bank Compaction Table
    // -------------------------------------------------------------------------
    logic [1:0] slot0_phys_w;
    logic [1:0] slot1_phys_w;
    logic [1:0] slot2_phys_w;
    logic [1:0] slot3_phys_w;
    logic       slot0_val_w;
    logic       slot1_val_w;
    logic       slot2_val_w;
    logic       slot3_val_w;
    logic [2:0] wr_idx_w;

    always_comb begin
        slot0_phys_w = 2'd0;
        slot1_phys_w = 2'd0;
        slot2_phys_w = 2'd0;
        slot3_phys_w = 2'd0;
        slot0_val_w  = 1'b0;
        slot1_val_w  = 1'b0;
        slot2_val_w  = 1'b0;
        slot3_val_w  = 1'b0;
        wr_idx_w     = 3'd0;

        if (bank_healthy_w[0]) begin
            slot0_phys_w = 2'd0;
            slot0_val_w  = 1'b1;
            wr_idx_w     = 3'd1;
        end
        if (bank_healthy_w[1]) begin
            case (wr_idx_w)
                3'd0: begin
                    slot0_phys_w = 2'd1;
                    slot0_val_w  = 1'b1;
                end
                default: begin
                    slot1_phys_w = 2'd1;
                    slot1_val_w  = 1'b1;
                end
            endcase
            wr_idx_w = wr_idx_w + 3'd1;
        end
        if (bank_healthy_w[2]) begin
            case (wr_idx_w)
                3'd0: begin
                    slot0_phys_w = 2'd2;
                    slot0_val_w  = 1'b1;
                end
                3'd1: begin
                    slot1_phys_w = 2'd2;
                    slot1_val_w  = 1'b1;
                end
                default: begin
                    slot2_phys_w = 2'd2;
                    slot2_val_w  = 1'b1;
                end
            endcase
            wr_idx_w = wr_idx_w + 3'd1;
        end
        if (bank_healthy_w[3]) begin
            case (wr_idx_w)
                3'd0: begin
                    slot0_phys_w = 2'd3;
                    slot0_val_w  = 1'b1;
                end
                3'd1: begin
                    slot1_phys_w = 2'd3;
                    slot1_val_w  = 1'b1;
                end
                3'd2: begin
                    slot2_phys_w = 2'd3;
                    slot2_val_w  = 1'b1;
                end
                default: begin
                    slot3_phys_w = 2'd3;
                    slot3_val_w  = 1'b1;
                end
            endcase
            wr_idx_w = wr_idx_w + 3'd1;
        end
    end

    logic       sel_valid_w;
    logic [1:0] sel_phys_w;

    always_comb begin
        if (!bist_sealed_q) begin
            // Pre-seal cold-boot March-C- BIST window: allow 1:1 physical bank probing
            // on powered non-latched banks while safe_core_quorum_o remains locked at 0!
            sel_phys_w  = cpu_log_bank_i;
            sel_valid_w = bank_pwr_en_o[cpu_log_bank_i];
        end else begin
            case (cpu_log_bank_i)
                2'd0: begin
                    sel_valid_w = slot0_val_w;
                    sel_phys_w  = slot0_phys_w;
                end
                2'd1: begin
                    sel_valid_w = slot1_val_w;
                    sel_phys_w  = slot1_phys_w;
                end
                2'd2: begin
                    sel_valid_w = slot2_val_w;
                    sel_phys_w  = slot2_phys_w;
                end
                default: begin
                    sel_valid_w = slot3_val_w;
                    sel_phys_w  = slot3_phys_w;
                end
            endcase
        end
    end

    assign mapped_phys_bank_o = sel_phys_w;
    assign phys_ram_addr_o    = {sel_phys_w, cpu_bank_offset_i};
    assign mem_access_fault_o = cpu_mem_req_i && (!sel_valid_w);

    always_comb begin
        phys_bank_cs_o = 4'b0000;
        if (cpu_mem_req_i && sel_valid_w) begin
            phys_bank_cs_o[sel_phys_w] = 1'b1;
        end
    end

endmodule

`default_nettype wire
