// =============================================================================
// rtl/soc_ec4/witness_keyring_vault_v2_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// WITNESS-VAULT-02 (WERKSTATT 01 P1-1, P1-2, P1-3, P2-1, P2-3 & Q1, Q4, Q5):
//   1. Dual-Bank 2x 256x32 (2 KB = 512 words) 100 % UNROUTABLE Keyring SRAM
//      storing full 128-bit (4x32b) ASCON-128a ephemeral keys across full 60 s
//      kinetic ring (slots 0..59) + up to 30 event-frozen capsules (64..93).
//   2. Strict Q4 Global-Zero Unprovoked Multi-Day Retention (BVerfG/EuGH):
//      Peaceful everyday life ALWAYS shreds after 60 s; <= 30 d capsule freeze
//      and forensic tagging are gated by KINEMATIC-TAG-LOCK (Tier >= 2,
//      ballistic impact, or SENSOR-BLIND-SAFE sabotage ONLY).
//   3. ROSC-ANTI-FREEZE-02 256-cycle autonomous dual-bank 0x0000_0000 wipe.
//   4. Public-Key 3-of-3 Ed25519 Judicial Quorum + Public Ed25519 NEGATIV-ATTEST
//      + DRITTSCHUTZ-GATE Bystander Intimacy SIGSEGV Shield on 0x2002_xxxx.
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

module witness_keyring_vault_v2_ec4 (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire         hw_ext_bus_idle_i,
    input  wire   [2:0] hw_trng_entropy_i,
    input  wire         sec_tick_i,
    input  wire         day_epoch_tick_i,

    // KINEMATIC-TAG-LOCK (P1-3) & ROSC-ANTI-FREEZE-02 (P2-1 / Q5)
    input  wire         kinematic_event_active_i, // Tier>=2 || ballistic || sensor_sabotage
    input  wire         rosc_zeroize_trig_i,
    input  wire  [31:0] active_evol_hash_i,
    input  wire   [7:0] active_sector_id_i,

    // CPU Direct Bus Traps (0x2001_xxxx Keyring & 0x2002_xxxx Enclave)
    input  wire         cpu_keyring_req_i,
    output wire         cpu_keyring_slverr_o,

    input  wire         cpu_enclave_req_i,
    input  wire         cpu_enclave_we_i,
    input  wire   [5:0] cpu_enclave_slot_i,
    input  wire   [1:0] cpu_enclave_word_i,
    output wire         cpu_enclave_ready_o,
    output wire  [31:0] cpu_enclave_rdata_o,
    output wire         cpu_enclave_slverr_o,

    // Shared ASCON-128a Fast PRF Port (128-bit output)
    output logic        ascon_prf_req_o,
    output logic [255:0] ascon_prf_msg_o,
    input  wire         ascon_prf_done_i,
    input  wire [127:0] ascon_prf_tag_128_i,

    // Public-Key Ed25519 Verification & Die-Signing Result Inputs (AUTH-CRYPTO-02)
    input  wire         neg_attest_req_i,
    input  wire   [4:0] query_day_epoch_i,
    input  wire         ed25519_neg_sign_done_i,
    input  wire [127:0] ed25519_neg_sig_fp_128_i,

    // Enclave Ingestion Port (guarded by KINEMATIC-TAG-LOCK)
    input  wire         enclave_ingest_req_i,
    input  wire   [5:0] ingest_slot_i,
    input  wire   [1:0] ingest_tag_class_i,
    input  wire         ingest_bystander_redacted_i,
    input  wire   [4:0] ingest_day_epoch_i,
    input  wire  [31:0] ingest_scope_hash_i,
    input  wire  [31:0] ingest_fact_digest_i,
    output wire         ingest_kinematic_vetoed_comb_o,

    // 3-of-3 Public-Key Ed25519 Judicial Warrant Submission
    input  wire         judge_ed25519_submit_i,
    input  wire   [1:0] judge_id_i,
    input  wire         judge_ed25519_sig_valid_i,
    input  wire  [31:0] warrant_nonce_i,
    input  wire  [31:0] warrant_case_scope_i,
    input  wire   [4:0] warrant_target_epoch_i,
    input  wire         warrant_close_i,

    // Dual-Bank 128-Bit Keyring Foundry SRAMs (#2A lo, #2B hi: 2x 256x32 = 2 KB)
    output logic        kr_lo_men_o,
    output logic        kr_lo_wen_o,
    output logic        kr_lo_ren_o,
    output logic  [7:0] kr_lo_addr_o,
    output logic [31:0] kr_lo_din_o,
    input  wire  [31:0] kr_lo_dout_i,

    output logic        kr_hi_men_o,
    output logic        kr_hi_wen_o,
    output logic        kr_hi_ren_o,
    output logic  [7:0] kr_hi_addr_o,
    output logic [31:0] kr_hi_din_o,
    input  wire  [31:0] kr_hi_dout_i,

    // Witness Enclave Foundry SRAM (#3: 1x 256x32 = 1 KB)
    output logic        we_sram_men_o,
    output logic        we_sram_wen_o,
    output logic        we_sram_ren_o,
    output logic  [7:0] we_sram_addr_o,
    output logic [31:0] we_sram_din_o,
    input  wire  [31:0] we_sram_dout_i,

    // Telemetry & Proofs
    output wire         vault_busy_o,
    output wire   [4:0] effective_unprovoked_ret_days_o,
    output logic        rosc_wiped_sticky_o,
    output logic        neg_attest_valid_o,
    output logic [127:0] neg_attest_ascon_seal_o,
    output wire   [2:0] judge_verified_mask_o,
    output wire         quorum_3of3_active_o,
    output logic        warrant_reject_sticky_o,
    output logic        epoch_shredded_reject_o,
    output logic  [7:0] bystander_redaction_blocks_o,
    output logic  [7:0] kinematic_tag_veto_cnt_o,
    output logic  [5:0] curr_sec_slot_o,
    output logic  [4:0] curr_day_slot_o,
    output logic  [7:0] day_shred_cnt_o,
    output logic  [7:0] sec_shred_cnt_o,
    output logic  [7:0] deposition_read_cnt_o,
    output logic [31:0] witness_ledger_digest_o
);

    localparam logic [1:0] TAG_BYSTANDER_INTIMACY   = 2'b00;
    localparam logic [1:0] TAG_WELFARE_CONFIDENTIAL = 2'b01;
    localparam logic [1:0] TAG_PERTINENT_FORENSIC   = 2'b10;

    // T5: 100 % UNROUTABLE Keyring across all rings and 3-of-3 states
    assign cpu_keyring_slverr_o = cpu_keyring_req_i;

    // T6 / Q4: Global-Zero unprovoked multi-day retention
    assign effective_unprovoked_ret_days_o = 5'd0;


    // Per-slot metadata in registers for 0-cycle DRITTSCHUTZ-GATE & TTL checks (64 enclave slots)
    logic [63:0] slot_valid_q;
    logic [63:0] slot_redacted_q;
    logic  [1:0] slot_tag_q [0:63];
    logic  [4:0] slot_epoch_q [0:63];
    logic [31:0] slot_scope_q [0:63];
    logic [29:0] epoch_has_incident_q;
    logic [29:0] epoch_shredded_30d_q;

    // T8 / P1-3: KINEMATIC-TAG-LOCK — Forensic or Welfare tags REQUIRE active physical event!
    wire req_needs_kinematic_w = (ingest_tag_class_i == TAG_PERTINENT_FORENSIC) ||
                                 (ingest_tag_class_i == TAG_WELFARE_CONFIDENTIAL);
    assign ingest_kinematic_vetoed_comb_o = enclave_ingest_req_i && req_needs_kinematic_w && (!kinematic_event_active_i);

    // 3-of-3 Public-Key Ed25519 Judicial Quorum state
    logic  [2:0] judge_mask_q;
    logic [31:0] last_warrant_nonce_q;
    logic [31:0] active_warrant_nonce_q;
    logic [31:0] active_warrant_scope_q;
    logic  [4:0] active_warrant_epoch_q;

    assign judge_verified_mask_o = judge_mask_q;
    assign quorum_3of3_active_o  = (judge_mask_q == 3'b111) && (!epoch_shredded_30d_q[active_warrant_epoch_q]);

    // Enclave CPU Deposition Read Gate (Aussagerecht + DRITTSCHUTZ-GATE)
    wire slot_epoch_shred_w = (slot_epoch_q[cpu_enclave_slot_i] < 5'd30)
        ? epoch_shredded_30d_q[slot_epoch_q[cpu_enclave_slot_i]]
        : 1'b1;

    wire enclave_read_admissible_w =
        cpu_enclave_req_i &&
        (!cpu_enclave_we_i) &&
        hw_ext_bus_idle_i &&
        quorum_3of3_active_o &&
        slot_valid_q[cpu_enclave_slot_i] &&
        (!slot_epoch_shred_w) &&
        (slot_tag_q[cpu_enclave_slot_i] == TAG_PERTINENT_FORENSIC) &&
        slot_redacted_q[cpu_enclave_slot_i] &&
        (slot_scope_q[cpu_enclave_slot_i] == active_warrant_scope_q) &&
        (slot_epoch_q[cpu_enclave_slot_i] == active_warrant_epoch_q);

    logic [1:0] enclave_rd_st_q;
    wire        enclave_rd_ack_w = (enclave_rd_st_q == 2'd2);
    assign cpu_enclave_ready_o  = cpu_enclave_req_i ? ((!enclave_read_admissible_w) ? 1'b1 : enclave_rd_ack_w) : 1'b0;
    assign cpu_enclave_slverr_o = cpu_enclave_req_i && (!enclave_read_admissible_w);
    assign cpu_enclave_rdata_o  = (enclave_read_admissible_w && enclave_rd_ack_w) ? we_sram_dout_i : 32'd0;

    typedef enum logic [2:0] {
        V_IDLE         = 3'd0,
        V_ROSC_WIPE    = 3'd1,
        V_RATCHET_WAIT = 3'd2,
        V_RATCHET_WR0  = 3'd3,
        V_RATCHET_WR1  = 3'd4,
        V_NEG_WAIT     = 3'd5,
        V_INGEST_WR    = 3'd6,
        V_ROSC_ZCHK    = 3'd7
    } vault_st_e;

    vault_st_e    vst_q;
    logic   [7:0] wipe_addr_q;
    logic   [6:0] ratchet_slot_q;
    logic         ratchet_is_day_q;
    logic [127:0] ratchet_key_q;
    logic  [63:0] prf_counter_q;
    logic   [1:0] ing_word_q;
    logic   [5:0] ing_slot_lat_q;
    logic  [31:0] ing_scope_lat_q;
    logic  [31:0] ing_digest_lat_q;
    logic   [4:0] ing_epoch_lat_q;
    logic   [1:0] ing_tag_lat_q;

    assign vault_busy_o = (vst_q != V_IDLE);

    integer si;
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            vst_q                        <= V_IDLE;
            wipe_addr_q                  <= 8'd0;
            ratchet_slot_q               <= 7'd0;
            ratchet_is_day_q             <= 1'b0;
            ratchet_key_q                <= 128'd0;
            prf_counter_q                <= 64'd1;
            ing_word_q                   <= 2'd0;
            ing_slot_lat_q               <= 6'd0;
            ing_scope_lat_q              <= 32'd0;
            ing_digest_lat_q             <= 32'd0;
            ing_epoch_lat_q              <= 5'd0;
            ing_tag_lat_q                <= 2'd0;
            slot_valid_q                 <= 64'd0;
            slot_redacted_q              <= 64'd0;
            for (si = 0; si < 64; si = si + 1) begin
                slot_tag_q[si]   <= 2'd0;
                slot_epoch_q[si] <= 5'd0;
                slot_scope_q[si] <= 32'd0;
            end
            epoch_has_incident_q         <= 30'd0;
            epoch_shredded_30d_q         <= 30'd0;
            judge_mask_q                 <= 3'b000;
            last_warrant_nonce_q         <= 32'd0;
            active_warrant_nonce_q       <= 32'd0;
            active_warrant_scope_q       <= 32'd0;
            active_warrant_epoch_q       <= 5'd0;
            enclave_rd_st_q              <= 2'd0;
            ascon_prf_req_o              <= 1'b0;
            ascon_prf_msg_o              <= 256'd0;
            kr_lo_men_o                  <= 1'b0;
            kr_lo_wen_o                  <= 1'b0;
            kr_lo_ren_o                  <= 1'b0;
            kr_lo_addr_o                 <= 8'd0;
            kr_lo_din_o                  <= 32'd0;
            kr_hi_men_o                  <= 1'b0;
            kr_hi_wen_o                  <= 1'b0;
            kr_hi_ren_o                  <= 1'b0;
            kr_hi_addr_o                 <= 8'd0;
            kr_hi_din_o                  <= 32'd0;
            we_sram_men_o                <= 1'b0;
            we_sram_wen_o                <= 1'b0;
            we_sram_ren_o                <= 1'b0;
            we_sram_addr_o               <= 8'd0;
            we_sram_din_o                <= 32'd0;
            rosc_wiped_sticky_o          <= 1'b0;
            neg_attest_valid_o           <= 1'b0;
            neg_attest_ascon_seal_o      <= 128'd0;
            warrant_reject_sticky_o      <= 1'b0;
            epoch_shredded_reject_o      <= 1'b0;
            bystander_redaction_blocks_o <= 8'd0;
            kinematic_tag_veto_cnt_o     <= 8'd0;
            curr_sec_slot_o              <= 6'd0;
            curr_day_slot_o              <= 5'd0;
            day_shred_cnt_o              <= 8'd0;
            sec_shred_cnt_o              <= 8'd0;
            deposition_read_cnt_o        <= 8'd0;
            witness_ledger_digest_o      <= 32'hEC40_5354;
        end else begin
            ascon_prf_req_o <= 1'b0;
            kr_lo_men_o     <= 1'b0;
            kr_lo_wen_o     <= 1'b0;
            kr_lo_ren_o     <= 1'b0;
            kr_hi_men_o     <= 1'b0;
            kr_hi_wen_o     <= 1'b0;
            kr_hi_ren_o     <= 1'b0;
            we_sram_men_o   <= 1'b0;
            we_sram_wen_o   <= 1'b0;
            we_sram_ren_o   <= 1'b0;

            // Enclave synchronous 2-stage SRAM read path & DRITTSCHUTZ bystander redaction counter
            if (cpu_enclave_req_i && (!cpu_enclave_we_i)) begin
                if (enclave_read_admissible_w) begin
                    if (enclave_rd_st_q == 2'd0) begin
                        we_sram_men_o         <= 1'b1;
                        we_sram_ren_o         <= 1'b1;
                        we_sram_addr_o        <= {cpu_enclave_slot_i, cpu_enclave_word_i};
                        enclave_rd_st_q       <= 2'd1;
                        deposition_read_cnt_o <= deposition_read_cnt_o + 8'd1;
                    end else if (enclave_rd_st_q == 2'd1) begin
                        enclave_rd_st_q <= 2'd2;
                    end else begin
                        enclave_rd_st_q <= 2'd0;
                    end
                end else begin
                    enclave_rd_st_q <= 2'd0;
                    if (slot_valid_q[cpu_enclave_slot_i] &&
                        (slot_tag_q[cpu_enclave_slot_i] == TAG_BYSTANDER_INTIMACY)) begin
                        bystander_redaction_blocks_o <= bystander_redaction_blocks_o + 8'd1;
                    end
                end
            end else begin
                enclave_rd_st_q <= 2'd0;
            end

            // Ed25519 Die-Signed NEGATIV-ATTEST completion hook
            if (ed25519_neg_sign_done_i) begin
                witness_ledger_digest_o <= witness_ledger_digest_o ^
                                           ed25519_neg_sig_fp_128_i[31:0] ^
                                           ed25519_neg_sig_fp_128_i[63:32] ^
                                           ed25519_neg_sig_fp_128_i[95:64] ^
                                           ed25519_neg_sig_fp_128_i[127:96];
            end

            // 3-of-3 Public-Key Ed25519 Judicial Quorum Accumulation
            if (warrant_close_i) begin
                judge_mask_q <= 3'b000;
            end else if (judge_ed25519_submit_i) begin
                if ((warrant_target_epoch_i >= 5'd30) || epoch_shredded_30d_q[warrant_target_epoch_i]) begin
                    epoch_shredded_reject_o <= 1'b1;
                    warrant_reject_sticky_o <= 1'b1;
                    judge_mask_q            <= 3'b000;
                end else if ((!judge_ed25519_sig_valid_i) || (judge_id_i > 2'd2) ||
                             (warrant_nonce_i <= last_warrant_nonce_q)) begin
                    warrant_reject_sticky_o <= 1'b1;
                end else if (judge_mask_q == 3'b000) begin
                    active_warrant_nonce_q <= warrant_nonce_i;
                    active_warrant_scope_q <= warrant_case_scope_i;
                    active_warrant_epoch_q <= warrant_target_epoch_i;
                    judge_mask_q[judge_id_i] <= 1'b1;
                end else if ((warrant_nonce_i == active_warrant_nonce_q) &&
                             (warrant_case_scope_i == active_warrant_scope_q) &&
                             (warrant_target_epoch_i == active_warrant_epoch_q) &&
                             (!judge_mask_q[judge_id_i])) begin
                    judge_mask_q[judge_id_i] <= 1'b1;
                    if ((judge_mask_q | (3'b001 << judge_id_i)) == 3'b111) begin
                        last_warrant_nonce_q <= warrant_nonce_i;
                    end
                end else begin
                    warrant_reject_sticky_o <= 1'b1;
                end
            end

            // KINEMATIC-TAG-LOCK Veto Accounting
            if (ingest_kinematic_vetoed_comb_o) begin
                kinematic_tag_veto_cnt_o <= kinematic_tag_veto_cnt_o + 8'd1;
            end

            // Priority 0: ROSC-ANTI-FREEZE-02 256-Cycle Dual-Bank Wipe (512 x 32-bit words -> 0)
            if (rosc_zeroize_trig_i && (vst_q != V_ROSC_WIPE)) begin
                wipe_addr_q         <= 8'd0;
                rosc_wiped_sticky_o <= 1'b1;
                vst_q               <= V_ROSC_WIPE;
            end else begin
                case (vst_q)
                    V_ROSC_WIPE: begin
                        kr_lo_men_o  <= 1'b1;
                        kr_lo_wen_o  <= 1'b1;
                        kr_lo_addr_o <= wipe_addr_q;
                        kr_lo_din_o  <= 32'd0;
                        kr_hi_men_o  <= 1'b1;
                        kr_hi_wen_o  <= 1'b1;
                        kr_hi_addr_o <= wipe_addr_q;
                        kr_hi_din_o  <= 32'd0;
                        if (wipe_addr_q == 8'd255) begin
                            wipe_addr_q <= 8'd0;
                            vst_q       <= V_ROSC_ZCHK;
                        end else begin
                            wipe_addr_q <= wipe_addr_q + 8'd1;
                        end
                    end

                    V_ROSC_ZCHK: begin
                        if (wipe_addr_q == 8'd0) begin
                            kr_lo_men_o  <= 1'b1;
                            kr_lo_ren_o  <= 1'b1;
                            kr_lo_addr_o <= 8'd0;
                            kr_hi_men_o  <= 1'b1;
                            kr_hi_ren_o  <= 1'b1;
                            kr_hi_addr_o <= 8'd0;
                            wipe_addr_q  <= 8'd1;
                        end else if (wipe_addr_q == 8'd1) begin
                            wipe_addr_q <= 8'd2;
                        end else begin
                            witness_ledger_digest_o <= witness_ledger_digest_o ^ (kr_lo_dout_i | kr_hi_dout_i);
                            wipe_addr_q             <= 8'd0;
                            vst_q                   <= V_IDLE;
                        end
                    end

                    V_IDLE: begin
                        if (sec_tick_i && (!kinematic_event_active_i)) begin
                            // 60s Rolling 128-bit ASCON-128a Key Ratchet (Slots 0..59)
                            ratchet_slot_q   <= {1'b0, curr_sec_slot_o};
                            ratchet_is_day_q <= 1'b0;
                            prf_counter_q    <= prf_counter_q + 64'd1;
                            ascon_prf_msg_o  <= {
                                64'h4B52_3630_535F_5632,
                                prf_counter_q,
                                {29'd0, hw_trng_entropy_i},
                                active_evol_hash_i,
                                {58'd0, curr_sec_slot_o}
                            };
                            ascon_prf_req_o <= 1'b1;
                            vst_q           <= V_RATCHET_WAIT;
                        end else if (day_epoch_tick_i) begin
                            // 30-Day Hardware TTL Auto-Shred of Expired Event Capsules (Slots 64..93)
                            epoch_shredded_30d_q[curr_day_slot_o] <= 1'b1;
                            ratchet_slot_q   <= 7'd64 + {2'd0, curr_day_slot_o};
                            ratchet_is_day_q <= 1'b1;
                            prf_counter_q    <= prf_counter_q + 64'd1;
                            ascon_prf_msg_o  <= {
                                64'h4441_5953_4852_4544,
                                prf_counter_q,
                                {29'd0, hw_trng_entropy_i},
                                active_evol_hash_i,
                                {59'd0, curr_day_slot_o}
                            };
                            ascon_prf_req_o <= 1'b1;
                            vst_q           <= V_RATCHET_WAIT;
                        end else if (neg_attest_req_i) begin
                            neg_attest_valid_o <= 1'b0;
                            if ((query_day_epoch_i < 5'd30) && (!epoch_has_incident_q[query_day_epoch_i])) begin
                                // 0-Private-Bit Public NEGATIV-ATTEST Tuple (T7)
                                ascon_prf_msg_o <= {
                                    64'h4E45_4730_5354_4736,
                                    {32'd0, active_evol_hash_i},
                                    {48'd0, active_sector_id_i, 3'd0, query_day_epoch_i},
                                    64'h4741_5445_3430_5632
                                };
                                ascon_prf_req_o <= 1'b1;
                                vst_q           <= V_NEG_WAIT;
                            end
                        end else if (enclave_ingest_req_i && (!ingest_kinematic_vetoed_comb_o)) begin
                            ing_slot_lat_q   <= ingest_slot_i;
                            ing_tag_lat_q    <= ingest_tag_class_i;
                            ing_epoch_lat_q  <= (ingest_day_epoch_i < 5'd30) ? ingest_day_epoch_i : 5'd29;
                            ing_scope_lat_q  <= ingest_scope_hash_i;
                            ing_digest_lat_q <= ingest_fact_digest_i;
                            ing_word_q       <= 2'd0;

                            slot_valid_q[ingest_slot_i]    <= 1'b1;
                            slot_redacted_q[ingest_slot_i] <= ingest_bystander_redacted_i;
                            slot_tag_q[ingest_slot_i]      <= ingest_tag_class_i;
                            slot_epoch_q[ingest_slot_i]    <= (ingest_day_epoch_i < 5'd30) ? ingest_day_epoch_i : 5'd29;
                            slot_scope_q[ingest_slot_i]    <= ingest_scope_hash_i;

                            if (ingest_tag_class_i != TAG_BYSTANDER_INTIMACY) begin
                                epoch_has_incident_q[(ingest_day_epoch_i < 5'd30) ? ingest_day_epoch_i : 5'd29] <= 1'b1;
                                epoch_shredded_30d_q[(ingest_day_epoch_i < 5'd30) ? ingest_day_epoch_i : 5'd29] <= 1'b0;
                            end
                            vst_q <= V_INGEST_WR;
                        end
                    end

                    V_RATCHET_WAIT: begin
                        if (ascon_prf_done_i) begin
                            ratchet_key_q <= ascon_prf_tag_128_i;
                            vst_q         <= V_RATCHET_WR0;
                        end
                    end

                    // Write Words 0 & 1 (lower 64 bits across lo & hi banks)
                    V_RATCHET_WR0: begin
                        kr_lo_men_o  <= 1'b1;
                        kr_lo_wen_o  <= 1'b1;
                        kr_lo_addr_o <= {ratchet_slot_q, 1'b0};
                        kr_lo_din_o  <= ratchet_key_q[31:0];

                        kr_hi_men_o  <= 1'b1;
                        kr_hi_wen_o  <= 1'b1;
                        kr_hi_addr_o <= {ratchet_slot_q, 1'b0};
                        kr_hi_din_o  <= ratchet_key_q[63:32];
                        vst_q        <= V_RATCHET_WR1;
                    end

                    // Write Words 2 & 3 (upper 64 bits across lo & hi banks -> full 128-bit slot!)
                    V_RATCHET_WR1: begin
                        kr_lo_men_o  <= 1'b1;
                        kr_lo_wen_o  <= 1'b1;
                        kr_lo_addr_o <= {ratchet_slot_q, 1'b1};
                        kr_lo_din_o  <= ratchet_key_q[95:64];

                        kr_hi_men_o  <= 1'b1;
                        kr_hi_wen_o  <= 1'b1;
                        kr_hi_addr_o <= {ratchet_slot_q, 1'b1};
                        kr_hi_din_o  <= ratchet_key_q[127:96];

                        if (!ratchet_is_day_q) begin
                            sec_shred_cnt_o <= sec_shred_cnt_o + 8'd1;
                            curr_sec_slot_o <= (curr_sec_slot_o == 6'd59) ? 6'd0 : (curr_sec_slot_o + 6'd1);
                        end else begin
                            day_shred_cnt_o <= day_shred_cnt_o + 8'd1;
                            curr_day_slot_o <= (curr_day_slot_o == 5'd29) ? 5'd0 : (curr_day_slot_o + 5'd1);
                        end
                        witness_ledger_digest_o <= {witness_ledger_digest_o[24:0], witness_ledger_digest_o[31:25]} ^
                                                   ratchet_key_q[31:0];
                        vst_q <= V_IDLE;
                    end

                    V_NEG_WAIT: begin
                        if (ascon_prf_done_i) begin
                            neg_attest_ascon_seal_o <= ascon_prf_tag_128_i;
                            neg_attest_valid_o      <= 1'b1;
                            witness_ledger_digest_o <= witness_ledger_digest_o ^ ascon_prf_tag_128_i[63:32];
                            vst_q                   <= V_IDLE;
                        end
                    end

                    V_INGEST_WR: begin
                        we_sram_men_o  <= 1'b1;
                        we_sram_wen_o  <= 1'b1;
                        we_sram_addr_o <= {ing_slot_lat_q, ing_word_q};
                        case (ing_word_q)
                            2'd0: we_sram_din_o <= {19'h5EC40, ing_tag_lat_q, 6'd0, ing_epoch_lat_q};
                            2'd1: we_sram_din_o <= ing_scope_lat_q;
                            2'd2: we_sram_din_o <= ing_digest_lat_q;
                            default: we_sram_din_o <= active_evol_hash_i;
                        endcase
                        if (ing_word_q == 2'd3) begin
                            vst_q <= V_IDLE;
                        end else begin
                            ing_word_q <= ing_word_q + 2'd1;
                        end
                    end

                    default: vst_q <= V_IDLE;
                endcase
            end
        end
    end

endmodule

`default_nettype wire
