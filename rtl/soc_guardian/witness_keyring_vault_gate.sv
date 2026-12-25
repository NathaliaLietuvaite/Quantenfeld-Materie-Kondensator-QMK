// =============================================================================
// rtl/soc_guardian/witness_keyring_vault_gate.sv
//
// PQMS-ODOS-MTSC-SECURITY-ROBOT (Gate 39 â€” QMK-GUARDIAN-SOC-V1)
// Sovereign Witness Architecture (`WITNESS-VAULT-01`):
//   1. Cryptographic Amnesia Ring (`60 s` rolling + `30 d` epoch auto-shred)
//      backed by physical Foundry SRAM #2 (`u_sram_witness_keyring`), 100 %
//      UNROUTABLE (`0`-cycle CPU SLVERR -> SIGSEGV) even post 3-judge quorum.
//   2. Court-Admissible Cryptographic Negative Witness Attestation (`NEGATIV-ATTEST`).
//   3. `3-of-3` Independent Judicial Quorum + Prosecutor Case-Scope Deposition
//      on Foundry SRAM #3 (`u_sram_witness_enclave`), enforcing Bystander
//      Dignity Redaction (`TAG_BYSTANDER_INTIMACY` hard-blocked with SLVERR).
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module witness_keyring_vault_gate (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire         hw_ext_bus_idle_i,
    input  wire   [2:0] hw_trng_entropy_i,
    input  wire         sec_tick_i,
    input  wire         day_epoch_tick_i,
    input  wire         tier23_freeze_active_i,
    input  wire  [31:0] active_evol_hash_i,
    input  wire   [7:0] active_sector_id_i,

    input  wire         cpu_keyring_req_i,
    output wire         cpu_keyring_slverr_o,

    input  wire         cpu_enclave_req_i,
    input  wire         cpu_enclave_we_i,
    input  wire   [5:0] cpu_enclave_slot_i,
    input  wire   [1:0] cpu_enclave_word_i,
    output wire         cpu_enclave_ready_o,
    output wire  [31:0] cpu_enclave_rdata_o,
    output wire         cpu_enclave_slverr_o,

    input  wire         neg_attest_req_i,
    input  wire   [4:0] query_day_epoch_i,

    input  wire         enclave_ingest_req_i,
    input  wire   [5:0] ingest_slot_i,
    input  wire   [1:0] ingest_tag_class_i,
    input  wire         ingest_bystander_redacted_i,
    input  wire   [4:0] ingest_day_epoch_i,
    input  wire  [31:0] ingest_scope_hash_i,
    input  wire  [31:0] ingest_fact_digest_i,

    input  wire         judge_sig_submit_i,
    input  wire   [1:0] judge_id_i,
    input  wire  [31:0] warrant_nonce_i,
    input  wire  [31:0] warrant_case_scope_i,
    input  wire   [4:0] warrant_target_epoch_i,
    input  wire  [63:0] judge_mac_64_i,
    input  wire         warrant_close_i,

    output logic        kr_sram_men_o,
    output logic        kr_sram_wen_o,
    output logic        kr_sram_ren_o,
    output logic  [7:0] kr_sram_addr_o,
    output logic [31:0] kr_sram_din_o,
    input  wire  [31:0] kr_sram_dout_i,

    output logic        we_sram_men_o,
    output logic        we_sram_wen_o,
    output logic        we_sram_ren_o,
    output logic  [7:0] we_sram_addr_o,
    output logic [31:0] we_sram_din_o,
    input  wire  [31:0] we_sram_dout_i,

    output wire         crypto_busy_o,
    output logic        neg_attest_valid_o,
    output logic [63:0] neg_attest_mac_o,
    output wire   [2:0] judge_verified_mask_o,
    output wire         quorum_3of3_active_o,
    output logic        warrant_reject_sticky_o,
    output logic        epoch_shredded_reject_o,
    output logic        bystander_redaction_blocks_o,
    output logic  [5:0] curr_sec_slot_o,
    output logic  [4:0] curr_day_slot_o,
    output logic  [7:0] day_shred_cnt_o,
    output logic  [7:0] sec_shred_cnt_o,
    output logic  [7:0] deposition_read_cnt_o,
    output logic [31:0] witness_ledger_digest_o
);

    localparam logic [1:0] TAG_BYSTANDER_INTIMACY = 2'b00;
    localparam logic [1:0] TAG_PERTINENT_FORENSIC = 2'b10;

    localparam logic [127:0] K_WITNESS_SEAL = 128'hA739_51D2_E48C_19F3_6B20_C84E_7D15_3A91;
    localparam logic [127:0] K_JUDGE_0      = 128'h31F0_8C42_9A7B_D51E_4E63_20A9_B81C_57D4;
    localparam logic [127:0] K_JUDGE_1      = 128'h7C29_D418_53E6_0FB2_91A4_67C3_E250_8B19;
    localparam logic [127:0] K_JUDGE_2      = 128'hE583_19A7_C40D_62F8_3B71_9E25_46D0_CA83;

    assign cpu_keyring_slverr_o = cpu_keyring_req_i;

    logic  [1:0] slot_tag_q      [0:7];
    logic        slot_redacted_q [0:7];
    logic        slot_valid_q    [0:7];
    logic  [4:0] slot_epoch_q    [0:7];
    logic [31:0] slot_scope_q    [0:7];
    wire   [2:0] cam_idx_w = cpu_enclave_slot_i[2:0];
    wire         cam_in_range_w = (cpu_enclave_slot_i < 6'd8);

    logic [29:0] epoch_has_incident_q;
    logic [29:0] epoch_shredded_since_ingest_q;
    logic  [5:0] total_days_elapsed_q;

    logic  [2:0] judge_mask_q;
    logic [31:0] last_warrant_nonce_q;
    logic [31:0] pending_nonce_q;
    logic [31:0] pending_scope_q;
    logic  [4:0] pending_epoch_q;

    assign judge_verified_mask_o = judge_mask_q;
    assign quorum_3of3_active_o  = (judge_mask_q == 3'b111);

    localparam logic [1:0] OP_NONE       = 2'd0;
    localparam logic [1:0] OP_RATCHET    = 2'd1;
    localparam logic [1:0] OP_NEG_ATTEST = 2'd2;
    localparam logic [1:0] OP_JUDGE_MAC  = 2'd3;

    logic  [1:0] crypto_op_q;
    logic        sip_start_q;
    logic [127:0] sip_key_q;
    logic [127:0] sip_msg_q;
    wire         sip_busy_w;
    wire         sip_done_w;
    wire  [63:0] sip_mac_w;

    logic  [1:0] pend_judge_id_q;
    logic [63:0] pend_judge_mac_q;
    logic [31:0] pend_j_nonce_q;
    logic [31:0] pend_j_scope_q;
    logic  [4:0] pend_j_epoch_q;
    logic        ratchet_is_day_q;
    logic [63:0] ratchet_seed_q;

    assign crypto_busy_o = sip_busy_w || sip_start_q || (crypto_op_q != OP_NONE);

    guardian_siphash_mac64 u_siphash (
        .clk_100m  (clk_100m),
        .rst_n     (rst_n),
        .start_i   (sip_start_q),
        .key_128_i (sip_key_q),
        .msg_128_i (sip_msg_q),
        .busy_o    (sip_busy_w),
        .done_o    (sip_done_w),
        .mac_64_o  (sip_mac_w)
    );

    logic        ing_phase_q;
    logic  [5:0] ing_slot_q;
    logic [31:0] ing_digest_q;

    wire [4:0] sel_slot_ep_w = slot_epoch_q[cam_idx_w];
    wire slot_epoch_is_shredded_w = (sel_slot_ep_w < 5'd30)
                                  ? epoch_shredded_since_ingest_q[sel_slot_ep_w]
                                  : 1'b1;

    wire slot_deposition_admissible_w =
        quorum_3of3_active_o &&
        hw_ext_bus_idle_i &&
        (!cpu_enclave_we_i) &&
        cam_in_range_w &&
        slot_valid_q[cam_idx_w] &&
        (!slot_epoch_is_shredded_w) &&
        (sel_slot_ep_w == pending_epoch_q) &&
        (slot_tag_q[cam_idx_w] == TAG_PERTINENT_FORENSIC) &&
        slot_redacted_q[cam_idx_w] &&
        (slot_scope_q[cam_idx_w] == pending_scope_q);

    wire cpu_enclave_denied_w = cpu_enclave_req_i && (!slot_deposition_admissible_w);
    logic enclave_rd_ack_q;

    assign cpu_enclave_slverr_o = cpu_enclave_denied_w;
    assign cpu_enclave_ready_o  = cpu_enclave_denied_w || enclave_rd_ack_q;
    assign cpu_enclave_rdata_o  = (enclave_rd_ack_q && slot_deposition_admissible_w)
                                ? we_sram_dout_i
                                : 32'd0;

    always_comb begin
        we_sram_men_o  = 1'b0;
        we_sram_wen_o  = 1'b0;
        we_sram_ren_o  = 1'b0;
        we_sram_addr_o = 8'd0;
        we_sram_din_o  = 32'd0;

        if (enclave_ingest_req_i) begin
            we_sram_men_o  = 1'b1;
            we_sram_wen_o  = 1'b1;
            we_sram_addr_o = {ingest_slot_i, 2'b00};
            we_sram_din_o  = {
                ingest_tag_class_i,
                ingest_bystander_redacted_i,
                1'b1,
                7'd0, ingest_day_epoch_i,
                active_sector_id_i,
                2'd0, curr_sec_slot_o
            };
        end else if (ing_phase_q) begin
            we_sram_men_o  = 1'b1;
            we_sram_wen_o  = 1'b1;
            we_sram_addr_o = {ing_slot_q, 2'b10};
            we_sram_din_o  = ing_digest_q;
        end else if (cpu_enclave_req_i && slot_deposition_admissible_w && (!enclave_rd_ack_q)) begin
            we_sram_men_o  = 1'b1;
            we_sram_ren_o  = 1'b1;
            we_sram_addr_o = {cpu_enclave_slot_i, cpu_enclave_word_i};
        end
    end

    integer i;
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 8; i = i + 1) begin
                slot_tag_q[i]      <= TAG_BYSTANDER_INTIMACY;
                slot_redacted_q[i] <= 1'b0;
                slot_valid_q[i]    <= 1'b0;
                slot_epoch_q[i]    <= 5'd0;
                slot_scope_q[i]    <= 32'd0;
            end
            epoch_has_incident_q          <= 30'd0;
            epoch_shredded_since_ingest_q <= 30'd0;
            total_days_elapsed_q          <= 6'd0;
            judge_mask_q                  <= 3'b000;
            last_warrant_nonce_q          <= 32'd0;
            pending_nonce_q               <= 32'd0;
            pending_scope_q               <= 32'd0;
            pending_epoch_q               <= 5'd0;
            crypto_op_q                   <= OP_NONE;
            sip_start_q                   <= 1'b0;
            sip_key_q                     <= 128'd0;
            sip_msg_q                     <= 128'd0;
            pend_judge_id_q               <= 2'd0;
            pend_judge_mac_q              <= 64'd0;
            pend_j_nonce_q                <= 32'd0;
            pend_j_scope_q                <= 32'd0;
            pend_j_epoch_q                <= 5'd0;
            ratchet_is_day_q              <= 1'b0;
            ratchet_seed_q                <= 64'h39EC_5F01_A2B4_C8D7;
            ing_phase_q                   <= 1'b0;
            ing_slot_q                    <= 6'd0;
            ing_digest_q                  <= 32'd0;
            enclave_rd_ack_q              <= 1'b0;
            kr_sram_men_o                 <= 1'b0;
            kr_sram_wen_o                 <= 1'b0;
            kr_sram_ren_o                 <= 1'b0;
            kr_sram_addr_o                <= 8'd0;
            kr_sram_din_o                 <= 32'd0;
            neg_attest_valid_o            <= 1'b0;
            neg_attest_mac_o              <= 64'd0;
            warrant_reject_sticky_o       <= 1'b0;
            epoch_shredded_reject_o       <= 1'b0;
            bystander_redaction_blocks_o  <= 1'b0;
            curr_sec_slot_o               <= 6'd0;
            curr_day_slot_o               <= 5'd0;
            day_shred_cnt_o               <= 8'd0;
            sec_shred_cnt_o               <= 8'd0;
            deposition_read_cnt_o         <= 8'd0;
            witness_ledger_digest_o       <= 32'h3900_A7E5;
        end else begin
            sip_start_q      <= 1'b0;
            kr_sram_men_o    <= 1'b0;
            kr_sram_wen_o    <= 1'b0;
            kr_sram_ren_o    <= 1'b0;
            ing_phase_q      <= 1'b0;
            enclave_rd_ack_q <= cpu_enclave_req_i && slot_deposition_admissible_w && (!enclave_rd_ack_q);

            if (cpu_enclave_req_i && slot_deposition_admissible_w && (!enclave_rd_ack_q)) begin
                deposition_read_cnt_o   <= deposition_read_cnt_o + 8'd1;
                witness_ledger_digest_o <= {witness_ledger_digest_o[23:0], 2'b10, cpu_enclave_slot_i}
                                         ^ pending_scope_q ^ we_sram_dout_i ^ kr_sram_dout_i;
            end

            if (cpu_enclave_req_i && quorum_3of3_active_o &&
                cam_in_range_w &&
                ((slot_tag_q[cam_idx_w] == TAG_BYSTANDER_INTIMACY) ||
                 (!slot_redacted_q[cam_idx_w]))) begin
                bystander_redaction_blocks_o <= 1'b1;
            end

            if (warrant_close_i) begin
                judge_mask_q <= 3'b000;
            end

            if (enclave_ingest_req_i) begin
                if (ingest_slot_i < 6'd8) begin
                    slot_tag_q[ingest_slot_i[2:0]]      <= ingest_tag_class_i;
                    slot_redacted_q[ingest_slot_i[2:0]] <= ingest_bystander_redacted_i;
                    slot_valid_q[ingest_slot_i[2:0]]    <= 1'b1;
                    slot_epoch_q[ingest_slot_i[2:0]]    <= (ingest_day_epoch_i < 5'd30) ? ingest_day_epoch_i : 5'd0;
                    slot_scope_q[ingest_slot_i[2:0]]    <= ingest_scope_hash_i;
                end
                if ((ingest_day_epoch_i < 5'd30) && (ingest_tag_class_i != TAG_BYSTANDER_INTIMACY)) begin
                    epoch_has_incident_q[ingest_day_epoch_i] <= 1'b1;
                end
                if (ingest_day_epoch_i < 5'd30) begin
                    epoch_shredded_since_ingest_q[ingest_day_epoch_i] <= 1'b0;
                end
                ing_phase_q  <= 1'b1;
                ing_slot_q   <= ingest_slot_i;
                ing_digest_q <= ingest_fact_digest_i;
            end

            if (crypto_op_q == OP_NONE) begin
                if (neg_attest_req_i) begin
                    if ((query_day_epoch_i < 5'd30) && (!epoch_has_incident_q[query_day_epoch_i])) begin
                        neg_attest_valid_o <= 1'b0;
                        crypto_op_q        <= OP_NEG_ATTEST;
                        sip_key_q          <= K_WITNESS_SEAL;
                        sip_msg_q          <= {
                            32'h4E45_4730,
                            19'd0, query_day_epoch_i, active_sector_id_i,
                            active_evol_hash_i,
                            32'h5354_4736
                        };
                        sip_start_q        <= 1'b1;
                    end else begin
                        neg_attest_valid_o <= 1'b0;
                    end
                end else if (judge_sig_submit_i) begin
                    if ((judge_id_i > 2'd2) ||
                        (warrant_target_epoch_i >= 5'd30) ||
                        (warrant_nonce_i <= last_warrant_nonce_q)) begin
                        warrant_reject_sticky_o <= 1'b1;
                    end else if (epoch_shredded_since_ingest_q[warrant_target_epoch_i]) begin
                        epoch_shredded_reject_o <= 1'b1;
                        warrant_reject_sticky_o <= 1'b1;
                    end else begin
                        pend_judge_id_q  <= judge_id_i;
                        pend_judge_mac_q <= judge_mac_64_i;
                        pend_j_nonce_q   <= warrant_nonce_i;
                        pend_j_scope_q   <= warrant_case_scope_i;
                        pend_j_epoch_q   <= warrant_target_epoch_i;
                        crypto_op_q      <= OP_JUDGE_MAC;
                        sip_key_q        <= (judge_id_i == 2'd0) ? K_JUDGE_0 :
                                            (judge_id_i == 2'd1) ? K_JUDGE_1 : K_JUDGE_2;
                        sip_msg_q        <= {
                            32'h5752_4E54,
                            25'd0, judge_id_i, warrant_target_epoch_i,
                            warrant_case_scope_i,
                            warrant_nonce_i
                        };
                        sip_start_q      <= 1'b1;
                    end
                end else if (day_epoch_tick_i) begin
                    ratchet_is_day_q <= 1'b1;
                    crypto_op_q      <= OP_RATCHET;
                    sip_key_q        <= K_WITNESS_SEAL;
                    sip_msg_q        <= {ratchet_seed_q, 53'd0, hw_trng_entropy_i, 3'd0, curr_day_slot_o};
                    sip_start_q      <= 1'b1;
                end else if (sec_tick_i && (!tier23_freeze_active_i)) begin
                    ratchet_is_day_q <= 1'b0;
                    crypto_op_q      <= OP_RATCHET;
                    sip_key_q        <= K_WITNESS_SEAL;
                    sip_msg_q        <= {ratchet_seed_q, 53'd0, hw_trng_entropy_i, 2'd0, curr_sec_slot_o};
                    sip_start_q      <= 1'b1;
                end
            end else if (sip_done_w) begin
                crypto_op_q <= OP_NONE;
                case (crypto_op_q)
                    OP_NEG_ATTEST: begin
                        neg_attest_mac_o        <= sip_mac_w;
                        neg_attest_valid_o      <= 1'b1;
                        witness_ledger_digest_o <= witness_ledger_digest_o ^ sip_mac_w[31:0];
                    end
                    OP_JUDGE_MAC: begin
                        if (sip_mac_w == pend_judge_mac_q) begin
                            if (judge_mask_q == 3'b000) begin
                                pending_nonce_q              <= pend_j_nonce_q;
                                pending_scope_q              <= pend_j_scope_q;
                                pending_epoch_q              <= pend_j_epoch_q;
                                judge_mask_q[pend_judge_id_q] <= 1'b1;
                            end else if ((pend_j_nonce_q == pending_nonce_q) &&
                                         (pend_j_scope_q == pending_scope_q) &&
                                         (pend_j_epoch_q == pending_epoch_q) &&
                                         (!judge_mask_q[pend_judge_id_q])) begin
                                judge_mask_q[pend_judge_id_q] <= 1'b1;
                                if ((judge_mask_q | (3'b001 << pend_judge_id_q)) == 3'b111) begin
                                    last_warrant_nonce_q    <= pend_j_nonce_q;
                                    witness_ledger_digest_o <= witness_ledger_digest_o ^ sip_mac_w[63:32];
                                end
                            end else begin
                                warrant_reject_sticky_o <= 1'b1;
                            end
                        end else begin
                            warrant_reject_sticky_o <= 1'b1;
                        end
                    end
                    OP_RATCHET: begin
                        ratchet_seed_q <= sip_mac_w;
                        kr_sram_men_o  <= 1'b1;
                        kr_sram_wen_o  <= 1'b1;
                        kr_sram_din_o  <= sip_mac_w[31:0] ^ sip_mac_w[63:32];
                        if (ratchet_is_day_q) begin
                            kr_sram_addr_o  <= 8'd128 + {3'd0, curr_day_slot_o};
                            day_shred_cnt_o <= day_shred_cnt_o + 8'd1;
                            if (total_days_elapsed_q >= 6'd29) begin
                                epoch_shredded_since_ingest_q[curr_day_slot_o] <= 1'b1;
                                epoch_has_incident_q[curr_day_slot_o]          <= 1'b0;
                                if (quorum_3of3_active_o && (pending_epoch_q == curr_day_slot_o)) begin
                                    judge_mask_q <= 3'b000;
                                end
                            end else begin
                                total_days_elapsed_q <= total_days_elapsed_q + 6'd1;
                            end
                            curr_day_slot_o <= (curr_day_slot_o == 5'd29) ? 5'd0 : (curr_day_slot_o + 5'd1);
                        end else begin
                            kr_sram_addr_o  <= {2'd0, curr_sec_slot_o};
                            sec_shred_cnt_o <= sec_shred_cnt_o + 8'd1;
                            curr_sec_slot_o <= (curr_sec_slot_o == 6'd59) ? 6'd0 : (curr_sec_slot_o + 6'd1);
                        end
                    end
                    default: begin end
                endcase
            end
        end
    end

endmodule

`default_nettype wire
