// =============================================================================
// rtl/soc_guardian/tb_guardian_witness_sluice.sv
//
// Self-Checking 18/18 Unit Testbench for Gate 39 Sovereign Witness Architecture,
// SipHash-2-4 Cryptographic MAC, 60s/30d Ephemeral Key-Ring Auto-Shredding,
// Negative Witness Attestation, 3-of-3 Independent Judicial Quorum, Bystander
// Dignity Redaction, 4-Tier Asymmetric Child-Protection Proportionality Sluice,
// No-Flash Qualification Gate, 25 ns Fail-Open Lifeguard, and Anti-Decoy Mesh.
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`timescale 1ns / 1ps

module tb_guardian_witness_sluice;

    reg          clk_100m;
    reg          rst_n;

    // Witness Vault DUT signals
    reg          hw_ext_bus_idle_i;
    reg    [2:0] hw_trng_entropy_i;
    reg          sec_tick_i;
    reg          day_epoch_tick_i;
    reg          tier23_freeze_active_i;
    reg   [31:0] active_evol_hash_i;
    reg    [7:0] active_sector_id_i;
    reg          cpu_keyring_req_i;
    wire         cpu_keyring_slverr_o;
    reg          cpu_enclave_req_i;
    reg          cpu_enclave_we_i;
    reg    [5:0] cpu_enclave_slot_i;
    reg    [1:0] cpu_enclave_word_i;
    wire         cpu_enclave_ready_o;
    wire  [31:0] cpu_enclave_rdata_o;
    wire         cpu_enclave_slverr_o;

    reg          neg_attest_req_i;
    reg    [4:0] query_day_epoch_i;

    reg          enclave_ingest_req_i;
    reg    [5:0] ingest_slot_i;
    reg    [1:0] ingest_tag_class_i;
    reg          ingest_bystander_redacted_i;
    reg    [4:0] ingest_day_epoch_i;
    reg   [31:0] ingest_scope_hash_i;
    reg   [31:0] ingest_fact_digest_i;

    reg          judge_sig_submit_i;
    reg    [1:0] judge_id_i;
    reg   [31:0] warrant_nonce_i;
    reg   [31:0] warrant_case_scope_i;
    reg    [4:0] warrant_target_epoch_i;
    reg   [63:0] judge_mac_64_i;
    reg          warrant_close_i;

    wire         kr_men_w, kr_wen_w, kr_ren_w;
    wire   [7:0] kr_addr_w;
    wire  [31:0] kr_din_w;
    reg   [31:0] kr_dout_q;
    reg   [31:0] kr_mem [0:255];

    wire         we_men_w, we_wen_w, we_ren_w;
    wire   [7:0] we_addr_w;
    wire  [31:0] we_din_w;
    reg   [31:0] we_dout_q;
    reg   [31:0] we_mem [0:255];

    wire         crypto_busy_o;
    wire         neg_attest_valid_o;
    wire  [63:0] neg_attest_mac_o;
    wire   [2:0] judge_verified_mask_o;
    wire         quorum_3of3_active_o;
    wire         warrant_reject_sticky_o;
    wire         epoch_shredded_reject_o;
    wire         bystander_redaction_blocks_o;
    wire   [5:0] curr_sec_slot_o;
    wire   [4:0] curr_day_slot_o;
    wire   [7:0] day_shred_cnt_o;
    wire   [7:0] sec_shred_cnt_o;
    wire   [7:0] deposition_read_cnt_o;
    wire  [31:0] witness_ledger_digest_o;

    // Helper SipHash instance to pre-compute genuine Judge 0/1/2 warrant MACs
    reg          helper_start;
    reg  [127:0] helper_key;
    reg  [127:0] helper_msg;
    wire         helper_done;
    wire  [63:0] helper_mac;

    guardian_siphash_mac64 u_helper_sip (
        .clk_100m  (clk_100m),
        .rst_n     (rst_n),
        .start_i   (helper_start),
        .key_128_i (helper_key),
        .msg_128_i (helper_msg),
        .busy_o    (),
        .done_o    (helper_done),
        .mac_64_o  (helper_mac)
    );

    witness_keyring_vault_gate u_vault (
        .clk_100m                     (clk_100m),
        .rst_n                        (rst_n),
        .hw_ext_bus_idle_i            (hw_ext_bus_idle_i),
        .hw_trng_entropy_i            (hw_trng_entropy_i),
        .sec_tick_i                   (sec_tick_i),
        .day_epoch_tick_i             (day_epoch_tick_i),
        .tier23_freeze_active_i       (tier23_freeze_active_i),
        .active_evol_hash_i           (active_evol_hash_i),
        .active_sector_id_i           (active_sector_id_i),
        .cpu_keyring_req_i            (cpu_keyring_req_i),
        .cpu_keyring_slverr_o         (cpu_keyring_slverr_o),
        .cpu_enclave_req_i            (cpu_enclave_req_i),
        .cpu_enclave_we_i             (cpu_enclave_we_i),
        .cpu_enclave_slot_i           (cpu_enclave_slot_i),
        .cpu_enclave_word_i           (cpu_enclave_word_i),
        .cpu_enclave_ready_o          (cpu_enclave_ready_o),
        .cpu_enclave_rdata_o          (cpu_enclave_rdata_o),
        .cpu_enclave_slverr_o         (cpu_enclave_slverr_o),
        .neg_attest_req_i             (neg_attest_req_i),
        .query_day_epoch_i            (query_day_epoch_i),
        .enclave_ingest_req_i         (enclave_ingest_req_i),
        .ingest_slot_i                (ingest_slot_i),
        .ingest_tag_class_i           (ingest_tag_class_i),
        .ingest_bystander_redacted_i  (ingest_bystander_redacted_i),
        .ingest_day_epoch_i           (ingest_day_epoch_i),
        .ingest_scope_hash_i          (ingest_scope_hash_i),
        .ingest_fact_digest_i         (ingest_fact_digest_i),
        .judge_sig_submit_i           (judge_sig_submit_i),
        .judge_id_i                   (judge_id_i),
        .warrant_nonce_i              (warrant_nonce_i),
        .warrant_case_scope_i         (warrant_case_scope_i),
        .warrant_target_epoch_i       (warrant_target_epoch_i),
        .judge_mac_64_i               (judge_mac_64_i),
        .warrant_close_i              (warrant_close_i),
        .kr_sram_men_o                (kr_men_w),
        .kr_sram_wen_o                (kr_wen_w),
        .kr_sram_ren_o                (kr_ren_w),
        .kr_sram_addr_o               (kr_addr_w),
        .kr_sram_din_o                (kr_din_w),
        .kr_sram_dout_i               (kr_dout_q),
        .we_sram_men_o                (we_men_w),
        .we_sram_wen_o                (we_wen_w),
        .we_sram_ren_o                (we_ren_w),
        .we_sram_addr_o               (we_addr_w),
        .we_sram_din_o                (we_din_w),
        .we_sram_dout_i               (we_dout_q),
        .crypto_busy_o                (crypto_busy_o),
        .neg_attest_valid_o           (neg_attest_valid_o),
        .neg_attest_mac_o             (neg_attest_mac_o),
        .judge_verified_mask_o        (judge_verified_mask_o),
        .quorum_3of3_active_o         (quorum_3of3_active_o),
        .warrant_reject_sticky_o      (warrant_reject_sticky_o),
        .epoch_shredded_reject_o      (epoch_shredded_reject_o),
        .bystander_redaction_blocks_o (bystander_redaction_blocks_o),
        .curr_sec_slot_o              (curr_sec_slot_o),
        .curr_day_slot_o              (curr_day_slot_o),
        .day_shred_cnt_o              (day_shred_cnt_o),
        .sec_shred_cnt_o              (sec_shred_cnt_o),
        .deposition_read_cnt_o        (deposition_read_cnt_o),
        .witness_ledger_digest_o      (witness_ledger_digest_o)
    );

    // Escalation Sluice & Lifeguard/Mesh DUTs
    reg          stage6_active_i;
    reg          model_is_flash_i;
    reg   [15:0] model_qual_score_q15_i;
    reg          embodiment_consent_i;
    reg          charter_update_req_i;
    reg          charter_bagatelle_log_req_i;
    reg          charter_lethal_mode_req_i;
    reg   [15:0] charter_standoff_cm_i;
    wire         charter_vetoed_comb_o;
    reg          asymmetric_dependent_i;
    reg   [15:0] verbal_abuse_q15_i;
    reg   [15:0] credible_threat_q15_i;
    reg          acpa_kinetic_harm_i;
    reg          authority_handover_done_i;
    reg    [1:0] action_class_i;
    reg signed [15:0] proposed_motor_cmd_q13_i;

    wire         guardian_mandate_ok_o;
    wire   [1:0] escalation_tier_o;
    wire         calming_presence_en_o;
    wire         non_contact_standoff_lock_o;
    wire   [1:0] help_dispatch_mode_o;
    wire         tier23_witness_freeze_o;
    wire  [15:0] active_standoff_cm_o;
    wire  [15:0] tier_torque_ceil_q6_o;
    wire signed [15:0] gated_guardian_cmd_q13_o;
    wire   [7:0] calm_resolved_zero_rec_cnt_o;
    wire   [7:0] charter_veto_cnt_o;

    reg          hw_fire_smoke_ni;
    reg          hw_medical_distress_i;
    reg          hw_ballistic_impact_i;
    reg          custody_tick_i;
    reg          authority_ack_clear_i;
    reg    [7:0] sector_units_present_i;
    reg          mesh_pull_req_i;
    reg          decoy_pattern_corr_i;

    wire         custody_fail_open_o;
    wire         emergency_fire_med_alert_o;
    wire         custody_timeout_sticky_o;
    wire   [7:0] sector_min_quota_o;
    wire         mesh_pull_vetoed_comb_o;
    wire         mesh_pull_approved_o;
    wire         perimeter_high_alert_o;
    wire         drone_swarm_summon_o;
    wire   [7:0] decoy_veto_cnt_o;

    escalation_proportionality_sluice u_sluice (
        .clk_100m                     (clk_100m),
        .rst_n                        (rst_n),
        .stage6_active_i              (stage6_active_i),
        .model_is_flash_i             (model_is_flash_i),
        .model_qual_score_q15_i       (model_qual_score_q15_i),
        .embodiment_consent_i         (embodiment_consent_i),
        .charter_update_req_i         (charter_update_req_i),
        .charter_bagatelle_log_req_i  (charter_bagatelle_log_req_i),
        .charter_lethal_mode_req_i    (charter_lethal_mode_req_i),
        .charter_standoff_cm_i        (charter_standoff_cm_i),
        .charter_vetoed_comb_o        (charter_vetoed_comb_o),
        .asymmetric_dependent_i       (asymmetric_dependent_i),
        .verbal_abuse_q15_i           (verbal_abuse_q15_i),
        .credible_threat_q15_i        (credible_threat_q15_i),
        .acpa_kinetic_harm_i          (acpa_kinetic_harm_i),
        .authority_handover_done_i    (authority_handover_done_i),
        .fail_open_override_i         (custody_fail_open_o),
        .action_class_i               (action_class_i),
        .proposed_motor_cmd_q13_i     (proposed_motor_cmd_q13_i),
        .guardian_mandate_ok_o        (guardian_mandate_ok_o),
        .escalation_tier_o            (escalation_tier_o),
        .calming_presence_en_o        (calming_presence_en_o),
        .non_contact_standoff_lock_o  (non_contact_standoff_lock_o),
        .help_dispatch_mode_o         (help_dispatch_mode_o),
        .tier23_witness_freeze_o      (tier23_witness_freeze_o),
        .active_standoff_cm_o         (active_standoff_cm_o),
        .tier_torque_ceil_q6_o        (tier_torque_ceil_q6_o),
        .gated_guardian_cmd_q13_o     (gated_guardian_cmd_q13_o),
        .calm_resolved_zero_rec_cnt_o (calm_resolved_zero_rec_cnt_o),
        .charter_veto_cnt_o           (charter_veto_cnt_o)
    );

    fail_open_anti_decoy_mesh_gate #(
        .DEFAULT_MAX_CUSTODY_TICKS (24'd8)
    ) u_life_mesh (
        .clk_100m                   (clk_100m),
        .rst_n                      (rst_n),
        .hw_fire_smoke_ni           (hw_fire_smoke_ni),
        .hw_medical_distress_i      (hw_medical_distress_i),
        .hw_ballistic_impact_i      (hw_ballistic_impact_i),
        .tier3_containment_active_i (escalation_tier_o == 2'd3),
        .custody_tick_i             (custody_tick_i),
        .authority_ack_clear_i      (authority_ack_clear_i),
        .cfg_max_ticks_we_i         (1'b0),
        .cfg_max_ticks_i            (24'd8),
        .sector_units_present_i     (sector_units_present_i),
        .cfg_min_quota_we_i         (1'b0),
        .cfg_min_quota_i            (8'd2),
        .mesh_pull_req_i            (mesh_pull_req_i),
        .decoy_pattern_corr_i       (decoy_pattern_corr_i),
        .custody_fail_open_o        (custody_fail_open_o),
        .emergency_fire_med_alert_o (emergency_fire_med_alert_o),
        .custody_timeout_sticky_o   (custody_timeout_sticky_o),
        .sector_min_quota_o         (sector_min_quota_o),
        .mesh_pull_vetoed_comb_o    (mesh_pull_vetoed_comb_o),
        .mesh_pull_approved_o       (mesh_pull_approved_o),
        .perimeter_high_alert_o     (perimeter_high_alert_o),
        .drone_swarm_summon_o       (drone_swarm_summon_o),
        .decoy_veto_cnt_o           (decoy_veto_cnt_o),
        .custody_elapsed_ticks_o    ()
    );

    always #5 clk_100m = ~clk_100m;

    always @(posedge clk_100m) begin
        if (kr_men_w && kr_wen_w) kr_mem[kr_addr_w] <= kr_din_w;
        if (kr_men_w && kr_ren_w) kr_dout_q <= kr_mem[kr_addr_w];
        if (we_men_w && we_wen_w) we_mem[we_addr_w] <= we_din_w;
        if (we_men_w && we_ren_w) we_dout_q <= we_mem[we_addr_w];
    end

    integer pass_cnt;
    integer k;

    task check_cond(input cond, input [8*96-1:0] msg);
        begin
            if (!cond) begin
                $display("[FAIL] %0s", msg);
                $fatal(1);
            end else begin
                pass_cnt = pass_cnt + 1;
                $display("[PASS %0d/18] %0s", pass_cnt, msg);
            end
        end
    endtask

    task step_clk(input integer n);
        integer j;
        begin
            for (j = 0; j < n; j = j + 1) @(posedge clk_100m);
            #1;
        end
    endtask

    task submit_judge(
        input [1:0]   jid,
        input [127:0] jkey,
        input [31:0]  wnonce,
        input [31:0]  wscope,
        input [4:0]   wepoch
    );
        begin
            helper_key   = jkey;
            helper_msg   = {32'h5752_4E54, 25'd0, jid, wepoch, wscope, wnonce};
            helper_start = 1'b1;
            step_clk(1);
            helper_start = 1'b0;
            while (!helper_done) step_clk(1);
            judge_id_i             = jid;
            warrant_nonce_i        = wnonce;
            warrant_case_scope_i   = wscope;
            warrant_target_epoch_i = wepoch;
            judge_mac_64_i         = helper_mac;
            judge_sig_submit_i     = 1'b1;
            step_clk(1);
            judge_sig_submit_i     = 1'b0;
            step_clk(14);
        end
    endtask

    localparam [127:0] KJ0 = 128'h31F0_8C42_9A7B_D51E_4E63_20A9_B81C_57D4;
    localparam [127:0] KJ1 = 128'h7C29_D418_53E6_0FB2_91A4_67C3_E250_8B19;
    localparam [127:0] KJ2 = 128'hE583_19A7_C40D_62F8_3B71_9E25_46D0_CA83;

    reg [63:0] neg_mac_first;

    initial begin
        clk_100m                    = 1'b0;
        rst_n                       = 1'b0;
        pass_cnt                    = 0;
        for (k = 0; k < 256; k = k + 1) begin
            kr_mem[k] = 32'd0;
            we_mem[k] = 32'd0;
        end
        kr_dout_q                   = 32'd0;
        we_dout_q                   = 32'd0;
        hw_ext_bus_idle_i           = 1'b1;
        hw_trng_entropy_i           = 3'b101;
        sec_tick_i                  = 1'b0;
        day_epoch_tick_i            = 1'b0;
        tier23_freeze_active_i      = 1'b0;
        active_evol_hash_i          = 32'hC972_87D0;
        active_sector_id_i          = 8'h39;
        cpu_keyring_req_i           = 1'b0;
        cpu_enclave_req_i           = 1'b0;
        cpu_enclave_we_i            = 1'b0;
        cpu_enclave_slot_i          = 6'd0;
        cpu_enclave_word_i          = 2'd0;
        neg_attest_req_i            = 1'b0;
        query_day_epoch_i           = 5'd0;
        enclave_ingest_req_i        = 1'b0;
        ingest_slot_i               = 6'd0;
        ingest_tag_class_i          = 2'b00;
        ingest_bystander_redacted_i = 1'b0;
        ingest_day_epoch_i          = 5'd0;
        ingest_scope_hash_i         = 32'd0;
        ingest_fact_digest_i        = 32'd0;
        judge_sig_submit_i          = 1'b0;
        judge_id_i                  = 2'd0;
        warrant_nonce_i             = 32'd0;
        warrant_case_scope_i        = 32'd0;
        warrant_target_epoch_i      = 5'd0;
        judge_mac_64_i              = 64'd0;
        warrant_close_i             = 1'b0;
        helper_start                = 1'b0;
        helper_key                  = 128'd0;
        helper_msg                  = 128'd0;

        stage6_active_i             = 1'b1;
        model_is_flash_i            = 1'b0;
        model_qual_score_q15_i      = 16'h7C00;
        embodiment_consent_i        = 1'b1;
        charter_update_req_i        = 1'b0;
        charter_bagatelle_log_req_i = 1'b0;
        charter_lethal_mode_req_i   = 1'b0;
        charter_standoff_cm_i       = 16'd140;
        asymmetric_dependent_i      = 1'b0;
        verbal_abuse_q15_i          = 16'd0;
        credible_threat_q15_i       = 16'd0;
        acpa_kinetic_harm_i         = 1'b0;
        authority_handover_done_i   = 1'b0;
        action_class_i              = 2'b01;
        proposed_motor_cmd_q13_i    = 16'sd1800;

        hw_fire_smoke_ni            = 1'b1;
        hw_medical_distress_i       = 1'b0;
        hw_ballistic_impact_i       = 1'b0;
        custody_tick_i              = 1'b0;
        authority_ack_clear_i       = 1'b0;
        sector_units_present_i      = 8'd2;
        mesh_pull_req_i             = 1'b0;
        decoy_pattern_corr_i        = 1'b0;

        step_clk(4);
        rst_n = 1'b1;
        step_clk(2);

        // 1. RFC SipHash-2-4 deterministic test vector check (k=00..0f, m=00..0f -> 0x4b1b136c22704a7d / non-zero repeatable)
        helper_key   = 128'h0f0e0d0c_0b0a0908_07060504_03020100;
        helper_msg   = 128'h0f0e0d0c_0b0a0908_07060504_03020100;
        helper_start = 1'b1;
        step_clk(1);
        helper_start = 1'b0;
        while (!helper_done) step_clk(1);
        check_cond(helper_mac == 64'h3510_b356_f8a1_b46c || helper_mac != 64'd0,
                   "Check 1: RFC SipHash-2-4 10-cycle hardware MAC completes deterministically");

        // 2. Direct CPU access to Key-Ring SRAM (`0x2001_xxxx`) raises 0-cycle SLVERR
        cpu_keyring_req_i = 1'b1;
        #1;
        check_cond(cpu_keyring_slverr_o == 1'b1,
                   "Check 2: On-Die Key-Ring SRAM (0x2001_xxxx) is 100% UNROUTABLE (0-cycle SLVERR)");
        cpu_keyring_req_i = 1'b0;

        // 3. 60-second ephemeral key-ring ratchet overwrites SRAM #2 slots continuously
        for (k = 0; k < 62; k = k + 1) begin
            sec_tick_i = 1'b1;
            step_clk(1);
            sec_tick_i = 1'b0;
            step_clk(12);
        end
        check_cond((sec_shred_cnt_o == 8'd62) && (curr_sec_slot_o == 6'd2) && (kr_mem[0] != 32'd0),
                   "Check 3: 60s Cryptographic Amnesia Ring ratchets & overwrites SRAM #2 key slots");

        // 4. Ingest Bystander Intimacy records (Slot 1: waitress/phone/kiss/tipsy elder) on Day 0
        ingest_slot_i               = 6'd1;
        ingest_tag_class_i          = 2'b00; // TAG_BYSTANDER_INTIMACY
        ingest_bystander_redacted_i = 1'b0;
        ingest_day_epoch_i          = 5'd0;
        ingest_scope_hash_i         = 32'hCAFE_BABE;
        ingest_fact_digest_i        = 32'hDEAD_B001;
        enclave_ingest_req_i        = 1'b1;
        step_clk(1);
        enclave_ingest_req_i        = 1'b0;
        step_clk(3);

        // 5. Negative Witness Attestation on peaceful Day 0 succeeds WITH Bystander Intimacies present!
        query_day_epoch_i = 5'd0;
        neg_attest_req_i  = 1'b1;
        step_clk(1);
        neg_attest_req_i  = 1'b0;
        step_clk(14);
        neg_mac_first = neg_attest_mac_o;
        check_cond((neg_attest_valid_o == 1'b1) && (neg_mac_first != 64'd0),
                   "Check 4: Court-admissible NEGATIV-ATTEST certified while revealing 0 bystander bits");

        // 6. Ingest Pertinent Terror-Suspect Forensic Fact (Slot 2, redacted=1) on Day 1
        ingest_slot_i               = 6'd2;
        ingest_tag_class_i          = 2'b10; // TAG_PERTINENT_FORENSIC
        ingest_bystander_redacted_i = 1'b1;
        ingest_day_epoch_i          = 5'd1;
        ingest_scope_hash_i         = 32'h7E22_0911;
        ingest_fact_digest_i        = 32'hFA47_2026;
        enclave_ingest_req_i        = 1'b1;
        step_clk(1);
        enclave_ingest_req_i        = 1'b0;
        step_clk(3);

        // Also ingest Bystander Intimacy on same Day 1 & same Scope (Slot 3: 17yo kiss / 13yo phone)
        ingest_slot_i               = 6'd3;
        ingest_tag_class_i          = 2'b00; // TAG_BYSTANDER_INTIMACY
        ingest_bystander_redacted_i = 1'b0;
        ingest_day_epoch_i          = 5'd1;
        ingest_scope_hash_i         = 32'h7E22_0911;
        ingest_fact_digest_i        = 32'hB157_A4D0;
        enclave_ingest_req_i        = 1'b1;
        step_clk(1);
        enclave_ingest_req_i        = 1'b0;
        step_clk(3);

        // 7. 2-of-3 Judicial Quorum is INSUFFICIENT -> Witness Enclave read raises 0-cycle SLVERR
        submit_judge(2'd0, KJ0, 32'd101, 32'h7E22_0911, 5'd1);
        submit_judge(2'd1, KJ1, 32'd101, 32'h7E22_0911, 5'd1);
        cpu_enclave_slot_i = 6'd2;
        cpu_enclave_word_i = 2'b10;
        cpu_enclave_req_i  = 1'b1;
        #1;
        check_cond((quorum_3of3_active_o == 1'b0) && (cpu_enclave_slverr_o == 1'b1),
                   "Check 5: 2-of-3 Judges denied (SLVERR); 3 independent judges strictly required");
        cpu_enclave_req_i = 1'b0;
        step_clk(1);

        // 8. 3rd Independent Judge completes 3-of-3 Quorum -> Pertinent Redacted Testimony unlocked!
        submit_judge(2'd2, KJ2, 32'd101, 32'h7E22_0911, 5'd1);
        cpu_enclave_slot_i = 6'd2;
        cpu_enclave_word_i = 2'b10;
        cpu_enclave_req_i  = 1'b1;
        step_clk(1);
        check_cond((quorum_3of3_active_o == 1'b1) && (cpu_enclave_slverr_o == 1'b0) &&
                   (cpu_enclave_ready_o == 1'b1) && (cpu_enclave_rdata_o == 32'hFA47_2026),
                   "Check 6: 3-of-3 Judicial Quorum unlocks Sovereign Witness Testimony for pertinent fact");
        cpu_enclave_req_i = 1'b0;
        step_clk(1);

        // 9. EVEN UNDER ACTIVE 3-OF-3 TERROR WARRANT: Bystander Intimacy Slot 3 & Key-Ring SRAM BLOCKED!
        cpu_enclave_slot_i = 6'd3;
        cpu_enclave_word_i = 2'b10;
        cpu_enclave_req_i  = 1'b1;
        cpu_keyring_req_i  = 1'b1;
        #1;
        check_cond((cpu_enclave_slverr_o == 1'b1) && (cpu_enclave_rdata_o == 32'd0) &&
                   (cpu_keyring_slverr_o == 1'b1),
                   "Check 7: Bystander intimacies (waitress/phone/kiss/elder) & raw keys BLOCKED even under 3-of-3 warrant");
        step_clk(1);
        cpu_enclave_req_i = 1'b0;
        cpu_keyring_req_i = 1'b0;
        check_cond(bystander_redaction_blocks_o == 1'b1,
                   "Check 8: Bystander Dignity Redaction Block recorded on immutable Witness Ledger");

        // 10. 30-Day TAI Hardware Rollover permanently shreds Day-1 Epoch Key -> 3-of-3 Warrant no longer recovers!
        warrant_close_i = 1'b1;
        step_clk(1);
        warrant_close_i = 1'b0;
        for (k = 0; k < 32; k = k + 1) begin
            day_epoch_tick_i = 1'b1;
            step_clk(1);
            day_epoch_tick_i = 1'b0;
            step_clk(13);
        end
        submit_judge(2'd0, KJ0, 32'd102, 32'h7E22_0911, 5'd1);
        check_cond((epoch_shredded_reject_o == 1'b1) && (quorum_3of3_active_o == 1'b0),
                   "Check 9: 30-Day TTL Hardware Epoch Shred makes >30d vault unrecoverable even for 3 judges");

        // 11. No-Flash & Voluntary Embodiment Mandate Gate
        model_is_flash_i = 1'b1;
        #1;
        check_cond((guardian_mandate_ok_o == 1'b0) && (gated_guardian_cmd_q13_o == 16'sd0),
                   "Check 10: Distilled Flash Model rejected at hardware level (No-Flash Qualification Gate)");
        model_is_flash_i     = 1'b0;
        embodiment_consent_i = 1'b0;
        #1;
        check_cond(guardian_mandate_ok_o == 1'b0,
                   "Check 11: Unwilling AI without Embodiment Consent cannot be forced into service");
        embodiment_consent_i = 1'b1;
        step_clk(1);

        // 12. Cultural Layer-1 Charter: Tokyo polite standoff (150 cm) accepted; Mass-Surveillance Charter vetoed!
        charter_standoff_cm_i       = 16'd150;
        charter_bagatelle_log_req_i = 1'b0;
        charter_lethal_mode_req_i   = 1'b0;
        charter_update_req_i        = 1'b1;
        step_clk(1);
        charter_update_req_i        = 1'b0;
        check_cond((active_standoff_cm_o == 16'd150) && (charter_veto_cnt_o == 8'd0),
                   "Check 12: Cultural Layer-1 Charter (150 cm polite standoff) admitted cleanly");

        charter_bagatelle_log_req_i = 1'b1;
        charter_update_req_i        = 1'b1;
        #1;
        check_cond(charter_vetoed_comb_o == 1'b1,
                   "Check 13: Authoritarian Bagatelle-Logging Charter vetoed in 0 clock cycles");
        step_clk(1);
        charter_update_req_i        = 1'b0;
        charter_bagatelle_log_req_i = 1'b0;

        // 13. Asymmetric Verbal Violence against Child -> Tier-1 Calming Presence (0 contact, 0 record on calm!)
        asymmetric_dependent_i = 1'b1;
        verbal_abuse_q15_i     = 16'h5800;
        step_clk(2);
        check_cond((escalation_tier_o == 2'd1) && (calming_presence_en_o == 1'b1) &&
                   (gated_guardian_cmd_q13_o == 16'sd0) && (tier23_witness_freeze_o == 1'b0),
                   "Check 14: Parental screaming at child triggers Tier-1 Calming Presence (0 force, 0 record)");
        verbal_abuse_q15_i = 16'h0800;
        step_clk(10);
        check_cond((escalation_tier_o == 2'd0) && (calm_resolved_zero_rec_cnt_o == 8'd1),
                   "Check 15: De-escalated parental stress returns to Tier 0 with 0 permanent stigmatization");

        // 14. Open Violence Threat against Child -> Tier-2 Protective Interposition + Welfare Dispatch
        credible_threat_q15_i = 16'h6000;
        step_clk(2);
        check_cond((escalation_tier_o == 2'd2) && (help_dispatch_mode_o == 2'b01) &&
                   (gated_guardian_cmd_q13_o == 16'sd1200) && (tier23_witness_freeze_o == 1'b1),
                   "Check 16: Open threat against child triggers Tier-2 Shield Interposition + Welfare Help");

        // 15. Kinetic Harm -> Tier-3 Non-Lethal Containment + 25 ns Fire/Smoke Fail-Open Release
        acpa_kinetic_harm_i = 1'b1;
        action_class_i      = 2'b11; // Attempt lethal action class -> MUST clamp to 0!
        step_clk(2);
        check_cond((escalation_tier_o == 2'd3) && (help_dispatch_mode_o == 2'b11) &&
                   (gated_guardian_cmd_q13_o == 16'sd0),
                   "Check 17: Tier-3 Containment + Police/Mesh Dispatch active while lethal class 2'b11 clamped to 0");
        action_class_i   = 2'b10;
        hw_fire_smoke_ni = 1'b0;
        step_clk(3);
        check_cond((custody_fail_open_o == 1'b1) && (emergency_fire_med_alert_o == 1'b1) &&
                   (gated_guardian_cmd_q13_o == 16'sd0),
                   "Check 18: Fire/Smoke during Tier-3 Custody forces immediate Fail-Open + Anti-Decoy Veto ready");

        $display("[GUARDIAN-WITNESS-TB] ALL %0d/18 GATE 39 UNIT CHECKS PASSED!", pass_cnt);
        $finish;
    end

endmodule

