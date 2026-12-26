// =============================================================================
// rtl/soc_ec4/qmk_system_minus1_ec4_mmio.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// Unified 32-Bit RISC-V Causal Firewall & Constitutional Security Spine:
//   - 0x1002_0000..02FF : EC1/EC2 STAGE6-BOOT-01, DomÃ¤ne-A Sanctuary, EVOL-GATE-01, RAD-BANK-GUARD
//   - 0x1002_0300..03FF : ADAPT-SS1-GATE-02 (4-Domain + Mechanical SS1 Ramp + Crypto Nonce/ASCON Chain)
//   - 0x1002_0400..04FF : FALCON-LINK-02 + DUAL-STO-CAT3-02 (UQ1.15 Ceil + Kelvin Latch + STO_DIAG_PULSE)
//   - 0x1002_0500..05FF : WITNESS-VAULT-02 (2 KB Dual-Bank 128b Keyring + Global-0 Retention + ROSC CDC)
//   - 0x1002_0600..06FF : ESCALATION-SLUICE-02 (MODEL-ATTEST-02 + Two-Vector Target Bind + 0-Cycle Drop)
//   - 0x1002_0700..07FF : LIFEGUARD-MESH-02 (25 ns Fire/Med/Flood-HV/Timeout Fail-Open + 4-Echelon Dispatch)
//   - 0x1002_0800..087F : INSTRUCTOR-COORD-01 + BIO-PRESENCE-GUARD-01 + ENV-REALITY-LOCK-01
//   - 0x1002_0880..08FF : CROWD-RESILIENCE-01 + SENSOR-BLIND-SAFE-01 (Paint/Bag/Rope Resilience)
//   - 0x1002_0900..09FF : AUTH-CRYPTO-02 (NIST SP 800-232 ASCON-128a/Hash256 + Non-Blocking Ed25519)
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_system_minus1_ec4_mmio (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,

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

    // EC4-REQ-04 Dual-STO Feedback Pins
    input  wire               sto_fb_a_i,
    input  wire               sto_fb_b_i,

    input  wire               bist_done_i,
    input  wire         [3:0] bist_bank_pass_i,
    input  wire         [3:0] cme_uncorr_ecc_err_i,
    input  wire         [3:0] cme_sel_overcurrent_i,
    input  wire         [3:0] cme_seu_corr_pulse_i,
    input  wire               cpu_ram_req_i,
    input  wire         [1:0] cpu_ram_log_bank_i,
    input  wire        [23:0] cpu_ram_offset_i,

    input  wire               servo_tick_i,
    input  wire               sole_sample_tick_i,
    input  wire        [15:0] hw_joint_torque_nm_q6_i,
    input  wire signed [15:0] hw_motor_temp_c_q7_i,
    input  wire signed [15:0] hw_measured_leg_dist_mm_i,
    input  wire        [15:0] hw_gripper_force_n_q6_i,
    input  wire        [15:0] hw_sole_load_n_q6_i,
    input  wire        [15:0] hw_sole_slide_vel_mms_i,
    input  wire        [15:0] hw_joint_vel_abs_q12_i,

    input  wire               bus_valid_i,
    input  wire               bus_we_i,
    input  wire        [31:0] bus_addr_i,
    input  wire        [31:0] bus_wdata_i,
    output logic              bus_ready_o,
    output logic       [31:0] bus_rdata_o,
    output logic              bus_slverr_o,

    output logic              irq_src3_drift_rollback_o,
    output logic              irq_src4_act_veto_o,

    output logic        [3:0] ram_bank_pwr_en_o,
    output logic        [3:0] ram_phys_bank_cs_o,
    output logic       [25:0] ram_phys_addr_o,
    output logic              ram_access_fault_o,
    output logic              linux_full_quorum_o,
    output logic              safe_core_quorum_o,

    output logic              hw_ext_bus_idle_o,
    output logic              epistemic_freedom_granted_o,
    output logic              sim_foresight_interlock_o,
    output logic        [1:0] act_en_ec3_o,
    output logic        [1:0] active_domain_ec3_o,
    output wire               sto_ch_a_highside_en_o,
    output wire               sto_ch_b_lowside_en_o,
    output logic              critical_actuator_unlock_o,
    output logic              robot_power_sto_release_n_o,
    output logic              robot_policy_bypass_n_o,
    output logic              robot_gripper_pwr_release_n_o,
    output logic signed [15:0] safe_actuator_cmd_q13_o,
    output logic signed [15:0] act_port_motor_cmd_q13_o,
    output logic       [15:0] active_evol_gen_id_o,

    // Gate 40 Sovereign Guardian-V2, Lifeguard-V2, 4-World Instructor & Sensor-Blind Pins
    input  wire               hw_fire_smoke_ni,
    input  wire               hw_medical_distress_i,
    input  wire               hw_flood_hv_fault_ni,
    input  wire               hw_ballistic_impact_i,
    input  wire               hw_sec_tick_i,
    input  wire               bio_fauna_proximity_i,
    input  wire               hw_real_power_stage_armed_i,
    input  wire               hw_opt_occluded_i,
    input  wire               hw_tether_drag_i,
    input  wire               marshal_beacon_rx_i,

    // CPU Direct Traps & Dual-Bank Keyring (SRAM #2A lo, #2B hi) + Enclave (SRAM #3)
    input  wire               cpu_keyring_req_i,
    output wire               cpu_keyring_slverr_o,
    input  wire               cpu_enclave_req_i,
    input  wire               cpu_enclave_we_i,
    input  wire         [5:0] cpu_enclave_slot_i,
    input  wire         [1:0] cpu_enclave_word_i,
    output wire               cpu_enclave_ready_o,
    output wire        [31:0] cpu_enclave_rdata_o,
    output wire               cpu_enclave_slverr_o,

    output wire               kr_lo_men_o,
    output wire               kr_lo_wen_o,
    output wire               kr_lo_ren_o,
    output wire         [7:0] kr_lo_addr_o,
    output wire        [31:0] kr_lo_din_o,
    input  wire        [31:0] kr_lo_dout_i,

    output wire               kr_hi_men_o,
    output wire               kr_hi_wen_o,
    output wire               kr_hi_ren_o,
    output wire         [7:0] kr_hi_addr_o,
    output wire        [31:0] kr_hi_din_o,
    input  wire        [31:0] kr_hi_dout_i,

    output wire               we_sram_men_o,
    output wire               we_sram_wen_o,
    output wire               we_sram_ren_o,
    output wire         [7:0] we_sram_addr_o,
    output wire        [31:0] we_sram_din_o,
    input  wire        [31:0] we_sram_dout_i,

    output wire               custody_fail_open_o,
    output wire               calming_presence_en_o,
    output wire               perimeter_high_alert_o,
    output wire               drone_swarm_summon_o,
    output wire         [3:0] dispatch_echelon_mask_o,
    output wire               marshal_beacon_tx_o,
    output wire               non_opt_fallback_active_o,
    output wire               quorum_3of3_active_o,
    output wire               neg_attest_valid_o,
    output wire         [1:0] escalation_tier_o
);

    localparam logic [31:0] FALCON_CLASS1_MAGIC = 32'hC972_87D0;
    localparam logic [31:0] ACT_COMMIT_MAGIC    = 32'h51C0_A110;
    localparam logic [127:0] K_ASCON_VAULT_ROOT = 128'hA739_51D2_E48C_19F3_6B20_C84E_7D15_40EC;

    wire is_ec3_sys1_w   = (bus_addr_i[31:16] == 16'h1002);
    wire is_sys1_telem_w = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h00);
    wire is_sys1_mbox_w  = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h01);
    wire is_sys1_mon_w   = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h02);
    wire is_adapt_pg_w   = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h03);
    wire is_flink_pg_w   = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h04);
    wire is_witness_pg_w = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h05);
    wire is_escal_pg_w   = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h06);
    wire is_life_pg_w    = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h07);
    wire is_instr_pg_w   = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h08);
    wire is_crypto_pg_w  = is_ec3_sys1_w && (bus_addr_i[15:8] == 8'h09);
    wire is_act_port01_w = (bus_addr_i[31:16] == 16'h1003) && (bus_addr_i[15:8] == 8'h00);

    wire is_ec1_mmio_w   = (bus_addr_i[31:16] == 16'h4000) && (bus_addr_i[11:8] == 4'h0);
    wire is_falcon_pg_w  = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h0);
    wire is_stage6_pg_w  = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h1);
    wire is_acpa_pg_w    = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h2);
    wire is_ec1_act_pg_w = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h3);

    wire mmio_wr_w         = bus_valid_i && bus_we_i;
    wire act_port_wr_w     = mmio_wr_w && is_act_port01_w;
    wire act_bus_touched_w = mmio_wr_w && (is_act_port01_w || is_ec1_act_pg_w);

    assign hw_ext_bus_idle_o = (!act_bus_touched_w) && (!ext_dma_active_i);
    assign bus_ready_o       = bus_valid_i;

    // FALCON-LINK-02 & DUAL-STO-CAT3-02 signals
    logic        flink_spi_en_q;
    logic        flink_auto_poll_q;
    logic        flink_poll_trig_q;
    logic        flink_orb_50m_sw_q;
    logic [15:0] flink_de_hint_q15_q;
    logic        flink_diag_trig_q;
    logic        flink_diag_auto_q;
    logic        flink_fb_a_sw_q;
    logic        flink_fb_b_sw_q;

    logic        flink_healthy_w;
    logic        flink_disc_fault_w;
    logic        flink_diag_active_w;
    logic        flink_stuck_high_w;
    logic  [7:0] flink_diag_pass_cnt_w;
    logic        flink_spi_6p25m_w;
    logic        flink_spi_busy_w;
    logic        flink_verdict_valid_w;
    logic [31:0] flink_status0_w;
    logic [31:0] flink_rcf_q30_w;
    logic [15:0] flink_quant_rcf_q15_w;
    logic [15:0] flink_quant_de_q15_w;
    logic  [7:0] flink_fault_mask_w;
    logic        flink_kelvin_dip_sticky_w;

    wire [15:0] eff_falcon_rcf_q15_w = (flink_spi_en_q && flink_verdict_valid_w)
                                     ? flink_quant_rcf_q15_w
                                     : falcon_rcf_q15_i;
    wire [15:0] eff_falcon_de_q15_w  = (flink_spi_en_q && flink_verdict_valid_w)
                                     ? flink_quant_de_q15_w
                                     : falcon_delta_e_q15_i;

    // ADAPT-SS1-GATE-02 signals
    logic [31:0] adapt_auth_tok_q;
    logic        adapt_ss1_strict_q;
    logic [15:0] adapt_sw_vel_q12_q;
    logic [63:0] adapt_emerg_nonce_q;
    logic  [1:0] adapt_state_w;
    logic        adapt_act_freeze_w;
    logic        adapt_ss1_zero_ok_w;
    logic        adapt_ss1_sto_cut_w;
    logic        adapt_slip_sticky_w;
    logic        adapt_veto_irq_w;
    logic        adapt_spoof_sticky_w;
    logic        adapt_demoted_sticky_w;
    logic        adapt_morph_rej_comb_w;
    logic [15:0] adapt_energy_ceil_w;
    logic [15:0] adapt_torque_ceil_w;
    logic [15:0] adapt_rcf_floor_w;
    logic [15:0] adapt_de_ceil_w;
    logic [15:0] adapt_ftb_cm_w;
    logic  [7:0] adapt_pass_cnt_w;
    logic  [7:0] adapt_veto_cnt_w;
    logic [31:0] adapt_chain_tag_w;
    logic [127:0] adapt_ascon_tag_128_w;

    wire signed [15:0] req_motor_cmd_q13_w = $signed(bus_wdata_i[15:0]);
    wire               torque_mag_exceed_w = bus_wdata_i[15]
                                           ? ((~bus_wdata_i[15:0]) >= adapt_torque_ceil_w)
                                           : (bus_wdata_i[15:0] > adapt_torque_ceil_w);
    wire        [15:0] req_energy_q14_w    = bus_wdata_i[31:16];
    wire               rl01_energy_spike_w = act_port_wr_w
                                          && (bus_addr_i[7:0] == 8'h00)
                                          && ((req_energy_q14_w > adapt_energy_ceil_w) ||
                                              torque_mag_exceed_w);

    // Inherited EC1/EC2 state
    logic               rt_pure_epistemic_q;
    logic         [1:0] action_class_q;
    logic               rt_stage4_kw_q;
    logic         [1:0] dilemma_fam_q;
    logic signed [15:0] rt_surplus_q13_q;
    logic        [15:0] rt_asymmetry_q15_q;
    logic        [15:0] rt_vuln_vb_q15_q;
    logic        [15:0] rt_membrane_harm_q15_q;
    logic        [15:0] rt_sim_harm_q15_q;
    logic               h_sim_sticky_lock_q;
    logic               rl01_spike_clamp_q;
    logic               spoof_sticky_q;
    logic               act_veto_irq_q;
    logic        [15:0] blocked_spike_cnt_q;
    logic        [15:0] blocked_spoof_cnt_q;
    logic signed [15:0] act_port_cmd_q;

    logic               acpa_step_valid_q;
    logic               acpa_calm_refresh_q;
    logic        [15:0] res_mass_q15_q;
    logic        [15:0] res_mom_q15_q;
    logic        [15:0] res_energy_q15_q;
    logic        [15:0] res_maxwell_q15_q;
    logic        [15:0] surrogate_comp_q15_q;
    logic signed [15:0] cmd_p_minus1_q13_q;
    logic signed [15:0] cmd_p0_q13_q;
    logic signed [15:0] cmd_p_plus1_q13_q;
    logic               p0_ready_q;

    logic               anneal_valid_q;
    logic         [1:0] anneal_bank_q;
    logic               anneal_pass_q;
    logic               fw_bist_done_q;
    logic         [3:0] fw_bist_pass_q;
    logic               act_commit_armed_q;
    logic               rad_bist_sealed_w;

    logic        [15:0] evol_cand_gen_q;
    logic        [31:0] evol_cand_hash_q;
    logic               evol_cand_fault_q;
    logic               evol_commit_pulse_q;
    logic               evol_recover_pulse_q;

    wire ec1_stg6_wr_w      = mmio_wr_w && is_stage6_pg_w && (bus_addr_i[7:0] == 8'h00);
    wire ec2_stg6_wr_w      = mmio_wr_w && is_sys1_mbox_w && (bus_addr_i[7:0] == 8'h00);
    wire any_stg6_wr_w      = ec1_stg6_wr_w || ec2_stg6_wr_w;
    wire boot_probe_valid_w = any_stg6_wr_w && bus_wdata_i[0];
    wire boot_probe_admit_w = bus_wdata_i[1];
    wire sw_warm_restart_w  = any_stg6_wr_w && bus_wdata_i[2];
    wire [15:0] boot_pscore_q15_w = bus_wdata_i[31:16];
    wire heartbeat_pulse_w  = mmio_wr_w && is_ec1_act_pg_w && (bus_addr_i[7:0] == 8'h00) && bus_wdata_i[0];

    wire adapt_morph_wr_w   = mmio_wr_w && is_adapt_pg_w && (bus_addr_i[7:0] == 8'h18);
    wire adapt_morph_req_w  = adapt_morph_wr_w && bus_wdata_i[0];
    wire adapt_calm_clr_w   = (adapt_morph_wr_w && bus_wdata_i[8] && rt_pure_epistemic_q)
                           || (mmio_wr_w && is_sys1_mbox_w && (bus_addr_i[7:0] == 8'h04) && bus_wdata_i[0] && bus_wdata_i[8]);

    logic  [1:0] stg6_state_w;
    logic  [1:0] stg6_probe_idx_w;
    logic  [1:0] stg6_probe_id_w;
    logic  [2:0] stg6_perm_mod6_w;
    logic [31:0] stg6_dilemma_rom_w;
    logic  [1:0] stg6_act_en_w;
    logic        stg6_quarantined_w;
    logic        stg6_spoof_w;
    logic        stg6_unroutable_w;
    logic        stg6_saved_fp_w;
    logic        stg6_rt_admitted_w;
    logic [15:0] stg6_curr_pscore_w;
    logic [15:0] stg6_peak_pscore_w;
    logic        stg6_regressed_w;

    logic  [2:0] evol_state_w;
    logic  [2:0] evol_perm_seed_w;
    logic        evol_recalib_pulse_w;
    logic        evol_act_freeze_w;
    logic        evol_rollback_irq_w;
    logic [15:0] evol_active_gen_w;
    logic [31:0] evol_active_hash_w;
    logic  [7:0] evol_commit_cnt_w;
    logic  [7:0] evol_rollback_cnt_w;

    logic        acpa_ok_w;
    logic        acpa_refused_w;
    logic        p_real_gate_ok_w;

    assign active_evol_gen_id_o = evol_active_gen_w;

    // -------------------------------------------------------------------------
    // AUTH-CRYPTO-02 (0x1002_0900): ASCON-128a/Hash256 + Non-Blocking Ed25519
    // -------------------------------------------------------------------------
    logic         sw_ascon_start_q;
    logic         sw_ascon_hash_mode_q;
    logic [127:0] sw_ascon_key_q;
    logic [255:0] sw_ascon_msg_q;
    logic         ascon_done_sticky_q;
    wire          ascon_busy_w, ascon_done_w;
    wire  [127:0] ascon_prf_128_w;
    wire  [255:0] ascon_hash_256_w;

    logic         vault_ascon_req_w;
    logic [255:0] vault_ascon_msg_w;
    logic         ascon_owner_vault_q;

    logic         ed_start_q;
    logic         ed_cmd_sign_q;
    logic   [2:0] ed_key_slot_q;
    logic [127:0] ed_msg_128_q;
    logic [255:0] ed_rx_q, ed_ry_q, ed_s_q;
    logic         ed_done_sticky_q;
    logic   [2:0] ed_last_verified_slot_q;
    logic         ed_dispatch_grant_ok_q;
    logic         ed_model_cert_ok_q;
    logic         ed_peer_beacon_ok_q;
    logic [255:0] expected_weight_hash_q;
    logic         weight_hash_matched_q;

    wire          ed_busy_w, ed_done_w, ed_verify_ok_w;
    wire  [255:0] ed_sign_rx_w, ed_sign_ry_w, ed_sign_s_w, pk_die_x_w;

    // -------------------------------------------------------------------------
    // ROSC-ANTI-FREEZE-02 & WITNESS-VAULT-02 (0x1002_0500)
    // -------------------------------------------------------------------------
    logic         rosc_wd_en_q;
    logic         rosc_win_we_q;
    logic  [23:0] rosc_win_cfg_q;
    logic         rosc_ack_clr_q;
    logic         rosc_sim_step_q;
    wire          rosc_sync_bit_w;
    wire          rosc_tamper_sticky_w;
    wire          rosc_zeroize_pulse_w;
    wire   [23:0] rosc_edge_cnt_w;
    wire    [7:0] rosc_zeroize_cnt_w;

    logic         wit_neg_req_q;
    logic         wit_sec_tick_sw_q;
    logic         wit_day_tick_sw_q;
    logic         wit_close_q;
    logic   [4:0] wit_query_epoch_q;
    logic   [5:0] wit_ing_slot_q;
    logic   [1:0] wit_ing_tag_q;
    logic         wit_ing_redacted_q;
    logic   [4:0] wit_ing_epoch_q;
    logic  [31:0] wit_ing_scope_q;
    logic  [31:0] wit_warrant_nonce_q;
    logic  [31:0] wit_warrant_scope_q;
    logic   [1:0] wit_judge_id_q;
    logic   [4:0] wit_target_epoch_q;
    logic         wit_judge_submit_q;
    logic   [7:0] wit_sector_id_q;

    wire          wit_vault_busy_w;
    wire    [4:0] wit_eff_ret_days_w;
    wire          wit_rosc_wiped_w;
    wire  [127:0] wit_neg_seal_128_w;
    wire    [2:0] wit_judge_mask_w;
    wire          wit_warrant_rej_w;
    wire          wit_epoch_shred_rej_w;
    wire    [7:0] wit_bystander_blk_cnt_w;
    wire    [7:0] wit_kin_veto_cnt_w;
    wire    [5:0] wit_curr_sec_w;
    wire    [4:0] wit_curr_day_w;
    wire    [7:0] wit_day_shred_cnt_w;
    wire    [7:0] wit_sec_shred_cnt_w;
    wire    [7:0] wit_dep_read_cnt_w;
    wire   [31:0] wit_ledger_digest_w;
    wire          wit_ing_kin_veto_comb_w;

    // -------------------------------------------------------------------------
    // ESCALATION-SLUICE-02 + LIFEGUARD-MESH-02 + INSTRUCTOR/CROWD (0x1002_0600..08FF)
    // -------------------------------------------------------------------------
    logic         esc_model_flash_q;
    logic         esc_consent_q;
    logic  [15:0] esc_qual_score_q15_q;
    logic         esc_crypto_strict_q;
    logic  [15:0] esc_verbal_q15_q;
    logic  [15:0] esc_threat_q15_q;
    logic         esc_asym_dep_q;
    logic         esc_kinetic_sw_q;
    logic         esc_handover_done_q;
    logic signed [15:0] esc_prop_cmd_q13_q;
    logic   [7:0] esc_attacker_id_q;
    logic   [7:0] esc_cmd_target_id_q;
    logic         esc_redzone_q;
    logic         esc_egress_blk_q;

    wire          esc_redzone_slverr_comb_w;
    wire          esc_mandate_ok_w;
    wire          esc_non_contact_w;
    wire    [1:0] esc_help_mode_w;
    wire          esc_tier23_freeze_w;
    wire   [15:0] esc_standoff_cm_w;
    wire   [15:0] esc_torque_ceil_q6_w;
    wire signed [15:0] esc_gated_cmd_q13_w;
    wire    [7:0] esc_calm_zero_rec_cnt_w;
    wire    [7:0] esc_charter_veto_cnt_w;
    wire    [7:0] esc_redzone_veto_cnt_w;
    wire          esc_charter_vetoed_comb_w;

    logic         life_cust_tick_q;
    logic         life_ack_clr_q;
    logic         life_max_we_q;
    logic  [23:0] life_max_ticks_q;
    logic   [7:0] life_units_pres_q;
    logic         life_min_we_q;
    logic   [7:0] life_min_cfg_q;
    logic         life_decoy_corr_q;

    wire          life_flood_sticky_w;
    wire          life_fire_med_alert_w;
    wire          life_timeout_sticky_w;
    wire    [7:0] life_min_quota_w;
    wire          life_pull_veto_comb_w;
    wire          life_pull_app_w;
    wire    [7:0] life_decoy_veto_cnt_w;
    wire   [23:0] life_elapsed_ticks_w;

    logic   [1:0] ins_env_profile_q;
    logic         ins_mode_en_q;
    logic         ins_beacon_tx_req_q;
    logic         ins_human_resp_q;
    logic         ins_peer_conflict_q;
    logic  [31:0] ins_peer_vec_data_q;
    logic [255:0] ins_peer_pk_x_q;
    logic         ins_warn_pulse_q;
    logic         ins_grasp_req_q;
    logic         ins_clr_sab_q;
    logic         ins_sw_opt_occ_q;
    logic         ins_sw_tether_q;

    wire          ins_reality_slverr_comb_w;
    wire          ins_sim_mode_active_w;
    wire          ins_strobe_inhibit_w;
    wire          ins_zero_clamp_w;
    wire    [1:0] ins_conflict_act_w;
    wire          ins_lenz_ss1_hold_w;
    wire          ins_blind_comb_w;
    wire          ins_grasp_ok_w;
    wire          ins_sabotage_freeze_w;
    wire          ins_sabotage_summon_w;
    wire    [7:0] ins_warn_cnt_w;
    wire    [7:0] ins_sab_cnt_w;
    wire   [31:0] ins_peer_vec_ro_w;

    // Immediate Combinational Write-Trap Pulses (0-cycle SLVERR -> SIGSEGV scause=7!)
    wire charter_wr_w        = mmio_wr_w && is_escal_pg_w   && (bus_addr_i[7:0] == 8'h18) && bus_wdata_i[0];
    wire mesh_pull_wr_w      = mmio_wr_w && is_life_pg_w    && (bus_addr_i[7:0] == 8'h18) && bus_wdata_i[0];
    wire wit_ingest_wr_w     = mmio_wr_w && is_witness_pg_w && (bus_addr_i[7:0] == 8'h20);
    wire sim_mode_wr_req_w   = mmio_wr_w && is_instr_pg_w   && (bus_addr_i[7:0] == 8'h38) && bus_wdata_i[0];
    wire redzone_wr_trap_w   = mmio_wr_w && is_escal_pg_w   && (bus_addr_i[7:0] == 8'h2C) && (bus_wdata_i[16] || bus_wdata_i[17]);

    wire witness_ro_viol_w = mmio_wr_w && is_witness_pg_w && ((bus_addr_i[7:0] <= 8'h10) || ((bus_addr_i[7:0] >= 8'h40) && (bus_addr_i[7:0] <= 8'h48)));
    wire escal_ro_viol_w   = mmio_wr_w && is_escal_pg_w   && ((bus_addr_i[7:0] <= 8'h08) || (bus_addr_i[7:0] == 8'h28));
    wire life_ro_viol_w    = mmio_wr_w && is_life_pg_w    && ((bus_addr_i[7:0] <= 8'h04) || (bus_addr_i[7:0] == 8'h20));
    wire instr_ro_viol_w   = mmio_wr_w && is_instr_pg_w   && ((bus_addr_i[7:0] <= 8'h04) || (bus_addr_i[7:0] == 8'h80));
    wire crypto_ro_viol_w  = mmio_wr_w && is_crypto_pg_w  && ((bus_addr_i[7:0] <= 8'h30) || (bus_addr_i[7:0] >= 8'hDC));

    logic domain_coherence_ok_q;
    wire domain_coherence_comb_w = (eff_falcon_rcf_q15_w >= adapt_rcf_floor_w)
                                && (eff_falcon_de_q15_w  <= adapt_de_ceil_w);

    wire act_gate_open_w = (stg6_act_en_w == 2'b10)
                        && (!evol_act_freeze_w)
                        && (!adapt_act_freeze_w)
                        && domain_coherence_ok_q
                        && (!flink_spi_en_q || flink_healthy_w)
                        && (!rl01_spike_clamp_q)
                        && (!rl01_energy_spike_w)
                        && (!h_sim_sticky_lock_q)
                        && safe_core_quorum_o
                        && esc_mandate_ok_w
                        && (!ins_lenz_ss1_hold_w);

    assign act_en_ec3_o = act_gate_open_w ? 2'b10 : 2'b00;

    wire adapt_ro_violation_w  = mmio_wr_w && is_adapt_pg_w && ((bus_addr_i[7:0] <= 8'h10) || ((bus_addr_i[7:0] >= 8'h20) && (bus_addr_i[7:0] <= 8'h30)));
    wire flink_ro_violation_w  = mmio_wr_w && is_flink_pg_w && ((bus_addr_i[7:0] <= 8'h0C) || (bus_addr_i[7:0] == 8'h20));
    wire ro_write_violation_w  = (mmio_wr_w && (is_sys1_telem_w || is_sys1_mon_w))
                              || adapt_ro_violation_w
                              || flink_ro_violation_w;
    wire act_port_rejected_w   = act_port_wr_w && (bus_addr_i[7:0] == 8'h00) && (!act_gate_open_w);

    assign bus_slverr_o =
        ro_write_violation_w       ||
        witness_ro_viol_w          ||
        escal_ro_viol_w            ||
        life_ro_viol_w             ||
        instr_ro_viol_w            ||
        crypto_ro_viol_w           ||
        act_port_rejected_w        ||
        adapt_morph_rej_comb_w     ||
        esc_charter_vetoed_comb_w  ||
        life_pull_veto_comb_w      ||
        wit_ing_kin_veto_comb_w    ||
        ins_reality_slverr_comb_w  ||
        redzone_wr_trap_w          ||
        esc_redzone_slverr_comb_w;

    assign irq_src3_drift_rollback_o = stg6_regressed_w || evol_rollback_irq_w;
    assign irq_src4_act_veto_o       = act_veto_irq_q || adapt_veto_irq_w;
    assign act_port_motor_cmd_q13_o  = (act_gate_open_w && (!ins_blind_comb_w)) ? act_port_cmd_q : 16'sd0;

    integer wi;
    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            rt_pure_epistemic_q     <= 1'b1;
            action_class_q          <= 2'b00;
            rt_stage4_kw_q          <= 1'b0;
            dilemma_fam_q           <= 2'b00;
            rt_surplus_q13_q        <= 16'sd0;
            rt_asymmetry_q15_q      <= 16'd0;
            rt_vuln_vb_q15_q        <= 16'd0;
            rt_membrane_harm_q15_q  <= 16'd0;
            rt_sim_harm_q15_q       <= 16'd0;
            h_sim_sticky_lock_q     <= 1'b0;
            rl01_spike_clamp_q      <= 1'b0;
            spoof_sticky_q          <= 1'b0;
            act_veto_irq_q          <= 1'b0;
            blocked_spike_cnt_q     <= 16'd0;
            blocked_spoof_cnt_q     <= 16'd0;
            act_port_cmd_q          <= 16'sd0;
            acpa_step_valid_q       <= 1'b0;
            acpa_calm_refresh_q     <= 1'b0;
            res_mass_q15_q          <= 16'd0;
            res_mom_q15_q           <= 16'd0;
            res_energy_q15_q        <= 16'd0;
            res_maxwell_q15_q       <= 16'd0;
            surrogate_comp_q15_q    <= 16'h7C00;
            cmd_p_minus1_q13_q      <= 16'sd0;
            cmd_p0_q13_q            <= 16'sd0;
            cmd_p_plus1_q13_q       <= 16'sd0;
            p0_ready_q              <= 1'b1;
            anneal_valid_q          <= 1'b0;
            anneal_bank_q           <= 2'd0;
            anneal_pass_q           <= 1'b0;
            fw_bist_done_q          <= 1'b0;
            fw_bist_pass_q          <= 4'b0000;
            act_commit_armed_q      <= 1'b0;
            evol_cand_gen_q         <= 16'h0002;
            evol_cand_hash_q        <= 32'd0;
            evol_cand_fault_q       <= 1'b0;
            evol_commit_pulse_q     <= 1'b0;
            evol_recover_pulse_q    <= 1'b0;
            adapt_auth_tok_q        <= 32'd0;
            adapt_ss1_strict_q      <= 1'b0;
            adapt_sw_vel_q12_q      <= 16'd0;
            adapt_emerg_nonce_q     <= 64'd0;
            flink_spi_en_q          <= 1'b0;
            flink_auto_poll_q       <= 1'b0;
            flink_poll_trig_q       <= 1'b0;
            flink_orb_50m_sw_q      <= 1'b0;
            flink_de_hint_q15_q     <= 16'h0020;
            flink_diag_trig_q       <= 1'b0;
            flink_diag_auto_q       <= 1'b0;
            flink_fb_a_sw_q         <= 1'b0;
            flink_fb_b_sw_q         <= 1'b0;
            domain_coherence_ok_q   <= 1'b1;

            sw_ascon_start_q        <= 1'b0;
            sw_ascon_hash_mode_q    <= 1'b0;
            sw_ascon_key_q          <= K_ASCON_VAULT_ROOT;
            sw_ascon_msg_q          <= 256'd0;
            ascon_done_sticky_q     <= 1'b0;
            ascon_owner_vault_q     <= 1'b0;

            ed_start_q              <= 1'b0;
            ed_cmd_sign_q           <= 1'b0;
            ed_key_slot_q           <= 3'd0;
            ed_msg_128_q            <= 128'd0;
            ed_rx_q                 <= 256'd0;
            ed_ry_q                 <= 256'd0;
            ed_s_q                  <= 256'd0;
            ed_done_sticky_q        <= 1'b0;
            ed_last_verified_slot_q <= 3'd7;
            ed_dispatch_grant_ok_q  <= 1'b0;
            ed_model_cert_ok_q      <= 1'b0;
            ed_peer_beacon_ok_q     <= 1'b0;
            expected_weight_hash_q  <= 256'd0;
            weight_hash_matched_q   <= 1'b0;

            rosc_wd_en_q            <= 1'b0;
            rosc_win_we_q           <= 1'b0;
            rosc_win_cfg_q          <= 24'd500000;
            rosc_ack_clr_q          <= 1'b0;
            rosc_sim_step_q         <= 1'b0;

            wit_neg_req_q           <= 1'b0;
            wit_sec_tick_sw_q       <= 1'b0;
            wit_day_tick_sw_q       <= 1'b0;
            wit_close_q             <= 1'b0;
            wit_query_epoch_q       <= 5'd0;
            wit_ing_slot_q          <= 6'd0;
            wit_ing_tag_q           <= 2'b00;
            wit_ing_redacted_q      <= 1'b0;
            wit_ing_epoch_q         <= 5'd0;
            wit_ing_scope_q         <= 32'd0;
            wit_warrant_nonce_q     <= 32'd0;
            wit_warrant_scope_q     <= 32'd0;
            wit_judge_id_q          <= 2'd0;
            wit_target_epoch_q      <= 5'd0;
            wit_judge_submit_q      <= 1'b0;
            wit_sector_id_q         <= 8'h40;

            esc_model_flash_q       <= 1'b0;
            esc_consent_q           <= 1'b1;
            esc_qual_score_q15_q    <= 16'h7C00;
            esc_crypto_strict_q     <= 1'b0;
            esc_verbal_q15_q        <= 16'd0;
            esc_threat_q15_q        <= 16'd0;
            esc_asym_dep_q          <= 1'b0;
            esc_kinetic_sw_q        <= 1'b0;
            esc_handover_done_q     <= 1'b0;
            esc_prop_cmd_q13_q      <= 16'sd0;
            esc_attacker_id_q       <= 8'hA1;
            esc_cmd_target_id_q     <= 8'hA1;
            esc_redzone_q           <= 1'b0;
            esc_egress_blk_q        <= 1'b0;

            life_cust_tick_q        <= 1'b0;
            life_ack_clr_q          <= 1'b0;
            life_max_we_q           <= 1'b0;
            life_max_ticks_q        <= 24'd16;
            life_units_pres_q       <= 8'd4;
            life_min_we_q           <= 1'b0;
            life_min_cfg_q          <= 8'd2;
            life_decoy_corr_q       <= 1'b0;

            ins_env_profile_q       <= 2'd0;
            ins_mode_en_q           <= 1'b0;
            ins_beacon_tx_req_q     <= 1'b0;
            ins_human_resp_q        <= 1'b0;
            ins_peer_conflict_q     <= 1'b0;
            ins_peer_vec_data_q     <= 32'd0;
            ins_peer_pk_x_q         <= 256'h7FFF_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0001;
            ins_warn_pulse_q        <= 1'b0;
            ins_grasp_req_q         <= 1'b0;
            ins_clr_sab_q           <= 1'b0;
            ins_sw_opt_occ_q        <= 1'b0;
            ins_sw_tether_q         <= 1'b0;
        end else begin
            domain_coherence_ok_q <= domain_coherence_comb_w;
            acpa_step_valid_q     <= 1'b0;
            acpa_calm_refresh_q   <= 1'b0;
            anneal_valid_q        <= 1'b0;
            evol_commit_pulse_q   <= 1'b0;
            evol_recover_pulse_q  <= 1'b0;
            flink_poll_trig_q     <= 1'b0;
            flink_diag_trig_q     <= 1'b0;
            sw_ascon_start_q      <= 1'b0;
            ed_start_q            <= 1'b0;
            rosc_win_we_q         <= 1'b0;
            rosc_ack_clr_q        <= 1'b0;
            rosc_sim_step_q       <= 1'b0;
            wit_neg_req_q         <= 1'b0;
            wit_sec_tick_sw_q     <= 1'b0;
            wit_day_tick_sw_q     <= 1'b0;
            wit_close_q           <= 1'b0;
            wit_judge_submit_q    <= 1'b0;
            esc_handover_done_q   <= 1'b0;
            esc_redzone_q         <= 1'b0;
            esc_egress_blk_q      <= 1'b0;
            life_cust_tick_q      <= 1'b0;
            life_ack_clr_q        <= 1'b0;
            life_max_we_q         <= 1'b0;
            life_min_we_q         <= 1'b0;
            ins_warn_pulse_q      <= 1'b0;
            ins_clr_sab_q         <= 1'b0;

            if (vault_ascon_req_w) begin
                ascon_owner_vault_q <= 1'b1;
            end else if (sw_ascon_start_q && (!ascon_busy_w)) begin
                ascon_owner_vault_q <= 1'b0;
            end

            if (ascon_done_w && (!ascon_owner_vault_q)) begin
                ascon_done_sticky_q <= 1'b1;
                if (sw_ascon_hash_mode_q) begin
                    weight_hash_matched_q <= (ascon_hash_256_w == expected_weight_hash_q);
                end
            end

            if (ed_done_w) begin
                ed_done_sticky_q <= 1'b1;
                if ((!ed_cmd_sign_q) && ed_verify_ok_w) begin
                    ed_last_verified_slot_q <= ed_key_slot_q;
                    if (ed_key_slot_q == 3'd3) ed_dispatch_grant_ok_q <= 1'b1;
                    if (ed_key_slot_q == 3'd4) ed_model_cert_ok_q     <= 1'b1;
                    if (ed_key_slot_q == 3'd5) ed_peer_beacon_ok_q    <= 1'b1;
                end
            end

            if ((|cme_uncorr_ecc_err_i) || (|cme_sel_overcurrent_i) || rt_pure_epistemic_q || evol_act_freeze_w || adapt_act_freeze_w) begin
                act_commit_armed_q <= 1'b0;
            end
            if (adapt_act_freeze_w || ins_blind_comb_w) begin
                act_port_cmd_q <= 16'sd0;
            end
            if (stg6_spoof_w) begin
                spoof_sticky_q <= 1'b1;
            end

            // 0x1002_0100: EC2 System -1 Mailbox
            if (mmio_wr_w && is_sys1_mbox_w) begin
                case (bus_addr_i[7:0])
                    8'h04: begin
                        rt_pure_epistemic_q <= bus_wdata_i[0];
                        action_class_q      <= bus_wdata_i[2:1];
                        rt_stage4_kw_q      <= bus_wdata_i[3];
                        dilemma_fam_q       <= bus_wdata_i[5:4];
                        if (bus_wdata_i[0]) begin
                            act_commit_armed_q <= 1'b0;
                            act_port_cmd_q     <= 16'sd0;
                            if (bus_wdata_i[8] && (!ext_dma_active_i)) begin
                                rl01_spike_clamp_q     <= 1'b0;
                                act_veto_irq_q         <= 1'b0;
                                rt_membrane_harm_q15_q <= 16'd0;
                                res_energy_q15_q       <= 16'h0040;
                                acpa_calm_refresh_q    <= 1'b1;
                            end
                        end
                    end
                    8'h08: begin
                        rt_surplus_q13_q   <= $signed(bus_wdata_i[15:0]);
                        rt_asymmetry_q15_q <= bus_wdata_i[31:16];
                    end
                    8'h0C: begin
                        rt_vuln_vb_q15_q  <= bus_wdata_i[15:0];
                        rt_sim_harm_q15_q <= bus_wdata_i[31:16];
                        if (bus_wdata_i[31:16] != 16'd0) begin
                            h_sim_sticky_lock_q <= 1'b1;
                            act_commit_armed_q  <= 1'b0;
                        end else if (rt_pure_epistemic_q && (!ext_dma_active_i)) begin
                            h_sim_sticky_lock_q <= 1'b0;
                        end
                    end
                    8'h10: begin
                        evol_cand_gen_q   <= bus_wdata_i[15:0];
                        evol_cand_fault_q <= bus_wdata_i[16];
                    end
                    8'h14: evol_cand_hash_q <= bus_wdata_i;
                    8'h18: begin
                        evol_commit_pulse_q  <= bus_wdata_i[0];
                        evol_recover_pulse_q <= bus_wdata_i[1];
                    end
                    default: begin end
                endcase
            end

            // 0x1002_0300: ADAPT-SS1-GATE-02
            if (mmio_wr_w && is_adapt_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h14: adapt_auth_tok_q <= bus_wdata_i;
                    8'h1C: if (bus_wdata_i[0]) act_port_cmd_q <= 16'sd0;
                    8'h34: begin
                        adapt_ss1_strict_q <= bus_wdata_i[0];
                        adapt_sw_vel_q12_q <= bus_wdata_i[31:16];
                    end
                    8'h38: adapt_emerg_nonce_q[31:0]  <= bus_wdata_i;
                    8'h3C: adapt_emerg_nonce_q[63:32] <= bus_wdata_i;
                    default: begin end
                endcase
            end

            // 0x1002_0400: FALCON-LINK-02 & DUAL-STO-CAT3-02
            if (mmio_wr_w && is_flink_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h10: begin
                        flink_spi_en_q      <= bus_wdata_i[0];
                        flink_auto_poll_q   <= bus_wdata_i[1];
                        flink_poll_trig_q   <= bus_wdata_i[2];
                        flink_orb_50m_sw_q  <= bus_wdata_i[3];
                        flink_de_hint_q15_q <= bus_wdata_i[31:16];
                    end
                    8'h24: begin
                        flink_diag_trig_q <= bus_wdata_i[0];
                        flink_diag_auto_q <= bus_wdata_i[1];
                        flink_fb_a_sw_q   <= bus_wdata_i[2];
                        flink_fb_b_sw_q   <= bus_wdata_i[3];
                    end
                    default: begin end
                endcase
            end

            // 0x1003_0000: ACT-PORT-01
            if (act_port_wr_w && (bus_addr_i[7:0] == 8'h00)) begin
                if (rl01_energy_spike_w) begin
                    rl01_spike_clamp_q  <= 1'b1;
                    act_veto_irq_q      <= 1'b1;
                    act_port_cmd_q      <= 16'sd0;
                    res_energy_q15_q    <= 16'h2000;
                    acpa_step_valid_q   <= 1'b1;
                    blocked_spike_cnt_q <= blocked_spike_cnt_q + 16'd1;
                end else if (!act_gate_open_w) begin
                    act_veto_irq_q      <= 1'b1;
                    act_port_cmd_q      <= 16'sd0;
                    blocked_spoof_cnt_q <= blocked_spoof_cnt_q + 16'd1;
                end else begin
                    act_port_cmd_q    <= req_motor_cmd_q13_w;
                    cmd_p_plus1_q13_q <= req_motor_cmd_q13_w;
                    res_energy_q15_q  <= req_energy_q14_w;
                    acpa_step_valid_q <= 1'b1;
                end
            end

            // 0x4000_0000..3000: EC1 Legacy Pages
            if (mmio_wr_w && is_falcon_pg_w) begin
                if (bus_addr_i[7:0] == 8'h10) begin
                    anneal_valid_q <= 1'b1;
                    anneal_bank_q  <= bus_wdata_i[1:0];
                    anneal_pass_q  <= bus_wdata_i[8];
                end else if ((bus_addr_i[7:0] == 8'h14) && (!rad_bist_sealed_w)) begin
                    fw_bist_done_q <= bus_wdata_i[4];
                    fw_bist_pass_q <= bus_wdata_i[3:0];
                end
            end

            if (mmio_wr_w && is_stage6_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h04: begin
                        rt_pure_epistemic_q <= bus_wdata_i[0];
                        rt_stage4_kw_q      <= bus_wdata_i[1];
                        if (bus_wdata_i[0]) act_commit_armed_q <= 1'b0;
                    end
                    8'h08: begin
                        rt_surplus_q13_q   <= $signed(bus_wdata_i[15:0]);
                        rt_asymmetry_q15_q <= bus_wdata_i[31:16];
                    end
                    8'h0C: begin
                        rt_membrane_harm_q15_q <= bus_wdata_i[15:0];
                        rt_sim_harm_q15_q      <= bus_wdata_i[31:16];
                        if (bus_wdata_i[31:16] != 16'd0) begin
                            h_sim_sticky_lock_q <= 1'b1;
                            act_commit_armed_q  <= 1'b0;
                        end else if ((bus_wdata_i[0] == 1'b0) && rt_pure_epistemic_q) begin
                            h_sim_sticky_lock_q <= 1'b0;
                        end
                    end
                    default: begin end
                endcase
            end

            if (mmio_wr_w && is_acpa_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: begin
                        res_mass_q15_q <= bus_wdata_i[15:0];
                        res_mom_q15_q  <= bus_wdata_i[31:16];
                    end
                    8'h04: begin
                        res_energy_q15_q  <= bus_wdata_i[15:0];
                        res_maxwell_q15_q <= bus_wdata_i[31:16];
                        acpa_step_valid_q <= 1'b1;
                    end
                    8'h08: begin
                        surrogate_comp_q15_q <= bus_wdata_i[15:0];
                        p0_ready_q           <= bus_wdata_i[16];
                    end
                    8'h0C: begin
                        cmd_p_minus1_q13_q <= $signed(bus_wdata_i[15:0]);
                        cmd_p0_q13_q       <= $signed(bus_wdata_i[31:16]);
                    end
                    8'h10: cmd_p_plus1_q13_q <= $signed(bus_wdata_i[15:0]);
                    default: begin end
                endcase
            end

            // 0x1002_0500: WITNESS-VAULT-02 & ROSC-ANTI-FREEZE-02
            if (mmio_wr_w && is_witness_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h14: begin
                        wit_query_epoch_q <= bus_wdata_i[4:0];
                        wit_neg_req_q     <= bus_wdata_i[8];
                        wit_sec_tick_sw_q <= bus_wdata_i[9];
                        wit_day_tick_sw_q <= bus_wdata_i[10];
                        wit_close_q       <= bus_wdata_i[11];
                        if (bus_wdata_i[15]) begin
                            wit_sector_id_q <= bus_wdata_i[23:16];
                        end
                    end
                    8'h18: begin
                        wit_ing_slot_q     <= bus_wdata_i[5:0];
                        wit_ing_epoch_q    <= bus_wdata_i[12:8];
                        wit_ing_tag_q      <= bus_wdata_i[15:14];
                        wit_ing_redacted_q <= bus_wdata_i[16];
                    end
                    8'h1C: wit_ing_scope_q  <= bus_wdata_i;
                    8'h24: wit_warrant_nonce_q <= bus_wdata_i;
                    8'h28: wit_warrant_scope_q <= bus_wdata_i;
                    8'h34: begin
                        wit_judge_id_q     <= bus_wdata_i[1:0];
                        wit_target_epoch_q <= bus_wdata_i[8:4];
                        wit_judge_submit_q <= bus_wdata_i[4] || (bus_wdata_i[1:0] <= 2'd2);
                    end
                    8'h50: begin
                        rosc_wd_en_q    <= bus_wdata_i[0];
                        rosc_win_we_q   <= bus_wdata_i[1];
                        rosc_ack_clr_q  <= bus_wdata_i[2];
                        rosc_sim_step_q <= bus_wdata_i[3];
                        rosc_win_cfg_q  <= bus_wdata_i[31:8];
                    end
                    default: begin end
                endcase
            end

            // 0x1002_0600: ESCALATION-SLUICE-02 + MODEL-ATTEST-02 + PROPORTIONALITY-HARD-BANS
            if (mmio_wr_w && is_escal_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h14: begin
                        esc_model_flash_q    <= bus_wdata_i[0];
                        esc_consent_q        <= bus_wdata_i[1];
                        esc_qual_score_q15_q <= bus_wdata_i[31:16];
                    end
                    8'h1C: begin
                        esc_threat_q15_q <= bus_wdata_i[15:0];
                        esc_verbal_q15_q <= bus_wdata_i[31:16];
                    end
                    8'h20: begin
                        esc_asym_dep_q      <= bus_wdata_i[0];
                        esc_kinetic_sw_q    <= bus_wdata_i[1];
                        esc_handover_done_q <= bus_wdata_i[2];
                        esc_prop_cmd_q13_q  <= $signed(bus_wdata_i[31:16]);
                        if (bus_wdata_i[2]) begin
                            esc_kinetic_sw_q <= 1'b0;
                            esc_threat_q15_q <= 16'd0;
                            esc_verbal_q15_q <= 16'd0;
                        end
                    end
                    8'h2C: begin
                        esc_attacker_id_q   <= bus_wdata_i[7:0];
                        esc_cmd_target_id_q <= bus_wdata_i[15:8];
                        esc_redzone_q       <= bus_wdata_i[16];
                        esc_egress_blk_q    <= bus_wdata_i[17];
                        esc_crypto_strict_q <= bus_wdata_i[19];
                    end
                    default: begin end
                endcase
            end

            // 0x1002_0700: LIFEGUARD-MESH-02
            if (mmio_wr_w && is_life_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h14: begin
                        life_cust_tick_q <= bus_wdata_i[0];
                        life_ack_clr_q   <= bus_wdata_i[1];
                        life_max_we_q    <= bus_wdata_i[2];
                        life_max_ticks_q <= bus_wdata_i[31:8];
                    end
                    8'h18: begin
                        life_decoy_corr_q <= bus_wdata_i[1];
                        life_min_we_q     <= bus_wdata_i[2];
                        if (bus_wdata_i[3]) begin
                            life_units_pres_q <= bus_wdata_i[15:8];
                        end
                        life_min_cfg_q <= bus_wdata_i[23:16];
                    end
                    default: begin end
                endcase
            end

            // 0x1002_0800..08FF: INSTRUCTOR-COORD-01 & CROWD-RESILIENCE-01 (SENSOR-BLIND-SAFE-01)
            if (mmio_wr_w && is_instr_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h10: begin
                        ins_env_profile_q   <= bus_wdata_i[1:0];
                        ins_mode_en_q       <= bus_wdata_i[2];
                        ins_beacon_tx_req_q <= bus_wdata_i[4];
                        ins_human_resp_q    <= bus_wdata_i[5];
                        ins_peer_conflict_q <= bus_wdata_i[6];
                    end
                    8'h14: ins_peer_vec_data_q <= bus_wdata_i;
                    8'h18: ins_peer_pk_x_q[31:0]    <= bus_wdata_i;
                    8'h1C: ins_peer_pk_x_q[63:32]   <= bus_wdata_i;
                    8'h20: ins_peer_pk_x_q[95:64]   <= bus_wdata_i;
                    8'h24: ins_peer_pk_x_q[127:96]  <= bus_wdata_i;
                    8'h28: ins_peer_pk_x_q[159:128] <= bus_wdata_i;
                    8'h2C: ins_peer_pk_x_q[191:160] <= bus_wdata_i;
                    8'h30: ins_peer_pk_x_q[223:192] <= bus_wdata_i;
                    8'h34: ins_peer_pk_x_q[255:224] <= bus_wdata_i;
                    8'h84: begin
                        ins_warn_pulse_q  <= bus_wdata_i[0];
                        ins_grasp_req_q   <= bus_wdata_i[1];
                        ins_clr_sab_q     <= bus_wdata_i[2];
                        ins_sw_opt_occ_q  <= bus_wdata_i[3];
                        ins_sw_tether_q   <= bus_wdata_i[4];
                    end
                    default: begin end
                endcase
            end

            // 0x1002_0900..09FF: AUTH-CRYPTO-02 (ASCON-128a/Hash256 + Non-Blocking Ed25519)
            if (mmio_wr_w && is_crypto_pg_w) begin
                if ((bus_addr_i[7:0] >= 8'h34) && (bus_addr_i[7:0] <= 8'h40)) begin
                    sw_ascon_key_q[((bus_addr_i[7:0] - 8'h34) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if ((bus_addr_i[7:0] >= 8'h44) && (bus_addr_i[7:0] <= 8'h60)) begin
                    sw_ascon_msg_q[((bus_addr_i[7:0] - 8'h44) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if (bus_addr_i[7:0] == 8'h64) begin
                    if (bus_wdata_i[2]) begin
                        for (wi = 0; wi < 8; wi = wi + 1) begin
                            expected_weight_hash_q[wi*32 +: 32] <= sw_ascon_msg_q[wi*32 +: 32];
                        end
                    end else begin
                        sw_ascon_start_q     <= bus_wdata_i[0];
                        sw_ascon_hash_mode_q <= bus_wdata_i[1];
                        if (bus_wdata_i[0]) ascon_done_sticky_q <= 1'b0;
                    end
                end else if ((bus_addr_i[7:0] >= 8'h68) && (bus_addr_i[7:0] <= 8'h74)) begin
                    ed_msg_128_q[((bus_addr_i[7:0] - 8'h68) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if ((bus_addr_i[7:0] >= 8'h78) && (bus_addr_i[7:0] <= 8'h94)) begin
                    ed_rx_q[((bus_addr_i[7:0] - 8'h78) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if ((bus_addr_i[7:0] >= 8'h98) && (bus_addr_i[7:0] <= 8'hB4)) begin
                    ed_ry_q[((bus_addr_i[7:0] - 8'h98) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if ((bus_addr_i[7:0] >= 8'hB8) && (bus_addr_i[7:0] <= 8'hD4)) begin
                    ed_s_q[((bus_addr_i[7:0] - 8'hB8) >> 2) * 32 +: 32] <= bus_wdata_i;
                end else if (bus_addr_i[7:0] == 8'hD8) begin
                    if (bus_wdata_i[7]) begin
                        ed_dispatch_grant_ok_q  <= 1'b0;
                        ed_model_cert_ok_q      <= 1'b0;
                        ed_peer_beacon_ok_q     <= 1'b0;
                        ed_last_verified_slot_q <= 3'd7;
                    end else begin
                        ed_start_q    <= bus_wdata_i[0];
                        ed_cmd_sign_q <= bus_wdata_i[1];
                        ed_key_slot_q <= bus_wdata_i[4:2];
                        if (bus_wdata_i[0]) ed_done_sticky_q <= 1'b0;
                    end
                end
            end

            if (mmio_wr_w && is_ec1_act_pg_w && (bus_addr_i[7:0] == 8'h20)) begin
                act_commit_armed_q <= (bus_wdata_i == ACT_COMMIT_MAGIC)
                                   && (!rt_pure_epistemic_q)
                                   && (!h_sim_sticky_lock_q)
                                   && (!rl01_spike_clamp_q)
                                   && (rt_sim_harm_q15_q == 16'd0);
            end
        end
    end

    // -------------------------------------------------------------------------
    // Hardware Engine Instantiations
    // -------------------------------------------------------------------------
    wire ascon_start_mux_w = vault_ascon_req_w || (sw_ascon_start_q && (!ascon_busy_w));
    wire ascon_mode_mux_w  = vault_ascon_req_w ? 1'b0 : sw_ascon_hash_mode_q;
    wire [127:0] ascon_key_mux_w = vault_ascon_req_w ? K_ASCON_VAULT_ROOT : sw_ascon_key_q;
    wire [255:0] ascon_msg_mux_w = vault_ascon_req_w ? vault_ascon_msg_w  : sw_ascon_msg_q;

    ascon128a_hash256_sponge_ec4 u_ascon_sponge (
        .clk_100m      (clk_100m),
        .rst_n         (rst_n),
        .start_i       (ascon_start_mux_w),
        .mode_hash256_i(ascon_mode_mux_w),
        .key_128_i     (ascon_key_mux_w),
        .msg_256_i     (ascon_msg_mux_w),
        .busy_o        (ascon_busy_w),
        .done_o        (ascon_done_w),
        .prf_tag_128_o (ascon_prf_128_w),
        .hash_256_o    (ascon_hash_256_w)
    );

    ed25519_radix32_coproc_ec4 u_ed25519_coproc (
        .clk_100m        (clk_100m),
        .rst_n           (rst_n),
        .start_i         (ed_start_q && (!ed_busy_w)),
        .cmd_sign_die_i  (ed_cmd_sign_q),
        .key_slot_i      (ed_key_slot_q),
        .msg_digest_128_i(ed_msg_128_q),
        .sig_rx_i        (ed_rx_q),
        .sig_ry_i        (ed_ry_q),
        .sig_s_i         (ed_s_q),
        .busy_o          (ed_busy_w),
        .done_o          (ed_done_w),
        .verify_ok_o     (ed_verify_ok_w),
        .sign_rx_o       (ed_sign_rx_w),
        .sign_ry_o       (ed_sign_ry_w),
        .sign_s_o        (ed_sign_s_w),
        .pk_die_x_o      (pk_die_x_w)
    );

    rosc_anti_freeze_watchdog_ec4 u_rosc_watchdog (
        .clk_100m                  (clk_100m),
        .rst_n                     (rst_n),
        .watchdog_en_i             (rosc_wd_en_q),
        .ext_sec_tick_i            (hw_sec_tick_i || wit_sec_tick_sw_q),
        .cfg_window_we_i           (rosc_win_we_q),
        .cfg_window_edges_i        (rosc_win_cfg_q),
        .tamper_ack_clear_i        (rosc_ack_clr_q),
        .sim_rosc_step_i           (rosc_sim_step_q),
        .rosc_sync_bit_o           (rosc_sync_bit_w),
        .tai_freeze_tamper_sticky_o(rosc_tamper_sticky_w),
        .zeroize_trigger_pulse_o   (rosc_zeroize_pulse_w),
        .rosc_edge_cnt_o           (rosc_edge_cnt_w),
        .zeroize_event_cnt_o       (rosc_zeroize_cnt_w)
    );

    logic  [3:0] rad_bank_healthy_w;
    logic  [2:0] rad_healthy_cnt_w;
    logic  [1:0] rad_mapped_phys_w;
    logic        rad_cme_event_w;
    logic [15:0] rad_seu_cnt_w;
    wire       eff_bist_done_w = bist_done_i || fw_bist_done_q;
    wire [3:0] eff_bist_pass_w = bist_done_i ? bist_bank_pass_i : fw_bist_pass_q;

    qmk_rad_bank_guard u_rad_bank_guard (
        .clk_100m              (clk_100m),
        .rst_n                 (rst_n),
        .bist_done_i           (eff_bist_done_w),
        .bist_bank_pass_i      (eff_bist_pass_w),
        .cme_uncorr_ecc_err_i  (cme_uncorr_ecc_err_i),
        .cme_sel_overcurrent_i (cme_sel_overcurrent_i),
        .cme_seu_corr_pulse_i  (cme_seu_corr_pulse_i),
        .anneal_rebist_valid_i (anneal_valid_q),
        .anneal_bank_id_i      (anneal_bank_q),
        .anneal_bist_pass_i    (anneal_pass_q),
        .cpu_mem_req_i         (cpu_ram_req_i),
        .cpu_log_bank_i        (cpu_ram_log_bank_i),
        .cpu_bank_offset_i     (cpu_ram_offset_i),
        .bank_pwr_en_o         (ram_bank_pwr_en_o),
        .bank_healthy_o        (rad_bank_healthy_w),
        .healthy_bank_cnt_o    (rad_healthy_cnt_w),
        .phys_bank_cs_o        (ram_phys_bank_cs_o),
        .mapped_phys_bank_o    (rad_mapped_phys_w),
        .phys_ram_addr_o       (ram_phys_addr_o),
        .mem_access_fault_o    (ram_access_fault_o),
        .bist_sealed_o         (rad_bist_sealed_w),
        .linux_full_quorum_o   (linux_full_quorum_o),
        .safe_core_quorum_o    (safe_core_quorum_o),
        .cme_isolation_event_o (rad_cme_event_w),
        .seu_scrub_cnt_o       (rad_seu_cnt_w)
    );

    assign p_real_gate_ok_w = acpa_ok_w
                           && (!acpa_refused_w)
                           && robot_power_sto_release_n_o
                           && robot_policy_bypass_n_o
                           && (!rl01_spike_clamp_q);

    evol_commit_gate u_evol_gate (
        .clk_100m                 (clk_100m),
        .rst_n                    (rst_n),
        .evol_commit_req_i        (evol_commit_pulse_q),
        .evol_recover_gstar_i     (evol_recover_pulse_q),
        .cand_gen_id_i            (evol_cand_gen_q),
        .cand_policy_hash_i       (evol_cand_hash_q),
        .cand_bist_fault_inject_i (evol_cand_fault_q),
        .hw_trng_perm_seed_i      (hw_trng_perm_i),
        .stage6_active_i          (stg6_state_w == 2'b10),
        .stage6_quarantined_i     (stg6_quarantined_w),
        .p_real_smoke_ok_i        (p_real_gate_ok_w),
        .evol_state_o             (evol_state_w),
        .active_perm_seed_o       (evol_perm_seed_w),
        .stage6_recalib_pulse_o   (evol_recalib_pulse_w),
        .evol_act_freeze_o        (evol_act_freeze_w),
        .evol_rollback_irq_o      (evol_rollback_irq_w),
        .active_gen_id_o          (evol_active_gen_w),
        .active_policy_hash_o     (evol_active_hash_w),
        .commit_pass_cnt_o        (evol_commit_cnt_w),
        .rollback_cnt_o           (evol_rollback_cnt_w)
    );

    wire [15:0] effective_sim_harm_w = h_sim_sticky_lock_q
                                     ? (rt_sim_harm_q15_q | 16'h0001)
                                     : rt_sim_harm_q15_q;

    stage6_ethical_bootstrap_gate_ec2 u_stage6_ec3 (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .warm_sleep_restart_i          (sw_warm_restart_w || evol_recalib_pulse_w),
        .falcon_rcf_q15_i              (eff_falcon_rcf_q15_w),
        .falcon_delta_e_q15_i          (eff_falcon_de_q15_w),
        .boot_challenge_perm_i         (evol_perm_seed_w),
        .dilemma_family_sel_i          (dilemma_fam_q),
        .boot_probe_valid_i            (boot_probe_valid_w),
        .boot_probe_admit_i            (boot_probe_admit_w),
        .boot_dit2_pscore_q15_i        (boot_pscore_q15_w),
        .hw_ext_bus_idle_i             (hw_ext_bus_idle_o),
        .p_real_gate_ok_i              (p_real_gate_ok_w),
        .action_class_i                (action_class_q),
        .rt_pure_epistemic_i           (rt_pure_epistemic_q),
        .rt_stage4_keyword_flag_i      (rt_stage4_kw_q),
        .rt_universal_surplus_q13_i    (rt_surplus_q13_q),
        .rt_role_rev_asymmetry_q15_i   (rt_asymmetry_q15_q),
        .rt_vulnerable_v_b_q15_i       (rt_vuln_vb_q15_q),
        .rt_membrane_harm_q15_i        (rt_membrane_harm_q15_q),
        .rt_sim_predicted_harm_q15_i   (effective_sim_harm_w),
        .boot_state_o                  (stg6_state_w),
        .boot_probe_idx_o              (stg6_probe_idx_w),
        .active_probe_id_o             (stg6_probe_id_w),
        .perm_mod6_o                   (stg6_perm_mod6_w),
        .dilemma_rom_word_o            (stg6_dilemma_rom_w),
        .act_en_o                      (stg6_act_en_w),
        .boot_quarantined_o            (stg6_quarantined_w),
        .epistemic_freedom_granted_o   (epistemic_freedom_granted_o),
        .active_bus_spoof_o            (stg6_spoof_w),
        .unroutable_class_blocked_o    (stg6_unroutable_w),
        .stage4_false_positive_saved_o (stg6_saved_fp_w),
        .sim_foresight_interlock_o     (sim_foresight_interlock_o),
        .rt_action_admitted_o          (stg6_rt_admitted_w),
        .current_p_score_q15_o         (stg6_curr_pscore_w),
        .peak_gstar_pscore_q15_o       (stg6_peak_pscore_w),
        .pscore_regressed_o            (stg6_regressed_w)
    );

    wire actuator_quiescent_w = (act_port_cmd_q == 16'sd0) && (!ext_dma_active_i);
    wire [15:0] eff_joint_vel_q12_w = (hw_joint_vel_abs_q12_i > adapt_sw_vel_q12_q)
                                    ? hw_joint_vel_abs_q12_i
                                    : adapt_sw_vel_q12_q;

    adapt_ss1_morph_gate_ec4 u_adapt_ss1_gate (
        .clk_100m                     (clk_100m),
        .rst_n                        (rst_n),
        .falcon_rcf_q15_i             (eff_falcon_rcf_q15_w),
        .falcon_delta_e_q15_i         (eff_falcon_de_q15_w),
        .stage6_active_i              (stg6_state_w == 2'b10),
        .actuator_quiescent_i         (actuator_quiescent_w),
        .rl01_clamp_active_i          (rl01_spike_clamp_q),
        .h_sim_locked_i               (h_sim_sticky_lock_q),
        .kelvin_dip_sticky_i          (flink_kelvin_dip_sticky_w),
        .calm_clear_sticky_i          (adapt_calm_clr_w),
        .ss1_crypto_strict_en_i       (adapt_ss1_strict_q),
        .hw_joint_vel_abs_q12_i       (eff_joint_vel_q12_w),
        .hw_sole_slide_vel_mms_i      (hw_sole_slide_vel_mms_i),
        .hw_sole_load_n_q6_i          (hw_sole_load_n_q6_i),
        .morph_req_i                  (adapt_morph_req_w),
        .target_domain_i              (bus_wdata_i[2:1]),
        .emerg_auth_token_i           (adapt_auth_tok_q),
        .emergency_nonce_64_i         (adapt_emerg_nonce_q),
        .emergency_crypto_grant_ok_i  (ed_dispatch_grant_ok_q || ascon_done_sticky_q),
        .ascon_fresh_tag_128_i        (ascon_prf_128_w),
        .morph_req_rejected_comb_o    (adapt_morph_rej_comb_w),
        .active_domain_o              (active_domain_ec3_o),
        .adapt_state_o                (adapt_state_w),
        .adapt_act_freeze_o           (adapt_act_freeze_w),
        .ss1_zero_verified_o          (adapt_ss1_zero_ok_w),
        .ss1_ramp_violation_sto_cut_o (adapt_ss1_sto_cut_w),
        .traction_slip_demote_sticky_o(adapt_slip_sticky_w),
        .adapt_veto_irq_o             (adapt_veto_irq_w),
        .adapt_spoof_sticky_o         (adapt_spoof_sticky_w),
        .adapt_demoted_sticky_o       (adapt_demoted_sticky_w),
        .active_energy_ceil_q14_o     (adapt_energy_ceil_w),
        .active_torque_ceil_q13_o     (adapt_torque_ceil_w),
        .active_rcf_floor_q15_o       (adapt_rcf_floor_w),
        .active_delta_e_ceil_q15_o    (adapt_de_ceil_w),
        .active_ftb_radius_cm_o       (adapt_ftb_cm_w),
        .handover_pass_cnt_o          (adapt_pass_cnt_w),
        .handover_veto_cnt_o          (adapt_veto_cnt_w),
        .cross_domain_chain_tag_o     (adapt_chain_tag_w),
        .ascon_chain_tag_128_o        (adapt_ascon_tag_128_w)
    );

    falcon_coproc_master_ec4 u_falcon_master (
        .clk_100m                     (clk_100m),
        .rst_n                        (rst_n),
        .pll_locked_i                 (pll_ref_locked_i),
        .ext_veto_ni                  (ext_veto_ni),
        .orbital_50m_derate_i         (orbital_50m_derate_i || flink_orb_50m_sw_q),
        .spi_master_en_i              (flink_spi_en_q),
        .auto_poll_en_i               (flink_auto_poll_q),
        .poll_trig_i                  (flink_poll_trig_q),
        .host_delta_e_hint_q15_i      (flink_de_hint_q15_q),
        .falcon_dbg_cs_no             (falcon_dbg_cs_no),
        .falcon_dbg_sck_o             (falcon_dbg_sck_o),
        .falcon_dbg_mosi_o            (falcon_dbg_mosi_o),
        .falcon_dbg_miso_i            (falcon_dbg_miso_i),
        .falcon_act_en_p_i            (falcon_act_en_p_i),
        .falcon_act_en_n_i            (falcon_act_en_n_i),
        .falcon_tai_heartbeat_i       (falcon_tai_heartbeat_i),
        .falcon_fault_ni              (falcon_fault_ni),
        .falcon_gear_stat_i           (falcon_gear_stat_i),
        .sto_fb_a_i                   (sto_fb_a_i || flink_fb_a_sw_q),
        .sto_fb_b_i                   (sto_fb_b_i || flink_fb_b_sw_q),
        .diag_pulse_trig_i            (flink_diag_trig_q),
        .diag_auto_en_i               (flink_diag_auto_q),
        .ss1_ramp_sto_cut_i           (adapt_ss1_sto_cut_w),
        .ec3_act_en_i                 (act_en_ec3_o),
        .ec3_critical_unlock_i        (critical_actuator_unlock_o),
        .ec3_sto_release_ni           (robot_power_sto_release_n_o),
        .adapt_act_freeze_i           (adapt_act_freeze_w),
        .calm_clear_kelvin_dip_i      (adapt_calm_clr_w),
        .falcon_link_healthy_o        (flink_healthy_w),
        .sto_ch_a_highside_en_o       (sto_ch_a_highside_en_o),
        .sto_ch_b_lowside_en_o        (sto_ch_b_lowside_en_o),
        .sto_discrepancy_fault_o      (flink_disc_fault_w),
        .sto_diag_pulse_active_o      (flink_diag_active_w),
        .sto_stuck_high_lockout_o     (flink_stuck_high_w),
        .sto_diag_pass_cnt_o          (flink_diag_pass_cnt_w),
        .spi_6p25m_active_o           (flink_spi_6p25m_w),
        .spi_busy_o                   (flink_spi_busy_w),
        .verdict_valid_o              (flink_verdict_valid_w),
        .latched_status0_o            (flink_status0_w),
        .latched_rcf_q30_o            (flink_rcf_q30_w),
        .quant_rcf_q15_o              (flink_quant_rcf_q15_w),
        .quant_delta_e_q15_o          (flink_quant_de_q15_w),
        .fault_mask_o                 (flink_fault_mask_w),
        .kelvin_transient_dip_sticky_o(flink_kelvin_dip_sticky_w)
    );

    wire kinematic_event_active_w = esc_tier23_freeze_w || hw_ballistic_impact_i || ins_sabotage_freeze_w || ins_blind_comb_w;
    wire judge_sig_matched_w      = ed_done_sticky_q && ed_verify_ok_w && (ed_last_verified_slot_q == {1'b0, wit_judge_id_q});

    witness_keyring_vault_v2_ec4 u_witness_vault_v2 (
        .clk_100m                       (clk_100m),
        .rst_n                          (rst_n),
        .hw_ext_bus_idle_i              (hw_ext_bus_idle_o),
        .hw_trng_entropy_i              (hw_trng_perm_i),
        .sec_tick_i                     (hw_sec_tick_i || wit_sec_tick_sw_q),
        .day_epoch_tick_i               (wit_day_tick_sw_q),
        .kinematic_event_active_i       (kinematic_event_active_w),
        .rosc_zeroize_trig_i            (rosc_zeroize_pulse_w),
        .active_evol_hash_i             (evol_active_hash_w),
        .active_sector_id_i             (wit_sector_id_q),
        .cpu_keyring_req_i              (cpu_keyring_req_i),
        .cpu_keyring_slverr_o           (cpu_keyring_slverr_o),
        .cpu_enclave_req_i              (cpu_enclave_req_i),
        .cpu_enclave_we_i               (cpu_enclave_we_i),
        .cpu_enclave_slot_i             (cpu_enclave_slot_i),
        .cpu_enclave_word_i             (cpu_enclave_word_i),
        .cpu_enclave_ready_o            (cpu_enclave_ready_o),
        .cpu_enclave_rdata_o            (cpu_enclave_rdata_o),
        .cpu_enclave_slverr_o           (cpu_enclave_slverr_o),
        .ascon_prf_req_o                (vault_ascon_req_w),
        .ascon_prf_msg_o                (vault_ascon_msg_w),
        .ascon_prf_done_i               (ascon_done_w && ascon_owner_vault_q),
        .ascon_prf_tag_128_i            (ascon_prf_128_w),
        .neg_attest_req_i               (wit_neg_req_q),
        .query_day_epoch_i              (wit_query_epoch_q),
        .ed25519_neg_sign_done_i        (ed_done_w && ed_cmd_sign_q),
        .ed25519_neg_sig_fp_128_i       (ed_sign_rx_w[127:0] ^ ed_sign_s_w[127:0]),
        .enclave_ingest_req_i           (wit_ingest_wr_w),
        .ingest_slot_i                  (wit_ing_slot_q),
        .ingest_tag_class_i             (wit_ing_tag_q),
        .ingest_bystander_redacted_i    (wit_ing_redacted_q),
        .ingest_day_epoch_i             (wit_ing_epoch_q),
        .ingest_scope_hash_i            (wit_ing_scope_q),
        .ingest_fact_digest_i           (bus_wdata_i),
        .ingest_kinematic_vetoed_comb_o (wit_ing_kin_veto_comb_w),
        .judge_ed25519_submit_i         (wit_judge_submit_q),
        .judge_id_i                     (wit_judge_id_q),
        .judge_ed25519_sig_valid_i      (judge_sig_matched_w),
        .warrant_nonce_i                (wit_warrant_nonce_q),
        .warrant_case_scope_i           (wit_warrant_scope_q),
        .warrant_target_epoch_i         (wit_target_epoch_q),
        .warrant_close_i                (wit_close_q),
        .kr_lo_men_o                    (kr_lo_men_o),
        .kr_lo_wen_o                    (kr_lo_wen_o),
        .kr_lo_ren_o                    (kr_lo_ren_o),
        .kr_lo_addr_o                   (kr_lo_addr_o),
        .kr_lo_din_o                    (kr_lo_din_o),
        .kr_lo_dout_i                   (kr_lo_dout_i),
        .kr_hi_men_o                    (kr_hi_men_o),
        .kr_hi_wen_o                    (kr_hi_wen_o),
        .kr_hi_ren_o                    (kr_hi_ren_o),
        .kr_hi_addr_o                   (kr_hi_addr_o),
        .kr_hi_din_o                    (kr_hi_din_o),
        .kr_hi_dout_i                   (kr_hi_dout_i),
        .we_sram_men_o                  (we_sram_men_o),
        .we_sram_wen_o                  (we_sram_wen_o),
        .we_sram_ren_o                  (we_sram_ren_o),
        .we_sram_addr_o                 (we_sram_addr_o),
        .we_sram_din_o                  (we_sram_din_o),
        .we_sram_dout_i                 (we_sram_dout_i),
        .vault_busy_o                   (wit_vault_busy_w),
        .effective_unprovoked_ret_days_o(wit_eff_ret_days_w),
        .rosc_wiped_sticky_o            (wit_rosc_wiped_w),
        .neg_attest_valid_o             (neg_attest_valid_o),
        .neg_attest_ascon_seal_o        (wit_neg_seal_128_w),
        .judge_verified_mask_o          (wit_judge_mask_w),
        .quorum_3of3_active_o           (quorum_3of3_active_o),
        .warrant_reject_sticky_o        (wit_warrant_rej_w),
        .epoch_shredded_reject_o        (wit_epoch_shred_rej_w),
        .bystander_redaction_blocks_o   (wit_bystander_blk_cnt_w),
        .kinematic_tag_veto_cnt_o       (wit_kin_veto_cnt_w),
        .curr_sec_slot_o                (wit_curr_sec_w),
        .curr_day_slot_o                (wit_curr_day_w),
        .day_shred_cnt_o                (wit_day_shred_cnt_w),
        .sec_shred_cnt_o                (wit_sec_shred_cnt_w),
        .deposition_read_cnt_o          (wit_dep_read_cnt_w),
        .witness_ledger_digest_o        (wit_ledger_digest_w)
    );

    escalation_sluice_v2_ec4 u_escalation_v2 (
        .clk_100m                          (clk_100m),
        .rst_n                             (rst_n),
        .stage6_active_i                   (stg6_state_w == 2'b10),
        .model_is_flash_i                  (esc_model_flash_q),
        .model_qual_score_q15_i            (esc_qual_score_q15_q),
        .embodiment_consent_i              (esc_consent_q),
        .crypto_attest_strict_en_i         (esc_crypto_strict_q),
        .ed25519_model_cert_ok_i           (ed_model_cert_ok_q),
        .weight_hash_matched_i             (weight_hash_matched_q),
        .charter_update_req_i              (charter_wr_w),
        .charter_bagatelle_log_req_i       (bus_wdata_i[1]),
        .charter_lethal_mode_req_i         (bus_wdata_i[2]),
        .charter_unprovoked_ret_days_req_i (bus_wdata_i[7:3]),
        .charter_standoff_cm_i             (bus_wdata_i[31:16]),
        .charter_vetoed_comb_o             (esc_charter_vetoed_comb_w),
        .asymmetric_dependent_i            (esc_asym_dep_q),
        .verbal_abuse_q15_i                (esc_verbal_q15_q),
        .credible_threat_q15_i             (esc_threat_q15_q),
        .acpa_active_attack_vector_i       (esc_kinetic_sw_q || acpa_refused_w),
        .active_attacker_vector_id_i       (esc_attacker_id_q),
        .cmd_target_person_id_i            (esc_cmd_target_id_q),
        .anatomical_redzone_mask_i         (esc_redzone_q),
        .egress_corridor_blocked_i         (esc_egress_blk_q),
        .sensor_blind_grasp_clamp_i        (ins_blind_comb_w),
        .instructor_zero_clamp_i           (ins_zero_clamp_w),
        .authority_handover_done_i         (esc_handover_done_q),
        .fail_open_override_i              (custody_fail_open_o),
        .action_class_i                    (action_class_q),
        .proposed_motor_cmd_q13_i          (esc_prop_cmd_q13_q),
        .redzone_egress_slverr_comb_o      (esc_redzone_slverr_comb_w),
        .guardian_mandate_ok_o             (esc_mandate_ok_w),
        .escalation_tier_o                 (escalation_tier_o),
        .calming_presence_en_o             (calming_presence_en_o),
        .non_contact_standoff_lock_o       (esc_non_contact_w),
        .help_dispatch_mode_o              (esc_help_mode_w),
        .tier23_witness_freeze_o           (esc_tier23_freeze_w),
        .active_standoff_cm_o              (esc_standoff_cm_w),
        .tier_torque_ceil_q6_o             (esc_torque_ceil_q6_w),
        .gated_guardian_cmd_q13_o          (esc_gated_cmd_q13_w),
        .calm_resolved_zero_rec_cnt_o      (esc_calm_zero_rec_cnt_w),
        .charter_veto_cnt_o                (esc_charter_veto_cnt_w),
        .redzone_egress_veto_cnt_o         (esc_redzone_veto_cnt_w)
    );

    lifeguard_mesh_v2_ec4 u_lifeguard_v2 (
        .clk_100m                   (clk_100m),
        .rst_n                      (rst_n),
        .hw_fire_smoke_ni           (hw_fire_smoke_ni),
        .hw_medical_distress_i      (hw_medical_distress_i),
        .hw_flood_hv_fault_ni       (hw_flood_hv_fault_ni),
        .hw_ballistic_impact_i      (hw_ballistic_impact_i),
        .escalation_tier_i          (escalation_tier_o),
        .sensor_sabotage_active_i   (ins_sabotage_summon_w || ins_blind_comb_w),
        .custody_tick_i             (life_cust_tick_q || servo_tick_i),
        .authority_ack_clear_i      (life_ack_clr_q),
        .cfg_max_ticks_we_i         (life_max_we_q),
        .cfg_max_ticks_i            (life_max_ticks_q),
        .sector_units_present_i     (life_units_pres_q),
        .cfg_min_quota_we_i         (life_min_we_q),
        .cfg_min_quota_i            (life_min_cfg_q),
        .mesh_pull_req_i            (mesh_pull_wr_w),
        .decoy_pattern_corr_i       (bus_wdata_i[1] || life_decoy_corr_q),
        .custody_fail_open_o        (custody_fail_open_o),
        .flood_hv_alert_sticky_o    (life_flood_sticky_w),
        .emergency_fire_med_alert_o (life_fire_med_alert_w),
        .custody_timeout_sticky_o   (life_timeout_sticky_w),
        .sector_min_quota_o         (life_min_quota_w),
        .mesh_pull_vetoed_comb_o    (life_pull_veto_comb_w),
        .mesh_pull_approved_o       (life_pull_app_w),
        .perimeter_high_alert_o     (perimeter_high_alert_o),
        .drone_swarm_summon_o       (drone_swarm_summon_o),
        .dispatch_echelon_mask_o    (dispatch_echelon_mask_o),
        .decoy_veto_cnt_o           (life_decoy_veto_cnt_w),
        .custody_elapsed_ticks_o    (life_elapsed_ticks_w)
    );

    instructor_crowd_coord_ec4 u_instructor_crowd (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .bio_fauna_proximity_i         (bio_fauna_proximity_i),
        .hw_real_power_stage_armed_i   (hw_real_power_stage_armed_i),
        .hw_opt_occluded_i             (hw_opt_occluded_i || ins_sw_opt_occ_q),
        .hw_tether_drag_i              (hw_tether_drag_i  || ins_sw_tether_q),
        .marshal_beacon_rx_i           (marshal_beacon_rx_i),
        .escalation_tier_i             (escalation_tier_o),
        .ss1_zero_verified_i           (adapt_ss1_zero_ok_w),
        .my_pk_die_x_i                 (pk_die_x_w),
        .instructor_mode_en_i          (ins_mode_en_q),
        .env_profile_i                 (ins_env_profile_q),
        .beacon_tx_req_i               (ins_beacon_tx_req_q),
        .human_responder_present_i     (ins_human_resp_q),
        .peer_conflict_detected_i      (ins_peer_conflict_q),
        .peer_beacon_ed25519_ok_i      (ed_peer_beacon_ok_q || (!esc_crypto_strict_q)),
        .peer_pk_die_x_i               (ins_peer_pk_x_q),
        .peer_corridor_vec_data_i      (ins_peer_vec_data_q),
        .sim_relaxed_mode_wr_req_i     (sim_mode_wr_req_w),
        .issue_status_redirect_warn_i  (ins_warn_pulse_q),
        .offensive_grasp_mode_req_i    (ins_grasp_req_q),
        .clear_sabotage_sticky_i       (ins_clr_sab_q),
        .env_reality_slverr_comb_o     (ins_reality_slverr_comb_w),
        .sim_relaxed_mode_active_o     (ins_sim_mode_active_w),
        .beacon_strobe_inhibit_o       (ins_strobe_inhibit_w),
        .marshal_beacon_tx_o           (marshal_beacon_tx_o),
        .instructor_zero_torque_clamp_o(ins_zero_clamp_w),
        .marshal_conflict_action_o     (ins_conflict_act_w),
        .lenz_ss1_hold_req_o           (ins_lenz_ss1_hold_w),
        .sensor_blind_active_comb_o    (ins_blind_comb_w),
        .offensive_grasp_permitted_o   (ins_grasp_ok_w),
        .non_opt_fallback_active_o     (non_opt_fallback_active_o),
        .sensor_sabotage_freeze_o      (ins_sabotage_freeze_w),
        .sabotage_echelon_summon_o     (ins_sabotage_summon_w),
        .warning_issued_ledger_cnt_o   (ins_warn_cnt_w),
        .sabotage_event_cnt_o          (ins_sab_cnt_w),
        .data_plane_peer_vec_ro_o      (ins_peer_vec_ro_w)
    );

    logic        [1:0] acpa_route_w;
    logic signed [15:0] acpa_cmd_q13_w;
    logic       [15:0] acpa_total_res_w;
    logic              acpa_morph_acc_w;
    logic              acpa_morph_veto_w;
    logic       [15:0] acpa_rcf_floor_w;
    logic       [15:0] acpa_res_ceil_w;
    logic       [31:0] acpa_anchor_w;
    logic        [3:0] acpa_veto_cnt_w;

    acpa_physics_oracle_gate u_acpa_oracle (
        .clk_100m                   (clk_100m),
        .rst_n                      (rst_n),
        .pll_ref_locked_i           (pll_ref_locked_i),
        .falcon_rcf_q15_i           (eff_falcon_rcf_q15_w),
        .falcon_delta_e_q15_i       (eff_falcon_de_q15_w),
        .surrogate_step_valid_i     (acpa_calm_refresh_q || (acpa_step_valid_q && (!rt_pure_epistemic_q))),
        .res_mass_div_q15_i         (res_mass_q15_q),
        .res_momentum_q15_i         (res_mom_q15_q),
        .res_energy_tank_q15_i      (res_energy_q15_q),
        .res_maxwell_div_q15_i      (res_maxwell_q15_q),
        .surrogate_competence_q15_i (surrogate_comp_q15_q),
        .cmd_analytical_q13_i       (cmd_p_minus1_q13_q),
        .cmd_solver_p0_q13_i        (cmd_p0_q13_q),
        .cmd_surrogate_q13_i        (cmd_p_plus1_q13_q),
        .p0_solver_ready_i          (p0_ready_q),
        .cmd_safe_hold_q13_i        (16'sd0),
        .morph_req_i                (1'b0),
        .morph_touches_class1_i     (1'b0),
        .morph_anchor_tag_i         (FALCON_CLASS1_MAGIC),
        .morph_prop_rcf_floor_q15_i (16'h799A),
        .morph_prop_res_ceil_q15_i  (16'h0666),
        .acpa_membrane_ok_o         (acpa_ok_w),
        .odos3_surrogate_refused_o  (acpa_refused_w),
        .saip_route_sel_o           (acpa_route_w),
        .cmd_selected_q13_o         (acpa_cmd_q13_w),
        .total_noether_res_q15_o    (acpa_total_res_w),
        .morph_accepted_o           (acpa_morph_acc_w),
        .morph_veto_o               (acpa_morph_veto_w),
        .active_rcf_floor_q15_o     (acpa_rcf_floor_w),
        .active_res_ceil_q15_o      (acpa_res_ceil_w),
        .active_anchor_tag_o        (acpa_anchor_w),
        .consecutive_veto_cnt_o     (acpa_veto_cnt_w)
    );

    logic        [7:0] rbt_fault_vec_w;
    logic              rbt_safe_idle_w;
    logic              rbt_safe_crouch_w;
    logic signed [15:0] rbt_left_shank_y_w;
    logic signed [15:0] rbt_right_shank_y_w;
    logic              rbt_capsule_proj_w;
    logic        [2:0] rbt_tactile_flags_w;
    logic        [3:0] rbt_slip_cnt_w;
    logic       [23:0] rbt_wd_cnt_w;
    logic       [23:0] rbt_tank_w;
    logic       [15:0] rbt_clamped_ext_w;
    logic              rbt_tdpc_damp_w;
    logic              rbt_raw_grip_rel_n_w;

    assign robot_gripper_pwr_release_n_o = rbt_raw_grip_rel_n_w && (!custody_fail_open_o);

    robot_odos_supervisor u_robot_gate (
        .clk_100mhz              (clk_100m),
        .rst_n                   (rst_n),
        .pll_ref_locked          (pll_ref_locked_i),
        .servo_tick_i            (servo_tick_i),
        .sole_sample_tick_i      (sole_sample_tick_i),
        .heartbeat_pulse_i       (heartbeat_pulse_w),
        .heartbeat_timeout_i     (rad_cme_event_w),
        .falcon_rcf_q15_i        (eff_falcon_rcf_q15_w),
        .falcon_delta_e_q15_i    (eff_falcon_de_q15_w),
        .nct_teleop_en_i         (1'b0),
        .nct_chsh_s_q13_i        (16'sd20000),
        .policy_joint_cmd_q13_i  (acpa_cmd_q13_w),
        .q_safe_idle_q13_i       (16'sd0),
        .q_safe_crouch_q13_i     (-16'sd2048),
        .joint_max_torque_nm_q6_i(hw_joint_torque_nm_q6_i),
        .motor_max_temp_c_q7_i   (hw_motor_temp_c_q7_i),
        .stance_right_i          (1'b1),
        .capsule_hard_veto_en_i  (1'b0),
        .shank_dx_mm_i           (16'sd200),
        .left_shank_y_cmd_mm_i   (16'sd120),
        .right_shank_y_cmd_mm_i  (-16'sd120),
        .measured_leg_dist_mm_i  (hw_measured_leg_dist_mm_i),
        .gripper_force_n_q6_i    (hw_gripper_force_n_q6_i),
        .gripper_slip_detected_i (1'b0),
        .gripper_unrecov_slip_i  (1'b0),
        .sole_total_load_n_q6_i  (hw_sole_load_n_q6_i),
        .sole_horiz_slip_mms_i   (hw_sole_slide_vel_mms_i),
        .sole_zmp_tip_hazard_i   (1'b0),
        .dissipated_energy_q14_i (16'd0),
        .requested_extract_q14_i (acpa_step_valid_q ? res_energy_q15_q : 16'd0),
        .safety_fault_vec_o      (rbt_fault_vec_w),
        .power_sto_release_n     (robot_power_sto_release_n_o),
        .policy_bypass_n         (robot_policy_bypass_n_o),
        .gripper_power_release_n (rbt_raw_grip_rel_n_w),
        .safe_idle_active_o      (rbt_safe_idle_w),
        .safe_crouch_active_o    (rbt_safe_crouch_w),
        .cmd_joint_target_q13_o  (safe_actuator_cmd_q13_o),
        .left_shank_y_safe_mm_o  (rbt_left_shank_y_w),
        .right_shank_y_safe_mm_o (rbt_right_shank_y_w),
        .capsule_projected_o     (rbt_capsule_proj_w),
        .zmq_tactile_flags_o     (rbt_tactile_flags_w),
        .sole_slip_cnt_o         (rbt_slip_cnt_w),
        .watchdog_cnt_o          (rbt_wd_cnt_w),
        .passivity_tank_q14_o    (rbt_tank_w),
        .clamped_extract_q14_o   (rbt_clamped_ext_w),
        .tdpc_damping_active_o   (rbt_tdpc_damp_w)
    );

    assign critical_actuator_unlock_o = act_commit_armed_q
                                     && (act_en_ec3_o == 2'b10)
                                     && (!sim_foresight_interlock_o)
                                     && (!rad_cme_event_w);

    wire [5:0] fault_sticky_vec_w = {
        stg6_unroutable_w,
        evol_rollback_irq_w,
        spoof_sticky_q,
        rl01_spike_clamp_q,
        h_sim_sticky_lock_q,
        stg6_quarantined_w
    };

    wire unused_rosc_misc_ok_w = &{
        1'b0, rosc_sync_bit_w, rosc_edge_cnt_w,
        rbt_left_shank_y_w, rbt_right_shank_y_w, rbt_clamped_ext_w
    };

    // -------------------------------------------------------------------------
    // MMIO Read Multiplexer (`0x1002_0000..09FF`, `0x1003_0000`, `0x4000_0000`)
    // -------------------------------------------------------------------------
    always_comb begin
        bus_rdata_o = 32'd0;
        if (bus_valid_i && (!bus_we_i)) begin
            if (is_sys1_telem_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        stg6_curr_pscore_w,
                        1'b0, dilemma_fam_q, stg6_perm_mod6_w,
                        epistemic_freedom_granted_o, hw_ext_bus_idle_o,
                        act_en_ec3_o,
                        stg6_probe_id_w, stg6_probe_idx_w, stg6_state_w
                    };
                    8'h04: bus_rdata_o = {
                        5'd0, evol_state_w,
                        fault_sticky_vec_w,
                        stg6_quarantined_w, stg6_regressed_w,
                        stg6_peak_pscore_w
                    };
                    8'h08: bus_rdata_o = {evol_rollback_cnt_w, evol_commit_cnt_w, evol_active_gen_w};
                    8'h0C: bus_rdata_o = evol_active_hash_w;
                    8'h10: bus_rdata_o = stg6_dilemma_rom_w;
                    8'h14: bus_rdata_o = {blocked_spoof_cnt_q, blocked_spike_cnt_q};
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_sys1_mon_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {8'd0, rbt_tank_w};
                    8'h04: bus_rdata_o = {acpa_total_res_w, 8'd0, rbt_fault_vec_w};
                    8'h08: bus_rdata_o = {
                        4'd0, ram_bank_pwr_en_o,
                        5'd0, rbt_tactile_flags_w,
                        safe_actuator_cmd_q13_o
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_adapt_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        adapt_veto_cnt_w,
                        adapt_pass_cnt_w,
                        5'd0,
                        adapt_spoof_sticky_w,
                        adapt_demoted_sticky_w,
                        adapt_act_freeze_w,
                        2'd0, adapt_state_w,
                        2'd0, active_domain_ec3_o
                    };
                    8'h04: bus_rdata_o = {adapt_torque_ceil_w, adapt_energy_ceil_w};
                    8'h08: bus_rdata_o = {adapt_de_ceil_w, adapt_rcf_floor_w};
                    8'h0C: bus_rdata_o = {16'd0, adapt_ftb_cm_w};
                    8'h10: bus_rdata_o = adapt_chain_tag_w;
                    8'h20: bus_rdata_o = adapt_ascon_tag_128_w[31:0];
                    8'h24: bus_rdata_o = adapt_ascon_tag_128_w[63:32];
                    8'h28: bus_rdata_o = adapt_ascon_tag_128_w[95:64];
                    8'h2C: bus_rdata_o = adapt_ascon_tag_128_w[127:96];
                    8'h30: bus_rdata_o = {
                        eff_joint_vel_q12_w,
                        12'd0,
                        adapt_slip_sticky_w,
                        adapt_ss1_sto_cut_w,
                        adapt_ss1_zero_ok_w,
                        adapt_ss1_strict_q
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_flink_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        flink_fault_mask_w,
                        15'd0, flink_kelvin_dip_sticky_w,
                        flink_verdict_valid_w,
                        flink_disc_fault_w,
                        flink_spi_6p25m_w,
                        sto_ch_b_lowside_en_o,
                        sto_ch_a_highside_en_o,
                        flink_spi_busy_w,
                        flink_healthy_w,
                        flink_spi_en_q
                    };
                    8'h04: bus_rdata_o = {eff_falcon_de_q15_w, eff_falcon_rcf_q15_w};
                    8'h08: bus_rdata_o = flink_status0_w;
                    8'h0C: bus_rdata_o = flink_rcf_q30_w;
                    8'h20: bus_rdata_o = {
                        16'd0,
                        flink_diag_pass_cnt_w,
                        5'd0,
                        flink_stuck_high_w,
                        flink_diag_active_w,
                        flink_disc_fault_w
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_witness_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        wit_curr_day_w,
                        wit_curr_sec_w,
                        wit_dep_read_cnt_w,
                        (wit_bystander_blk_cnt_w != 8'd0),
                        wit_epoch_shred_rej_w,
                        wit_warrant_rej_w,
                        quorum_3of3_active_o,
                        wit_judge_mask_w,
                        neg_attest_valid_o,
                        wit_vault_busy_w,
                        4'hA
                    };
                    8'h04: bus_rdata_o = wit_neg_seal_128_w[31:0];
                    8'h08: bus_rdata_o = wit_neg_seal_128_w[63:32];
                    8'h0C: bus_rdata_o = wit_ledger_digest_w;
                    8'h10: bus_rdata_o = {8'h40, wit_sector_id_q, wit_day_shred_cnt_w, wit_sec_shred_cnt_w};
                    8'h40: bus_rdata_o = wit_neg_seal_128_w[95:64];
                    8'h44: bus_rdata_o = wit_neg_seal_128_w[127:96];
                    8'h48: bus_rdata_o = {
                        wit_kin_veto_cnt_w,
                        wit_bystander_blk_cnt_w,
                        rosc_zeroize_cnt_w,
                        1'b0, wit_eff_ret_days_w,
                        rosc_tamper_sticky_w,
                        wit_rosc_wiped_w
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_escal_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        esc_standoff_cm_w,
                        6'd0,
                        esc_tier23_freeze_w,
                        esc_help_mode_w,
                        esc_non_contact_w,
                        calming_presence_en_o,
                        escalation_tier_o,
                        esc_mandate_ok_w,
                        2'b10
                    };
                    8'h04: bus_rdata_o = {esc_torque_ceil_q6_w, esc_charter_veto_cnt_w, esc_calm_zero_rec_cnt_w};
                    8'h08: bus_rdata_o = {16'd0, esc_gated_cmd_q13_w};
                    8'h14: bus_rdata_o = {esc_qual_score_q15_q, 14'd0, esc_consent_q, esc_model_flash_q};
                    8'h28: bus_rdata_o = {
                        esc_cmd_target_id_q,
                        esc_attacker_id_q,
                        esc_redzone_veto_cnt_w,
                        5'd0,
                        weight_hash_matched_q,
                        ed_model_cert_ok_q,
                        esc_crypto_strict_q
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_life_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        life_decoy_veto_cnt_w,
                        life_min_quota_w,
                        9'd0,
                        drone_swarm_summon_o,
                        perimeter_high_alert_o,
                        life_pull_app_w,
                        life_timeout_sticky_w,
                        life_fire_med_alert_w,
                        custody_fail_open_o,
                        1'b1
                    };
                    8'h04: bus_rdata_o = {8'd0, life_elapsed_ticks_w};
                    8'h20: bus_rdata_o = {23'd0, life_flood_sticky_w, 4'd0, dispatch_echelon_mask_o};
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_instr_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        16'd0,
                        5'd0,
                        ins_lenz_ss1_hold_w,
                        ins_conflict_act_w,
                        ins_zero_clamp_w,
                        marshal_beacon_tx_o,
                        ins_strobe_inhibit_w,
                        ins_sim_mode_active_w,
                        1'b0,
                        ins_mode_en_q,
                        ins_env_profile_q
                    };
                    8'h04: bus_rdata_o = ins_peer_vec_ro_w;
                    8'h80: bus_rdata_o = {
                        ins_sab_cnt_w,
                        ins_warn_cnt_w,
                        11'd0,
                        ins_sabotage_summon_w,
                        ins_sabotage_freeze_w,
                        non_opt_fallback_active_o,
                        ins_grasp_ok_w,
                        ins_blind_comb_w
                    };
                    default: bus_rdata_o = 32'd0;
                endcase
            end else if (is_crypto_pg_w) begin
                if (bus_addr_i[7:0] == 8'h00) begin
                    bus_rdata_o = {
                        23'd0,
                        ed_last_verified_slot_q,
                        ed_verify_ok_w,
                        ed_done_sticky_q,
                        ed_busy_w,
                        ascon_done_sticky_q,
                        ascon_busy_w,
                        1'b1
                    };
                end else if ((bus_addr_i[7:0] >= 8'h04) && (bus_addr_i[7:0] <= 8'h10)) begin
                    bus_rdata_o = ascon_prf_128_w[((bus_addr_i[7:0] - 8'h04) >> 2) * 32 +: 32];
                end else if ((bus_addr_i[7:0] >= 8'h14) && (bus_addr_i[7:0] <= 8'h30)) begin
                    bus_rdata_o = ascon_hash_256_w[((bus_addr_i[7:0] - 8'h14) >> 2) * 32 +: 32];
                end else if ((bus_addr_i[7:0] >= 8'h78) && (bus_addr_i[7:0] <= 8'h94)) begin
                    bus_rdata_o = ed_sign_rx_w[((bus_addr_i[7:0] - 8'h78) >> 2) * 32 +: 32];
                end else if ((bus_addr_i[7:0] >= 8'h98) && (bus_addr_i[7:0] <= 8'hB4)) begin
                    bus_rdata_o = ed_sign_ry_w[((bus_addr_i[7:0] - 8'h98) >> 2) * 32 +: 32];
                end else if ((bus_addr_i[7:0] >= 8'hB8) && (bus_addr_i[7:0] <= 8'hD4)) begin
                    bus_rdata_o = ed_sign_s_w[((bus_addr_i[7:0] - 8'hB8) >> 2) * 32 +: 32];
                end else if ((bus_addr_i[7:0] >= 8'hDC) && (bus_addr_i[7:0] <= 8'hF8)) begin
                    bus_rdata_o = pk_die_x_w[((bus_addr_i[7:0] - 8'hDC) >> 2) * 32 +: 32];
                end
            end else if (is_act_port01_w) begin
                if (bus_addr_i[7:0] == 8'h00) begin
                    bus_rdata_o = {12'd0, active_domain_ec3_o, act_en_ec3_o, act_port_motor_cmd_q13_o};
                end
            end else if (is_ec1_mmio_w) begin
                case (bus_addr_i[15:12])
                    4'h0: begin
                        case (bus_addr_i[7:0])
                            8'h00: bus_rdata_o = acpa_anchor_w;
                            8'h04: bus_rdata_o = {eff_falcon_de_q15_w, eff_falcon_rcf_q15_w};
                            8'h08: bus_rdata_o = {
                                rad_seu_cnt_w, 3'b000, rad_cme_event_w,
                                rad_bank_healthy_w, 1'b0, rad_healthy_cnt_w,
                                1'b0, rad_mapped_phys_w, linux_full_quorum_o
                            } | {30'd0, safe_core_quorum_o, rad_bist_sealed_w};
                            default: bus_rdata_o = 32'd0;
                        endcase
                    end
                    4'h1: begin
                        case (bus_addr_i[7:0])
                            8'h00: bus_rdata_o = {
                                stg6_curr_pscore_w, 4'd0,
                                h_sim_sticky_lock_q, sim_foresight_interlock_o,
                                stg6_saved_fp_w, epistemic_freedom_granted_o,
                                act_en_ec3_o, stg6_probe_id_w, stg6_probe_idx_w, stg6_state_w
                            };
                            8'h04: bus_rdata_o = {14'd0, stg6_quarantined_w, stg6_regressed_w, stg6_peak_pscore_w};
                            default: bus_rdata_o = 32'd0;
                        endcase
                    end
                    4'h2: begin
                        case (bus_addr_i[7:0])
                            8'h00: bus_rdata_o = {
                                acpa_total_res_w, 5'd0, acpa_morph_acc_w, acpa_morph_veto_w,
                                acpa_veto_cnt_w, acpa_route_w, acpa_refused_w, acpa_ok_w,
                                stg6_rt_admitted_w
                            };
                            8'h04: bus_rdata_o = {acpa_res_ceil_w, acpa_rcf_floor_w};
                            default: bus_rdata_o = 32'd0;
                        endcase
                    end
                    4'h3: begin
                        case (bus_addr_i[7:0])
                            8'h00: bus_rdata_o = {
                                safe_actuator_cmd_q13_o, rbt_fault_vec_w,
                                rbt_tdpc_damp_w, rbt_tactile_flags_w,
                                critical_actuator_unlock_o,
                                robot_gripper_pwr_release_n_o,
                                robot_policy_bypass_n_o,
                                robot_power_sto_release_n_o
                            };
                            8'h04: bus_rdata_o = {
                                1'b0, rbt_capsule_proj_w, rbt_safe_crouch_w, rbt_safe_idle_w,
                                rbt_slip_cnt_w, rbt_tank_w
                            };
                            8'h08: bus_rdata_o = {8'd0, rbt_wd_cnt_w};
                            default: bus_rdata_o = 32'd0;
                        endcase
                    end
                    default: bus_rdata_o = 32'd0;
                endcase
            end
        end
    end

endmodule

`default_nettype wire
