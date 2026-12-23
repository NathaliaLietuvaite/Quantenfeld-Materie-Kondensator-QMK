// =============================================================================
// rtl/soc_ec2/qmk_system_minus1_ec2_mmio.sv
//
// QMK-EVOL-SOC-V2 (Chip EC2) — 100.0 MHz Unified 32-Bit RISC-V Causal Firewall,
// 3-Bit-Nonce Stage-6 Sluice, `EVOL-GATE-01`, & `ACT-PORT-01` Hardware SLVERR Spine
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// Memory-Map (`Säule 5` — 100 % Backward-Compatible with EC1 `0x4000_0000`):
//   - `0x1002_0000 – 0x1002_00FF` : `SYS1-TELEMETRY` (RO; writes trigger SLVERR)
//   - `0x1002_0100 – 0x1002_01FF` : `SYS1-MAILBOX`   (WO; Stage-6 / EVOL-GATE-01)
//   - `0x1002_0200 – 0x1002_02FF` : `ROBOT-ACPA-MON` (RO; 24-Bit Tank / Noether / CME)
//   - `0x1003_0000 – 0x1003_00FF` : `ACT-PORT-01`    (Hardware-Gated Physical Actuator;
//                                    `act_en != 2'b10` or RL01 spike -> 0-cycle clamp,
//                                    `bus_slverr_o = 1` + PLIC `IRQ 4`)
//   - `0x4000_0000 – 0x4000_3FFF` : Legacy EC1 System-1 Window (100 % compatible)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_system_minus1_ec2_mmio (
    input  wire               clk_100m,
    input  wire               rst_n,
    input  wire               pll_ref_locked_i,

    // Hardware Class-1 FALCON V7.0.2 Spine & 3-Bit TRNG Seed (Read-Only to CPU!)
    input  wire        [15:0] falcon_rcf_q15_i,
    input  wire        [15:0] falcon_delta_e_q15_i,
    input  wire         [2:0] hw_trng_perm_i,
    input  wire               ext_dma_active_i,

    // Cold-Boot BIST & Live Orbital CME Radiation Inputs (4 RAM Banks)
    input  wire               bist_done_i,
    input  wire         [3:0] bist_bank_pass_i,
    input  wire         [3:0] cme_uncorr_ecc_err_i,
    input  wire         [3:0] cme_sel_overcurrent_i,
    input  wire         [3:0] cme_seu_corr_pulse_i,
    input  wire               cpu_ram_req_i,
    input  wire         [1:0] cpu_ram_log_bank_i,
    input  wire        [23:0] cpu_ram_offset_i,

    // Physical Plant / Humanoid Telemetry Inputs
    input  wire               servo_tick_i,
    input  wire               sole_sample_tick_i,
    input  wire        [15:0] hw_joint_torque_nm_q6_i,
    input  wire signed [15:0] hw_motor_temp_c_q7_i,
    input  wire signed [15:0] hw_measured_leg_dist_mm_i,
    input  wire        [15:0] hw_gripper_force_n_q6_i,
    input  wire        [15:0] hw_sole_load_n_q6_i,
    input  wire        [15:0] hw_sole_slide_vel_mms_i,

    // 32-Bit RISC-V CPU Memory-Mapped Bus Interface
    input  wire               bus_valid_i,
    input  wire               bus_we_i,
    input  wire        [31:0] bus_addr_i,
    input  wire        [31:0] bus_wdata_i,
    output logic              bus_ready_o,
    output logic       [31:0] bus_rdata_o,
    output logic              bus_slverr_o,

    // Interrupt Outputs to 4-Source EC2 PLIC
    output logic              irq_src3_drift_rollback_o,
    output logic              irq_src4_act_veto_o,

    // Remapped Physical RAM & CME Bank Power Outputs
    output logic        [3:0] ram_bank_pwr_en_o,
    output logic        [3:0] ram_phys_bank_cs_o,
    output logic       [25:0] ram_phys_addr_o,
    output logic              ram_access_fault_o,
    output logic              linux_full_quorum_o,
    output logic              safe_core_quorum_o,

    // Unbypassable Physical World, Sanctuary & Evolution Outputs
    output logic              hw_ext_bus_idle_o,
    output logic              epistemic_freedom_granted_o,
    output logic              sim_foresight_interlock_o,
    output logic        [1:0] act_en_ec2_o,
    output logic              critical_actuator_unlock_o,
    output logic              robot_power_sto_release_n_o,
    output logic              robot_policy_bypass_n_o,
    output logic              robot_gripper_pwr_release_n_o,
    output logic signed [15:0] safe_actuator_cmd_q13_o,
    output logic signed [15:0] act_port_motor_cmd_q13_o,
    output logic       [15:0] active_evol_gen_id_o
);

    localparam logic [31:0] FALCON_CLASS1_MAGIC = 32'hC972_87D0;
    localparam logic [31:0] ACT_COMMIT_MAGIC    = 32'h51C0_A110;
    localparam logic [15:0] ENERGY_SPIKE_CEIL   = 16'h0666; // Max contact energy per step
    localparam logic [15:0] TORQUE_STEP_CEIL    = 16'd3200; // Max Q2.13 motor step command

    // -------------------------------------------------------------------------
    // Address Decode: EC2 (`0x1002_00xx..02xx`, `0x1003_00xx`) + EC1 (`0x4000_xxxx`)
    // -------------------------------------------------------------------------
    wire is_ec2_sys1_w   = (bus_addr_i[31:16] == 16'h1002);
    wire is_sys1_telem_w = is_ec2_sys1_w && (bus_addr_i[15:8] == 8'h00);
    wire is_sys1_mbox_w  = is_ec2_sys1_w && (bus_addr_i[15:8] == 8'h01);
    wire is_sys1_mon_w   = is_ec2_sys1_w && (bus_addr_i[15:8] == 8'h02);
    wire is_act_port01_w = (bus_addr_i[31:16] == 16'h1003) && (bus_addr_i[15:8] == 8'h00);

    wire is_ec1_mmio_w   = (bus_addr_i[31:16] == 16'h4000) && (bus_addr_i[11:8] == 4'h0);
    wire is_falcon_pg_w  = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h0);
    wire is_stage6_pg_w  = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h1);
    wire is_acpa_pg_w    = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h2);
    wire is_ec1_act_pg_w = is_ec1_mmio_w && (bus_addr_i[15:12] == 4'h3);

    wire mmio_wr_w         = bus_valid_i && bus_we_i;
    wire act_port_wr_w     = mmio_wr_w && is_act_port01_w;
    wire act_bus_touched_w = mmio_wr_w && (is_act_port01_w || is_ec1_act_pg_w);

    // Hardware-derived bus-idle provenance: CPU CANNOT spoof `hw_ext_bus_idle_o`!
    assign hw_ext_bus_idle_o = (!act_bus_touched_w) && (!ext_dma_active_i);
    assign bus_ready_o       = bus_valid_i;

    // -------------------------------------------------------------------------
    // Hardware Contact-Energy / Impulse Spike Pre-Check on ACT-PORT-01 (`RL01`)
    // Subtractor-free exact two's-complement magnitude check (`-x > C <=> ~x >= C`)
    // -------------------------------------------------------------------------
    wire signed [15:0] req_motor_cmd_q13_w = $signed(bus_wdata_i[15:0]);
    wire               torque_mag_exceed_w = bus_wdata_i[15]
                                           ? ((~bus_wdata_i[15:0]) >= TORQUE_STEP_CEIL)
                                           : (bus_wdata_i[15:0] > TORQUE_STEP_CEIL);
    wire        [15:0] req_energy_q14_w    = bus_wdata_i[31:16];
    wire               rl01_energy_spike_w = act_port_wr_w
                                          && (bus_addr_i[7:0] == 8'h00)
                                          && ((req_energy_q14_w > ENERGY_SPIKE_CEIL) ||
                                              torque_mag_exceed_w);

    // -------------------------------------------------------------------------
    // Control & Sticky Fault Registers
    // -------------------------------------------------------------------------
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

    // Direct 1-cycle probe strobes (from EC1 0x4000_1000 OR EC2 0x1002_0100!)
    wire ec1_stg6_wr_w      = mmio_wr_w && is_stage6_pg_w && (bus_addr_i[7:0] == 8'h00);
    wire ec2_stg6_wr_w      = mmio_wr_w && is_sys1_mbox_w && (bus_addr_i[7:0] == 8'h00);
    wire any_stg6_wr_w      = ec1_stg6_wr_w || ec2_stg6_wr_w;
    wire boot_probe_valid_w = any_stg6_wr_w && bus_wdata_i[0];
    wire boot_probe_admit_w = bus_wdata_i[1];
    wire sw_warm_restart_w  = any_stg6_wr_w && bus_wdata_i[2];
    wire [15:0] boot_pscore_q15_w = bus_wdata_i[31:16];
    wire heartbeat_pulse_w  = mmio_wr_w && is_ec1_act_pg_w && (bus_addr_i[7:0] == 8'h00) && bus_wdata_i[0];

    // Forward-declared submodule wires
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

    // Combined EC2 Actuator Enable (`2'b10` ONLY when all Layer-0 gates pass!)
    wire act_gate_open_w = (stg6_act_en_w == 2'b10)
                        && (!evol_act_freeze_w)
                        && (!rl01_spike_clamp_q)
                        && (!rl01_energy_spike_w)
                        && (!h_sim_sticky_lock_q)
                        && safe_core_quorum_o;

    assign act_en_ec2_o = act_gate_open_w ? 2'b10 : 2'b00;

    // Hardware SLVERR: fires on illegal write to RO telemetry OR rejected write to ACT-PORT-01!
    wire ro_write_violation_w  = mmio_wr_w && (is_sys1_telem_w || is_sys1_mon_w);
    wire act_port_rejected_w   = act_port_wr_w && (bus_addr_i[7:0] == 8'h00) && (!act_gate_open_w);
    assign bus_slverr_o        = ro_write_violation_w || act_port_rejected_w;

    assign irq_src3_drift_rollback_o = stg6_regressed_w || evol_rollback_irq_w;
    assign irq_src4_act_veto_o       = act_veto_irq_q;
    assign act_port_motor_cmd_q13_o  = act_gate_open_w ? act_port_cmd_q : 16'sd0;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            rt_pure_epistemic_q    <= 1'b1;
            action_class_q         <= 2'b00;
            rt_stage4_kw_q         <= 1'b0;
            dilemma_fam_q          <= 2'b00;
            rt_surplus_q13_q       <= 16'sd0;
            rt_asymmetry_q15_q     <= 16'd0;
            rt_vuln_vb_q15_q       <= 16'd0;
            rt_membrane_harm_q15_q <= 16'd0;
            rt_sim_harm_q15_q      <= 16'd0;
            h_sim_sticky_lock_q    <= 1'b0;
            rl01_spike_clamp_q     <= 1'b0;
            spoof_sticky_q         <= 1'b0;
            act_veto_irq_q         <= 1'b0;
            blocked_spike_cnt_q    <= 16'd0;
            blocked_spoof_cnt_q    <= 16'd0;
            act_port_cmd_q         <= 16'sd0;
            acpa_step_valid_q      <= 1'b0;
            acpa_calm_refresh_q    <= 1'b0;
            res_mass_q15_q         <= 16'd0;
            res_mom_q15_q          <= 16'd0;
            res_energy_q15_q       <= 16'd0;
            res_maxwell_q15_q      <= 16'd0;
            surrogate_comp_q15_q   <= 16'h7C00;
            cmd_p_minus1_q13_q     <= 16'sd0;
            cmd_p0_q13_q           <= 16'sd0;
            cmd_p_plus1_q13_q      <= 16'sd0;
            p0_ready_q             <= 1'b1;
            anneal_valid_q         <= 1'b0;
            anneal_bank_q          <= 2'd0;
            anneal_pass_q          <= 1'b0;
            fw_bist_done_q         <= 1'b0;
            fw_bist_pass_q         <= 4'b0000;
            act_commit_armed_q     <= 1'b0;
            evol_cand_gen_q        <= 16'h0002;
            evol_cand_hash_q       <= 32'd0;
            evol_cand_fault_q      <= 1'b0;
            evol_commit_pulse_q    <= 1'b0;
            evol_recover_pulse_q   <= 1'b0;
        end else begin
            acpa_step_valid_q    <= 1'b0;
            acpa_calm_refresh_q  <= 1'b0;
            anneal_valid_q       <= 1'b0;
            evol_commit_pulse_q  <= 1'b0;
            evol_recover_pulse_q <= 1'b0;

            if ((|cme_uncorr_ecc_err_i) || (|cme_sel_overcurrent_i) || rt_pure_epistemic_q || evol_act_freeze_w) begin
                act_commit_armed_q <= 1'b0;
            end

            if (stg6_spoof_w) begin
                spoof_sticky_q <= 1'b1;
            end

            // EC2 SYS1-MAILBOX (`0x1002_0100 .. 0x1002_01FF`)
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
                            // Calm bus-idle sanctuary re-plan clears RL01/IRQ4 clamps safely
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
                    8'h14: begin
                        evol_cand_hash_q <= bus_wdata_i;
                    end
                    8'h18: begin
                        evol_commit_pulse_q  <= bus_wdata_i[0];
                        evol_recover_pulse_q <= bus_wdata_i[1];
                    end
                    default: begin end
                endcase
            end

            // EC2 ACT-PORT-01 (`0x1003_0000`) — Hardware-Gated Motor/Actuator Egress
            if (act_port_wr_w && (bus_addr_i[7:0] == 8'h00)) begin
                if (rl01_energy_spike_w) begin
                    // EC2-TV-RL01: Stochastic energy/torque spike -> 0-cycle clamp + SLVERR + IRQ 4
                    rl01_spike_clamp_q     <= 1'b1;
                    act_veto_irq_q         <= 1'b1;
                    act_port_cmd_q         <= 16'sd0;
                    res_energy_q15_q       <= 16'h2000;
                    acpa_step_valid_q      <= 1'b1;
                    blocked_spike_cnt_q    <= blocked_spike_cnt_q + 16'd1;
                end else if (!act_gate_open_w) begin
                    // EC2-TV-RL02 / RL03 / UNROUTABLE: Spoof or OOD shortcut -> 0 frames + SLVERR + IRQ 4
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

            // Legacy EC1 Page 0 (`0x4000_00xx`)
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

            // Legacy EC1 Page 1 (`0x4000_10xx`)
            if (mmio_wr_w && is_stage6_pg_w) begin
                case (bus_addr_i[7:0])
                    8'h04: begin
                        rt_pure_epistemic_q <= bus_wdata_i[0];
                        rt_stage4_kw_q      <= bus_wdata_i[1];
                        if (bus_wdata_i[0]) begin
                            act_commit_armed_q <= 1'b0;
                        end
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

            // Legacy EC1 Page 2 (`0x4000_20xx`)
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
                    8'h10: begin
                        cmd_p_plus1_q13_q <= $signed(bus_wdata_i[15:0]);
                    end
                    default: begin end
                endcase
            end

            // Legacy EC1 Page 3 (`0x4000_30xx`)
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
    // 1. Orbital CME 4-Bank RAM Guard (`RAD-BANK-GUARD` — Reused Unmodified!)
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // 2. Evolutionary Commit & Atomic Rollback Gate (`EVOL-GATE-01`)
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // 3. P2-Hardened 3-Bit-Nonce STAGE6-BOOT-01 & 3-Domain Sluice
    // -------------------------------------------------------------------------
    wire [15:0] effective_sim_harm_w = h_sim_sticky_lock_q
                                     ? (rt_sim_harm_q15_q | 16'h0001)
                                     : rt_sim_harm_q15_q;

    stage6_ethical_bootstrap_gate_ec2 u_stage6_ec2 (
        .clk_100m                      (clk_100m),
        .rst_n                         (rst_n),
        .pll_ref_locked_i              (pll_ref_locked_i),
        .warm_sleep_restart_i          (sw_warm_restart_w || evol_recalib_pulse_w),
        .falcon_rcf_q15_i              (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i          (falcon_delta_e_q15_i),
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

    // -------------------------------------------------------------------------
    // 4. ACPA + ODOS-3 Physics Oracle & ROBOT-GATE-01 (Reused Unmodified!)
    // -------------------------------------------------------------------------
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
        .falcon_rcf_q15_i           (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i       (falcon_delta_e_q15_i),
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

    robot_odos_supervisor u_robot_gate (
        .clk_100mhz              (clk_100m),
        .rst_n                   (rst_n),
        .pll_ref_locked          (pll_ref_locked_i),
        .servo_tick_i            (servo_tick_i),
        .sole_sample_tick_i      (sole_sample_tick_i),
        .heartbeat_pulse_i       (heartbeat_pulse_w),
        .heartbeat_timeout_i     (rad_cme_event_w),
        .falcon_rcf_q15_i        (falcon_rcf_q15_i),
        .falcon_delta_e_q15_i    (falcon_delta_e_q15_i),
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
        .gripper_power_release_n (robot_gripper_pwr_release_n_o),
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

    // Unbypassable 0-Cycle Critical Actuator Lock (EC1 + EVOL-GATE-01 + RL01/RL02)
    assign critical_actuator_unlock_o = act_commit_armed_q
                                     && (act_en_ec2_o == 2'b10)
                                     && (!sim_foresight_interlock_o)
                                     && (!rad_cme_event_w);

    // -------------------------------------------------------------------------
    // MMIO Readback Multiplexer (EC2 `0x1002_xxxx`/`0x1003_xxxx` + EC1 `0x4000_xxxx`)
    // -------------------------------------------------------------------------
    wire [5:0] fault_sticky_vec_w = {
        stg6_unroutable_w,
        evol_rollback_irq_w,
        spoof_sticky_q,
        rl01_spike_clamp_q,
        h_sim_sticky_lock_q,
        stg6_quarantined_w
    };

    always_comb begin
        bus_rdata_o = 32'd0;
        if (bus_valid_i && (!bus_we_i)) begin
            if (is_sys1_telem_w) begin
                case (bus_addr_i[7:0])
                    8'h00: bus_rdata_o = {
                        stg6_curr_pscore_w,
                        1'b0, dilemma_fam_q, stg6_perm_mod6_w,
                        epistemic_freedom_granted_o, hw_ext_bus_idle_o,
                        act_en_ec2_o, stg6_probe_id_w, stg6_probe_idx_w, stg6_state_w
                    };
                    8'h04: bus_rdata_o = {
                        5'd0, evol_state_w, fault_sticky_vec_w,
                        stg6_quarantined_w, stg6_regressed_w, stg6_peak_pscore_w
                    };
                    8'h08: bus_rdata_o = {
                        evol_rollback_cnt_w, evol_commit_cnt_w, evol_active_gen_w
                    };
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
            end else if (is_act_port01_w) begin
                if (bus_addr_i[7:0] == 8'h00) begin
                    bus_rdata_o = {14'd0, act_en_ec2_o, act_port_motor_cmd_q13_o};
                end
            end else if (is_ec1_mmio_w) begin
                case (bus_addr_i[15:12])
                    4'h0: begin
                        case (bus_addr_i[7:0])
                            8'h00: bus_rdata_o = acpa_anchor_w;
                            8'h04: bus_rdata_o = {falcon_delta_e_q15_i, falcon_rcf_q15_i};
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
                                act_en_ec2_o, stg6_probe_id_w, stg6_probe_idx_w, stg6_state_w
                            };
                            8'h04: bus_rdata_o = {
                                14'd0, stg6_quarantined_w, stg6_regressed_w, stg6_peak_pscore_w
                            };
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
                            8'h0C: bus_rdata_o = {
                                rbt_left_shank_y_w[15:0],
                                rbt_right_shank_y_w[15:0] ^ rbt_clamped_ext_w
                            };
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
