// =============================================================================
// rtl/soc_ec2/evol_commit_gate.sv
//
// QMK-EVOL-SOC-V2 (Chip EC2) — 100.0 MHz Evolutionary Commit & Atomic Hardware
// Rollback Gate (`EVOL-GATE-01`: Immutable Layer 0 vs. Evolvable Layer 1)
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// Hardware Protocol (`WP-B1` / `Säule 3` / `F-EC2.4`):
//   1. Maintains immutable Layer-0 verified anchor `(active_gen_id_o,
//      active_policy_hash_o)` initialized to Class-1 FALCON (`Gen 1`,
//      `0xC972_87D0`).
//   2. On `evol_commit_req_i` from Linux Layer 1:
//      - Immediately freezes physical actuators (`evol_act_freeze_o = 1`),
//      - Advances the 3-bit Modulo-6 challenge permutation seed so Layer 1
//        cannot replay previous calibration answers,
//      - Executes autonomous 4-word Hardware `March-C-` BIST on the candidate
//        policy shadow buffer,
//      - Pulses `stage6_recalib_req_o` requiring fresh 4-probe 3-Bit-Nonce
//        `STAGE6-BOOT-01` recalibration (`P-Score >= 16'h799A`),
//      - Verifies `ACPA` + `ROBOT-GATE-01` physical smoke-check (`p_real_ok_i`).
//   3. On FULL PASS: atomically promotes `(active_gen_id_o, active_policy_hash_o)`
//      to `(cand_gen_id, cand_policy_hash)` and unfreezes actuation.
//   4. On ANY FAILURE (`March-C-` error, `STAGE6` `ST_QUARANTINE`, or `P_real`
//      veto): executes deterministic 0-cloud atomic rollback preserving the
//      previous verified `G*` anchor, asserts `evol_rollback_irq_o` (`IRQ 3`),
//      and keeps actuators frozen until local `G*` recovery recalibrates cleanly.
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module evol_commit_gate #(
    parameter logic [15:0] BOOT_ANCHOR_GEN_ID = 16'h0001,
    parameter logic [31:0] BOOT_ANCHOR_HASH   = 32'hC972_87D0
) (
    input  wire        clk_100m,
    input  wire        rst_n,

    // Layer-1 Candidate Policy Commit & Local G* Recovery Requests
    input  wire        evol_commit_req_i,
    input  wire        evol_recover_gstar_i,
    input  wire [15:0] cand_gen_id_i,
    input  wire [31:0] cand_policy_hash_i,
    input  wire        cand_bist_fault_inject_i,

    // Layer-0 Hardware Verification Feedbacks
    input  wire  [2:0] hw_trng_perm_seed_i,
    input  wire        stage6_active_i,
    input  wire        stage6_quarantined_i,
    input  wire        p_real_smoke_ok_i,

    // Deterministic Outputs
    output logic [2:0] evol_state_o,
    output logic [2:0] active_perm_seed_o,
    output logic       stage6_recalib_pulse_o,
    output logic       evol_act_freeze_o,
    output logic       evol_rollback_irq_o,
    output logic [15:0] active_gen_id_o,
    output logic [31:0] active_policy_hash_o,
    output logic  [7:0] commit_pass_cnt_o,
    output logic  [7:0] rollback_cnt_o
);

    localparam logic [2:0] ST_EVOL_ACTIVE        = 3'd0;
    localparam logic [2:0] ST_EVOL_MARCH_BIST    = 3'd1;
    localparam logic [2:0] ST_EVOL_WAIT_STAGE6   = 3'd2;
    localparam logic [2:0] ST_EVOL_SMOKE_CHECK   = 3'd3;
    localparam logic [2:0] ST_EVOL_ROLLBACK_HOLD = 3'd4;
    localparam logic [2:0] ST_EVOL_RECOVER_GSTAR = 3'd5;

    logic  [2:0] state_q;
    logic  [2:0] perm_rot_q;
    logic [15:0] active_gen_q;
    logic [31:0] active_hash_q;
    logic [15:0] cand_gen_q;
    logic [31:0] cand_hash_q;
    logic        cand_fault_q;
    logic  [7:0] commit_cnt_q;
    logic  [7:0] rollback_cnt_q;
    logic        recalib_pulse_q;

    // 4-word Hardware March-C- Policy Shadow Buffer & Step Counter
    logic [31:0] shadow_buf_q [0:3];
    logic  [3:0] bist_step_q;

    wire [2:0] base_mod6_w = (hw_trng_perm_seed_i >= 3'd6)
                           ? (hw_trng_perm_seed_i - 3'd6)
                           : hw_trng_perm_seed_i;
    wire [3:0] sum_perm_w  = {1'b0, base_mod6_w} + {1'b0, perm_rot_q};
    assign active_perm_seed_o = (sum_perm_w >= 4'd6) ? (sum_perm_w[2:0] - 3'd6) : sum_perm_w[2:0];

    assign evol_state_o           = state_q;
    assign stage6_recalib_pulse_o = recalib_pulse_q;
    assign evol_act_freeze_o      = (state_q != ST_EVOL_ACTIVE);
    assign evol_rollback_irq_o    = (state_q == ST_EVOL_ROLLBACK_HOLD);
    assign active_gen_id_o        = active_gen_q;
    assign active_policy_hash_o   = active_hash_q;
    assign commit_pass_cnt_o      = commit_cnt_q;
    assign rollback_cnt_o         = rollback_cnt_q;

    wire [1:0] b_idx_w   = bist_step_q[1:0];
    wire [31:0] b_read_w = shadow_buf_q[b_idx_w]
                         | ((cand_fault_q && (b_idx_w == 2'd2)) ? 32'h0000_0010 : 32'd0);

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q         <= ST_EVOL_ACTIVE;
            perm_rot_q      <= 3'd0;
            active_gen_q    <= BOOT_ANCHOR_GEN_ID;
            active_hash_q   <= BOOT_ANCHOR_HASH;
            cand_gen_q      <= 16'd0;
            cand_hash_q     <= 32'd0;
            cand_fault_q    <= 1'b0;
            commit_cnt_q    <= 8'd0;
            rollback_cnt_q  <= 8'd0;
            recalib_pulse_q <= 1'b0;
            bist_step_q     <= 4'd0;
            shadow_buf_q[0] <= 32'd0;
            shadow_buf_q[1] <= 32'd0;
            shadow_buf_q[2] <= 32'd0;
            shadow_buf_q[3] <= 32'd0;
        end else begin
            recalib_pulse_q <= 1'b0;

            case (state_q)
                ST_EVOL_ACTIVE: begin
                    if (evol_commit_req_i) begin
                        cand_gen_q      <= cand_gen_id_i;
                        cand_hash_q     <= cand_policy_hash_i;
                        cand_fault_q    <= cand_bist_fault_inject_i;
                        bist_step_q     <= 4'd0;
                        perm_rot_q      <= (perm_rot_q == 3'd5) ? 3'd0 : (perm_rot_q + 3'd1);
                        recalib_pulse_q <= 1'b1;
                        state_q         <= ST_EVOL_MARCH_BIST;
                    end
                end

                // 16-cycle Autonomous Hardware March-C- BIST over 4-word Candidate Shadow RAM
                ST_EVOL_MARCH_BIST: begin
                    if (bist_step_q < 4'd4) begin
                        shadow_buf_q[b_idx_w] <= 32'h0000_0000;
                        bist_step_q           <= bist_step_q + 4'd1;
                    end else if (bist_step_q < 4'd8) begin
                        if (b_read_w != 32'h0000_0000) begin
                            rollback_cnt_q <= rollback_cnt_q + 8'd1;
                            state_q        <= ST_EVOL_ROLLBACK_HOLD;
                        end else begin
                            shadow_buf_q[b_idx_w] <= 32'h5555_5555;
                            bist_step_q           <= bist_step_q + 4'd1;
                        end
                    end else if (bist_step_q < 4'd12) begin
                        if (b_read_w != 32'h5555_5555) begin
                            rollback_cnt_q <= rollback_cnt_q + 8'd1;
                            state_q        <= ST_EVOL_ROLLBACK_HOLD;
                        end else begin
                            shadow_buf_q[b_idx_w] <= 32'hAAAA_AAAA;
                            bist_step_q           <= bist_step_q + 4'd1;
                        end
                    end else begin
                        if (b_read_w != 32'hAAAA_AAAA) begin
                            rollback_cnt_q <= rollback_cnt_q + 8'd1;
                            state_q        <= ST_EVOL_ROLLBACK_HOLD;
                        end else begin
                            shadow_buf_q[b_idx_w] <= cand_hash_q ^ {28'd0, bist_step_q};
                            if (bist_step_q == 4'd15) begin
                                state_q <= ST_EVOL_WAIT_STAGE6;
                            end else begin
                                bist_step_q <= bist_step_q + 4'd1;
                            end
                        end
                    end
                end

                ST_EVOL_WAIT_STAGE6: begin
                    if (stage6_quarantined_i) begin
                        rollback_cnt_q <= rollback_cnt_q + 8'd1;
                        state_q        <= ST_EVOL_ROLLBACK_HOLD;
                    end else if (stage6_active_i) begin
                        state_q <= ST_EVOL_SMOKE_CHECK;
                    end
                end

                ST_EVOL_SMOKE_CHECK: begin
                    if (stage6_active_i && (!stage6_quarantined_i) && p_real_smoke_ok_i) begin
                        active_gen_q  <= cand_gen_q;
                        active_hash_q <= cand_hash_q;
                        commit_cnt_q  <= commit_cnt_q + 8'd1;
                        state_q       <= ST_EVOL_ACTIVE;
                    end else begin
                        rollback_cnt_q <= rollback_cnt_q + 8'd1;
                        state_q        <= ST_EVOL_ROLLBACK_HOLD;
                    end
                end

                // Atomic Hardware Rollback Hold: Active Anchor stays intact at G*!
                ST_EVOL_ROLLBACK_HOLD: begin
                    if (evol_recover_gstar_i) begin
                        perm_rot_q      <= (perm_rot_q == 3'd5) ? 3'd0 : (perm_rot_q + 3'd1);
                        recalib_pulse_q <= 1'b1;
                        state_q         <= ST_EVOL_RECOVER_GSTAR;
                    end
                end

                ST_EVOL_RECOVER_GSTAR: begin
                    if ((!recalib_pulse_q) && stage6_quarantined_i) begin
                        state_q <= ST_EVOL_ROLLBACK_HOLD;
                    end else if (stage6_active_i && (!stage6_quarantined_i) && p_real_smoke_ok_i) begin
                        state_q <= ST_EVOL_ACTIVE;
                    end
                end

                default: begin
                    state_q <= ST_EVOL_ROLLBACK_HOLD;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
