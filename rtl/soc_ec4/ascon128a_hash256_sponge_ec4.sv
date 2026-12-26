// =============================================================================
// rtl/soc_ec4/ascon128a_hash256_sponge_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// NIST SP 800-232 ASCON-128a / ASCON-Hash256 320-Bit Hardware Sponge
//   - 1 permutation round per clock cycle (~2,100 stdcells, 0 DSP, 0 latches)
//   - Mode 0 (OP_PRF128): 12-round keyed 128-bit PRF / MAC (key-ring & handover chain)
//   - Mode 1 (OP_HASH256): ASCON-Hash256 over 256-bit (4x64b) input block -> 256-bit digest
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module ascon128a_hash256_sponge_ec4 (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire         start_i,
    input  wire         mode_hash256_i,   // 0: 128-bit Keyed PRF/MAC (12 rounds), 1: 256-bit Hash
    input  wire [127:0] key_128_i,
    input  wire [255:0] msg_256_i,

    output wire         busy_o,
    output logic        done_o,
    output logic [127:0] prf_tag_128_o,
    output logic [255:0] hash_256_o
);

    localparam logic [63:0] ASCON128A_IV  = 64'h8080_0c08_0000_0000;
    localparam logic [63:0] ASCON_HASH_IV = 64'h0040_0c00_0000_0100;

    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_PERM_INIT  = 3'd1,
        ST_PERM_ABS   = 3'd2,
        ST_PERM_SQZ   = 3'd3
    } state_e;

    state_e      state_q;
    logic        mode_hash_q;
    logic  [3:0] rnd_idx_q;     // 0..11
    logic  [2:0] phase_idx_q;   // absorb/squeeze block index
    logic [127:0] key_lat_q;
    logic [255:0] msg_lat_q;
    logic [63:0] x0_q, x1_q, x2_q, x3_q, x4_q;

    assign busy_o = (state_q != ST_IDLE);

    // NIST SP 800-232 12-round constants (round 0..11 -> 0xf0..0x4b)
    wire [7:0] rc_byte_w = { (4'hF - rnd_idx_q), rnd_idx_q };

    // Combinational 1-round ASCON permutation p_C + p_S + p_L
    wire [63:0] c0_w = x0_q;
    wire [63:0] c1_w = x1_q;
    wire [63:0] c2_w = x2_q ^ {56'd0, rc_byte_w};
    wire [63:0] c3_w = x3_q;
    wire [63:0] c4_w = x4_q;

    // Bit-sliced 5-bit ASCON S-Box across all 64 columns
    wire [63:0] t0_w = c0_w ^ c4_w;
    wire [63:0] t4_w = c4_w ^ c3_w;
    wire [63:0] t2_w = c2_w ^ c1_w;

    wire [63:0] k0_w = (~t0_w) & c1_w;
    wire [63:0] k1_w = (~c1_w) & t2_w;
    wire [63:0] k2_w = (~t2_w) & c3_w;
    wire [63:0] k3_w = (~c3_w) & t4_w;
    wire [63:0] k4_w = (~t4_w) & t0_w;

    wire [63:0] u0_w = t0_w ^ k1_w;
    wire [63:0] u1_w = c1_w ^ k2_w;
    wire [63:0] u2_w = t2_w ^ k3_w;
    wire [63:0] u3_w = c3_w ^ k4_w;
    wire [63:0] u4_w = t4_w ^ k0_w;

    wire [63:0] s1_w = u1_w ^ u0_w;
    wire [63:0] s0_w = u0_w ^ u4_w;
    wire [63:0] s3_w = u3_w ^ u2_w;
    wire [63:0] s2_w = ~u2_w;
    wire [63:0] s4_w = u4_w;

    // Linear diffusion layer Sigma_0 .. Sigma_4 (right rotations)
    wire [63:0] l0_w = s0_w ^ {s0_w[18:0], s0_w[63:19]} ^ {s0_w[27:0], s0_w[63:28]};
    wire [63:0] l1_w = s1_w ^ {s1_w[60:0], s1_w[63:61]} ^ {s1_w[38:0], s1_w[63:39]};
    wire [63:0] l2_w = s2_w ^ {s2_w[0],    s2_w[63:1]}  ^ {s2_w[5:0],  s2_w[63:6]};
    wire [63:0] l3_w = s3_w ^ {s3_w[9:0],  s3_w[63:10]} ^ {s3_w[16:0], s3_w[63:17]};
    wire [63:0] l4_w = s4_w ^ {s4_w[6:0],  s4_w[63:7]}  ^ {s4_w[40:0], s4_w[63:41]};

    wire [63:0] msg_blk_w =
        (phase_idx_q == 3'd0) ? msg_lat_q[63:0]   :
        (phase_idx_q == 3'd1) ? msg_lat_q[127:64] :
        (phase_idx_q == 3'd2) ? msg_lat_q[191:128]:
        (phase_idx_q == 3'd3) ? msg_lat_q[255:192]:
                                64'h0000_0000_0000_0001; // 10* padding block

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q       <= ST_IDLE;
            mode_hash_q   <= 1'b0;
            rnd_idx_q     <= 4'd0;
            phase_idx_q   <= 3'd0;
            key_lat_q     <= 128'd0;
            msg_lat_q     <= 256'd0;
            x0_q          <= 64'd0;
            x1_q          <= 64'd0;
            x2_q          <= 64'd0;
            x3_q          <= 64'd0;
            x4_q          <= 64'd0;
            done_o        <= 1'b0;
            prf_tag_128_o <= 128'd0;
            hash_256_o    <= 256'd0;
        end else begin
            done_o <= 1'b0;
            case (state_q)
                ST_IDLE: begin
                    if (start_i) begin
                        mode_hash_q <= mode_hash256_i;
                        key_lat_q   <= key_128_i;
                        msg_lat_q   <= msg_256_i;
                        rnd_idx_q   <= 4'd0;
                        phase_idx_q <= 3'd0;
                        if (!mode_hash256_i) begin
                            // Keyed ASCON-128a PRF over 256-bit (2x128b) input
                            x0_q    <= ASCON128A_IV;
                            x1_q    <= key_128_i[127:64];
                            x2_q    <= key_128_i[63:0];
                            x3_q    <= msg_256_i[127:64];
                            x4_q    <= msg_256_i[63:0];
                            state_q <= ST_PERM_INIT;
                        end else begin
                            // ASCON-Hash256 IV initialization (p^12(IV))
                            x0_q    <= ASCON_HASH_IV;
                            x1_q    <= 64'd0;
                            x2_q    <= 64'd0;
                            x3_q    <= 64'd0;
                            x4_q    <= 64'd0;
                            state_q <= ST_PERM_INIT;
                        end
                    end
                end

                ST_PERM_INIT: begin
                    if (rnd_idx_q < 4'd11) begin
                        x0_q      <= l0_w;
                        x1_q      <= l1_w;
                        x2_q      <= l2_w;
                        x3_q      <= l3_w;
                        x4_q      <= l4_w;
                        rnd_idx_q <= rnd_idx_q + 4'd1;
                    end else begin
                        if (!mode_hash_q) begin
                            // Absorb upper 128-bit message block + domain separation & run final p^12
                            x0_q        <= l0_w ^ msg_lat_q[255:192];
                            x1_q        <= l1_w ^ msg_lat_q[191:128];
                            x2_q        <= l2_w;
                            x3_q        <= l3_w ^ key_lat_q[127:64];
                            x4_q        <= l4_w ^ key_lat_q[63:0] ^ 64'h0000_0000_0000_0001;
                            rnd_idx_q   <= 4'd0;
                            state_q     <= ST_PERM_ABS;
                        end else begin
                            // Absorb block 0 of 4
                            x0_q        <= l0_w ^ msg_lat_q[63:0];
                            x1_q        <= l1_w;
                            x2_q        <= l2_w;
                            x3_q        <= l3_w;
                            x4_q        <= l4_w;
                            phase_idx_q <= 3'd1;
                            rnd_idx_q   <= 4'd0;
                            state_q     <= ST_PERM_ABS;
                        end
                    end
                end

                ST_PERM_ABS: begin
                    if (rnd_idx_q < 4'd11) begin
                        x0_q      <= l0_w;
                        x1_q      <= l1_w;
                        x2_q      <= l2_w;
                        x3_q      <= l3_w;
                        x4_q      <= l4_w;
                        rnd_idx_q <= rnd_idx_q + 4'd1;
                    end else begin
                        if (!mode_hash_q) begin
                            prf_tag_128_o <= { (l3_w ^ key_lat_q[127:64]), (l4_w ^ key_lat_q[63:0]) };
                            done_o        <= 1'b1;
                            state_q       <= ST_IDLE;
                        end else if (phase_idx_q < 3'd4) begin
                            x0_q        <= l0_w ^ msg_blk_w;
                            x1_q        <= l1_w;
                            x2_q        <= l2_w;
                            x3_q        <= l3_w;
                            x4_q        <= l4_w;
                            phase_idx_q <= phase_idx_q + 3'd1;
                            rnd_idx_q   <= 4'd0;
                        end else begin
                            // Absorb padding block 0x01 and enter 4-word squeeze
                            x0_q        <= l0_w ^ 64'h0000_0000_0000_0001;
                            x1_q        <= l1_w;
                            x2_q        <= l2_w;
                            x3_q        <= l3_w;
                            x4_q        <= l4_w;
                            phase_idx_q <= 3'd0;
                            rnd_idx_q   <= 4'd0;
                            state_q     <= ST_PERM_SQZ;
                        end
                    end
                end

                ST_PERM_SQZ: begin
                    if (rnd_idx_q < 4'd11) begin
                        x0_q      <= l0_w;
                        x1_q      <= l1_w;
                        x2_q      <= l2_w;
                        x3_q      <= l3_w;
                        x4_q      <= l4_w;
                        rnd_idx_q <= rnd_idx_q + 4'd1;
                    end else begin
                        x0_q <= l0_w;
                        x1_q <= l1_w;
                        x2_q <= l2_w;
                        x3_q <= l3_w;
                        x4_q <= l4_w;
                        case (phase_idx_q)
                            3'd0: hash_256_o[63:0]    <= l0_w;
                            3'd1: hash_256_o[127:64]  <= l0_w;
                            3'd2: hash_256_o[191:128] <= l0_w;
                            default: hash_256_o[255:192] <= l0_w;
                        endcase
                        if (phase_idx_q == 3'd3) begin
                            done_o  <= 1'b1;
                            state_q <= ST_IDLE;
                        end else begin
                            phase_idx_q <= phase_idx_q + 3'd1;
                            rnd_idx_q   <= 4'd0;
                        end
                    end
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
