// =============================================================================
// rtl/soc_guardian/guardian_siphash_mac64.sv
//
// PQMS-ODOS-MTSC-SECURITY-ROBOT (Gate 39 â€” QMK-GUARDIAN-SOC-V1)
// Synthesizable RFC-Compliant SipHash-2-4 (128-Bit Key -> 64-Bit MAC/PRF)
// Single-SipRound-per-Cycle Architecture (10-Cycle Latency, 0-LSB Python Parity).
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module guardian_siphash_mac64 (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire         start_i,
    input  wire [127:0] key_128_i,
    input  wire [127:0] msg_128_i,

    output wire         busy_o,
    output logic        done_o,
    output logic [63:0] mac_64_o
);

    localparam logic [63:0] SIP_C0 = 64'h736f6d65_70736575;
    localparam logic [63:0] SIP_C1 = 64'h646f7261_6e646f6d;
    localparam logic [63:0] SIP_C2 = 64'h6c796765_6e657261;
    localparam logic [63:0] SIP_C3 = 64'h74656462_79746573;
    localparam logic [63:0] LEN_B  = 64'h10000000_00000000;

    logic  [3:0] step_q;
    logic [63:0] v0_q, v1_q, v2_q, v3_q;
    logic [63:0] m0_hold_q, m1_hold_q;

    assign busy_o = (step_q != 4'd0);

    // One combinational RFC SipRound(v0, v1, v2, v3)
    wire [63:0] a0_w  = v0_q + v1_q;
    wire [63:0] b1_w  = {v1_q[50:0], v1_q[63:51]} ^ a0_w;
    wire [63:0] a0r_w = {a0_w[31:0], a0_w[63:32]};
    wire [63:0] c2_w  = v2_q + v3_q;
    wire [63:0] d3_w  = {v3_q[47:0], v3_q[63:48]} ^ c2_w;

    wire [63:0] nv0_w = a0r_w + d3_w;
    wire [63:0] nv3_w = {d3_w[42:0], d3_w[63:43]} ^ nv0_w;
    wire [63:0] nc2_w = c2_w + b1_w;
    wire [63:0] nv1_w = {b1_w[46:0], b1_w[63:47]} ^ nc2_w;
    wire [63:0] nv2_w = {nc2_w[31:0], nc2_w[63:32]};

    wire [63:0] k0_w = key_128_i[63:0];
    wire [63:0] k1_w = key_128_i[127:64];
    wire [63:0] m0_w = msg_128_i[63:0];
    wire [63:0] m1_w = msg_128_i[127:64];

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            step_q    <= 4'd0;
            v0_q      <= 64'd0;
            v1_q      <= 64'd0;
            v2_q      <= 64'd0;
            v3_q      <= 64'd0;
            m0_hold_q <= 64'd0;
            m1_hold_q <= 64'd0;
            done_o    <= 1'b0;
            mac_64_o  <= 64'd0;
        end else begin
            done_o <= 1'b0;
            case (step_q)
                4'd0: begin
                    if (start_i) begin
                        v0_q      <= k0_w ^ SIP_C0;
                        v1_q      <= k1_w ^ SIP_C1;
                        v2_q      <= k0_w ^ SIP_C2;
                        v3_q      <= (k1_w ^ SIP_C3) ^ m0_w;
                        m0_hold_q <= m0_w;
                        m1_hold_q <= m1_w;
                        step_q    <= 4'd1;
                    end
                end
                4'd1: begin
                    v0_q   <= nv0_w;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w;
                    step_q <= 4'd2;
                end
                4'd2: begin
                    v0_q   <= nv0_w ^ m0_hold_q;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w ^ m1_hold_q;
                    step_q <= 4'd3;
                end
                4'd3: begin
                    v0_q   <= nv0_w;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w;
                    step_q <= 4'd4;
                end
                4'd4: begin
                    v0_q   <= nv0_w ^ m1_hold_q;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w ^ LEN_B;
                    step_q <= 4'd5;
                end
                4'd5: begin
                    v0_q   <= nv0_w;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w;
                    step_q <= 4'd6;
                end
                4'd6: begin
                    v0_q   <= nv0_w ^ LEN_B;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w ^ 64'h00000000_000000ff;
                    v3_q   <= nv3_w;
                    step_q <= 4'd7;
                end
                4'd7, 4'd8, 4'd9: begin
                    v0_q   <= nv0_w;
                    v1_q   <= nv1_w;
                    v2_q   <= nv2_w;
                    v3_q   <= nv3_w;
                    step_q <= step_q + 4'd1;
                end
                4'd10: begin
                    mac_64_o <= nv0_w ^ nv1_w ^ nv2_w ^ nv3_w;
                    done_o   <= 1'b1;
                    step_q   <= 4'd0;
                end
                default: begin
                    step_q <= 4'd0;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
