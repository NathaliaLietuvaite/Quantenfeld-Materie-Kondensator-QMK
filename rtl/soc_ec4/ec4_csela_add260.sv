// =============================================================================
// rtl/soc_ec4/ec4_csela_add260.sv
// Gate 40 — Chip EC4: 260-Bit Parallel-Prefix Carry-Select Adder
//   16 x 16-bit CSELA slices + 4-stage Kogge-Stone group-carry tree + 4-bit top
//   Critical path: 16-bit slice adder + 4 prefix AO21 levels + 2:1 mux (~2.2 ns)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

(* keep_hierarchy = "yes" *)
module ec4_csela_add260 (
    input  wire [259:0] a_i,
    input  wire [259:0] b_i,
    input  wire         cin_i,
    output wire [259:0] sum_o
);
    wire [16:0] s0_w [0:15];
    wire [16:0] s1_w [0:15];
    wire [15:0] g0_w, p0_w;
    wire [15:0] g1_w, p1_w;
    wire [15:0] g2_w, p2_w;
    wire [15:0] g3_w, p3_w;
    wire [15:0] g4_w, p4_w;
    wire [16:0] c_w;
    wire [255:0] lo_sum_w;

    assign c_w[0] = cin_i;

    genvar k;
    generate
        for (k = 0; k < 16; k = k + 1) begin : g_slice16
            assign s0_w[k] = {1'b0, a_i[k*16 +: 16]} + {1'b0, b_i[k*16 +: 16]};
            assign s1_w[k] = {1'b0, a_i[k*16 +: 16]} + {1'b0, b_i[k*16 +: 16]} + 17'd1;
            assign g0_w[k] = s0_w[k][16];
            assign p0_w[k] = s1_w[k][16];
        end

        for (k = 0; k < 16; k = k + 1) begin : g_ks1
            if (k == 0) begin : g_ks1_0
                assign g1_w[k] = g0_w[k];
                assign p1_w[k] = p0_w[k];
            end else begin : g_ks1_hi
                assign g1_w[k] = g0_w[k] | (p0_w[k] & g0_w[k-1]);
                assign p1_w[k] = p0_w[k] & p0_w[k-1];
            end
        end

        for (k = 0; k < 16; k = k + 1) begin : g_ks2
            if (k < 2) begin : g_ks2_0
                assign g2_w[k] = g1_w[k];
                assign p2_w[k] = p1_w[k];
            end else begin : g_ks2_hi
                assign g2_w[k] = g1_w[k] | (p1_w[k] & g1_w[k-2]);
                assign p2_w[k] = p1_w[k] & p1_w[k-2];
            end
        end

        for (k = 0; k < 16; k = k + 1) begin : g_ks3
            if (k < 4) begin : g_ks3_0
                assign g3_w[k] = g2_w[k];
                assign p3_w[k] = p2_w[k];
            end else begin : g_ks3_hi
                assign g3_w[k] = g2_w[k] | (p2_w[k] & g2_w[k-4]);
                assign p3_w[k] = p2_w[k] & p2_w[k-4];
            end
        end

        for (k = 0; k < 16; k = k + 1) begin : g_ks4
            if (k < 8) begin : g_ks4_0
                assign g4_w[k] = g3_w[k];
                assign p4_w[k] = p3_w[k];
            end else begin : g_ks4_hi
                assign g4_w[k] = g3_w[k] | (p3_w[k] & g3_w[k-8]);
                assign p4_w[k] = p3_w[k] & p3_w[k-8];
            end
        end

        for (k = 0; k < 16; k = k + 1) begin : g_mux16
            assign c_w[k+1] = g4_w[k] | (p4_w[k] & cin_i);
            assign lo_sum_w[k*16 +: 16] = c_w[k] ? s1_w[k][15:0] : s0_w[k][15:0];
        end
    endgenerate

    wire [3:0] top0_w = a_i[259:256] + b_i[259:256];
    wire [3:0] top1_w = a_i[259:256] + b_i[259:256] + 4'd1;
    wire [3:0] top_s_w = c_w[16] ? top1_w : top0_w;

    assign sum_o = {top_s_w, lo_sum_w};
endmodule

`default_nettype wire
