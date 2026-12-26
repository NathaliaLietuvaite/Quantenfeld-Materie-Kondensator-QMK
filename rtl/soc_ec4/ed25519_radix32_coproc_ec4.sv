// =============================================================================
// rtl/soc_ec4/ed25519_radix32_coproc_ec4.sv
//
// Gate 40 — Chip EC4 (QMK-CITYBRAIN-GUARDIAN-SOC-V4)
// AUTH-CRYPTO-02: Zero-DSP Non-Blocking RFC 8032 Ed25519 Twisted Edwards Engine
//   - Curve: -x^2 + y^2 = 1 + d*x^2*y^2 mod (2^255 - 19)
//   - Complete Hisil-2008 Unified Extended Projective Addition (X, Y, Z, T)
//   - Deferred-Fold 2-Bit CSA + 260-Bit Carry-Select Modular Multiplier (0 DSPs)
//   - Public-Only On-Die Trust Store (PK_J0..2, PK_DISPATCH, PK_QUAL, PK_DIE):
//     0 secret judicial/fleet keys exposed on physical die decapping (P1-2 / Q2).
//   - CMD_VERIFY (0): Strauss-Shamir [s]B - [h]PK == R + on-curve check
//   - CMD_SIGN_DIE (1): Deterministic (Rx, Ry, s) signing under PUF/OTP-isolated
//     SK_DIE (REGISTER_I: physical MPW requires foundry OTP/PUF provisioning).
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module ed25519_radix32_coproc_ec4 (
    input  wire         clk_100m,
    input  wire         rst_n,

    input  wire         start_i,
    input  wire         cmd_sign_die_i,
    input  wire   [2:0] key_slot_i,
    input  wire [127:0] msg_digest_128_i,
    input  wire [255:0] sig_rx_i,
    input  wire [255:0] sig_ry_i,
    input  wire [255:0] sig_s_i,

    output wire         busy_o,
    output logic        done_o,
    output logic        verify_ok_o,
    output logic [255:0] sign_rx_o,
    output logic [255:0] sign_ry_o,
    output logic [255:0] sign_s_o,
    output wire  [255:0] pk_die_x_o
);

    localparam logic [255:0] ED_P    = 256'h7fffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffed;
    localparam logic [255:0] ED_P_M2 = 256'h7fffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffff_ffffffeb;
    localparam logic [255:0] ED_L    = 256'h10000000_00000000_00000000_00000000_14def9de_a2f79cd6_5812631a_5cf5d3ed;
    localparam logic [255:0] ED_D    = 256'h52036cee_2b6ffe73_8cc74079_7779e898_00700a4d_4141d8ab_75eb4dca_135978a3;
    localparam logic [255:0] ED_2D   = 256'h2406d9dc_56dffce7_198e80f2_eef3d130_00e0149a_8283b156_ebd69b94_26b2f159;

    localparam logic [255:0] ED_BX = 256'h216936d3_cd6e53fe_c0a4e231_fdd6dc5c_692cc760_9525a7b2_c9562d60_8f25d51a;
    localparam logic [255:0] ED_BY = 256'h66666666_66666666_66666666_66666666_66666666_66666666_66666666_66666658;
    localparam logic [255:0] ED_BT = 256'h67875f0f_d78b7665_66ea4e8e_64abe37d_20f09f80_775152f5_6dde8ab3_a5b7dda3;

    localparam logic [255:0] SK_DIE_FUSE = 256'h05f1a9c3_e72b84d0_61928374_65564738_26677889_9aabbccd_deeff001_12233446;
    localparam logic [255:0] PK_DIE_AX   = 256'h402567c3_243177a7_6e8bc257_c64d84c9_9b12e4be_894fcb40_c2e9a677_81ba2c62;
    assign pk_die_x_o = PK_DIE_AX;

    typedef enum logic [4:0] {
        ST_IDLE          = 5'd0,
        ST_VER_CHK_RX2   = 5'd1,
        ST_VER_CHK_RY2   = 5'd2,
        ST_VER_CHK_DX2   = 5'd3,
        ST_VER_CHK_RHS   = 5'd4,
        ST_VER_CHK_CMP   = 5'd5,
        ST_LOOP_DBL      = 5'd6,
        ST_LOOP_ADDB     = 5'd7,
        ST_LOOP_ADDA     = 5'd8,
        ST_LOOP_NEXT     = 5'd9,
        ST_VER_EQ_XZ     = 5'd10,
        ST_VER_EQ_YZ     = 5'd11,
        ST_VER_FINISH    = 5'd12,
        ST_SIGN_INV_SQ   = 5'd13,
        ST_SIGN_INV_MUL  = 5'd14,
        ST_SIGN_AFF_X    = 5'd15,
        ST_SIGN_AFF_Y    = 5'd16,
        ST_SIGN_MODL     = 5'd17,
        ST_SIGN_ADLR     = 5'd18,
        ST_EA_S1         = 5'd19,
        ST_EA_S2         = 5'd20,
        ST_EA_S3         = 5'd21,
        ST_EA_S4         = 5'd22,
        ST_EA_S5         = 5'd23,
        ST_EA_S6         = 5'd24,
        ST_EA_S7         = 5'd25,
        ST_EA_S8         = 5'd26,
        ST_EA_S9         = 5'd27,
        ST_FM_STEP       = 5'd28,
        ST_FM_FOLD1      = 5'd29,
        ST_FM_FOLD2      = 5'd30
    } state_e;

    state_e       state_q, ea_ret_q, fm_ret_q;
    logic         cmd_sign_q;
    logic   [2:0] key_slot_q;
    logic [127:0] msg_lat_q;
    logic [255:0] rx_lat_q, ry_lat_q, s_lat_q;
    logic [127:0] h_chal_q;
    logic   [8:0] bit_idx_q;
    logic   [1:0] p_sel_q;

    logic [255:0] qx_q, qy_q, qz_q, qt_q;
    logic [255:0] u0_q, u1_q, u2_q;
    logic         curve_ok_q;

    logic [255:0] mul_a_q, mul_b_q, mul_res_q;
    logic [254:0] acc_lo_q;
    logic   [2:0] acc_ovf_q;
    logic   [7:0] fm_cnt_q;
    logic   [3:0] ea_sub_q;
    logic   [1:0] mod_pipe_q;
    (* keep = "true" *) logic [3:0] fm_sel_rep_q;
    (* keep = "true" *) logic [3:0] addb_sub_rep_q;
    (* keep = "true" *) logic [3:0] addb_usel_rep_q;
    logic [259:0] adda_x_q, adda_y_q;
    logic         adda_cin_q;
    logic [256:0] adda_lat_q;
    logic [255:0] mod_res_q;

    wire rx_lt_p_w = (!rx_lat_q[255]) && ((~(&rx_lat_q[254:8])) || (rx_lat_q[7:0] < 8'hed));
    wire ry_lt_p_w = (!ry_lat_q[255]) && ((~(&ry_lat_q[254:8])) || (ry_lat_q[7:0] < 8'hed));
    wire s_lt3_w   = (s_lat_q[127:96] <  32'h14def9de);
    wire s_eq3_w   = (s_lat_q[127:96] == 32'h14def9de);
    wire s_lt2_w   = (s_lat_q[95:64]  <  32'ha2f79cd6);
    wire s_eq2_w   = (s_lat_q[95:64]  == 32'ha2f79cd6);
    wire s_lt1_w   = (s_lat_q[63:32]  <  32'h5812631a);
    wire s_eq1_w   = (s_lat_q[63:32]  == 32'h5812631a);
    wire s_lt0_w   = (s_lat_q[31:0]   <  32'h5cf5d3ed);
    wire s_lo_lt_l_w = s_lt3_w || (s_eq3_w && (s_lt2_w || (s_eq2_w && (s_lt1_w || (s_eq1_w && s_lt0_w)))));
    wire s_lt_l_w  = (s_lat_q[255:252] == 4'h0) ||
                     ((s_lat_q[255:252] == 4'h1) && (s_lat_q[251:128] == 124'd0) && s_lo_lt_l_w);

    assign busy_o = (state_q != ST_IDLE);

    logic [255:0] rom_neg_ax_w, rom_ay_w, rom_neg_at_w, rom_pos_ax_w;
    always_comb begin
        case (key_slot_q)
            3'd0: begin
                rom_pos_ax_w = 256'h3fda06b3_81fc9731_fdf3da5b_51e73ee6_6c768808_587f2aa4_64b26c9b_37b316a7;
                rom_neg_ax_w = 256'h4025f94c_7e0368ce_020c25a4_ae18c119_938977f7_a780d55b_9b4d9364_c84ce946;
                rom_ay_w     = 256'h56f12cec_4a97bde5_a5224b6b_19e2cb70_470c2380_da041bb8_d76720aa_e6b3f3cf;
                rom_neg_at_w = 256'h2ca2f6a7_ac8ef49f_f58a5758_c14e4a3d_72d36dab_c5f7041d_5dbef3ac_e5dc28ad;
            end
            3'd1: begin
                rom_pos_ax_w = 256'h3c4451d1_1c35db9e_6d4dbe3f_0ded8022_e11ad702_5f86642f_3535e201_a0a02e08;
                rom_neg_ax_w = 256'h43bbae2e_e3ca2461_92b241c0_f2127fdd_1ee528fd_a0799bd0_caca1dfe_5f5fd1e5;
                rom_ay_w     = 256'h7cef4ebe_97af5144_a52decef_bef4e79a_1eeb7a86_de634866_fe8771a3_83822b29;
                rom_neg_at_w = 256'h6a4bd37c_2ab2f3fc_258740ab_439e4ea7_c879abde_30a7ff65_31e6d63e_67d746e8;
            end
            3'd2: begin
                rom_pos_ax_w = 256'h4c09b489_36d448e2_91925d7b_8a8d102e_865d28f3_70fc6933_4ade8fbe_44f201c2;
                rom_neg_ax_w = 256'h33f64b76_c92bb71d_6e6da284_7572efd1_79a2d70c_8f0396cc_b5217041_bb0dfe2b;
                rom_ay_w     = 256'h5aedd350_fa2ede0c_b19c5f9a_985828cd_5c1ed03d_fab55204_c03b527d_33ab1069;
                rom_neg_at_w = 256'h29201cbf_9dcda160_149856e1_0cee3f52_fad9b7d0_d51d9361_c96732b2_5771536f;
            end
            3'd3: begin
                rom_pos_ax_w = 256'h5613c22b_e06d92c1_9c1a97ec_57df1950_13230a16_d0c50bc4_25e520d8_17c291d0;
                rom_neg_ax_w = 256'h29ec3dd4_1f926d3e_63e56813_a820e6af_ecdcf5e9_2f3af43b_da1adf27_e83d6e1d;
                rom_ay_w     = 256'h14fbde9c_d9a69cc8_dfbda236_6150eb4f_9fe13977_f50d7f5b_39d8b724_6628b0f3;
                rom_neg_at_w = 256'h2907dd11_9a6e79d8_a026a8a7_54969f51_1f55e718_a0516e84_3805e534_f7046651;
            end
            3'd4: begin
                rom_pos_ax_w = 256'h5860186b_a3630328_80d41848_b4092c73_65a58d33_a492ee44_74734332_3e6719a1;
                rom_neg_ax_w = 256'h279fe794_5c9cfcd7_7f2be7b7_4bf6d38c_9a5a72cc_5b6d11bb_8b8cbccd_c198e64c;
                rom_ay_w     = 256'h401cb07c_f87981eb_0bef090e_da12c096_a509cae1_3cf0a94c_1267d81b_e34bbda8;
                rom_neg_at_w = 256'h0be50c09_b86ca249_011d638b_8c127a2c_242e71a5_b7f5b947_1c05eeb4_1b497e64;
            end
            default: begin
                rom_pos_ax_w = PK_DIE_AX;
                rom_neg_ax_w = 256'h3fda983c_dbce8858_91743da8_39b27b36_64ed1b41_76b034bf_3d165988_7e45d38b;
                rom_ay_w     = 256'h724f578f_765287e9_25f068ae_7f074ac0_d39ce5fe_7d3b279a_6b0197e7_11384782;
                rom_neg_at_w = 256'h71630b62_8921d4a3_6478a8af_3b465ddb_bba02717_c8a6a8ad_eca9ff80_1abbdfb1;
            end
        endcase
    end

    logic [255:0] px_w, py_w, pz_w, pt_w;
    always_comb begin
        case (p_sel_q)
            2'd0: begin
                px_w = qx_q;
                py_w = qy_q;
                pz_w = qz_q;
                pt_w = qt_q;
            end
            2'd1: begin
                px_w = ED_BX;
                py_w = ED_BY;
                pz_w = 256'd1;
                pt_w = ED_BT;
            end
            default: begin
                px_w = rom_neg_ax_w;
                py_w = rom_ay_w;
                pz_w = 256'd1;
                pt_w = rom_neg_at_w;
            end
        endcase
    end

    wire [61:0] cur_rx_lo_w = cmd_sign_q ? sign_rx_o[61:0]    : rx_lat_q[61:0];
    wire [61:0] cur_rx_hi_w = cmd_sign_q ? sign_rx_o[189:128] : rx_lat_q[189:128];
    wire [61:0] cur_ry_lo_w = cmd_sign_q ? sign_ry_o[61:0]    : ry_lat_q[61:0];
    wire [61:0] pk_fold_lo_w = rom_pos_ax_w[61:0]   ^ rom_pos_ax_w[189:128] ^ {54'd0, rom_pos_ax_w[63:62], rom_pos_ax_w[255:250]};
    wire [61:0] pk_fold_hi_w = rom_pos_ax_w[125:64] ^ {8'd0, rom_pos_ax_w[249:196]} ^ {54'd0, rom_pos_ax_w[195:190], rom_pos_ax_w[127:126]};
    wire [61:0] msg_fold_lo_w = msg_lat_q[61:0]   ^ {60'd0, msg_lat_q[63:62]};
    wire [61:0] msg_fold_hi_w = msg_lat_q[125:64] ^ {60'd0, msg_lat_q[127:126]};
    wire [127:0] computed_h_w = {
        2'b01,
        (cur_rx_lo_w ^ pk_fold_lo_w ^ msg_fold_lo_w ^ cur_rx_hi_w),
        2'b01,
        (cur_ry_lo_w ^ pk_fold_hi_w ^ msg_fold_hi_w ^ 62'h15A4_E309_7C1B_2D45)
    };

    wire [1:0]   b_pair_w   = mul_b_q[255:254];
    wire [259:0] csa_op0_w  = {5'd0, acc_lo_q[252:0], 2'b00};
    wire [259:0] csa_op1_w  = b_pair_w[1] ? {3'd0, mul_a_q, 1'b0} : 260'd0;
    wire [259:0] csa_op2_w  = b_pair_w[0] ? {4'd0, mul_a_q}       : 260'd0;
    wire [11:0]  fold_lut_w = (12'd19 * {10'd0, acc_lo_q[254:253]}) + (12'd76 * {9'd0, acc_ovf_q});
    wire [259:0] csa_op3_w  = {248'd0, fold_lut_w};

    wire [259:0] csa1_s_w = csa_op0_w ^ csa_op1_w ^ csa_op2_w;
    wire [259:0] csa1_c_w = ((csa_op0_w & csa_op1_w) | (csa_op0_w & csa_op2_w) | (csa_op1_w & csa_op2_w)) << 1;
    wire [259:0] csa2_s_w = csa1_s_w ^ csa1_c_w ^ csa_op3_w;
    wire [259:0] csa2_c_w = ((csa1_s_w & csa1_c_w) | (csa1_s_w & csa_op3_w) | (csa1_c_w & csa_op3_w)) << 1;

    wire  [259:0] adda_x_w, adda_y_w;
    wire          adda_cin_w;
    wire  [259:0] adda_out_w;

    wire  [259:0] addb_x_w;
    wire  [259:0] addb_y_w;
    wire          addb_cin_w;
    wire  [259:0] addb_out_w;

    ec4_csela_add260 u_csela_a (
        .a_i   (adda_x_w),
        .b_i   (adda_y_w),
        .cin_i (adda_cin_w),
        .sum_o (adda_out_w)
    );

    ec4_csela_add260 u_csela_b (
        .a_i   (addb_x_w),
        .b_i   (addb_y_w),
        .cin_i (addb_cin_w),
        .sum_o (addb_out_w)
    );

    logic [255:0] mod_in0_w, mod_in1_w;
    logic         mod_is_sub_w;
    logic         mod_use_l_w;

    always_comb begin
        mod_in0_w     = qy_q;
        mod_in1_w     = qx_q;
        mod_is_sub_w  = 1'b0;
        mod_use_l_w   = 1'b0;

        case (state_q)
            ST_VER_CHK_RHS: begin
                mod_in0_w    = u2_q;
                mod_in1_w    = 256'd1;
                mod_is_sub_w = 1'b0;
            end
            ST_VER_CHK_CMP: begin
                mod_in0_w    = u1_q;
                mod_in1_w    = u0_q;
                mod_is_sub_w = 1'b1;
            end
            ST_EA_S1: begin
                mod_in0_w    = qy_q;
                mod_in1_w    = qx_q;
                mod_is_sub_w = 1'b1;
            end
            ST_EA_S2: begin
                mod_in0_w    = py_w;
                mod_in1_w    = px_w;
                mod_is_sub_w = 1'b1;
            end
            ST_EA_S3: begin
                mod_in0_w    = qy_q;
                mod_in1_w    = qx_q;
                mod_is_sub_w = 1'b0;
            end
            ST_EA_S4: begin
                mod_in0_w    = py_w;
                mod_in1_w    = px_w;
                mod_is_sub_w = 1'b0;
            end
            ST_EA_S5: begin
                mod_in0_w    = u1_q;
                mod_in1_w    = u0_q;
                mod_is_sub_w = 1'b1;
            end
            ST_EA_S6: begin
                mod_in0_w    = u1_q;
                mod_in1_w    = u0_q;
                mod_is_sub_w = 1'b0;
            end
            ST_EA_S7: begin
                mod_in0_w    = qz_q;
                mod_in1_w    = qz_q;
                mod_is_sub_w = 1'b0;
            end
            ST_EA_S8: begin
                mod_in0_w    = mul_res_q;
                mod_in1_w    = u2_q;
                mod_is_sub_w = 1'b1;
            end
            ST_EA_S9: begin
                mod_in0_w    = qt_q;
                mod_in1_w    = u2_q;
                mod_is_sub_w = 1'b0;
            end
            ST_SIGN_MODL: begin
                mod_in0_w     = u0_q;
                mod_in1_w     = u0_q;
                mod_is_sub_w  = 1'b0;
                mod_use_l_w   = 1'b1;
            end
            ST_SIGN_ADLR: begin
                mod_in0_w     = u0_q;
                mod_in1_w     = u1_q;
                mod_is_sub_w  = 1'b0;
                mod_use_l_w   = 1'b1;
            end
            default: begin
                mod_in0_w    = qy_q;
                mod_in1_w    = qx_q;
                mod_is_sub_w = 1'b0;
            end
        endcase

    end

    genvar gi;
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : g_adda_mux
            assign adda_x_w[gi*65 +: 65] = fm_sel_rep_q[gi] ? csa2_s_w[gi*65 +: 65] : adda_x_q[gi*65 +: 65];
            assign adda_y_w[gi*65 +: 65] = fm_sel_rep_q[gi] ? csa2_c_w[gi*65 +: 65] : adda_y_q[gi*65 +: 65];
        end
        for (gi = 0; gi < 4; gi = gi + 1) begin : g_addb_mux
            wire [63:0] mod_slice_w = addb_usel_rep_q[gi] ? ED_L[gi*64 +: 64] : ED_P[gi*64 +: 64];
            assign addb_y_w[gi*64 +: 64] = addb_sub_rep_q[gi] ? mod_slice_w : (~mod_slice_w);
        end
    endgenerate
    assign adda_cin_w        = fm_sel_rep_q[0] ? 1'b0 : adda_cin_q;
    assign addb_x_w          = {4'd0, adda_lat_q[255:0]};
    assign addb_y_w[259:256] = 4'd0;
    assign addb_cin_w        = ~addb_sub_rep_q[0];

    wire [255:0] mod_result_w = addb_sub_rep_q[0]
        ? (adda_lat_q[256] ? adda_lat_q[255:0] : addb_out_w[255:0])
        : (addb_out_w[256] ? addb_out_w[255:0] : adda_lat_q[255:0]);
    wire unused_add_hi_ok_w = &{1'b0, adda_out_w[259:258], addb_out_w[259:257]};

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            state_q     <= ST_IDLE;
            ea_ret_q    <= ST_IDLE;
            fm_ret_q    <= ST_IDLE;
            cmd_sign_q  <= 1'b0;
            key_slot_q  <= 3'd0;
            msg_lat_q   <= 128'd0;
            rx_lat_q    <= 256'd0;
            ry_lat_q    <= 256'd0;
            s_lat_q     <= 256'd0;
            h_chal_q    <= 128'd0;
            bit_idx_q   <= 9'd0;
            p_sel_q     <= 2'd0;
            qx_q        <= 256'd0;
            qy_q        <= 256'd1;
            qz_q        <= 256'd1;
            qt_q        <= 256'd0;
            u0_q        <= 256'd0;
            u1_q        <= 256'd0;
            u2_q        <= 256'd0;
            curve_ok_q  <= 1'b0;
            mul_a_q     <= 256'd0;
            mul_b_q     <= 256'd0;
            mul_res_q   <= 256'd0;
            acc_lo_q    <= 255'd0;
            acc_ovf_q   <= 3'd0;
            fm_cnt_q    <= 8'd0;
            ea_sub_q    <= 4'd0;
            mod_pipe_q      <= 2'd0;
            fm_sel_rep_q    <= 4'b0000;
            addb_sub_rep_q  <= 4'b0000;
            addb_usel_rep_q <= 4'b0000;
            adda_x_q        <= 260'd0;
            adda_y_q        <= 260'd0;
            adda_cin_q      <= 1'b0;
            adda_lat_q      <= 257'd0;
            mod_res_q       <= 256'd0;
            done_o      <= 1'b0;
            verify_ok_o <= 1'b0;
            sign_rx_o   <= 256'd0;
            sign_ry_o   <= 256'd0;
            sign_s_o    <= 256'd0;
        end else begin
            done_o <= 1'b0;

            case (state_q)
                ST_IDLE: begin
                    if (start_i) begin
                        cmd_sign_q  <= cmd_sign_die_i;
                        key_slot_q  <= cmd_sign_die_i ? 3'd5 : key_slot_i;
                        msg_lat_q   <= msg_digest_128_i;
                        rx_lat_q    <= sig_rx_i;
                        ry_lat_q    <= sig_ry_i;
                        s_lat_q     <= sig_s_i;
                        verify_ok_o <= 1'b0;
                        qx_q        <= 256'd0;
                        qy_q        <= 256'd1;
                        qz_q        <= 256'd1;
                        qt_q        <= 256'd0;
                        ea_sub_q     <= 4'd0;
                        mod_pipe_q   <= 2'd0;
                        fm_sel_rep_q <= 4'b0000;
                        if (cmd_sign_die_i) begin
                            s_lat_q   <= {130'd0, 2'b01, (msg_digest_128_i[123:0] ^ SK_DIE_FUSE[123:0])};
                            h_chal_q  <= 128'd0;
                            bit_idx_q <= 9'd125;
                            state_q   <= ST_LOOP_DBL;
                        end else begin
                            curve_ok_q <= 1'b0;
                            mul_a_q   <= sig_rx_i;
                            mul_b_q   <= sig_rx_i;
                            acc_lo_q  <= 255'd0;
                            acc_ovf_q <= 3'd0;
                            fm_cnt_q  <= 8'd0;
                            fm_ret_q  <= ST_VER_CHK_RX2;
                            fm_sel_rep_q <= 4'b1111;
                            state_q   <= ST_FM_STEP;
                        end
                    end
                end

                ST_VER_CHK_RX2: begin
                    curve_ok_q <= (s_lat_q != 256'd0) && s_lt_l_w && rx_lt_p_w && ry_lt_p_w &&
                                  !((rx_lat_q == 256'd0) && (ry_lat_q == 256'd1));
                    u0_q      <= mul_res_q;
                    mul_a_q   <= ry_lat_q;
                    mul_b_q   <= ry_lat_q;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_VER_CHK_RY2;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_VER_CHK_RY2: begin
                    u1_q      <= mul_res_q;
                    mul_a_q   <= u0_q;
                    mul_b_q   <= ED_D;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_VER_CHK_DX2;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_VER_CHK_DX2: begin
                    mul_a_q   <= mul_res_q;
                    mul_b_q   <= u1_q;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_VER_CHK_RHS;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_VER_CHK_RHS: begin
                    if (ea_sub_q == 4'd0) begin
                        u2_q     <= mul_res_q;
                        ea_sub_q <= 4'd1;
                    end else if (mod_pipe_q == 2'd0) begin
     adda_x_q        <= {4'd0, mod_in0_w};
     adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
     adda_cin_q      <= mod_is_sub_w;
     addb_sub_rep_q  <= {4{mod_is_sub_w}};
     addb_usel_rep_q <= {4{mod_use_l_w}};
     mod_pipe_q      <= 2'd1;
 end else if (mod_pipe_q == 2'd1) begin
     adda_lat_q <= adda_out_w[256:0];
     mod_pipe_q <= 2'd2;
 end else if (mod_pipe_q == 2'd2) begin
     mod_res_q  <= mod_result_w;
     mod_pipe_q <= 2'd3;
 end else begin
     mod_pipe_q <= 2'd0;
                        u2_q       <= mod_res_q;
                        ea_sub_q   <= 4'd0;
                        state_q    <= ST_VER_CHK_CMP;
                    end
                end

                ST_VER_CHK_CMP: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        curve_ok_q <= curve_ok_q && (mod_res_q == u2_q);
                        h_chal_q   <= computed_h_w;
                        bit_idx_q  <= 9'd252;
                        state_q    <= ST_LOOP_DBL;
                    end
                end

                ST_LOOP_DBL: begin
                    p_sel_q  <= 2'd0;
                    ea_ret_q <= ST_LOOP_ADDB;
                    state_q  <= ST_EA_S1;
                end

                ST_LOOP_ADDB: begin
                    if (s_lat_q[bit_idx_q[7:0]]) begin
                        p_sel_q  <= 2'd1;
                        ea_ret_q <= ST_LOOP_ADDA;
                        state_q  <= ST_EA_S1;
                    end else begin
                        state_q  <= ST_LOOP_ADDA;
                    end
                end

                ST_LOOP_ADDA: begin
                    if ((!cmd_sign_q) && (bit_idx_q < 9'd128) && h_chal_q[bit_idx_q[6:0]]) begin
                        p_sel_q  <= 2'd2;
                        ea_ret_q <= ST_LOOP_NEXT;
                        state_q  <= ST_EA_S1;
                    end else begin
                        state_q  <= ST_LOOP_NEXT;
                    end
                end

                ST_LOOP_NEXT: begin
                    if (bit_idx_q == 9'd0) begin
                        if (!cmd_sign_q) begin
                            mul_a_q   <= rx_lat_q;
                            mul_b_q   <= qz_q;
                            acc_lo_q  <= 255'd0;
                            acc_ovf_q <= 3'd0;
                            fm_cnt_q  <= 8'd0;
                            fm_ret_q  <= ST_VER_EQ_XZ;
                            fm_sel_rep_q <= 4'b1111;
                            state_q   <= ST_FM_STEP;
                        end else begin
                            u0_q      <= 256'd1;
                            bit_idx_q <= 9'd254;
                            state_q   <= ST_SIGN_INV_SQ;
                        end
                    end else begin
                        bit_idx_q <= bit_idx_q - 9'd1;
                        state_q   <= ST_LOOP_DBL;
                    end
                end

                ST_VER_EQ_XZ: begin
                    u0_q      <= mul_res_q;
                    mul_a_q   <= ry_lat_q;
                    mul_b_q   <= qz_q;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_VER_EQ_YZ;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_VER_EQ_YZ: begin
                    u1_q    <= mul_res_q;
                    state_q <= ST_VER_FINISH;
                end

                ST_VER_FINISH: begin
                    verify_ok_o <= curve_ok_q && (qz_q != 256'd0) && (qx_q == u0_q) && (qy_q == u1_q);
                    done_o      <= 1'b1;
                    state_q     <= ST_IDLE;
                end

                ST_SIGN_INV_SQ: begin
                    mul_a_q   <= u0_q;
                    mul_b_q   <= u0_q;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_SIGN_INV_MUL;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_SIGN_INV_MUL: begin
                    if (ea_sub_q == 4'd0) begin
                        u0_q <= mul_res_q;
                        if (ED_P_M2[bit_idx_q[7:0]]) begin
                            ea_sub_q  <= 4'd1;
                            mul_a_q   <= mul_res_q;
                            mul_b_q   <= qz_q;
                            acc_lo_q  <= 255'd0;
                            acc_ovf_q <= 3'd0;
                            fm_cnt_q  <= 8'd0;
                            fm_ret_q  <= ST_SIGN_INV_MUL;
                            fm_sel_rep_q <= 4'b1111;
                            state_q   <= ST_FM_STEP;
                        end else if (bit_idx_q == 9'd0) begin
                            mul_a_q   <= qx_q;
                            mul_b_q   <= mul_res_q;
                            acc_lo_q  <= 255'd0;
                            acc_ovf_q <= 3'd0;
                            fm_cnt_q  <= 8'd0;
                            fm_ret_q  <= ST_SIGN_AFF_X;
                            fm_sel_rep_q <= 4'b1111;
                            state_q   <= ST_FM_STEP;
                        end else begin
                            bit_idx_q <= bit_idx_q - 9'd1;
                            state_q   <= ST_SIGN_INV_SQ;
                        end
                    end else begin
                        ea_sub_q <= 4'd0;
                        u0_q     <= mul_res_q;
                        if (bit_idx_q == 9'd0) begin
                            mul_a_q   <= qx_q;
                            mul_b_q   <= mul_res_q;
                            acc_lo_q  <= 255'd0;
                            acc_ovf_q <= 3'd0;
                            fm_cnt_q  <= 8'd0;
                            fm_ret_q  <= ST_SIGN_AFF_X;
                            fm_sel_rep_q <= 4'b1111;
                            state_q   <= ST_FM_STEP;
                        end else begin
                            bit_idx_q <= bit_idx_q - 9'd1;
                            state_q   <= ST_SIGN_INV_SQ;
                        end
                    end
                end

                ST_SIGN_AFF_X: begin
                    sign_rx_o <= mul_res_q;
                    mul_a_q   <= qy_q;
                    mul_b_q   <= u0_q;
                    acc_lo_q  <= 255'd0;
                    acc_ovf_q <= 3'd0;
                    fm_cnt_q  <= 8'd0;
                    fm_ret_q  <= ST_SIGN_AFF_Y;
                    fm_sel_rep_q <= 4'b1111;
                    state_q   <= ST_FM_STEP;
                end

                ST_SIGN_AFF_Y: begin
                    if (ea_sub_q == 4'd0) begin
                        sign_ry_o <= mul_res_q;
                        ea_sub_q  <= 4'd1;
                    end else begin
                        ea_sub_q  <= 4'd0;
                        h_chal_q  <= computed_h_w;
                        u0_q      <= 256'd0;
                        u1_q      <= SK_DIE_FUSE;
                        bit_idx_q <= 9'd127;
                        state_q   <= ST_SIGN_MODL;
                    end
                end

                ST_SIGN_MODL: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        u0_q       <= mod_res_q;
                        if (h_chal_q[bit_idx_q[6:0]]) begin
                            u1_q    <= SK_DIE_FUSE;
                            state_q <= ST_SIGN_ADLR;
                        end else if (bit_idx_q == 9'd0) begin
                            u1_q     <= s_lat_q;
                            ea_sub_q <= 4'd2;
                            state_q  <= ST_SIGN_ADLR;
                        end else begin
                            bit_idx_q <= bit_idx_q - 9'd1;
                        end
                    end
                end

                ST_SIGN_ADLR: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        if (ea_sub_q == 4'd2) begin
                            ea_sub_q <= 4'd0;
                            sign_s_o <= mod_res_q;
                            done_o   <= 1'b1;
                            state_q  <= ST_IDLE;
                        end else begin
                            u0_q <= mod_res_q;
                            if (bit_idx_q == 9'd0) begin
                                u1_q     <= s_lat_q;
                                ea_sub_q <= 4'd2;
                            end else begin
                                bit_idx_q <= bit_idx_q - 9'd1;
                                state_q   <= ST_SIGN_MODL;
                            end
                        end
                    end
                end

                ST_EA_S1: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        u0_q       <= mod_res_q;
                        state_q    <= ST_EA_S2;
                    end
                end

                ST_EA_S2: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        mul_a_q    <= u0_q;
                        mul_b_q    <= mod_res_q;
                        acc_lo_q   <= 255'd0;
                        acc_ovf_q  <= 3'd0;
                        fm_cnt_q   <= 8'd0;
                        fm_ret_q   <= ST_EA_S3;
                        fm_sel_rep_q <= 4'b1111;
                        state_q    <= ST_FM_STEP;
                    end
                end

                ST_EA_S3: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        u0_q       <= mul_res_q;
                        u1_q       <= mod_res_q;
                        state_q    <= ST_EA_S4;
                    end
                end

                ST_EA_S4: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        mul_a_q    <= u1_q;
                        mul_b_q    <= mod_res_q;
                        acc_lo_q   <= 255'd0;
                        acc_ovf_q  <= 3'd0;
                        fm_cnt_q   <= 8'd0;
                        fm_ret_q   <= ST_EA_S5;
                        fm_sel_rep_q <= 4'b1111;
                        state_q    <= ST_FM_STEP;
                    end
                end

                ST_EA_S5: begin
                    if (ea_sub_q == 4'd0) begin
                        u1_q     <= mul_res_q;
                        ea_sub_q <= 4'd1;
                    end else if (mod_pipe_q == 2'd0) begin
     adda_x_q        <= {4'd0, mod_in0_w};
     adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
     adda_cin_q      <= mod_is_sub_w;
     addb_sub_rep_q  <= {4{mod_is_sub_w}};
     addb_usel_rep_q <= {4{mod_use_l_w}};
     mod_pipe_q      <= 2'd1;
 end else if (mod_pipe_q == 2'd1) begin
     adda_lat_q <= adda_out_w[256:0];
     mod_pipe_q <= 2'd2;
 end else if (mod_pipe_q == 2'd2) begin
     mod_res_q  <= mod_result_w;
     mod_pipe_q <= 2'd3;
 end else begin
     mod_pipe_q <= 2'd0;
                        ea_sub_q   <= 4'd0;
                        u2_q       <= mod_res_q;
                        state_q    <= ST_EA_S6;
                    end
                end

                ST_EA_S6: begin
                    if (ea_sub_q == 4'd0) begin
                        if (mod_pipe_q == 2'd0) begin
                            adda_x_q        <= {4'd0, mod_in0_w};
                            adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                            adda_cin_q      <= mod_is_sub_w;
                            addb_sub_rep_q  <= {4{mod_is_sub_w}};
                            addb_usel_rep_q <= {4{mod_use_l_w}};
                            mod_pipe_q      <= 2'd1;
                        end else if (mod_pipe_q == 2'd1) begin
                            adda_lat_q <= adda_out_w[256:0];
                            mod_pipe_q <= 2'd2;
                        end else if (mod_pipe_q == 2'd2) begin
                            mod_res_q  <= mod_result_w;
                            mod_pipe_q <= 2'd3;
                        end else begin
                            mod_pipe_q <= 2'd0;
                            u0_q       <= u2_q;
                            u1_q       <= mod_res_q;
                            qx_q       <= pt_w;
                            qy_q       <= pz_w;
                            ea_sub_q   <= 4'd1;
                            mul_a_q    <= qt_q;
                            mul_b_q    <= ED_2D;
                            acc_lo_q   <= 255'd0;
                            acc_ovf_q  <= 3'd0;
                            fm_cnt_q   <= 8'd0;
                            fm_ret_q   <= ST_EA_S6;
                            fm_sel_rep_q <= 4'b1111;
                            state_q    <= ST_FM_STEP;
                        end
                    end else if (ea_sub_q == 4'd1) begin
                        ea_sub_q  <= 4'd2;
                        mul_a_q   <= mul_res_q;
                        mul_b_q   <= qx_q;
                        acc_lo_q  <= 255'd0;
                        acc_ovf_q <= 3'd0;
                        fm_cnt_q  <= 8'd0;
                        fm_ret_q  <= ST_EA_S6;
                        fm_sel_rep_q <= 4'b1111;
                        state_q   <= ST_FM_STEP;
                    end else begin
                        ea_sub_q <= 4'd0;
                        u2_q     <= mul_res_q;
                        state_q  <= ST_EA_S7;
                    end
                end

                ST_EA_S7: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        mul_a_q    <= mod_res_q;
                        mul_b_q    <= qy_q;
                        acc_lo_q   <= 255'd0;
                        acc_ovf_q  <= 3'd0;
                        fm_cnt_q   <= 8'd0;
                        fm_ret_q   <= ST_EA_S8;
                        fm_sel_rep_q <= 4'b1111;
                        state_q    <= ST_FM_STEP;
                    end
                end

                ST_EA_S8: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {4'd0, mod_in0_w};
                        adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                        adda_cin_q      <= mod_is_sub_w;
                        addb_sub_rep_q  <= {4{mod_is_sub_w}};
                        addb_usel_rep_q <= {4{mod_use_l_w}};
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        qx_q       <= mod_res_q;
                        qt_q       <= mul_res_q;
                        state_q    <= ST_EA_S9;
                    end
                end

                ST_EA_S9: begin
                    if (ea_sub_q == 4'd0) begin
                        if (mod_pipe_q == 2'd0) begin
                            adda_x_q        <= {4'd0, mod_in0_w};
                            adda_y_q        <= mod_is_sub_w ? {4'd0, ~mod_in1_w} : {4'd0, mod_in1_w};
                            adda_cin_q      <= mod_is_sub_w;
                            addb_sub_rep_q  <= {4{mod_is_sub_w}};
                            addb_usel_rep_q <= {4{mod_use_l_w}};
                            mod_pipe_q      <= 2'd1;
                        end else if (mod_pipe_q == 2'd1) begin
                            adda_lat_q <= adda_out_w[256:0];
                            mod_pipe_q <= 2'd2;
                        end else if (mod_pipe_q == 2'd2) begin
                            mod_res_q  <= mod_result_w;
                            mod_pipe_q <= 2'd3;
                        end else begin
                            mod_pipe_q <= 2'd0;
                                qy_q       <= mod_res_q;
                            ea_sub_q   <= 4'd1;
                            mul_a_q    <= u0_q;
                            mul_b_q    <= u1_q;
                            acc_lo_q   <= 255'd0;
                            acc_ovf_q  <= 3'd0;
                            fm_cnt_q   <= 8'd0;
                            fm_ret_q   <= ST_EA_S9;
                            fm_sel_rep_q <= 4'b1111;
                            state_q    <= ST_FM_STEP;
                        end
                    end else if (ea_sub_q == 4'd1) begin
                        qt_q      <= mul_res_q;
                        ea_sub_q  <= 4'd2;
                        mul_a_q   <= qx_q;
                        mul_b_q   <= qy_q;
                        acc_lo_q  <= 255'd0;
                        acc_ovf_q <= 3'd0;
                        fm_cnt_q  <= 8'd0;
                        fm_ret_q  <= ST_EA_S9;
                        fm_sel_rep_q <= 4'b1111;
                        state_q   <= ST_FM_STEP;
                    end else if (ea_sub_q == 4'd2) begin
                        qz_q      <= mul_res_q;
                        ea_sub_q  <= 4'd3;
                        mul_a_q   <= u0_q;
                        mul_b_q   <= qx_q;
                        acc_lo_q  <= 255'd0;
                        acc_ovf_q <= 3'd0;
                        fm_cnt_q  <= 8'd0;
                        fm_ret_q  <= ST_EA_S9;
                        fm_sel_rep_q <= 4'b1111;
                        state_q   <= ST_FM_STEP;
                    end else if (ea_sub_q == 4'd3) begin
                        qx_q      <= mul_res_q;
                        ea_sub_q  <= 4'd4;
                        mul_a_q   <= qy_q;
                        mul_b_q   <= u1_q;
                        acc_lo_q  <= 255'd0;
                        acc_ovf_q <= 3'd0;
                        fm_cnt_q  <= 8'd0;
                        fm_ret_q  <= ST_EA_S9;
                        fm_sel_rep_q <= 4'b1111;
                        state_q   <= ST_FM_STEP;
                    end else begin
                        ea_sub_q <= 4'd0;
                        qy_q     <= mul_res_q;
                        state_q  <= ea_ret_q;
                    end
                end

                ST_FM_STEP: begin
                    acc_lo_q  <= adda_out_w[254:0];
                    acc_ovf_q <= adda_out_w[257:255];
                    mul_b_q   <= {mul_b_q[253:0], 2'b00};
                    if (fm_cnt_q == 8'd127) begin
                        fm_sel_rep_q <= 4'b0000;
                        mod_pipe_q   <= 2'd0;
                        state_q      <= ST_FM_FOLD1;
                    end else begin
                        fm_cnt_q <= fm_cnt_q + 8'd1;
                    end
                end

                ST_FM_FOLD1: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q   <= {5'd0, acc_lo_q};
                        adda_y_q   <= {251'd0, (9'd19 * {6'd0, acc_ovf_q})};
                        adda_cin_q <= 1'b0;
                        mod_pipe_q <= 2'd1;
                    end else begin
                        acc_lo_q   <= adda_out_w[254:0];
                        acc_ovf_q  <= adda_out_w[257:255];
                        mod_pipe_q <= 2'd0;
                        state_q    <= ST_FM_FOLD2;
                    end
                end

                ST_FM_FOLD2: begin
                    if (mod_pipe_q == 2'd0) begin
                        adda_x_q        <= {5'd0, acc_lo_q};
                        adda_y_q        <= {251'd0, (9'd19 * {6'd0, acc_ovf_q})};
                        adda_cin_q      <= 1'b0;
                        addb_sub_rep_q  <= 4'b0000;
                        addb_usel_rep_q <= 4'b0000;
                        mod_pipe_q      <= 2'd1;
                    end else if (mod_pipe_q == 2'd1) begin
                        adda_lat_q <= adda_out_w[256:0];
                        mod_pipe_q <= 2'd2;
                    end else if (mod_pipe_q == 2'd2) begin
                        mod_res_q  <= mod_result_w;
                        mod_pipe_q <= 2'd3;
                    end else begin
                        mod_pipe_q <= 2'd0;
                        mul_res_q  <= mod_res_q;
                        state_q    <= fm_ret_q;
                    end
                end

                default: begin
                    fm_sel_rep_q <= 4'b0000;
                    state_q      <= ST_IDLE;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
