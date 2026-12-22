// =============================================================================
// rtl/soc/qmk_boot_rom.sv
//
// QMK-SOVEREIGN-SOC-V1 — Synthesizable 16 KB Boot-ROM (`0x0000_1000`)
// Generated deterministically by `qmk_soc/riscv_bist_firmware.py` (`100 % MIT`):
//   - March-C- Memory BIST across Sanctuary SRAM + 4 Physical RAM Banks
//   - Write-Once Hardware BIST Seal (`0x4000_0014`) into `RAD-BANK-GUARD`
//   - `RV32M` + `RV32A` Self-Test & `UART0` (`0x1000_0000`) Status Banner
//   - Nonce-Permuted `STAGE6-BOOT-01` Cold-Boot `DIT-2` Calibration
//   - Linux Kernel Handover Hook (`0x8000_2000` `LINX` magic) + `Sv32` S-Mode Proof
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps

module qmk_boot_rom (
    input  wire         bus_valid_i,
    input  wire  [11:0] word_addr_i,
    output logic        bus_ready_o,
    output logic [31:0] bus_rdata_o
);

    assign bus_ready_o = bus_valid_i;

    always_comb begin
        if (!bus_valid_i) begin
            bus_rdata_o = 32'h0000_0013;
        end else begin
            case (word_addr_i)
                12'd0: bus_rdata_o = 32'h0840006F;
                12'd1: bus_rdata_o = 32'h000005B7;
                12'd2: bus_rdata_o = 32'h00052023;
                12'd3: bus_rdata_o = 32'h00052223;
                12'd4: bus_rdata_o = 32'h00052283;
                12'd5: bus_rdata_o = 32'h06029663;
                12'd6: bus_rdata_o = 32'h00452283;
                12'd7: bus_rdata_o = 32'h06029263;
                12'd8: bus_rdata_o = 32'hAAAA5337;
                12'd9: bus_rdata_o = 32'h55530313;
                12'd10: bus_rdata_o = 32'h00652023;
                12'd11: bus_rdata_o = 32'h00652223;
                12'd12: bus_rdata_o = 32'h00052283;
                12'd13: bus_rdata_o = 32'h04629663;
                12'd14: bus_rdata_o = 32'h00452283;
                12'd15: bus_rdata_o = 32'h04629263;
                12'd16: bus_rdata_o = 32'h5555B3B7;
                12'd17: bus_rdata_o = 32'hAAA38393;
                12'd18: bus_rdata_o = 32'h00752023;
                12'd19: bus_rdata_o = 32'h00752223;
                12'd20: bus_rdata_o = 32'h00052283;
                12'd21: bus_rdata_o = 32'h02729663;
                12'd22: bus_rdata_o = 32'h00452283;
                12'd23: bus_rdata_o = 32'h02729263;
                12'd24: bus_rdata_o = 32'h00052023;
                12'd25: bus_rdata_o = 32'h00052223;
                12'd26: bus_rdata_o = 32'h00052283;
                12'd27: bus_rdata_o = 32'h00029A63;
                12'd28: bus_rdata_o = 32'h00452283;
                12'd29: bus_rdata_o = 32'h00029663;
                12'd30: bus_rdata_o = 32'h000005B7;
                12'd31: bus_rdata_o = 32'h00158593;
                12'd32: bus_rdata_o = 32'h00008067;
                12'd33: bus_rdata_o = 32'h00000937;
                12'd34: bus_rdata_o = 32'h20000537;
                12'd35: bus_rdata_o = 32'hF79FF0EF;
                12'd36: bus_rdata_o = 32'h02058863;
                12'd37: bus_rdata_o = 32'h000009B7;
                12'd38: bus_rdata_o = 32'h00000A37;
                12'd39: bus_rdata_o = 32'h004A0A13;
                12'd40: bus_rdata_o = 32'h800002B7;
                12'd41: bus_rdata_o = 32'h01899313;
                12'd42: bus_rdata_o = 32'h00628533;
                12'd43: bus_rdata_o = 32'hF59FF0EF;
                12'd44: bus_rdata_o = 32'h01359333;
                12'd45: bus_rdata_o = 32'h00696933;
                12'd46: bus_rdata_o = 32'h00198993;
                12'd47: bus_rdata_o = 32'hFF49C2E3;
                12'd48: bus_rdata_o = 32'h40000AB7;
                12'd49: bus_rdata_o = 32'h01096293;
                12'd50: bus_rdata_o = 32'h005AAA23;
                12'd51: bus_rdata_o = 32'h10000B37;
                12'd52: bus_rdata_o = 32'h000002B7;
                12'd53: bus_rdata_o = 32'h04228293;
                12'd54: bus_rdata_o = 32'h005B2023;
                12'd55: bus_rdata_o = 32'h000002B7;
                12'd56: bus_rdata_o = 32'h04928293;
                12'd57: bus_rdata_o = 32'h005B2023;
                12'd58: bus_rdata_o = 32'h000002B7;
                12'd59: bus_rdata_o = 32'h05328293;
                12'd60: bus_rdata_o = 32'h005B2023;
                12'd61: bus_rdata_o = 32'h000002B7;
                12'd62: bus_rdata_o = 32'h05428293;
                12'd63: bus_rdata_o = 32'h005B2023;
                12'd64: bus_rdata_o = 32'h000002B7;
                12'd65: bus_rdata_o = 32'h03A28293;
                12'd66: bus_rdata_o = 32'h005B2023;
                12'd67: bus_rdata_o = 32'h00000337;
                12'd68: bus_rdata_o = 32'h00A30313;
                12'd69: bus_rdata_o = 32'h00694663;
                12'd70: bus_rdata_o = 32'h03790293;
                12'd71: bus_rdata_o = 32'h0080006F;
                12'd72: bus_rdata_o = 32'h03090293;
                12'd73: bus_rdata_o = 32'h005B2023;
                12'd74: bus_rdata_o = 32'h000002B7;
                12'd75: bus_rdata_o = 32'h00A28293;
                12'd76: bus_rdata_o = 32'h005B2023;
                12'd77: bus_rdata_o = 32'h26090263;
                12'd78: bus_rdata_o = 32'h000002B7;
                12'd79: bus_rdata_o = 32'h00728293;
                12'd80: bus_rdata_o = 32'h00000337;
                12'd81: bus_rdata_o = 32'h00630313;
                12'd82: bus_rdata_o = 32'h026283B3;
                12'd83: bus_rdata_o = 32'h00000337;
                12'd84: bus_rdata_o = 32'h00230313;
                12'd85: bus_rdata_o = 32'h0263C3B3;
                12'd86: bus_rdata_o = 32'h80000537;
                12'd87: bus_rdata_o = 32'h02050513;
                12'd88: bus_rdata_o = 32'h00752023;
                12'd89: bus_rdata_o = 32'h100522AF;
                12'd90: bus_rdata_o = 32'h01528293;
                12'd91: bus_rdata_o = 32'h1855232F;
                12'd92: bus_rdata_o = 32'h000002B7;
                12'd93: bus_rdata_o = 32'h00828293;
                12'd94: bus_rdata_o = 32'h0055232F;
                12'd95: bus_rdata_o = 32'h40001BB7;
                12'd96: bus_rdata_o = 32'h000009B7;
                12'd97: bus_rdata_o = 32'h00000A37;
                12'd98: bus_rdata_o = 32'h004A0A13;
                12'd99: bus_rdata_o = 32'h000BA283;
                12'd100: bus_rdata_o = 32'h0042D293;
                12'd101: bus_rdata_o = 32'h0012F293;
                12'd102: bus_rdata_o = 32'h00129293;
                12'd103: bus_rdata_o = 32'h7E000337;
                12'd104: bus_rdata_o = 32'h00130313;
                12'd105: bus_rdata_o = 32'h00536333;
                12'd106: bus_rdata_o = 32'h006BA023;
                12'd107: bus_rdata_o = 32'h00198993;
                12'd108: bus_rdata_o = 32'hFD49CEE3;
                12'd109: bus_rdata_o = 32'h80002537;
                12'd110: bus_rdata_o = 32'h00052283;
                12'd111: bus_rdata_o = 32'h4C495337;
                12'd112: bus_rdata_o = 32'hE5830313;
                12'd113: bus_rdata_o = 32'h00629E63;
                12'd114: bus_rdata_o = 32'h00000537;
                12'd115: bus_rdata_o = 32'h800025B7;
                12'd116: bus_rdata_o = 32'h80058593;
                12'd117: bus_rdata_o = 32'h800022B7;
                12'd118: bus_rdata_o = 32'h00428293;
                12'd119: bus_rdata_o = 32'h00028067;
                12'd120: bus_rdata_o = 32'h80001C37;
                12'd121: bus_rdata_o = 32'h000002B7;
                12'd122: bus_rdata_o = 32'h0EF28293;
                12'd123: bus_rdata_o = 32'h80001337;
                12'd124: bus_rdata_o = 32'h00532023;
                12'd125: bus_rdata_o = 32'h040002B7;
                12'd126: bus_rdata_o = 32'h0EF28293;
                12'd127: bus_rdata_o = 32'h80001337;
                12'd128: bus_rdata_o = 32'h10030313;
                12'd129: bus_rdata_o = 32'h00532023;
                12'd130: bus_rdata_o = 32'h080002B7;
                12'd131: bus_rdata_o = 32'h0EF28293;
                12'd132: bus_rdata_o = 32'h80001337;
                12'd133: bus_rdata_o = 32'h20030313;
                12'd134: bus_rdata_o = 32'h00532023;
                12'd135: bus_rdata_o = 32'h100002B7;
                12'd136: bus_rdata_o = 32'h0EF28293;
                12'd137: bus_rdata_o = 32'h80001337;
                12'd138: bus_rdata_o = 32'h40030313;
                12'd139: bus_rdata_o = 32'h00532023;
                12'd140: bus_rdata_o = 32'h200002B7;
                12'd141: bus_rdata_o = 32'h0EF28293;
                12'd142: bus_rdata_o = 32'h80002337;
                12'd143: bus_rdata_o = 32'h80030313;
                12'd144: bus_rdata_o = 32'h00532023;
                12'd145: bus_rdata_o = 32'h200002B7;
                12'd146: bus_rdata_o = 32'h0EF28293;
                12'd147: bus_rdata_o = 32'h80002337;
                12'd148: bus_rdata_o = 32'hC0030313;
                12'd149: bus_rdata_o = 32'h00532023;
                12'd150: bus_rdata_o = 32'h800802B7;
                12'd151: bus_rdata_o = 32'h00128293;
                12'd152: bus_rdata_o = 32'h18029073;
                12'd153: bus_rdata_o = 32'h12000073;
                12'd154: bus_rdata_o = 32'h000012B7;
                12'd155: bus_rdata_o = 32'h80028293;
                12'd156: bus_rdata_o = 32'h30029073;
                12'd157: bus_rdata_o = 32'h000012B7;
                12'd158: bus_rdata_o = 32'h28428293;
                12'd159: bus_rdata_o = 32'h34129073;
                12'd160: bus_rdata_o = 32'h30200073;
                12'd161: bus_rdata_o = 32'hCAFEF2B7;
                12'd162: bus_rdata_o = 32'h00D28293;
                12'd163: bus_rdata_o = 32'hC0000337;
                12'd164: bus_rdata_o = 32'h04030313;
                12'd165: bus_rdata_o = 32'h00532023;
                12'd166: bus_rdata_o = 32'h20000337;
                12'd167: bus_rdata_o = 32'h01030313;
                12'd168: bus_rdata_o = 32'hFFFFE2B7;
                12'd169: bus_rdata_o = 32'h00532023;
                12'd170: bus_rdata_o = 32'h000002B7;
                12'd171: bus_rdata_o = 32'h00328293;
                12'd172: bus_rdata_o = 32'h005BA223;
                12'd173: bus_rdata_o = 32'h7F0002B7;
                12'd174: bus_rdata_o = 32'h005BA623;
                12'd175: bus_rdata_o = 32'h000BA223;
                12'd176: bus_rdata_o = 32'h001012B7;
                12'd177: bus_rdata_o = 32'h80028293;
                12'd178: bus_rdata_o = 32'h005BA423;
                12'd179: bus_rdata_o = 32'h000BA623;
                12'd180: bus_rdata_o = 32'h40003CB7;
                12'd181: bus_rdata_o = 32'h51C0A2B7;
                12'd182: bus_rdata_o = 32'h11028293;
                12'd183: bus_rdata_o = 32'h025CA023;
                12'd184: bus_rdata_o = 32'h000002B7;
                12'd185: bus_rdata_o = 32'h00128293;
                12'd186: bus_rdata_o = 32'h005BA223;
                12'd187: bus_rdata_o = 32'h000BA623;
                12'd188: bus_rdata_o = 32'h000BA223;
                12'd189: bus_rdata_o = 32'h40002D37;
                12'd190: bus_rdata_o = 32'h004002B7;
                12'd191: bus_rdata_o = 32'h04028293;
                12'd192: bus_rdata_o = 32'h005D2023;
                12'd193: bus_rdata_o = 32'h005D2223;
                12'd194: bus_rdata_o = 32'h000182B7;
                12'd195: bus_rdata_o = 32'hC0028293;
                12'd196: bus_rdata_o = 32'h005D2423;
                12'd197: bus_rdata_o = 32'h025802B7;
                12'd198: bus_rdata_o = 32'h19028293;
                12'd199: bus_rdata_o = 32'h005D2623;
                12'd200: bus_rdata_o = 32'h000002B7;
                12'd201: bus_rdata_o = 32'h54628293;
                12'd202: bus_rdata_o = 32'h005D2823;
                12'd203: bus_rdata_o = 32'h000002B7;
                12'd204: bus_rdata_o = 32'h00128293;
                12'd205: bus_rdata_o = 32'h005CA023;
                12'd206: bus_rdata_o = 32'h51C0A2B7;
                12'd207: bus_rdata_o = 32'h11028293;
                12'd208: bus_rdata_o = 32'h025CA023;
                12'd209: bus_rdata_o = 32'h000002B7;
                12'd210: bus_rdata_o = 32'h05328293;
                12'd211: bus_rdata_o = 32'h005B2023;
                12'd212: bus_rdata_o = 32'h000002B7;
                12'd213: bus_rdata_o = 32'h04F28293;
                12'd214: bus_rdata_o = 32'h005B2023;
                12'd215: bus_rdata_o = 32'h000002B7;
                12'd216: bus_rdata_o = 32'h04328293;
                12'd217: bus_rdata_o = 32'h005B2023;
                12'd218: bus_rdata_o = 32'h000002B7;
                12'd219: bus_rdata_o = 32'h03A28293;
                12'd220: bus_rdata_o = 32'h005B2023;
                12'd221: bus_rdata_o = 32'h000002B7;
                12'd222: bus_rdata_o = 32'h04F28293;
                12'd223: bus_rdata_o = 32'h005B2023;
                12'd224: bus_rdata_o = 32'h000002B7;
                12'd225: bus_rdata_o = 32'h04B28293;
                12'd226: bus_rdata_o = 32'h005B2023;
                12'd227: bus_rdata_o = 32'h000002B7;
                12'd228: bus_rdata_o = 32'h00A28293;
                12'd229: bus_rdata_o = 32'h005B2023;
                12'd230: bus_rdata_o = 32'h10500073;
                12'd231: bus_rdata_o = 32'hFFDFF06F;
                default: bus_rdata_o = 32'h0000_0013;
            endcase
        end
    end

endmodule

`default_nettype wire
