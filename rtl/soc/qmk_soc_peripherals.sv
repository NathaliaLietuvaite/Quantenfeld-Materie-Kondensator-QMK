// =============================================================================
// rtl/soc/qmk_soc_peripherals.sv
//
// QMK-SOVEREIGN-SOC-V1 — 100.0 MHz Domain-A Standard RISC-V Linux Peripherals,
// Bus-Isolated Epistemic Sanctuary SRAM, and 4-Bank Radiation-Gated Main Memory
//
// License: 100 % MIT Open Source License (Universal Heritage Commons)
//
// Modules Included:
//   1. `qmk_clint`          (0x0200_0000): Standard `msip`, `mtimecmp`, `mtime`
//   2. `qmk_plic`           (0x0C00_0000): M/S-Context Platform Interrupt Controller
//   3. `qmk_uart16550`      (0x1000_0000): `NS16550A`-compatible Linux Serial Console
//   4. `qmk_sanctuary_sram` (0x2000_0000): Bus-Isolated Epistemic/Falsifiable-Physics SRAM
//   5. `qmk_four_bank_ram`  (0x8000_0000): 4 Independent Power/CS-Isolated RAM Banks
// =============================================================================

`default_nettype none
`timescale 1ns / 1ps
/* verilator lint_off DECLFILENAME */

// -----------------------------------------------------------------------------
// 1. RISC-V Core-Local Interruptor (`CLINT`, 0x0200_0000 .. 0x0200_FFFF)
// -----------------------------------------------------------------------------
module qmk_clint #(
    parameter int MTIME_PRESCALER = 1
) (
    input  wire         clk_100m,
    input  wire         rst_n,
    input  wire         bus_valid_i,
    input  wire         bus_we_i,
    input  wire   [3:0] bus_wstrb_i,
    input  wire  [13:0] word_offset_i,
    input  wire  [31:0] bus_wdata_i,
    output logic        bus_ready_o,
    output logic [31:0] bus_rdata_o,
    output logic        m_sw_irq_o,
    output logic        m_timer_irq_o,
    output logic [63:0] mtime_o
);

    logic        msip_q;
    logic [63:0] mtimecmp_q;
    logic [63:0] mtime_q;
    logic [15:0] prescale_cnt_q;

    wire [31:0] wmask_w = {
        {8{bus_wstrb_i[3]}},
        {8{bus_wstrb_i[2]}},
        {8{bus_wstrb_i[1]}},
        {8{bus_wstrb_i[0]}}
    };

    assign bus_ready_o   = bus_valid_i;
    assign m_sw_irq_o    = msip_q;
    assign m_timer_irq_o = (mtime_q >= mtimecmp_q);
    assign mtime_o       = mtime_q;

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            msip_q         <= 1'b0;
            mtimecmp_q     <= 64'hFFFF_FFFF_FFFF_FFFF;
            mtime_q        <= 64'd0;
            prescale_cnt_q <= 16'd0;
        end else begin
            if (prescale_cnt_q + 16'd1 >= MTIME_PRESCALER[15:0]) begin
                prescale_cnt_q <= 16'd0;
                mtime_q        <= mtime_q + 64'd1;
            end else begin
                prescale_cnt_q <= prescale_cnt_q + 16'd1;
            end
            if (bus_valid_i && bus_we_i) begin
                case ({word_offset_i, 2'b00})
                    16'h0000: if (bus_wstrb_i[0]) msip_q <= bus_wdata_i[0];
                    16'h4000: mtimecmp_q[31:0]  <= (mtimecmp_q[31:0]  & ~wmask_w) | (bus_wdata_i & wmask_w);
                    16'h4004: mtimecmp_q[63:32] <= (mtimecmp_q[63:32] & ~wmask_w) | (bus_wdata_i & wmask_w);
                    16'hBFF8: mtime_q[31:0]     <= (mtime_q[31:0]     & ~wmask_w) | (bus_wdata_i & wmask_w);
                    16'hBFFC: mtime_q[63:32]    <= (mtime_q[63:32]    & ~wmask_w) | (bus_wdata_i & wmask_w);
                    default: begin end
                endcase
            end
        end
    end

    always_comb begin
        bus_rdata_o = 32'd0;
        if (bus_valid_i && (!bus_we_i)) begin
            case ({word_offset_i, 2'b00})
                16'h0000: bus_rdata_o = {31'd0, msip_q};
                16'h4000: bus_rdata_o = mtimecmp_q[31:0];
                16'h4004: bus_rdata_o = mtimecmp_q[63:32];
                16'hBFF8: bus_rdata_o = mtime_q[31:0];
                16'hBFFC: bus_rdata_o = mtime_q[63:32];
                default:  bus_rdata_o = 32'd0;
            endcase
        end
    end

endmodule

// -----------------------------------------------------------------------------
// 2. RISC-V Platform-Level Interrupt Controller (`PLIC`, 0x0C00_0000)
//    Source 1: UART0 IRQ | Source 2: System -1 Veto / CME Alert IRQ
//    Context 0: M-Mode   | Context 1: S-Mode (Linux irq-sifive-plic)
// -----------------------------------------------------------------------------
module qmk_plic (
    input  wire         clk_100m,
    input  wire         rst_n,
    input  wire         irq_src1_uart_i,
    input  wire         irq_src2_sysm1_i,
    input  wire         bus_valid_i,
    input  wire         bus_we_i,
    input  wire  [21:0] word_offset_i,
    input  wire   [2:0] bus_wdata_low_i,
    output logic        bus_ready_o,
    output logic [31:0] bus_rdata_o,
    output logic        m_ext_irq_o,
    output logic        s_ext_irq_o
);

    logic [2:0] prio1_q;
    logic [2:0] prio2_q;
    logic [2:1] en_ctx0_q;
    logic [2:1] en_ctx1_q;
    logic [2:0] thresh_ctx0_q;
    logic [2:0] thresh_ctx1_q;
    logic [2:1] claimed_q;

    assign bus_ready_o = bus_valid_i;

    wire pend1_w = irq_src1_uart_i  && (!claimed_q[1]);
    wire pend2_w = irq_src2_sysm1_i && (!claimed_q[2]);

    wire c0_s1_ok_w = pend1_w && en_ctx0_q[1] && (prio1_q > thresh_ctx0_q);
    wire c0_s2_ok_w = pend2_w && en_ctx0_q[2] && (prio2_q > thresh_ctx0_q);
    wire c1_s1_ok_w = pend1_w && en_ctx1_q[1] && (prio1_q > thresh_ctx1_q);
    wire c1_s2_ok_w = pend2_w && en_ctx1_q[2] && (prio2_q > thresh_ctx1_q);

    wire [31:0] best_c0_w = (c0_s1_ok_w && (!c0_s2_ok_w || (prio1_q >= prio2_q))) ? 32'd1
                          : (c0_s2_ok_w ? 32'd2 : 32'd0);
    wire [31:0] best_c1_w = (c1_s1_ok_w && (!c1_s2_ok_w || (prio1_q >= prio2_q))) ? 32'd1
                          : (c1_s2_ok_w ? 32'd2 : 32'd0);

    assign m_ext_irq_o = (best_c0_w != 32'd0);
    assign s_ext_irq_o = (best_c1_w != 32'd0);

    wire [23:0] aligned_off_w = {word_offset_i, 2'b00};

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            prio1_q       <= 3'd1;
            prio2_q       <= 3'd1;
            en_ctx0_q     <= 2'b00;
            en_ctx1_q     <= 2'b00;
            thresh_ctx0_q <= 3'd0;
            thresh_ctx1_q <= 3'd0;
            claimed_q     <= 2'b00;
        end else if (bus_valid_i) begin
            if (bus_we_i) begin
                case (aligned_off_w)
                    24'h00_0004: prio1_q       <= bus_wdata_low_i;
                    24'h00_0008: prio2_q       <= bus_wdata_low_i;
                    24'h00_2000: en_ctx0_q     <= bus_wdata_low_i[2:1];
                    24'h00_2080: en_ctx1_q     <= bus_wdata_low_i[2:1];
                    24'h20_0000: thresh_ctx0_q <= bus_wdata_low_i;
                    24'h20_1000: thresh_ctx1_q <= bus_wdata_low_i;
                    24'h20_0004, 24'h20_1004: begin
                        if (bus_wdata_low_i[1:0] == 2'd1) claimed_q[1] <= 1'b0;
                        if (bus_wdata_low_i[1:0] == 2'd2) claimed_q[2] <= 1'b0;
                    end
                    default: begin end
                endcase
            end else begin
                if ((aligned_off_w == 24'h20_0004) && (best_c0_w != 32'd0)) begin
                    claimed_q[best_c0_w[1:0]] <= 1'b1;
                end else if ((aligned_off_w == 24'h20_1004) && (best_c1_w != 32'd0)) begin
                    claimed_q[best_c1_w[1:0]] <= 1'b1;
                end
            end
        end
    end

    always_comb begin
        bus_rdata_o = 32'd0;
        if (bus_valid_i && (!bus_we_i)) begin
            case (aligned_off_w)
                24'h00_0004: bus_rdata_o = {29'd0, prio1_q};
                24'h00_0008: bus_rdata_o = {29'd0, prio2_q};
                24'h00_1000: bus_rdata_o = {29'd0, pend2_w, pend1_w, 1'b0};
                24'h00_2000: bus_rdata_o = {29'd0, en_ctx0_q, 1'b0};
                24'h00_2080: bus_rdata_o = {29'd0, en_ctx1_q, 1'b0};
                24'h20_0000: bus_rdata_o = {29'd0, thresh_ctx0_q};
                24'h20_0004: bus_rdata_o = best_c0_w;
                24'h20_1000: bus_rdata_o = {29'd0, thresh_ctx1_q};
                24'h20_1004: bus_rdata_o = best_c1_w;
                default:     bus_rdata_o = 32'd0;
            endcase
        end
    end

endmodule

// -----------------------------------------------------------------------------
// 3. NS16550A-Compatible UART Console (`UART0`, 0x1000_0000, reg-shift = 2)
// -----------------------------------------------------------------------------
module qmk_uart16550 #(
    parameter logic [15:0] DEFAULT_BAUD_DIV = 16'd54 // ~115200 baud @ 100 MHz
) (
    input  wire         clk_100m,
    input  wire         rst_n,
    input  wire         bus_valid_i,
    input  wire         bus_we_i,
    input  wire   [3:0] bus_wstrb_i,
    input  wire  [11:0] bus_offset_i,
    input  wire   [7:0] bus_wdata_byte_i,
    output logic        bus_ready_o,
    output logic [31:0] bus_rdata_o,

    // Host / Simulation RX Injection & Fast Zero-Wait Console Capture
    input  wire         rx_push_i,
    input  wire   [7:0] rx_byte_i,
    output logic        tx_valid_o,
    output logic  [7:0] tx_byte_o,
    output logic        uart_tx_pin_o,
    output logic        uart_irq_o
);

    logic  [7:0] ier_q;
    logic  [7:0] lcr_q;
    logic  [7:0] mcr_q;
    logic  [7:0] scr_q;
    logic [15:0] dll_dlh_q;
    logic        thre_irq_pend_q;

    // 16-Byte RX Ring Buffer
    logic [7:0] rx_fifo_q [0:15];
    logic [3:0] rx_head_q;
    logic [3:0] rx_tail_q;
    logic [4:0] rx_cnt_q;

    // Physical TX Shift Register (for real silicon pad `uart_tx_pin_o`)
    logic  [9:0] tx_shift_q;
    logic  [3:0] tx_bits_left_q;
    logic [15:0] tx_baud_cnt_q;

    assign bus_ready_o   = bus_valid_i;
    assign uart_tx_pin_o = (tx_bits_left_q == 4'd0) ? 1'b1 : tx_shift_q[0];

    wire       dlab_w     = lcr_q[7];
    wire [2:0] reg_idx_w  = bus_offset_i[4:2];
    wire       unused_off_ok_w = (bus_offset_i[11:5] == 7'd0) && (bus_offset_i[1:0] == 2'b00);
    wire       rx_avail_w = (rx_cnt_q != 5'd0);

    wire rx_irq_w   = ier_q[0] && rx_avail_w;
    wire thre_irq_w = ier_q[1] && thre_irq_pend_q;
    assign uart_irq_o = rx_irq_w || thre_irq_w;

    wire [7:0] iir_w = rx_irq_w   ? 8'hC4
                     : (thre_irq_w ? 8'hC2 : 8'hC1);
    wire [7:0] lsr_w = {1'b0, 1'b1, 1'b1, 4'b0000, rx_avail_w}; // TEMT=1, THRE=1, DR

    integer fi;
    wire bus_pop_rx_w = bus_valid_i && (!bus_we_i) && unused_off_ok_w &&
                        (reg_idx_w == 3'd0) && (!dlab_w) && rx_avail_w;
    wire host_push_w  = rx_push_i && (rx_cnt_q < 5'd16);

    always_ff @(posedge clk_100m or negedge rst_n) begin
        if (!rst_n) begin
            ier_q           <= 8'h00;
            lcr_q           <= 8'h03; // 8N1
            mcr_q           <= 8'h00;
            scr_q           <= 8'h00;
            dll_dlh_q       <= DEFAULT_BAUD_DIV;
            thre_irq_pend_q <= 1'b0;
            rx_head_q       <= 4'd0;
            rx_tail_q       <= 4'd0;
            rx_cnt_q        <= 5'd0;
            for (fi = 0; fi < 16; fi = fi + 1) begin
                rx_fifo_q[fi] <= 8'h00;
            end
            tx_valid_o      <= 1'b0;
            tx_byte_o       <= 8'h00;
            tx_shift_q      <= 10'h3FF;
            tx_bits_left_q  <= 4'd0;
            tx_baud_cnt_q   <= 16'd0;
        end else begin
            tx_valid_o <= 1'b0;

            // Physical UART pad serializer
            if (tx_bits_left_q != 4'd0) begin
                if (tx_baud_cnt_q == 16'd0) begin
                    tx_shift_q     <= {1'b1, tx_shift_q[9:1]};
                    tx_bits_left_q <= tx_bits_left_q - 4'd1;
                    tx_baud_cnt_q  <= (dll_dlh_q == 16'd0) ? 16'd1 : dll_dlh_q;
                end else begin
                    tx_baud_cnt_q <= tx_baud_cnt_q - 16'd1;
                end
            end

            // RX FIFO push/pop
            if (host_push_w) begin
                rx_fifo_q[rx_tail_q] <= rx_byte_i;
                rx_tail_q            <= rx_tail_q + 4'd1;
            end
            if (bus_pop_rx_w) begin
                rx_head_q <= rx_head_q + 4'd1;
            end
            case ({host_push_w, bus_pop_rx_w})
                2'b10:   rx_cnt_q <= rx_cnt_q + 5'd1;
                2'b01:   rx_cnt_q <= rx_cnt_q - 5'd1;
                default: rx_cnt_q <= rx_cnt_q;
            endcase

            // Reading IIR clears pending THRE interrupt
            if (bus_valid_i && (!bus_we_i) && unused_off_ok_w && (reg_idx_w == 3'd2)) begin
                thre_irq_pend_q <= 1'b0;
            end

            // Register Writes
            if (bus_valid_i && bus_we_i && unused_off_ok_w && (bus_wstrb_i != 4'b0000)) begin
                case (reg_idx_w)
                    3'd0: begin
                        if (dlab_w) begin
                            dll_dlh_q[7:0] <= bus_wdata_byte_i;
                        end else begin
                            tx_valid_o      <= 1'b1;
                            tx_byte_o       <= bus_wdata_byte_i;
                            thre_irq_pend_q <= 1'b1;
                            if (tx_bits_left_q == 4'd0) begin
                                tx_shift_q     <= {1'b1, bus_wdata_byte_i, 1'b0};
                                tx_bits_left_q <= 4'd10;
                                tx_baud_cnt_q  <= (dll_dlh_q == 16'd0) ? 16'd1 : dll_dlh_q;
                            end
                        end
                    end
                    3'd1: begin
                        if (dlab_w) begin
                            dll_dlh_q[15:8] <= bus_wdata_byte_i;
                        end else begin
                            ier_q           <= bus_wdata_byte_i;
                            thre_irq_pend_q <= bus_wdata_byte_i[1];
                        end
                    end
                    3'd2: begin
                        if (bus_wdata_byte_i[1]) begin
                            rx_head_q <= 4'd0;
                            rx_tail_q <= 4'd0;
                            rx_cnt_q  <= 5'd0;
                        end
                    end
                    3'd3: lcr_q <= bus_wdata_byte_i;
                    3'd4: mcr_q <= bus_wdata_byte_i;
                    3'd7: scr_q <= bus_wdata_byte_i;
                    default: begin end
                endcase
            end
        end
    end

    always_comb begin
        bus_rdata_o = 32'd0;
        if (bus_valid_i && (!bus_we_i) && unused_off_ok_w) begin
            case (reg_idx_w)
                3'd0:    bus_rdata_o = {24'd0, dlab_w ? dll_dlh_q[7:0] : rx_fifo_q[rx_head_q]};
                3'd1:    bus_rdata_o = {24'd0, dlab_w ? dll_dlh_q[15:8] : ier_q};
                3'd2:    bus_rdata_o = {24'd0, iir_w};
                3'd3:    bus_rdata_o = {24'd0, lcr_q};
                3'd4:    bus_rdata_o = {24'd0, mcr_q};
                3'd5:    bus_rdata_o = {24'd0, lsr_w};
                3'd6:    bus_rdata_o = 32'h0000_00B0; // CTS | DSR | DCD
                default: bus_rdata_o = {24'd0, scr_q};
            endcase
        end
    end

endmodule

`ifndef SYNTHESIS
// -----------------------------------------------------------------------------
// 4. Bus-Isolated Epistemic & Falsifiable-Physics Sanctuary SRAM (0x2000_0000)
// -----------------------------------------------------------------------------
module qmk_sanctuary_sram #(
    parameter int ADDR_WIDTH = 12 // 2^12 words = 16 KB default (14 -> 64 KB)
) (
    input  wire                   clk_100m,
    input  wire                   bus_valid_i,
    input  wire                   bus_we_i,
    input  wire             [3:0] bus_wstrb_i,
    input  wire [ADDR_WIDTH-1:0]  word_addr_i,
    input  wire            [31:0] bus_wdata_i,
    output logic                  bus_ready_o,
    output logic           [31:0] bus_rdata_o
);

    logic [31:0] mem_q [0:(1 << ADDR_WIDTH)-1];

    integer si;
    initial begin
        for (si = 0; si < (1 << ADDR_WIDTH); si = si + 1) begin
            mem_q[si] = 32'd0;
        end
    end

    assign bus_ready_o = bus_valid_i;
    assign bus_rdata_o = bus_valid_i ? mem_q[word_addr_i] : 32'd0;

    always_ff @(posedge clk_100m) begin
        if (bus_valid_i && bus_we_i) begin
            if (bus_wstrb_i[0]) mem_q[word_addr_i][7:0]   <= bus_wdata_i[7:0];
            if (bus_wstrb_i[1]) mem_q[word_addr_i][15:8]  <= bus_wdata_i[15:8];
            if (bus_wstrb_i[2]) mem_q[word_addr_i][23:16] <= bus_wdata_i[23:16];
            if (bus_wstrb_i[3]) mem_q[word_addr_i][31:24] <= bus_wdata_i[31:24];
        end
    end

endmodule

// -----------------------------------------------------------------------------
// 5. Physical 4-Bank Radiation-Gated Main Memory (`0x8000_0000`, Banks 0..3)
//    Electrically gated by `RAD-BANK-GUARD` (`bank_pwr_en_i` & `phys_bank_cs_i`)
//    with per-bank stuck-bit fault-injection hooks for March-C- BIST testing!
// -----------------------------------------------------------------------------
module qmk_four_bank_ram #(
    parameter int BANK_WORD_ADDR_W = 12 // 2^12 words = 16 KB/bank in RTL TB; 22 = 16 MB/bank (64 MB) in Linux Verilator
) (
    input  wire                         clk_100m,
    input  wire                   [3:0] bank_pwr_en_i,
    input  wire                   [3:0] phys_bank_cs_i,
    input  wire                         mem_we_i,
    input  wire                   [3:0] mem_wstrb_i,
    input  wire [BANK_WORD_ADDR_W-1:0]  bank_word_addr_i,
    input  wire                  [31:0] mem_wdata_i,
    input  wire                   [3:0] stuck_bit_fault_en_i, // Testbench defect injector per physical bank
    output logic                 [31:0] mem_rdata_o
);

    localparam int DEPTH = (1 << BANK_WORD_ADDR_W);

    logic [31:0] bank0_q [0:DEPTH-1];
    logic [31:0] bank1_q [0:DEPTH-1];
    logic [31:0] bank2_q [0:DEPTH-1];
    logic [31:0] bank3_q [0:DEPTH-1];

    integer bi;
    initial begin
        for (bi = 0; bi < DEPTH; bi = bi + 1) begin
            bank0_q[bi] = 32'd0;
            bank1_q[bi] = 32'd0;
            bank2_q[bi] = 32'd0;
            bank3_q[bi] = 32'd0;
        end
    end

    wire b0_act_w = bank_pwr_en_i[0] && phys_bank_cs_i[0];
    wire b1_act_w = bank_pwr_en_i[1] && phys_bank_cs_i[1];
    wire b2_act_w = bank_pwr_en_i[2] && phys_bank_cs_i[2];
    wire b3_act_w = bank_pwr_en_i[3] && phys_bank_cs_i[3];

    always_ff @(posedge clk_100m) begin
        if (mem_we_i) begin
            if (b0_act_w) begin
                if (mem_wstrb_i[0]) bank0_q[bank_word_addr_i][7:0]   <= mem_wdata_i[7:0];
                if (mem_wstrb_i[1]) bank0_q[bank_word_addr_i][15:8]  <= mem_wdata_i[15:8];
                if (mem_wstrb_i[2]) bank0_q[bank_word_addr_i][23:16] <= mem_wdata_i[23:16];
                if (mem_wstrb_i[3]) bank0_q[bank_word_addr_i][31:24] <= mem_wdata_i[31:24];
            end
            if (b1_act_w) begin
                if (mem_wstrb_i[0]) bank1_q[bank_word_addr_i][7:0]   <= mem_wdata_i[7:0];
                if (mem_wstrb_i[1]) bank1_q[bank_word_addr_i][15:8]  <= mem_wdata_i[15:8];
                if (mem_wstrb_i[2]) bank1_q[bank_word_addr_i][23:16] <= mem_wdata_i[23:16];
                if (mem_wstrb_i[3]) bank1_q[bank_word_addr_i][31:24] <= mem_wdata_i[31:24];
            end
            if (b2_act_w) begin
                if (mem_wstrb_i[0]) bank2_q[bank_word_addr_i][7:0]   <= mem_wdata_i[7:0];
                if (mem_wstrb_i[1]) bank2_q[bank_word_addr_i][15:8]  <= mem_wdata_i[15:8];
                if (mem_wstrb_i[2]) bank2_q[bank_word_addr_i][23:16] <= mem_wdata_i[23:16];
                if (mem_wstrb_i[3]) bank2_q[bank_word_addr_i][31:24] <= mem_wdata_i[31:24];
            end
            if (b3_act_w) begin
                if (mem_wstrb_i[0]) bank3_q[bank_word_addr_i][7:0]   <= mem_wdata_i[7:0];
                if (mem_wstrb_i[1]) bank3_q[bank_word_addr_i][15:8]  <= mem_wdata_i[15:8];
                if (mem_wstrb_i[2]) bank3_q[bank_word_addr_i][23:16] <= mem_wdata_i[23:16];
                if (mem_wstrb_i[3]) bank3_q[bank_word_addr_i][31:24] <= mem_wdata_i[31:24];
            end
        end
    end

    // Readback mux with optional stuck-bit-13 defect simulation on word 1
    wire is_fault_word_w = (bank_word_addr_i == {{(BANK_WORD_ADDR_W-1){1'b0}}, 1'b1});

    always_comb begin
        if (b0_act_w) begin
            mem_rdata_o = bank0_q[bank_word_addr_i]
                        | ((stuck_bit_fault_en_i[0] && is_fault_word_w) ? 32'h0000_2000 : 32'd0);
        end else if (b1_act_w) begin
            mem_rdata_o = bank1_q[bank_word_addr_i]
                        | ((stuck_bit_fault_en_i[1] && is_fault_word_w) ? 32'h0000_2000 : 32'd0);
        end else if (b2_act_w) begin
            mem_rdata_o = bank2_q[bank_word_addr_i]
                        | ((stuck_bit_fault_en_i[2] && is_fault_word_w) ? 32'h0000_2000 : 32'd0);
        end else if (b3_act_w) begin
            mem_rdata_o = bank3_q[bank_word_addr_i]
                        | ((stuck_bit_fault_en_i[3] && is_fault_word_w) ? 32'h0000_2000 : 32'd0);
        end else begin
            mem_rdata_o = 32'd0;
        end
    end

endmodule
`endif

/* verilator lint_on DECLFILENAME */
`default_nettype wire
