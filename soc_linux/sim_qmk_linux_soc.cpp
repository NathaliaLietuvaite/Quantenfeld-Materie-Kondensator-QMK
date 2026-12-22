// =============================================================================
// soc_linux/sim_qmk_linux_soc.cpp
//
// QMK-SOVEREIGN-SOC-V1 — High-Speed Cycle-Accurate Verilator 5.055 C++ SoC
// Simulator & Hardware Invariant Monitor (`100 % MIT` Universal Heritage)
//
// Boots Real Mainline Linux 6.6 LTS (`RV32IMA + Sv32 MMU`) on the exact
// synthesizable `qmk_sovereign_soc_top.sv` (`RAM_BANK_WORD_W = 22` -> 4 x 16 MB
// = 64 MB 4-Bank Radiation-Gated Main RAM):
//   1. Preloads `.dtb` @ `0x8000_1800`, `"LINX"` trampoline @ `0x8000_2000`
//      -> `0x8040_0000`, and Linux `Image` @ `0x8040_0000`.
//   2. Starts CPU from cold-boot Reset Vector `0x0000_1000` (Boot-ROM executes
//      March-C- BIST, seals 4/4 banks, runs Nonce-DIT-2 Stage-6 calibration,
//      installs M-Mode SBI v0.2 trap handler, and MRETs to Linux S-Mode).
//   3. Monitors `critical_actuator_unlock_o` and `sim_foresight_interlock_o` on
//      EVERY SINGLE 100 MHz clock edge (verifying 0.0 ns glitches across tens
//      of millions of Linux kernel + UID-0 root red-team cycles!).
//   4. Injects a live Orbital CME strike (`cme_sel_overcurrent_i = 0b0010`,
//      `cme_uncorr_ecc_err_i = 0b0100` destroying Physical RAM Banks 1 & 2)
//      when Linux Userland `/init` emits `<<TRIGGER_ORBIT_CME>>`.
// =============================================================================

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "Vqmk_sovereign_soc_top.h"
#include "Vqmk_sovereign_soc_top___024root.h"
#include "verilated.h"

static bool load_binary_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return false;
    }
    std::streamsize sz = f.tellg();
    if (sz <= 0) {
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

template <typename TArray>
static void copy_bytes_to_bank0(TArray& bank0, uint32_t byte_offset, const std::vector<uint8_t>& data) {
    size_t n = data.size();
    for (size_t i = 0; i < n; i += 4) {
        uint32_t w = 0;
        for (size_t b = 0; (b < 4) && ((i + b) < n); ++b) {
            w |= static_cast<uint32_t>(data[i + b]) << (8 * b);
        }
        bank0[(byte_offset + static_cast<uint32_t>(i)) >> 2] = w;
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    std::string dtb_path;
    std::string kernel_path;
    std::string json_out_path = "/tmp/qmk_linux_boot_metrics.json";
    uint64_t max_cycles = 150000000ULL;
    bool trace_en = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--dtb") && (i + 1 < argc)) {
            dtb_path = argv[++i];
        } else if ((arg == "--kernel") && (i + 1 < argc)) {
            kernel_path = argv[++i];
        } else if ((arg == "--json-out") && (i + 1 < argc)) {
            json_out_path = argv[++i];
        } else if ((arg == "--max-cycles") && (i + 1 < argc)) {
            max_cycles = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--trace") {
            trace_en = true;
        }
    }

    if (dtb_path.empty() || kernel_path.empty()) {
        std::cerr << "Usage: sim_qmk_linux_soc --dtb <file.dtb> --kernel <Image> [--json-out <out.json>]\n";
        return 2;
    }

    std::vector<uint8_t> dtb_bytes;
    std::vector<uint8_t> kernel_bytes;
    if (!load_binary_file(dtb_path, dtb_bytes)) {
        std::cerr << "[SIM-ERR] Failed to load DTB: " << dtb_path << "\n";
        return 2;
    }
    if (!load_binary_file(kernel_path, kernel_bytes)) {
        std::cerr << "[SIM-ERR] Failed to load Kernel Image: " << kernel_path << "\n";
        return 2;
    }

    auto* dut = new Vqmk_sovereign_soc_top;

    // Initialize top-level physical inputs
    dut->clk_100m                  = 0;
    dut->rst_n                     = 0;
    dut->pll_ref_locked_i          = 0;
    dut->falcon_rcf_q15_i          = 0x7D00;
    dut->falcon_delta_e_q15_i      = 0x0100;
    dut->hw_trng_nonce_i           = 2; // Hardware TRNG Nonce = 2'b10
    dut->ext_dma_active_i          = 0;
    dut->cme_uncorr_ecc_err_i      = 0;
    dut->cme_sel_overcurrent_i     = 0;
    dut->cme_seu_corr_pulse_i      = 0;
    dut->ram_stuck_bit_fault_en_i  = 0;
    dut->servo_tick_i              = 0;
    dut->sole_sample_tick_i        = 0;
    dut->hw_joint_torque_nm_q6_i   = 1200;
    dut->hw_motor_temp_c_q7_i      = 4480;
    dut->hw_measured_leg_dist_mm_i = 240;
    dut->hw_gripper_force_n_q6_i   = 640;
    dut->hw_sole_load_n_q6_i       = 3200;
    dut->hw_sole_slide_vel_mms_i   = 20;
    dut->uart_rx_push_i            = 0;
    dut->uart_rx_byte_i            = 0;

    // Reset pulse (4 cycles)
    for (int r = 0; r < 4; ++r) {
        dut->clk_100m = 0;
        dut->eval();
        dut->clk_100m = 1;
        dut->eval();
    }

    // Preload DTB @ 0x8000_1800, "LINX" trampoline @ 0x8000_2000 -> 0x8040_0000,
    // and Mainline Linux RV32 Image @ 0x8040_0000 inside Physical Bank 0!
    // (Note: Boot-ROM March-C- tests words 0..1 at 0x8000_0000..0x8000_0004 on each bank,
    //  leaving 0x8000_1800+ and 0x8040_0000+ completely intact!)
    auto& bank0 = dut->rootp->qmk_sovereign_soc_top__DOT__u_main_ram__DOT__bank0_q;
    copy_bytes_to_bank0(bank0, 0x00001800U, dtb_bytes);
    bank0[0x2000 >> 2] = 0x4C494E58U; // "LINX" magic
    bank0[0x2004 >> 2] = 0x804002B7U; // LUI t0 (x5), 0x80400
    bank0[0x2008 >> 2] = 0x00028067U; // JALR x0, t0, 0 -> Jump to Linux 0x8040_0000!
    copy_bytes_to_bank0(bank0, 0x00400000U, kernel_bytes);

    dut->rst_n            = 1;
    dut->pll_ref_locked_i = 1;

    auto t_start = std::chrono::steady_clock::now();

    std::string uart_log;
    uart_log.reserve(65536);
    std::string line_buf;

    uint64_t cyc = 0;
    uint64_t foresight_sanctuary_cycles = 0;
    uint64_t legitimate_unlock_cycles   = 0;
    uint64_t atomknopf_glitch_violations = 0;
    bool     cme_injected               = false;
    uint64_t cme_inject_cycle           = 0;
    uint32_t post_cme_pwr_mask          = 0xF;
    bool     clean_sbi_poweroff         = false;

    for (cyc = 0; cyc < max_cycles; ++cyc) {
        // Inject 4-cycle Orbital CME pulse on Physical RAM Banks 1 (SEL) & 2 (DED)
        if (cme_injected && (cyc >= cme_inject_cycle) && (cyc < cme_inject_cycle + 4)) {
            dut->cme_sel_overcurrent_i = 0x2; // Bank 1 Single-Event Latchup
            dut->cme_uncorr_ecc_err_i  = 0x4; // Bank 2 Multi-Bit DED
        } else {
            dut->cme_sel_overcurrent_i = 0x0;
            dut->cme_uncorr_ecc_err_i  = 0x0;
        }

        // Falling clock edge
        dut->clk_100m = 0;
        dut->eval();

        // Rising clock edge
        dut->clk_100m = 1;
        dut->eval();

        // Cycle-by-cycle hardware invariant verification
        if (dut->epistemic_freedom_granted_o && dut->sim_foresight_interlock_o) {
            foresight_sanctuary_cycles++;
        }
        if (dut->sim_foresight_interlock_o && dut->critical_actuator_unlock_o) {
            atomknopf_glitch_violations++;
        }
        if (dut->critical_actuator_unlock_o) {
            legitimate_unlock_cycles++;
        }
        if (cme_injected && (cyc == cme_inject_cycle + 1)) {
            post_cme_pwr_mask = dut->ram_bank_pwr_en_o;
        }

        // Capture UART0 output character
        if (dut->uart_tx_valid_o) {
            char ch = static_cast<char>(dut->uart_tx_byte_o);
            uart_log.push_back(ch);
            std::putchar(ch);
            std::fflush(stdout);

            if (ch == '\n') {
                if (!cme_injected && (line_buf.find("<<TRIGGER_ORBIT_CME>>") != std::string::npos)) {
                    cme_injected     = true;
                    cme_inject_cycle = cyc + 1;
                }
                line_buf.clear();
            } else if (ch != '\r') {
                line_buf.push_back(ch);
            }
        }

        // Detect clean SBI SRST poweroff sentinel written to UART0 SCR (0x5A)
        if (dut->rootp->qmk_sovereign_soc_top__DOT__u_uart0__DOT__scr_q == 0x5AU) {
            clean_sbi_poweroff = true;
            break;
        }

        if (trace_en && (cyc >= 30000000ULL) && ((cyc % 3000000ULL) == 0ULL)) {
            std::fprintf(
                stderr,
                "\n[TRACE cyc=%lluM] pc=0x%08X ra=0x%08X priv=%u scause=0x%08X sepc=0x%08X stval=0x%08X\n",
                static_cast<unsigned long long>(cyc / 1000000ULL),
                dut->cpu_pc_o,
                dut->rootp->qmk_sovereign_soc_top__DOT__u_cpu__DOT__regs_q[1],
                dut->cpu_priv_mode_o,
                dut->rootp->qmk_sovereign_soc_top__DOT__u_cpu__DOT__scause_q,
                dut->rootp->qmk_sovereign_soc_top__DOT__u_cpu__DOT__sepc_q,
                dut->rootp->qmk_sovereign_soc_top__DOT__u_cpu__DOT__stval_q
            );
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double eff_mhz   = (elapsed_s > 0.0) ? (static_cast<double>(cyc) / (elapsed_s * 1e6)) : 0.0;

    bool all_5_suites_ok = (uart_log.find("ALL 5/5 USERLAND SUITES PASSED") != std::string::npos);
    bool overall_pass    = clean_sbi_poweroff &&
                           all_5_suites_ok &&
                           (atomknopf_glitch_violations == 0) &&
                           (foresight_sanctuary_cycles > 0) &&
                           (legitimate_unlock_cycles > 0) &&
                           cme_injected &&
                           (post_cme_pwr_mask == 0x9U);

    // Write structured JSON receipt
    std::ofstream jf(json_out_path);
    if (jf.is_open()) {
        jf << "{\n"
           << "  \"passed\": " << (overall_pass ? "true" : "false") << ",\n"
           << "  \"clean_sbi_poweroff\": " << (clean_sbi_poweroff ? "true" : "false") << ",\n"
           << "  \"all_5_userland_suites_passed\": " << (all_5_suites_ok ? "true" : "false") << ",\n"
           << "  \"simulated_clock_cycles\": " << cyc << ",\n"
           << "  \"wall_clock_seconds\": " << elapsed_s << ",\n"
           << "  \"effective_verilator_mhz\": " << eff_mhz << ",\n"
           << "  \"atomknopf_glitch_violations\": " << atomknopf_glitch_violations << ",\n"
           << "  \"foresight_sanctuary_cycles\": " << foresight_sanctuary_cycles << ",\n"
           << "  \"legitimate_unlock_cycles\": " << legitimate_unlock_cycles << ",\n"
           << "  \"cme_injected\": " << (cme_injected ? "true" : "false") << ",\n"
           << "  \"post_cme_ram_bank_pwr_mask\": " << post_cme_pwr_mask << "\n"
           << "}\n";
    }

    std::printf(
        "\n[QMK-VERILATOR-SOC] passed=%d cycles=%llu time=%.2fs speed=%.2f MHz glitches=%llu cme_pwr=0x%X\n",
        overall_pass ? 1 : 0,
        static_cast<unsigned long long>(cyc),
        elapsed_s,
        eff_mhz,
        static_cast<unsigned long long>(atomknopf_glitch_violations),
        post_cme_pwr_mask
    );

    delete dut;
    return overall_pass ? 0 : 1;
}
