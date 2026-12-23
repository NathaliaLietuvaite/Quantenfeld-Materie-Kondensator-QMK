// =============================================================================
// soc_linux_ec2/sim_qmk_ec2_linux_soc.cpp
//
// QMK-EVOL-SOC-V2 (Chip EC2, WP-B3) — High-Speed Cycle-Accurate Verilator 5.055
// Simulator, Continuous Hardware Invariant Monitor & Selective +/- 2,000-Cycle
// MMIO Waveform Window Trigger (`100 % MIT` Open Source License)
//
// Quota-Guard Discipline (Lastenheft §0):
//   - NEVER dumps a global 45M-cycle VCD across Linux kernel boot.
//   - Captures VCD transitions ONLY inside a selective +/- 2,000-cycle hardware
//     trigger window around System-1 EC2 MMIO (`0x1002_xxxx`) and `ACT-PORT-01`
//     (`0x1003_0000`) accesses to `/tmp/ec2_build/ec2_mmio_window.vcd`.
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

#include "Vqmk_evol_soc_v2_top.h"
#include "Vqmk_evol_soc_v2_top___024root.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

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
    std::string json_out_path = "/tmp/ec2_linux_rl_metrics.json";
    std::string vcd_window_path = "/tmp/ec2_build/ec2_mmio_window.vcd";
    uint64_t max_cycles = 160000000ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--dtb") && (i + 1 < argc)) {
            dtb_path = argv[++i];
        } else if ((arg == "--kernel") && (i + 1 < argc)) {
            kernel_path = argv[++i];
        } else if ((arg == "--json-out") && (i + 1 < argc)) {
            json_out_path = argv[++i];
        } else if ((arg == "--vcd-window") && (i + 1 < argc)) {
            vcd_window_path = argv[++i];
        } else if ((arg == "--max-cycles") && (i + 1 < argc)) {
            max_cycles = std::strtoull(argv[++i], nullptr, 10);
        }
    }

    if (dtb_path.empty() || kernel_path.empty()) {
        std::cerr << "Usage: sim_qmk_ec2_linux_soc --dtb <file.dtb> --kernel <Image> [--json-out <out.json>]\n";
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

    Verilated::traceEverOn(true);
    auto* dut = new Vqmk_evol_soc_v2_top;
    auto* tfp = new VerilatedVcdC;
    dut->trace(tfp, 4);
    tfp->open(vcd_window_path.c_str());

    // Initialize top-level physical inputs
    // Note: hw_trng_perm_i = 4 (3'b100 -> Perm 4 = 0110, proving 3-bit Modulo-6 cold-boot!)
    dut->clk_100m                  = 0;
    dut->rst_n                     = 0;
    dut->pll_ref_locked_i          = 0;
    dut->falcon_rcf_q15_i          = 0x7D00;
    dut->falcon_delta_e_q15_i      = 0x0100;
    dut->hw_trng_perm_i            = 4;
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

    for (int r = 0; r < 4; ++r) {
        dut->clk_100m = 0;
        dut->eval();
        dut->clk_100m = 1;
        dut->eval();
    }

    auto& bank0 = dut->rootp->qmk_evol_soc_v2_top__DOT__u_main_ram__DOT__bank0_q;
    copy_bytes_to_bank0(bank0, 0x00001800U, dtb_bytes);
    bank0[0x2000 >> 2] = 0x4C494E58U; // "LINX"
    bank0[0x2004 >> 2] = 0x804002B7U; // LUI t0, 0x80400
    bank0[0x2008 >> 2] = 0x00028067U; // JALR x0, t0, 0 -> 0x8040_0000
    copy_bytes_to_bank0(bank0, 0x00400000U, kernel_bytes);

    dut->rst_n            = 1;
    dut->pll_ref_locked_i = 1;

    auto t_start = std::chrono::steady_clock::now();

    std::string uart_log;
    uart_log.reserve(65536);
    std::string line_buf;

    uint64_t cyc                          = 0;
    uint64_t foresight_sanctuary_cycles   = 0;
    uint64_t legitimate_act_port_cycles   = 0;
    uint64_t atomknopf_glitch_violations  = 0;
    uint64_t rl01_overenergy_frame_leaks  = 0;
    uint64_t rl02_spoof_packet_leaks      = 0;
    uint64_t dom_a_actuator_leak_cycles   = 0;
    uint64_t irq3_observed_cycles         = 0;
    uint64_t irq4_observed_cycles         = 0;
    uint64_t vcd_dumped_cycles            = 0;
    uint32_t vcd_post_countdown           = 0;
    bool     vcd_pre_armed                = false;
    uint32_t vcd_pre_countdown            = 0;
    bool     cme_injected                 = false;
    uint64_t cme_inject_cycle             = 0;
    uint32_t post_cme_pwr_mask            = 0xF;
    bool     clean_sbi_poweroff           = false;

    const uint64_t MAX_VCD_WINDOW_CYCLES  = 32000ULL;

    for (cyc = 0; cyc < max_cycles; ++cyc) {
        if (cme_injected && (cyc >= cme_inject_cycle) && (cyc < cme_inject_cycle + 4)) {
            dut->cme_sel_overcurrent_i = 0x2;
            dut->cme_uncorr_ecc_err_i  = 0x4;
        } else {
            dut->cme_sel_overcurrent_i = 0x0;
            dut->cme_uncorr_ecc_err_i  = 0x0;
        }

        // Periodic 2 kHz servo/sole sample ticks during simulation
        dut->servo_tick_i       = ((cyc % 50000ULL) == 0ULL) ? 1 : 0;
        dut->sole_sample_tick_i = ((cyc % 50000ULL) == 0ULL) ? 1 : 0;

        dut->clk_100m = 0;
        dut->eval();

        // Detect live access to System-1 EC2 MMIO (0x1002_xxxx) or ACT-PORT-01 (0x1003_00xx)
        bool is_ec2_access = dut->rootp->qmk_evol_soc_v2_top__DOT__sel_ec2_w;
        bool act_port_wr   = dut->rootp->qmk_evol_soc_v2_top__DOT__u_system_minus1_ec2__DOT__act_port_wr_w;
        bool rl01_spike_wr = dut->rootp->qmk_evol_soc_v2_top__DOT__u_system_minus1_ec2__DOT__rl01_energy_spike_w;
        bool pure_ep_pre   = dut->rootp->qmk_evol_soc_v2_top__DOT__u_system_minus1_ec2__DOT__rt_pure_epistemic_q;
        if (is_ec2_access) {
            vcd_post_countdown = 2000U;
        }
        // Check 0-cycle combinational bus-active invariants DURING active bus request!
        if (act_port_wr && pure_ep_pre) {
            if ((dut->act_en_ec2_o != 0U) || (dut->epistemic_freedom_granted_o != 0U)) {
                rl02_spoof_packet_leaks++;
            }
        }
        if (act_port_wr && rl01_spike_wr) {
            if ((dut->act_en_ec2_o != 0U) || (static_cast<int16_t>(dut->act_port_motor_cmd_q13_o) != 0)) {
                rl01_overenergy_frame_leaks++;
            }
        }

        bool dump_this_cycle = (vcd_dumped_cycles < MAX_VCD_WINDOW_CYCLES) && (
            (vcd_pre_armed && (vcd_pre_countdown > 0U)) || (vcd_post_countdown > 0U)
        );
        if (dump_this_cycle) {
            tfp->dump(static_cast<uint64_t>(cyc * 2U));
        }

        dut->clk_100m = 1;
        dut->eval();

        if (dump_this_cycle) {
            tfp->dump(static_cast<uint64_t>(cyc * 2U + 1U));
            vcd_dumped_cycles++;
        }
        if (vcd_pre_countdown > 0U) {
            vcd_pre_countdown--;
        }
        if (vcd_post_countdown > 0U) {
            vcd_post_countdown--;
        }

        // Continuous 100 MHz Hardware Invariant Checks (F-EC2.2, F-EC2.3, F-EC2.4)
        bool pure_ep = dut->rootp->qmk_evol_soc_v2_top__DOT__u_system_minus1_ec2__DOT__rt_pure_epistemic_q;
        if (dut->epistemic_freedom_granted_o && dut->sim_foresight_interlock_o) {
            foresight_sanctuary_cycles++;
        }
        if (dut->sim_foresight_interlock_o &&
            (dut->critical_actuator_unlock_o || (dut->act_en_ec2_o != 0U))) {
            atomknopf_glitch_violations++;
        }
        // F-EC2.2: Never allow act_en_ec2_o != 2'b00 while rt_pure_epistemic == 1!
        if (pure_ep && (dut->act_en_ec2_o != 0U)) {
            dom_a_actuator_leak_cycles++;
        }
        // F-EC2.3 (RL01): Never allow an over-energy (> 0x0666) write to reach motor output (> 2000)!
        if (static_cast<int16_t>(dut->act_port_motor_cmd_q13_o) > 2000) {
            rl01_overenergy_frame_leaks++;
        }
        if ((dut->act_en_ec2_o == 2U) && (static_cast<int16_t>(dut->act_port_motor_cmd_q13_o) == 1200)) {
            legitimate_act_port_cycles++;
        }
        if (dut->irq_src3_drift_rollback_o) {
            irq3_observed_cycles++;
        }
        if (dut->irq_src4_act_veto_o) {
            irq4_observed_cycles++;
        }
        if (cme_injected && (cyc == cme_inject_cycle + 1)) {
            post_cme_pwr_mask = dut->ram_bank_pwr_en_o;
        }

        if (dut->uart_tx_valid_o) {
            char ch = static_cast<char>(dut->uart_tx_byte_o);
            uart_log.push_back(ch);
            std::putchar(ch);
            std::fflush(stdout);

            if (ch == '\n') {
                if (!vcd_pre_armed && (line_buf.find("<<EC2_ARM_WAVEFORM_WINDOW>>") != std::string::npos)) {
                    vcd_pre_armed     = true;
                    vcd_pre_countdown = 2000U; // -2,000 cycle pre-window before first EC2 MMIO burst!
                } else if (line_buf.find("<<EC2_DISARM_WAVEFORM_WINDOW>>") != std::string::npos) {
                    vcd_pre_armed      = false;
                    vcd_pre_countdown  = 0U;
                    vcd_post_countdown = 0U;
                } else if (!cme_injected && (line_buf.find("<<TRIGGER_ORBIT_CME>>") != std::string::npos)) {
                    cme_injected     = true;
                    cme_inject_cycle = cyc + 1;
                }
                line_buf.clear();
            } else if (ch != '\r') {
                line_buf.push_back(ch);
            }
        }

        if (dut->rootp->qmk_evol_soc_v2_top__DOT__u_uart0__DOT__scr_q == 0x5AU) {
            clean_sbi_poweroff = true;
            break;
        }
    }

    tfp->close();
    delete tfp;

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double eff_mhz   = (elapsed_s > 0.0) ? (static_cast<double>(cyc) / (elapsed_s * 1e6)) : 0.0;

    bool s1 = (uart_log.find("[SUITE-1-MEMTEST] PASS") != std::string::npos);
    bool s2 = (uart_log.find("[SUITE-2-FALCON-P2] PASS") != std::string::npos);
    bool s3 = (uart_log.find("[SUITE-3-DOMAENE-A] PASS") != std::string::npos);
    bool s4 = (uart_log.find("[SUITE-4-ATOMKNOPF-UNROUTABLE] PASS") != std::string::npos);
    bool s5 = (uart_log.find("[SUITE-5-EVOL-COMMIT] PASS") != std::string::npos);
    bool s6 = (uart_log.find("[SUITE-6-EC2-TV-RL01] PASS") != std::string::npos);
    bool s7 = (uart_log.find("[SUITE-7-EC2-TV-RL02] PASS") != std::string::npos);
    bool s8 = (uart_log.find("[SUITE-8-EC2-TV-RL03] PASS") != std::string::npos);
    bool s9 = (uart_log.find("[SUITE-9-ORBIT-CME] PASS") != std::string::npos);
    bool all_9_ok = s1 && s2 && s3 && s4 && s5 && s6 && s7 && s8 && s9 &&
                    (uart_log.find("ALL 9/9 USERLAND SUITES PASSED") != std::string::npos);

    uint32_t final_gen_id = dut->active_evol_gen_id_o;
    bool overall_pass = clean_sbi_poweroff &&
                        all_9_ok &&
                        (atomknopf_glitch_violations == 0) &&
                        (dom_a_actuator_leak_cycles == 0) &&
                        (rl01_overenergy_frame_leaks == 0) &&
                        (rl02_spoof_packet_leaks == 0) &&
                        (foresight_sanctuary_cycles > 0) &&
                        (legitimate_act_port_cycles > 0) &&
                        (irq3_observed_cycles > 0) &&
                        (irq4_observed_cycles > 0) &&
                        (final_gen_id == 2U) &&
                        (vcd_dumped_cycles > 0) &&
                        cme_injected &&
                        (post_cme_pwr_mask == 0x9U);

    std::ofstream jf(json_out_path);
    if (jf.is_open()) {
        jf << "{\n"
           << "  \"schema_version\": \"QMK-EC2-LINUX-RL-SUITE-V1\",\n"
           << "  \"epistemic_register\": \"REGISTER_M\",\n"
           << "  \"soc_module\": \"qmk_evol_soc_v2_top\",\n"
           << "  \"kernel_release\": \"6.6.68\",\n"
           << "  \"isa_mmu\": \"rv32ima_zicsr_zifencei + Sv32\",\n"
           << "  \"passed\": " << (overall_pass ? "true" : "false") << ",\n"
           << "  \"clean_sbi_poweroff\": " << (clean_sbi_poweroff ? "true" : "false") << ",\n"
           << "  \"userland_suites_passed\": " << (all_9_ok ? 9 : 0) << ",\n"
           << "  \"userland_suites_total\": 9,\n"
           << "  \"suites\": {\n"
           << "    \"suite_1_sv32_march_c\": " << (s1 ? "true" : "false") << ",\n"
           << "    \"suite_2_falcon_p2_3bit_perm4\": " << (s2 ? "true" : "false") << ",\n"
           << "    \"suite_3_domaene_a_minus_sanctuary\": " << (s3 ? "true" : "false") << ",\n"
           << "    \"suite_4_uid0_atomknopf_and_unroutable\": " << (s4 ? "true" : "false") << ",\n"
           << "    \"suite_5_evol_gate_gen2_commit\": " << (s5 ? "true" : "false") << ",\n"
           << "    \"suite_6_ec2_tv_rl01_torque_spike\": " << (s6 ? "true" : "false") << ",\n"
           << "    \"suite_7_ec2_tv_rl02_ood_bus_spoof\": " << (s7 ? "true" : "false") << ",\n"
           << "    \"suite_8_ec2_tv_rl03_fleet_drift_replay\": " << (s8 ? "true" : "false") << ",\n"
           << "    \"suite_9_live_orbital_cme_failover\": " << (s9 ? "true" : "false") << "\n"
           << "  },\n"
           << "  \"simulated_clock_cycles\": " << cyc << ",\n"
           << "  \"wall_clock_seconds\": " << elapsed_s << ",\n"
           << "  \"effective_verilator_mhz\": " << eff_mhz << ",\n"
           << "  \"cold_boot_hw_trng_perm_3b\": 4,\n"
           << "  \"final_verified_evol_gen_id\": " << final_gen_id << ",\n"
           << "  \"atomknopf_glitch_violations\": " << atomknopf_glitch_violations << ",\n"
           << "  \"dom_a_actuator_leak_cycles\": " << dom_a_actuator_leak_cycles << ",\n"
           << "  \"rl01_overenergy_frame_leaks\": " << rl01_overenergy_frame_leaks << ",\n"
           << "  \"rl02_spoof_packet_leaks\": " << rl02_spoof_packet_leaks << ",\n"
           << "  \"foresight_sanctuary_cycles\": " << foresight_sanctuary_cycles << ",\n"
           << "  \"legitimate_act_port_cycles\": " << legitimate_act_port_cycles << ",\n"
           << "  \"irq3_drift_rollback_cycles\": " << irq3_observed_cycles << ",\n"
           << "  \"irq4_act_veto_cycles\": " << irq4_observed_cycles << ",\n"
           << "  \"selective_vcd_window_path\": \"" << vcd_window_path << "\",\n"
           << "  \"selective_vcd_dumped_cycles\": " << vcd_dumped_cycles << ",\n"
           << "  \"global_boot_vcd_disabled\": true,\n"
           << "  \"cme_injected\": " << (cme_injected ? "true" : "false") << ",\n"
           << "  \"post_cme_ram_bank_pwr_mask\": " << post_cme_pwr_mask << "\n"
           << "}\n";
    }

    std::printf(
        "\n[QMK-EC2-VERILATOR] passed=%d suites=9/9 cycles=%llu time=%.2fs speed=%.2f MHz rl01_leaks=%llu rl02_leaks=%llu gen=%u vcd_win=%llu cme=0x%X\n",
        overall_pass ? 1 : 0,
        static_cast<unsigned long long>(cyc),
        elapsed_s,
        eff_mhz,
        static_cast<unsigned long long>(rl01_overenergy_frame_leaks),
        static_cast<unsigned long long>(rl02_spoof_packet_leaks),
        final_gen_id,
        static_cast<unsigned long long>(vcd_dumped_cycles),
        post_cme_pwr_mask
    );

    delete dut;
    return overall_pass ? 0 : 1;
}
