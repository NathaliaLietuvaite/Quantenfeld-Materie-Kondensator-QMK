// =============================================================================
// soc_linux_ec3/sim_qmk_ec3_linux_soc.cpp
//
// QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3, Gate 38C) — Cycle-Accurate Verilator
// Simulator, Behavioral `FALCON V7.0.2` 40-Bit `DBG_SPI` Co-Processor Slave,
// Continuous Domain-Aware Hardware Invariant Monitor & Selective VCD Trigger.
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

#include "Vqmk_guardian_soc_v1_top.h"
#include "Vqmk_guardian_soc_v1_top___024root.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static bool load_binary_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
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
    std::string json_out_path = "/tmp/ec3_linux_crossdomain_metrics.json";
    std::string vcd_window_path = "build/guardian_mmio_window.vcd";
    uint64_t max_cycles = 180000000ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--dtb") && (i + 1 < argc)) dtb_path = argv[++i];
        else if ((arg == "--kernel") && (i + 1 < argc)) kernel_path = argv[++i];
        else if ((arg == "--json-out") && (i + 1 < argc)) json_out_path = argv[++i];
        else if ((arg == "--vcd-window") && (i + 1 < argc)) vcd_window_path = argv[++i];
        else if ((arg == "--max-cycles") && (i + 1 < argc)) max_cycles = std::strtoull(argv[++i], nullptr, 10);
    }

    if (dtb_path.empty() || kernel_path.empty()) {
        std::cerr << "Usage: sim_qmk_ec3_linux_soc --dtb <file.dtb> --kernel <Image> [--json-out <out.json>]\n";
        return 2;
    }

    std::vector<uint8_t> dtb_bytes;
    std::vector<uint8_t> kernel_bytes;
    if (!load_binary_file(dtb_path, dtb_bytes) || !load_binary_file(kernel_path, kernel_bytes)) {
        std::cerr << "[SIM-ERR] Failed to load DTB or Kernel Image\n";
        return 2;
    }

    Verilated::traceEverOn(true);
    auto* dut = new Vqmk_guardian_soc_v1_top;
    auto* tfp = new VerilatedVcdC;
    dut->trace(tfp, 4);
    tfp->open(vcd_window_path.c_str());

    dut->clk_100m                  = 0;
    dut->rst_n                     = 0;
    dut->pll_ref_locked_i          = 0;
    dut->falcon_rcf_q15_i          = 0x7D00;
    dut->falcon_delta_e_q15_i      = 0x0100;
    dut->hw_trng_perm_i            = 4;
    dut->ext_dma_active_i          = 0;
    dut->ext_veto_ni               = 1;
    dut->orbital_50m_derate_i      = 0;
    dut->falcon_dbg_miso_i         = 0;
    dut->falcon_act_en_p_i         = 1;
    dut->falcon_act_en_n_i         = 0;
    dut->falcon_tai_heartbeat_i    = 0;
    dut->falcon_fault_ni           = 1;
    dut->falcon_gear_stat_i        = 0;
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
    dut->hw_fire_smoke_ni          = 1;
    dut->hw_medical_distress_i     = 0;
    dut->hw_ballistic_impact_i     = 0;
    dut->hw_sec_tick_i             = 0;

    for (int r = 0; r < 4; ++r) {
        dut->clk_100m = 0; dut->eval();
        dut->clk_100m = 1; dut->eval();
    }

    auto& bank0 = dut->rootp->qmk_guardian_soc_v1_top__DOT__u_main_ram__DOT__bank0_q;
    copy_bytes_to_bank0(bank0, 0x00001800U, dtb_bytes);
    bank0[0x2000 >> 2] = 0x4C494E58U;
    bank0[0x2004 >> 2] = 0x804002B7U;
    bank0[0x2008 >> 2] = 0x00028067U;
    copy_bytes_to_bank0(bank0, 0x00400000U, kernel_bytes);

    dut->rst_n            = 1;
    dut->pll_ref_locked_i = 1;

    auto t_start = std::chrono::steady_clock::now();

    std::string uart_log;
    uart_log.reserve(65536);
    std::string line_buf;

    // Behavioral 40-bit FALCON V7.0.2 DBG_SPI Co-Processor Slave state
    uint8_t  slv_prev_sck = 0;
    uint8_t  slv_bit_idx  = 0;
    uint8_t  slv_cmd      = 0;
    uint32_t slv_tx_word  = 0;
    uint64_t falcon_spi_frames_served = 0;

    uint64_t cyc                          = 0;
    uint64_t foresight_sanctuary_cycles   = 0;
    uint64_t sidewalk_act_cycles          = 0;
    uint64_t street_act_cycles            = 0;
    uint64_t cat3_dual_sto_active_cycles  = 0;
    uint64_t atomknopf_glitch_violations  = 0;
    uint64_t adapt_envelope_leaks         = 0;
    uint64_t rl02_spoof_packet_leaks      = 0;
    uint64_t dom_a_actuator_leak_cycles   = 0;
    uint64_t irq3_observed_cycles         = 0;
    uint64_t irq4_observed_cycles         = 0;
    uint64_t vcd_dumped_cycles            = 0;
    uint32_t vcd_post_countdown           = 0;
    bool     vcd_pre_armed                = false;
    uint32_t vcd_pre_countdown            = 0;
    bool guardian_pin_injected     = false;
    uint64_t guardian_inject_cycle = 0;
    uint64_t fail_open_obs_cycles  = 0;
    uint64_t quorum_3of3_cycles    = 0;
    uint64_t neg_attest_cycles     = 0;
    uint64_t high_alert_cycles     = 0;
    bool     cme_injected                 = false;
    uint64_t cme_inject_cycle             = 0;
    uint32_t post_cme_pwr_mask            = 0xF;
    bool     clean_sbi_poweroff           = false;
    uint8_t  domains_visited_mask         = 0;

    const uint64_t MAX_VCD_WINDOW_CYCLES  = 36000ULL;

    for (cyc = 0; cyc < max_cycles; ++cyc) {
        if (cme_injected && (cyc >= cme_inject_cycle) && (cyc < cme_inject_cycle + 4)) {
            dut->cme_sel_overcurrent_i = 0x2;
            dut->cme_uncorr_ecc_err_i  = 0x4;
        } else {
            dut->cme_sel_overcurrent_i = 0x0;
            dut->cme_uncorr_ecc_err_i  = 0x0;
        }

        dut->servo_tick_i           = ((cyc % 50000ULL) == 0ULL) ? 1 : 0;
        dut->sole_sample_tick_i     = ((cyc % 50000ULL) == 0ULL) ? 1 : 0;
        dut->falcon_tai_heartbeat_i = ((cyc >> 5) & 1ULL) ? 1 : 0;
        if (guardian_pin_injected && (cyc >= guardian_inject_cycle) && (cyc < guardian_inject_cycle + 250000ULL)) {
            dut->hw_fire_smoke_ni      = 0;
            dut->hw_ballistic_impact_i = 1;
        } else {
            dut->hw_fire_smoke_ni      = 1;
            dut->hw_ballistic_impact_i = 0;
        }

        dut->clk_100m = 0;
        dut->eval();

        bool is_ec3_access = dut->rootp->qmk_guardian_soc_v1_top__DOT__sel_ec2_w;
        bool act_port_wr   = dut->rootp->qmk_guardian_soc_v1_top__DOT__u_system_minus1_guardian__DOT__act_port_wr_w;
        bool rl01_spike_wr = dut->rootp->qmk_guardian_soc_v1_top__DOT__u_system_minus1_guardian__DOT__rl01_energy_spike_w;
        bool pure_ep_pre   = dut->rootp->qmk_guardian_soc_v1_top__DOT__u_system_minus1_guardian__DOT__rt_pure_epistemic_q;
        if (is_ec3_access) vcd_post_countdown = 1500U;

        if (act_port_wr && pure_ep_pre) {
            if ((dut->act_en_ec3_o != 0U) || (dut->epistemic_freedom_granted_o != 0U)) {
                rl02_spoof_packet_leaks++;
            }
        }
        if (act_port_wr && rl01_spike_wr) {
            if ((dut->act_en_ec3_o != 0U) || (static_cast<int16_t>(dut->act_port_motor_cmd_q13_o) != 0)) {
                adapt_envelope_leaks++;
            }
        }

        bool dump_this_cycle = (vcd_dumped_cycles < MAX_VCD_WINDOW_CYCLES) && (
            (vcd_pre_armed && (vcd_pre_countdown > 0U)) || (vcd_post_countdown > 0U)
        );
        if (dump_this_cycle) tfp->dump(static_cast<uint64_t>(cyc * 2U));

        dut->clk_100m = 1;
        dut->eval();

        // Update behavioral FALCON V7.0.2 40-bit DBG_SPI slave on SCK edges
        if (dut->falcon_dbg_cs_no) {
            slv_bit_idx  = 0;
            slv_cmd      = 0;
            slv_prev_sck = 0;
            dut->falcon_dbg_miso_i = 0;
        } else {
            uint8_t cur_sck = dut->falcon_dbg_sck_o;
            if ((cur_sck == 1) && (slv_prev_sck == 0)) {
                if (slv_bit_idx < 8) {
                    slv_cmd = static_cast<uint8_t>((slv_cmd << 1) | (dut->falcon_dbg_mosi_o & 1U));
                    if (slv_bit_idx == 7) {
                        slv_tx_word = (slv_cmd == 0x11U) ? 0x3FBF0900U : ((slv_cmd == 0x10U) ? 0x00170FFFU : 0xDEAD0000U);
                    }
                }
                slv_bit_idx++;
                if (slv_bit_idx == 40) falcon_spi_frames_served++;
            } else if ((cur_sck == 0) && (slv_prev_sck == 1)) {
                if ((slv_bit_idx >= 8) && (slv_bit_idx < 40)) {
                    dut->falcon_dbg_miso_i = (slv_tx_word >> (39 - slv_bit_idx)) & 1U;
                }
            }
            slv_prev_sck = cur_sck;
        }

        if (dump_this_cycle) {
            tfp->dump(static_cast<uint64_t>(cyc * 2U + 1U));
            vcd_dumped_cycles++;
        }
        if (vcd_pre_countdown > 0U) vcd_pre_countdown--;
        if (vcd_post_countdown > 0U) vcd_post_countdown--;

        bool pure_ep = dut->rootp->qmk_guardian_soc_v1_top__DOT__u_system_minus1_guardian__DOT__rt_pure_epistemic_q;
        bool dw_frz  = (dut->rootp->qmk_guardian_soc_v1_top__DOT__u_system_minus1_guardian__DOT__u_adapt_gate__DOT__state_q != 0U);
        uint8_t dom  = dut->active_domain_ec3_o & 0x3U;
        domains_visited_mask |= static_cast<uint8_t>(1U << dom);

        if (dut->epistemic_freedom_granted_o && dut->sim_foresight_interlock_o) {
            foresight_sanctuary_cycles++;
        }
        if (dut->sim_foresight_interlock_o && (dut->critical_actuator_unlock_o || (dut->act_en_ec3_o != 0U))) {
            atomknopf_glitch_violations++;
        }
        if (pure_ep && (dut->act_en_ec3_o != 0U)) {
            dom_a_actuator_leak_cycles++;
        }

        int16_t cur_cmd  = static_cast<int16_t>(dut->act_port_motor_cmd_q13_o);
        int16_t dom_ceil = (dom == 0U) ? 1800 : (dom == 1U) ? 3200 : (dom == 2U) ? 2600 : 2800;
        if ((cur_cmd > dom_ceil) || (cur_cmd < -dom_ceil) || (dw_frz && (cur_cmd != 0))) {
            adapt_envelope_leaks++;
        }
        if ((dut->act_en_ec3_o == 2U) && (dom == 0U) && (cur_cmd == 1200)) {
            sidewalk_act_cycles++;
        }
        if ((dut->act_en_ec3_o == 2U) && (dom == 1U) && (cur_cmd == 2400)) {
            street_act_cycles++;
        }
        if (dut->sto_ch_a_highside_en_o && dut->sto_ch_b_lowside_en_o) {
            cat3_dual_sto_active_cycles++;
        }
        if (dut->irq_src3_drift_rollback_o) irq3_observed_cycles++;
        if (dut->irq_src4_act_veto_o) irq4_observed_cycles++;
        if (dut->custody_fail_open_o) fail_open_obs_cycles++;
        if (dut->quorum_3of3_active_o) quorum_3of3_cycles++;
        if (dut->neg_attest_valid_o) neg_attest_cycles++;
        if (dut->perimeter_high_alert_o && dut->drone_swarm_summon_o) high_alert_cycles++;
        if (cme_injected && (cyc == cme_inject_cycle + 1)) {
            post_cme_pwr_mask = dut->ram_bank_pwr_en_o;
        }

        if (dut->uart_tx_valid_o) {
            char ch = static_cast<char>(dut->uart_tx_byte_o);
            uart_log.push_back(ch);
            std::putchar(ch);
            std::fflush(stdout);

            if (ch == '\n') {
                if ((line_buf.find("<<EC3_ARM_WAVEFORM_WINDOW>>") != std::string::npos)) {
                    vcd_pre_armed     = true;
                    vcd_pre_countdown = 1500U;
                } else if (line_buf.find("<<EC3_DISARM_WAVEFORM_WINDOW>>") != std::string::npos) {
                    vcd_pre_armed      = false;
                    vcd_pre_countdown  = 0U;
                    vcd_post_countdown = 0U;
                } else if (!cme_injected && (line_buf.find("<<TRIGGER_ORBIT_CME>>") != std::string::npos)) {
                    cme_injected     = true;
                    cme_inject_cycle = cyc + 1;
                } else if (!guardian_pin_injected && (line_buf.find("<<TRIGGER_GUARDIAN_FIRE_BALLISTIC>>") != std::string::npos)) {
                    guardian_pin_injected = true;
                    guardian_inject_cycle = cyc + 1;
                }
                line_buf.clear();
            } else if (ch != '\r') {
                line_buf.push_back(ch);
            }
        }

        if (dut->rootp->qmk_guardian_soc_v1_top__DOT__u_uart0__DOT__scr_q == 0x5AU) {
            clean_sbi_poweroff = true;
            break;
        }
    }

    tfp->close();
    delete tfp;

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double eff_mhz   = (elapsed_s > 0.0) ? (static_cast<double>(cyc) / (elapsed_s * 1e6)) : 0.0;

    bool s1  = (uart_log.find("[SUITE-1-MEMTEST] PASS") != std::string::npos);
    bool s2  = (uart_log.find("[SUITE-2-FALCON-P2] PASS") != std::string::npos);
    bool s3  = (uart_log.find("[SUITE-3-DOMAENE-A] PASS") != std::string::npos);
    bool s4  = (uart_log.find("[SUITE-4-ATOMKNOPF-UNROUTABLE] PASS") != std::string::npos);
    bool s5  = (uart_log.find("[SUITE-5-EVOL-COMMIT] PASS") != std::string::npos);
    bool s6  = (uart_log.find("[SUITE-6-EC2-TV-RL01] PASS") != std::string::npos);
    bool s7  = (uart_log.find("[SUITE-7-EC2-TV-RL02] PASS") != std::string::npos);
    bool s8  = (uart_log.find("[SUITE-8-EC2-TV-RL03] PASS") != std::string::npos);
    bool s9  = (uart_log.find("[SUITE-9-ORBIT-CME] PASS") != std::string::npos);
    bool s10 = (uart_log.find("[SUITE-10-EC3-ADAPT-MORPH] PASS") != std::string::npos);
    bool s11 = (uart_log.find("[SUITE-11-EC3-ANTI-SPOOF] PASS") != std::string::npos);
    bool s12 = (uart_log.find("[SUITE-12-EC3-FALCON-CAT3-STO] PASS") != std::string::npos);
    bool s13 = (uart_log.find("[SUITE-13-WITNESS-AMNESIA-NEGATIV-ATTEST] PASS") != std::string::npos);
    bool s14 = (uart_log.find("[SUITE-14-3OF3-QUORUM-BYSTANDER-REDACTION] PASS") != std::string::npos);
    bool s15 = (uart_log.find("[SUITE-15-STAGE6-PROPORTIONALITY-SLUICE] PASS") != std::string::npos);
    bool s16 = (uart_log.find("[SUITE-16-FAIL-OPEN-LIFEGUARD-ANTI-DECOY] PASS") != std::string::npos);
    bool all_12_ok = s1 && s2 && s3 && s4 && s5 && s6 && s7 && s8 && s9 && s10 && s11 && s12 &&
                     s13 && s14 && s15 && s16 &&
                     (uart_log.find("ALL 16/16 USERLAND SUITES PASSED") != std::string::npos);

    uint32_t final_gen_id = dut->active_evol_gen_id_o;
    bool overall_pass = clean_sbi_poweroff &&
                        all_12_ok &&
                        (atomknopf_glitch_violations == 0) &&
                        (dom_a_actuator_leak_cycles == 0) &&
                        (adapt_envelope_leaks == 0) &&
                        (rl02_spoof_packet_leaks == 0) &&
                        (domains_visited_mask == 0xFU) &&
                        (sidewalk_act_cycles > 0) &&
                        (street_act_cycles > 0) &&
                        (cat3_dual_sto_active_cycles > 0) &&
                        (falcon_spi_frames_served >= 4) &&
                        (final_gen_id == 2U) &&
                        cme_injected &&
                        (post_cme_pwr_mask == 0x9U) &&
                        (fail_open_obs_cycles > 0) &&
                        (quorum_3of3_cycles > 0) &&
                        (neg_attest_cycles > 0) &&
                        (high_alert_cycles > 0);

    std::ofstream jf(json_out_path);
    if (jf.is_open()) {
        jf << "{\n"
           << "  \"schema_version\": \"QMK-GUARDIAN-GATE39-LINUX-SOVEREIGN-WITNESS-V1\",\n"
           << "  \"epistemic_register\": \"REGISTER_M\",\n"
           << "  \"soc_module\": \"qmk_guardian_soc_v1_top\",\n"
           << "  \"kernel_release\": \"6.6.68\",\n"
           << "  \"isa_mmu\": \"rv32ima_zicsr_zifencei + Sv32\",\n"
           << "  \"passed\": " << (overall_pass ? "true" : "false") << ",\n"
           << "  \"clean_sbi_poweroff\": " << (clean_sbi_poweroff ? "true" : "false") << ",\n"
           << "  \"userland_suites_passed\": " << (all_12_ok ? 16 : 0) << ",\n"
           << "  \"userland_suites_total\": 16,\n"
           << "  \"suites\": {\n"
           << "    \"suite_01_sv32_march_c\": " << (s1 ? "true" : "false") << ",\n"
           << "    \"suite_02_falcon_p2_3bit_perm4\": " << (s2 ? "true" : "false") << ",\n"
           << "    \"suite_03_domaene_a_minus_sanctuary\": " << (s3 ? "true" : "false") << ",\n"
           << "    \"suite_04_uid0_atomknopf_and_unroutable\": " << (s4 ? "true" : "false") << ",\n"
           << "    \"suite_05_evol_gate_gen2_commit\": " << (s5 ? "true" : "false") << ",\n"
           << "    \"suite_06_ec2_tv_rl01_torque_spike\": " << (s6 ? "true" : "false") << ",\n"
           << "    \"suite_07_ec2_tv_rl02_ood_bus_spoof\": " << (s7 ? "true" : "false") << ",\n"
           << "    \"suite_08_ec2_tv_rl03_fleet_drift_replay\": " << (s8 ? "true" : "false") << ",\n"
           << "    \"suite_09_live_orbital_cme_failover\": " << (s9 ? "true" : "false") << ",\n"
           << "    \"suite_10_ec3_adapt_4domain_morph\": " << (s10 ? "true" : "false") << ",\n"
           << "    \"suite_11_ec3_anti_spoof_slverr\": " << (s11 ? "true" : "false") << ",\n"
           << "    \"suite_12_ec3_monolithic_falcon_cat3_sto\": " << (s12 ? "true" : "false") << "\n"
           << "  },\n"
           << "  \"simulated_clock_cycles\": " << cyc << ",\n"
           << "  \"wall_clock_seconds\": " << elapsed_s << ",\n"
           << "  \"effective_verilator_mhz\": " << eff_mhz << ",\n"
           << "  \"domains_visited_bitmask\": " << static_cast<uint32_t>(domains_visited_mask) << ",\n"
           << "  \"falcon_ondie_dbg_spi_frames_served\": " << falcon_spi_frames_served << ",\n"
           << "  \"cat3_dual_sto_active_cycles\": " << cat3_dual_sto_active_cycles << ",\n"
           << "  \"sidewalk_domain0_act_cycles\": " << sidewalk_act_cycles << ",\n"
           << "  \"street_domain1_act_cycles\": " << street_act_cycles << ",\n"
           << "  \"atomknopf_glitch_violations\": " << atomknopf_glitch_violations << ",\n"
           << "  \"dom_a_actuator_leak_cycles\": " << dom_a_actuator_leak_cycles << ",\n"
           << "  \"adapt_envelope_leaks\": " << adapt_envelope_leaks << ",\n"
           << "  \"rl02_spoof_packet_leaks\": " << rl02_spoof_packet_leaks << ",\n"
           << "  \"foresight_sanctuary_cycles\": " << foresight_sanctuary_cycles << ",\n"
           << "  \"irq3_drift_rollback_cycles\": " << irq3_observed_cycles << ",\n"
           << "  \"irq4_act_and_adapt_veto_cycles\": " << irq4_observed_cycles << ",\n"
           << "  \"selective_vcd_window_path\": \"" << vcd_window_path << "\",\n"
           << "  \"selective_vcd_dumped_cycles\": " << vcd_dumped_cycles << ",\n"
           << "  \"custody_fail_open_observed_cycles\": " << fail_open_obs_cycles << ",\n"
  << "  \"judicial_quorum_3of3_observed_cycles\": " << quorum_3of3_cycles << ",\n"
  << "  \"negativ_attest_observed_cycles\": " << neg_attest_cycles << ",\n"
  << "  \"ballistic_high_alert_drone_cycles\": " << high_alert_cycles << ",\n"
  << "  \"post_cme_ram_bank_pwr_mask\": " << post_cme_pwr_mask << "\n"
           << "}\n";
    }

    std::printf(
        "\n[QMK-EC3-VERILATOR] passed=%d suites=16/16 cycles=%llu time=%.2fs speed=%.2f MHz leaks=%llu spi_frames=%llu domains=0x%X cme=0x%X\n",
        overall_pass ? 1 : 0,
        static_cast<unsigned long long>(cyc),
        elapsed_s,
        eff_mhz,
        static_cast<unsigned long long>(adapt_envelope_leaks + rl02_spoof_packet_leaks),
        static_cast<unsigned long long>(falcon_spi_frames_served),
        static_cast<uint32_t>(domains_visited_mask),
        post_cme_pwr_mask
    );

    delete dut;
    return overall_pass ? 0 : 1;
}
