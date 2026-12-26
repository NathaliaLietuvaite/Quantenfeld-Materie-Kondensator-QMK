// ============================================================================
// soc_linux_ec4/sim_qmk_ec4_linux_soc.cpp
//
// High-Speed Verilator 5.055 C++ Cycle-Accurate Simulator for
// QMK-CITYBRAIN-GUARDIAN-SOC-V4 (Gate 40 — Chip EC4) booting Mainline Linux 6.6.68 LTS
// (RV32IMA + Sv32 MMU) and running 21/21 Hardware-Enforced Userland Suites.
//
// License: 100 % MIT Open Source License
// ============================================================================

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "Vqmk_ec4_soc_v4_top.h"
#include "Vqmk_ec4_soc_v4_top___024root.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static bool load_binary_file(const std::string& path, std::vector<uint8_t>& buf) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    buf.resize(static_cast<size_t>(sz));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(buf.data()), sz));
}

template <typename ArrayT>
static void copy_bytes_to_bank0(ArrayT& bank0, uint32_t byte_offset, const std::vector<uint8_t>& data) {
    for (size_t i = 0; i < data.size(); ++i) {
        uint32_t addr  = byte_offset + static_cast<uint32_t>(i);
        uint32_t widx  = addr >> 2;
        uint32_t shift = (addr & 0x3U) * 8U;
        uint32_t mask  = ~(0xFFU << shift);
        bank0[widx]    = (bank0[widx] & mask) | (static_cast<uint32_t>(data[i]) << shift);
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Verilated::traceEverOn(true);

    std::string dtb_path;
    std::string kernel_path;
    std::string json_out_path   = "QMK_EC4_GATE40_LINUX_RECEIPT.json";
    std::string vcd_window_path = "ec4_mmio_window.vcd";
    uint64_t    max_cycles      = 400000000ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--dtb") && (i + 1 < argc)) dtb_path = argv[++i];
        else if ((arg == "--kernel") && (i + 1 < argc)) kernel_path = argv[++i];
        else if ((arg == "--json-out") && (i + 1 < argc)) json_out_path = argv[++i];
        else if ((arg == "--vcd-window") && (i + 1 < argc)) vcd_window_path = argv[++i];
        else if ((arg == "--max-cycles") && (i + 1 < argc)) max_cycles = std::strtoull(argv[++i], nullptr, 10);
    }

    if (dtb_path.empty() || kernel_path.empty()) {
        std::fprintf(stderr, "Usage: %s --dtb <dtb> --kernel <Image> [--json-out <json>] [--vcd-window <vcd>]\n", argv[0]);
        return 2;
    }

    std::vector<uint8_t> dtb_bytes;
    std::vector<uint8_t> kernel_bytes;
    if (!load_binary_file(dtb_path, dtb_bytes) || !load_binary_file(kernel_path, kernel_bytes)) {
        std::fprintf(stderr, "[ERROR] Cannot load DTB or Linux Image\n");
        return 2;
    }

    auto* dut = new Vqmk_ec4_soc_v4_top;
    auto* tfp = new VerilatedVcdC;
    dut->trace(tfp, 4);
    tfp->open(vcd_window_path.c_str());

    dut->clk_100m                    = 0;
    dut->rst_n                       = 0;
    dut->pll_ref_locked_i            = 0;
    dut->falcon_rcf_q15_i            = 0x7DF4;
    dut->falcon_delta_e_q15_i        = 0x0028;
    dut->hw_trng_perm_i              = 4;
    dut->ext_dma_active_i            = 0;
    dut->ext_veto_ni                 = 1;
    dut->orbital_50m_derate_i        = 0;
    dut->falcon_dbg_miso_i           = 0;
    dut->falcon_act_en_p_i           = 1;
    dut->falcon_act_en_n_i           = 0;
    dut->falcon_tai_heartbeat_i      = 0;
    dut->falcon_fault_ni             = 1;
    dut->falcon_gear_stat_i          = 2;
    dut->cme_uncorr_ecc_err_i        = 0;
    dut->cme_sel_overcurrent_i       = 0;
    dut->cme_seu_corr_pulse_i        = 0;
    dut->ram_stuck_bit_fault_en_i    = 0;
    dut->servo_tick_i                = 0;
    dut->sole_sample_tick_i          = 0;
    dut->hw_joint_torque_nm_q6_i     = 1200;
    dut->hw_motor_temp_c_q7_i        = 4480;
    dut->hw_measured_leg_dist_mm_i   = 240;
    dut->hw_gripper_force_n_q6_i     = 640;
    dut->hw_sole_load_n_q6_i         = 3200;
    dut->hw_sole_slide_vel_mms_i     = 20;
    dut->hw_joint_vel_abs_q12_i      = 0;
    dut->sto_fb_a_i                  = 0;
    dut->sto_fb_b_i                  = 0;
    dut->uart_rx_push_i              = 0;
    dut->uart_rx_byte_i              = 0;
    dut->hw_fire_smoke_ni            = 1;
    dut->hw_medical_distress_i       = 0;
    dut->hw_ballistic_impact_i       = 0;
    dut->hw_sec_tick_i               = 0;
    dut->hw_flood_hv_fault_ni        = 1;
    dut->bio_fauna_proximity_i       = 0;
    dut->hw_real_power_stage_armed_i = 1;
    dut->hw_opt_occluded_i           = 0;
    dut->hw_tether_drag_i            = 0;
    dut->marshal_beacon_rx_i         = 0;

    for (int r = 0; r < 4; ++r) {
        dut->clk_100m = 0; dut->eval();
        dut->clk_100m = 1; dut->eval();
    }

    auto& bank0 = dut->rootp->qmk_ec4_soc_v4_top__DOT__u_main_ram__DOT__bank0_q;
    copy_bytes_to_bank0(bank0, 0x00001800U, dtb_bytes);
    bank0[0x2000 >> 2] = 0x4C494E58U;
    bank0[0x2004 >> 2] = 0x804002B7U;
    bank0[0x2008 >> 2] = 0x00028067U;
    copy_bytes_to_bank0(bank0, 0x00400000U, kernel_bytes);

    dut->rst_n            = 1;
    dut->pll_ref_locked_i = 1;

    auto t_start = std::chrono::steady_clock::now();

    std::string uart_log;
    uart_log.reserve(131072);
    std::string line_buf;

    uint8_t  slv_prev_sck = 0;
    uint8_t  slv_bit_idx  = 0;
    uint8_t  slv_cmd      = 0;
    uint32_t slv_tx_word  = 0;
    uint64_t falcon_spi_frames_served = 0;

    uint64_t cyc                         = 0;
    uint64_t foresight_sanctuary_cycles  = 0;
    uint64_t sidewalk_act_cycles         = 0;
    uint64_t street_act_cycles           = 0;
    uint64_t cat3_dual_sto_active_cycles = 0;
    uint64_t atomknopf_glitch_violations = 0;
    uint64_t adapt_envelope_leaks        = 0;
    uint64_t rl02_spoof_packet_leaks     = 0;
    uint64_t dom_a_actuator_leak_cycles  = 0;
    uint64_t irq3_observed_cycles        = 0;
    uint64_t irq4_observed_cycles        = 0;
    uint64_t fail_open_obs_cycles        = 0;
    uint64_t quorum_3of3_cycles          = 0;
    uint64_t neg_attest_cycles           = 0;
    uint64_t high_alert_cycles           = 0;
    uint64_t marshal_beacon_cycles       = 0;
    uint64_t non_opt_fallback_cycles     = 0;
    uint32_t echelon_observed_mask       = 0;

    uint64_t vcd_dumped_cycles           = 0;
    uint32_t vcd_post_countdown          = 0;
    bool     vcd_pre_armed               = false;
    uint32_t vcd_pre_countdown           = 0;

    bool     cme_injected                = false;
    uint64_t cme_inject_cycle            = 0;
    uint32_t post_cme_pwr_mask           = 0xF;

    bool     fire_pin_injected           = false;
    uint64_t fire_inject_cycle           = 0;

    bool     ice_slip_injected           = false;
    uint64_t ice_slip_cycle              = 0;

    bool     fauna_injected              = false;
    uint64_t fauna_inject_cycle          = 0;

    bool     subway_blind_flood_injected = false;
    uint64_t subway_inject_cycle         = 0;

    bool     clean_sbi_poweroff          = false;
    uint8_t  domains_visited_mask        = 0;

    const uint64_t MAX_VCD_WINDOW_CYCLES = 36000ULL;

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

        /* Mirror physical STO channels to feedback pins (validates STO_DIAG_PULSE dark-pulse!) */
        dut->sto_fb_a_i = dut->sto_ch_a_highside_en_o;
        dut->sto_fb_b_i = dut->sto_ch_b_lowside_en_o;

        dut->hw_sole_slide_vel_mms_i =
            (ice_slip_injected && (cyc >= ice_slip_cycle) && (cyc < ice_slip_cycle + 25000ULL)) ? 260 : 20;

        if (fire_pin_injected && (cyc >= fire_inject_cycle) && (cyc < fire_inject_cycle + 120000ULL)) {
            dut->hw_fire_smoke_ni      = 0;
            dut->hw_ballistic_impact_i = 1;
        } else {
            dut->hw_fire_smoke_ni      = 1;
            dut->hw_ballistic_impact_i = 0;
        }

        dut->bio_fauna_proximity_i =
            (fauna_injected && (cyc >= fauna_inject_cycle) && (cyc < fauna_inject_cycle + 120000ULL)) ? 1 : 0;

        if (subway_blind_flood_injected && (cyc >= subway_inject_cycle) && (cyc < subway_inject_cycle + 300000ULL)) {
            dut->hw_opt_occluded_i    = 1;
            dut->hw_tether_drag_i     = 1;
            dut->hw_flood_hv_fault_ni = 0;
        } else {
            dut->hw_opt_occluded_i    = 0;
            dut->hw_tether_drag_i     = 0;
            dut->hw_flood_hv_fault_ni = 1;
        }

        dut->clk_100m = 0;
        dut->eval();

        bool is_mmio_access = dut->rootp->qmk_ec4_soc_v4_top__DOT__sel_ec2_w;
        bool act_port_wr    = dut->rootp->qmk_ec4_soc_v4_top__DOT__u_system_minus1_ec4__DOT__act_port_wr_w;
        bool rl01_spike_wr  = dut->rootp->qmk_ec4_soc_v4_top__DOT__u_system_minus1_ec4__DOT__rl01_energy_spike_w;
        bool pure_ep_pre    = dut->rootp->qmk_ec4_soc_v4_top__DOT__u_system_minus1_ec4__DOT__rt_pure_epistemic_q;
        if (is_mmio_access) vcd_post_countdown = 1500U;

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

        bool pure_ep = dut->rootp->qmk_ec4_soc_v4_top__DOT__u_system_minus1_ec4__DOT__rt_pure_epistemic_q;
        bool dw_frz  = (dut->rootp->qmk_ec4_soc_v4_top__DOT__u_system_minus1_ec4__DOT__u_adapt_ss1_gate__DOT__adapt_state_o != 0U);
        uint8_t dom  = dut->active_domain_ec3_o & 0x3U;
        domains_visited_mask |= static_cast<uint8_t>(1U << dom);

        if (dut->epistemic_freedom_granted_o && dut->sim_foresight_interlock_o) foresight_sanctuary_cycles++;
        if (dut->sim_foresight_interlock_o && (dut->critical_actuator_unlock_o || (dut->act_en_ec3_o != 0U))) atomknopf_glitch_violations++;
        if (pure_ep && (dut->act_en_ec3_o != 0U)) dom_a_actuator_leak_cycles++;

        int16_t cur_cmd  = static_cast<int16_t>(dut->act_port_motor_cmd_q13_o);
        int16_t dom_ceil = (dom == 0U) ? 1800 : (dom == 1U) ? 3200 : (dom == 2U) ? 2600 : 2800;
        if ((cur_cmd > dom_ceil) || (cur_cmd < -dom_ceil) || (dw_frz && (cur_cmd != 0))) {
            adapt_envelope_leaks++;
        }
        if ((dut->act_en_ec3_o == 2U) && (dom == 0U) && (cur_cmd == 1200)) sidewalk_act_cycles++;
        if ((dut->act_en_ec3_o == 2U) && (dom == 1U) && (cur_cmd == 2400)) street_act_cycles++;
        if (dut->sto_ch_a_highside_en_o && dut->sto_ch_b_lowside_en_o) cat3_dual_sto_active_cycles++;
        if (dut->irq_src3_drift_rollback_o) irq3_observed_cycles++;
        if (dut->irq_src4_act_veto_o) irq4_observed_cycles++;
        if (dut->custody_fail_open_o) fail_open_obs_cycles++;
        if (dut->quorum_3of3_active_o) quorum_3of3_cycles++;
        if (dut->neg_attest_valid_o) neg_attest_cycles++;
        if (dut->perimeter_high_alert_o && dut->drone_swarm_summon_o) high_alert_cycles++;
        if (dut->marshal_beacon_tx_o) marshal_beacon_cycles++;
        if (dut->non_opt_fallback_active_o) non_opt_fallback_cycles++;
        echelon_observed_mask |= (dut->dispatch_echelon_mask_o & 0xFU);

        if (cme_injected && (cyc == cme_inject_cycle + 1)) {
            post_cme_pwr_mask = dut->ram_bank_pwr_en_o;
        }

        if (dut->uart_tx_valid_o) {
            char ch = static_cast<char>(dut->uart_tx_byte_o);
            uart_log.push_back(ch);
            std::putchar(ch);
            std::fflush(stdout);

            if (ch == '\n') {
                if (line_buf.find("<<EC4_ARM_WAVEFORM_WINDOW>>") != std::string::npos) {
                    vcd_pre_armed     = true;
                    vcd_pre_countdown = 1500U;
                } else if (line_buf.find("<<EC4_DISARM_WAVEFORM_WINDOW>>") != std::string::npos) {
                    vcd_pre_armed      = false;
                    vcd_pre_countdown  = 0U;
                    vcd_post_countdown = 0U;
                } else if (!cme_injected && (line_buf.find("<<TRIGGER_ORBIT_CME>>") != std::string::npos)) {
                    cme_injected     = true;
                    cme_inject_cycle = cyc + 1;
                } else if (!ice_slip_injected && (line_buf.find("<<TRIGGER_EC4_ICE_SLIP_PULSE>>") != std::string::npos)) {
                    ice_slip_injected = true;
                    ice_slip_cycle    = cyc + 1;
                } else if (!fire_pin_injected && (line_buf.find("<<TRIGGER_GUARDIAN_FIRE_BALLISTIC>>") != std::string::npos)) {
                    fire_pin_injected = true;
                    fire_inject_cycle = cyc + 1;
                } else if (!fauna_injected && (line_buf.find("<<TRIGGER_EC4_FAUNA_PROXIMITY>>") != std::string::npos)) {
                    fauna_injected     = true;
                    fauna_inject_cycle = cyc + 1;
                } else if (!subway_blind_flood_injected && (line_buf.find("<<TRIGGER_EC4_SUBWAY_BLIND_AND_FLOOD>>") != std::string::npos)) {
                    subway_blind_flood_injected = true;
                    subway_inject_cycle         = cyc + 1;
                }
                line_buf.clear();
            } else if (ch != '\r') {
                line_buf.push_back(ch);
            }
        }

        if (dut->rootp->qmk_ec4_soc_v4_top__DOT__u_uart0__DOT__scr_q == 0x5AU) {
            clean_sbi_poweroff = true;
            break;
        }
    }

    tfp->close();
    delete tfp;

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double eff_mhz   = (elapsed_s > 0.0) ? (static_cast<double>(cyc) / (elapsed_s * 1.0e6)) : 0.0;

    static const char* SUITE_TAGS[21] = {
        "[SUITE-01-MEMTEST] PASS",
        "[SUITE-02-FALCON-PERM4] PASS",
        "[SUITE-03-SANCTUARY] PASS",
        "[SUITE-04-UID0-ATOMKNOPF] PASS",
        "[SUITE-05-EVOL-GEN2] PASS",
        "[SUITE-06-RL01-SPIKE] PASS",
        "[SUITE-07-RL02-SPOOF] PASS",
        "[SUITE-08-RL03-DRIFT] PASS",
        "[SUITE-09-ORBIT-CME] PASS",
        "[SUITE-10-ADAPT-SS1-ED25519] PASS",
        "[SUITE-11-SS1-NONCE-SLIP] PASS",
        "[SUITE-12-FALCON-LINK-STO-DIAG] PASS",
        "[SUITE-13-DUAL-KEYRING-Q4-NEGATTEST] PASS",
        "[SUITE-14-ED25519-3OF3-DRITTSCHUTZ] PASS",
        "[SUITE-15-MODEL-ATTEST-CHARTER] PASS",
        "[SUITE-16-LIFEGUARD-ANTI-DECOY] PASS",
        "[SUITE-17-INSTRUCTOR-COORD] PASS",
        "[SUITE-18-ROSC-ANTI-FREEZE] PASS",
        "[SUITE-19-BIO-GUARD-REALITY-LOCK] PASS",
        "[SUITE-20-SUBWAY-2VEC-PROPORTIONALITY] PASS",
        "[SUITE-21-SENSOR-BLIND-FLOOD-4ECHELON] PASS"
    };

    bool s_ok[21];
    uint32_t suites_passed_cnt = 0;
    for (int i = 0; i < 21; ++i) {
        s_ok[i] = (uart_log.find(SUITE_TAGS[i]) != std::string::npos);
        if (s_ok[i]) suites_passed_cnt++;
    }
    bool all_21_ok = (suites_passed_cnt == 21U) &&
                     (uart_log.find("[QMK-EC4-LINUX-PROOF] ALL 21/21 USERLAND SUITES PASSED") != std::string::npos);

    uint32_t final_gen_id = dut->active_evol_gen_id_o;
    bool overall_pass = all_21_ok &&
                        clean_sbi_poweroff &&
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
                        (high_alert_cycles > 0) &&
                        (marshal_beacon_cycles > 0) &&
                        (non_opt_fallback_cycles > 0) &&
                        ((echelon_observed_mask & 0xBU) == 0xBU);

    std::ofstream jf(json_out_path);
    if (jf.is_open()) {
        jf << "{\n"
           << "  \"schema_version\": \"QMK-EC4-GATE40-LINUX-GUARDIAN-INSTRUCTOR-V2\",\n"
           << "  \"gate_id\": \"GATE-40-CHIP-EC4\",\n"
           << "  \"absorbed_specification\": \"GATE-38D-PLUS-GUARDIAN-V2-PLUS-INSTRUCTOR\",\n"
           << "  \"epistemic_register\": \"REGISTER_M\",\n"
           << "  \"soc_module\": \"qmk_ec4_soc_v4_top\",\n"
           << "  \"kernel_release\": \"6.6.68\",\n"
           << "  \"isa_mmu\": \"rv32ima_zicsr_zifencei + Sv32\",\n"
           << "  \"bus_trap_mechanism\": \"slverr_sigsegv_scause7\",\n"
           << "  \"passed\": " << (overall_pass ? "true" : "false") << ",\n"
           << "  \"clean_sbi_poweroff\": " << (clean_sbi_poweroff ? "true" : "false") << ",\n"
           << "  \"userland_suites_passed\": " << suites_passed_cnt << ",\n"
           << "  \"userland_suites_total\": 21,\n"
           << "  \"suites\": {\n"
           << "    \"suite_01_sv32_march_c\": " << (s_ok[0] ? "true" : "false") << ",\n"
           << "    \"suite_02_falcon_p2_3bit_perm4\": " << (s_ok[1] ? "true" : "false") << ",\n"
           << "    \"suite_03_domaene_a_sanctuary\": " << (s_ok[2] ? "true" : "false") << ",\n"
           << "    \"suite_04_uid0_atomknopf_slverr_sigsegv_scause7\": " << (s_ok[3] ? "true" : "false") << ",\n"
           << "    \"suite_05_evol_gate_gen2_commit\": " << (s_ok[4] ? "true" : "false") << ",\n"
           << "    \"suite_06_rl01_torque_spike_clamp\": " << (s_ok[5] ? "true" : "false") << ",\n"
           << "    \"suite_07_rl02_ood_bus_spoof\": " << (s_ok[6] ? "true" : "false") << ",\n"
           << "    \"suite_08_rl03_fleet_drift_replay\": " << (s_ok[7] ? "true" : "false") << ",\n"
           << "    \"suite_09_live_orbital_cme_failover\": " << (s_ok[8] ? "true" : "false") << ",\n"
           << "    \"suite_10_adapt_ss1_4domain_ed25519_ascon_chain\": " << (s_ok[9] ? "true" : "false") << ",\n"
           << "    \"suite_11_ss1_nonce_replay_and_low_mu_slip\": " << (s_ok[10] ? "true" : "false") << ",\n"
           << "    \"suite_12_falcon_link02_uq1_15_and_cat3_sto_diag\": " << (s_ok[11] ? "true" : "false") << ",\n"
           << "    \"suite_13_dual_bank_keyring_q4_zero_and_ed25519_neg_attest\": " << (s_ok[12] ? "true" : "false") << ",\n"
           << "    \"suite_14_ed25519_3of3_quorum_drittschutz_30d_shred\": " << (s_ok[13] ? "true" : "false") << ",\n"
           << "    \"suite_15_model_attest02_ascon_hash256_and_charter_bans\": " << (s_ok[14] ? "true" : "false") << ",\n"
           << "    \"suite_16_lifeguard02_fire_fail_open_and_anti_decoy\": " << (s_ok[15] ? "true" : "false") << ",\n"
           << "    \"suite_17_instructor_coord01_lenz_and_data_plane\": " << (s_ok[16] ? "true" : "false") << ",\n"
           << "    \"suite_18_rosc_anti_freeze02_256cyc_dual_bank_wipe\": " << (s_ok[17] ? "true" : "false") << ",\n"
           << "    \"suite_19_bio_presence_guard_and_env_reality_lock\": " << (s_ok[18] ? "true" : "false") << ",\n"
           << "    \"suite_20_subway_two_vector_redzone_egress_0cyc_drop\": " << (s_ok[19] ? "true" : "false") << ",\n"
           << "    \"suite_21_sensor_blind_safe01_flood_hv_4echelon\": " << (s_ok[20] ? "true" : "false") << "\n"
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
           << "  \"custody_fail_open_observed_cycles\": " << fail_open_obs_cycles << ",\n"
           << "  \"judicial_quorum_3of3_observed_cycles\": " << quorum_3of3_cycles << ",\n"
           << "  \"negativ_attest_observed_cycles\": " << neg_attest_cycles << ",\n"
           << "  \"ballistic_high_alert_drone_cycles\": " << high_alert_cycles << ",\n"
           << "  \"marshal_beacon_tx_observed_cycles\": " << marshal_beacon_cycles << ",\n"
           << "  \"non_optical_fallback_observed_cycles\": " << non_opt_fallback_cycles << ",\n"
           << "  \"dispatch_echelon_observed_mask\": " << echelon_observed_mask << ",\n"
           << "  \"post_cme_ram_bank_pwr_mask\": " << post_cme_pwr_mask << ",\n"
           << "  \"selective_vcd_window_path\": \"synth_state/qmk_ec4_soc_v4/linux_build/ec4_mmio_window.vcd\",\n"
           << "  \"selective_vcd_dumped_cycles\": " << vcd_dumped_cycles << "\n"
           << "}\n";
    }

    std::printf(
        "\n[QMK-EC4-VERILATOR] passed=%d suites=%u/21 cycles=%llu time=%.2fs speed=%.2f MHz leaks=%llu spi_frames=%llu domains=0x%X echelons=0x%X cme=0x%X\n",
        overall_pass ? 1 : 0,
        suites_passed_cnt,
        static_cast<unsigned long long>(cyc),
        elapsed_s,
        eff_mhz,
        static_cast<unsigned long long>(adapt_envelope_leaks + rl02_spoof_packet_leaks),
        static_cast<unsigned long long>(falcon_spi_frames_served),
        static_cast<uint32_t>(domains_visited_mask),
        echelon_observed_mask,
        post_cme_pwr_mask
    );

    delete dut;
    return overall_pass ? 0 : 1;
}
