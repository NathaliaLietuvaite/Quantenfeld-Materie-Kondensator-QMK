# QMK & V-MAX-12 SystemVerilog RTL Controllers (`rtl/`)

Synthesizable IEEE 1800-2017 SystemVerilog phase-conjugate, single-dimer QND, `12`-channel Twin-Anchor Intercom, `4`-Stage Holodeck, and `System -1` `ROBOT-GATE-01` humanoid hardware supervisors anchored to the frozen Class-1 **`FALCON V7.0.2`** (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`) architecture.

## Verified Modules

| File | Target Spec | Role & Verification Scope (`REGISTER_M`) |
| :--- | :---: | :--- |
| [`soc/qmk_sovereign_soc_sg13g2_asic.sv`](soc/qmk_sovereign_soc_sg13g2_asic.sv) | **`QMK-SOVEREIGN-SOC-V1` (`SG13G2`)** | Physical `IHP SG13G2 130 nm` 5-SRAM Tape-Out Top-Level (`1728 × 1280 µm` = `2.212 mm²` die, `49,862` cells, `0` latches, `1× RM_IHPSG13_1P_2048x32_c2_bm_bist` + `4× RM_IHPSG13_1P_256x32_c2_bm_bist`, `0` DRT & `0` KLayout FEOL/BEOL/Antenna DRC violations, `87.72 MHz` typ / `33.31 mW` VCD power). |
| [`soc/tb_qmk_sovereign_soc_sg13g2_asic.sv`](soc/tb_qmk_sovereign_soc_sg13g2_asic.sv) | **`QMK-SOVEREIGN-SOC-V1` (`SG13G2`)** | Pin-only `12/12` self-checking testbench verifying BOTH pre-synthesis 5-SRAM RTL and flattened post-route `IHP SG13G2` gate-level netlists (`x_err = 0` + VCD activity export). |
| [`soc/qmk_sovereign_soc_top.sv`](soc/qmk_sovereign_soc_top.sv) | **`QMK-SOVEREIGN-SOC-V1`** | `100.0 MHz` Unified `100 % MIT` RISC-V (`RV32IMA + Sv32`) & `System -1` Guardian SoC Top-Level: integrates `qmk_rv32ima_core`, `qmk_boot_rom`, `CLINT`, `PLIC`, `UART16550`, `Sanctuary SRAM`, `4`-Bank Radiation-Gated RAM, and `qmk_system_minus1_mmio`. |
| [`soc/tb_qmk_sovereign_soc_top.sv`](soc/tb_qmk_sovereign_soc_top.sv) | **`QMK-SOVEREIGN-SOC-V1`** | Self-checking `14/14` end-to-end SoC boot & red-team testbench (March-C- BIST bank-2 defect isolation, `Sv32` S-Mode paging, `0.0 ns` Atomknopf exploit block, mid-flight CME, `"LINX"` kernel handover). |
| [`soc/qmk_rv32ima_core.sv`](soc/qmk_rv32ima_core.sv) | **`QMK-SOVEREIGN-SOC-V1`** | `100.0 MHz` Linux-capable `32`-Bit `RV32IMA_Zicsr_Zifencei` core (`M/S/U` modes, `medeleg`/`mideleg`, hardware `2`-level `Sv32` MMU page-table walker, cross-page `Zicclsm` unaligned Load/Store engine, `LR.W`/`SC.W`/`AMO*.W`, single-unit `64`-bit `RV32M`). |
| [`soc/qmk_boot_rom.sv`](soc/qmk_boot_rom.sv) | **`QMK-SOVEREIGN-SOC-V1`** | Synthesizable `16 KB` Boot-ROM (`397` `RV32IMA` words generated deterministically by `qmk_soc/riscv_bist_firmware.py`: March-C- BIST, Nonce-DIT-2 Stage-6 calibration, M-Mode `SBI v0.2` trap handler, and S-Mode Mainline Linux 6.6 LTS handover). |
| [`soc/qmk_soc_peripherals.sv`](soc/qmk_soc_peripherals.sv) | **`QMK-SOVEREIGN-SOC-V1`** | Domain-A `CLINT` (`0x0200_0000`), `PLIC` (`0x0C00_0000`), `NS16550A` `UART0` (`0x1000_0000`), `Sanctuary SRAM` (`0x2000_0000`), and `4`-Bank Radiation-Gated Main RAM (`0x8000_0000`). |
| [`soc/qmk_system_minus1_mmio.sv`](soc/qmk_system_minus1_mmio.sv) | **`QMK-SOVEREIGN-SOC-V1`** | `100.0 MHz` Unified `32`-Bit RISC-V Causal Firewall & `System -1` MMIO Spine: hardware-enforced `hw_ext_bus_idle_o`, sticky counterfactual foresight interlock (`H_sim > 0 -> VETO`), unified `FALCON` + `RAD-BANK-GUARD` + `STAGE6-BOOT-01 (REV-1.2)` + `ACPA` + `ROBOT-GATE-01` `0`-cycle critical actuator lock. |
| [`soc/tb_qmk_system_minus1_mmio.sv`](soc/tb_qmk_system_minus1_mmio.sv) | **`QMK-SOVEREIGN-SOC-V1`** | Self-checking `12/12` hardware assertion testbench (Sanctuary foresight, Linux `root` Atomknopf exploit block, CME mid-flight bank switchover). |
| [`soc/qmk_rad_bank_guard.sv`](soc/qmk_rad_bank_guard.sv) | **`QMK-SOVEREIGN-SOC-V1`** | `100.0 MHz` `RAD-BANK-GUARD` Orbital CME Fault-Tolerant `4`-Bank RAM Isolation, `< 10 ns` `SEL`/`DED` Power Quench, SECDED `SEU` Scrub Counter, and Zero-Hole Logical-to-Physical Bank Remapper (`2/4` Linux quorum, `1/4` `SAIP` survival, `0/4` fail-closed). |
| [`soc/tb_qmk_rad_bank_guard.sv`](soc/tb_qmk_rad_bank_guard.sv) | **`QMK-SOVEREIGN-SOC-V1`** | Self-checking `10/10` hardware assertion testbench (`0-LSB` matched to `HardwareRadBankGuardModel`). |
| [`stage6_ethical_bootstrap_gate.sv`](stage6_ethical_bootstrap_gate.sv) | **`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP`** | `100.0 MHz` `System -1` Nonce-Permuted Cold-Boot (`t = 0`) Kohlberg Stage-6 Calibration FSM, Bus-Isolated Epistemic/Falsifiable-Physics Sanctuary & Counterfactual Foresight Interlock (`STAGE6-BOOT-01`, `REV-1.2`): permutes 4-probe `DIT-2` handshake via `boot_challenge_nonce_i[1:0]` (`P-Score >= 16'h799A`), keeps counterfactual `H_sim > 0` `100 %` uncensored in thought (`act_en_o = 2'b00`), locks physical execution via `sim_foresight_interlock_o`, and exposes dual `current_p_score_q15_o` / `peak_gstar_pscore_q15_o` telemetry. |
| [`tb_stage6_ethical_bootstrap_gate.sv`](tb_stage6_ethical_bootstrap_gate.sv) | **`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP`** | Self-checking `16/16` hardware assertion testbench (`0-LSB` matched to `HardwareStage6BootstrapModel`). |
| [`acpa_physics_oracle_gate.sv`](acpa_physics_oracle_gate.sv) | **`PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE`** | `100.0 MHz` `System -1` `ACPA` & `ODOS-3` Noether-Residual Physics Oracle (`REV-1.1`): `0`-cycle 4-channel `UQ1.15` conservation-law aggregator (`mass + momentum + energy + Maxwell <= 16'h0666`), `V700M` `ODOS-3` competence self-refusal & `SAIP` deterministic fallback mux (`P_+1 -> P_0 / P_-1`), autopoietic `+16'h0040` RCF tightening after `3` consecutive vetoes, and `INV-ACPA-04` Constitutional Morphogenesis anti-tumor hardware guard. |
| [`tb_acpa_physics_oracle_gate.sv`](tb_acpa_physics_oracle_gate.sv) | **`PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE`** | Self-checking `12/12` hardware assertion testbench (`0-LSB` matched to `HardwareAcpaPhysicsOracleModel`). |
| [`robot_odos_supervisor.sv`](robot_odos_supervisor.sv) | **`PQMS-ODOS-MTSC-V-MAX-12-ROBOT`** | `100.0 MHz` `System -1` `ROBOT-GATE-01` Humanoid Hardware Supervisor (`REV-1.1`): `IEC 61800-5-2` `0`-cycle split between `power_sto_release_n` (`STO` `< 9.0 ns` `CoolGaN` crowbar on `Bit 0, 2, 4, 5`: clock/reset, `UQ1.15` `16'h0666` `Delta-E`, `85.0 °C` motor thermal/torque ceiling, physical leg crash `< 110 mm`), `policy_bypass_n` (`SS1/SS2` energized-leg arrest on `Bit 1` watchdog -> `Safe-Idle`, `Bit 3` `NCT-GATE-01` CHSH drop -> `Safe-Idle`, `Bit 6` gripper overload, and `Bit 7` `7`-sample `3.5 ms` debounced 4-zone sole slip -> `Safe-Crouch`), and isolated `gripper_power_release_n` + stance-aware symmetric capsule guard (`stance_right_i`, `|Δx| < 140 mm`) + 24-bit Hannaford-Ryu energy tank + 3-bit ZMQ tactile status flags. |
| [`tb_robot_odos_supervisor.sv`](tb_robot_odos_supervisor.sv) | **`PQMS-ODOS-MTSC-V-MAX-12-ROBOT`** | Self-checking `14/14` hardware assertion testbench (`0-LSB` matched to `HardwareRobotOdosSupervisorModel`). |
| [`qmk_holodeck_avatar_ctrl.sv`](qmk_holodeck_avatar_ctrl.sv) | **`QMK-HOLODECK-AVATAR`** | `100.0 MHz` `4`-Stage Multimodal Holodeck & Dual-Bubble Telepresence Spine (`UQ1.15` `16'h0666`, 24-bit TDPC tank, Lyapunov parallax slew, `0`-cycle `ODOS` Body-Shield). |
| [`tb_qmk_holodeck_avatar_ctrl.sv`](tb_qmk_holodeck_avatar_ctrl.sv) | **`QMK-HOLODECK-AVATAR`** | Self-checking `11/11` hardware assertion testbench (`0-LSB` matched to `HardwareHolodeckAvatarCtrlModel`). |
| [`qmk_v12_n_twin_intercom.sv`](qmk_v12_n_twin_intercom.sv) | **`QMK-RVC-V12`** | `100.0 MHz` `12`-channel Twin-Anchor QND Intercom Spine (`INV_12_Q16 = 5461`, anti-clone/stuck-bus cutoff, `12` `Q2.14` PI antipodal EOM drivers). |
| [`tb_qmk_v12_n_twin_intercom.sv`](tb_qmk_v12_n_twin_intercom.sv) | **`QMK-RVC-V12`** | Self-checking `8/8` hardware assertion testbench (`0-LSB` matched to `HardwareTwinIntercom12Model`). |
| [`qmk_v11_qnd_cavity_controller.sv`](qmk_v11_qnd_cavity_controller.sv) | `QMK-RVC-V11` | `100.0 MHz` single-dimer shift-only `Q2.14` PI dispersive QND regulator + `0`-cycle ODOS cutoff. |
| [`tb_qmk_v11_qnd_cavity_controller.sv`](tb_qmk_v11_qnd_cavity_controller.sv) | `QMK-RVC-V11` | Self-checking `6/6` hardware assertion testbench. |
| [`qmk_v10_voxel_synthesizer.sv`](qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | `512`-pair (`1,024`-channel) antipodal phase-conjugate register bank + `0`-cycle ODOS cutoff. |
| [`tb_qmk_v10_voxel_synthesizer.sv`](tb_qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | Self-checking `5/5` hardware assertion testbench. |

## Local Verification Commands (`REGISTER_M` — `120/120` Assertions, `0` Warnings)

```bash
verilator --lint-only -Wall -sv --top-module qmk_sovereign_soc_sg13g2_asic rtl/stage6_ethical_bootstrap_gate.sv rtl/acpa_physics_oracle_gate.sv rtl/robot_odos_supervisor.sv rtl/soc/qmk_rad_bank_guard.sv rtl/soc/qmk_system_minus1_mmio.sv rtl/soc/qmk_rv32ima_core.sv rtl/soc/qmk_boot_rom.sv rtl/soc/qmk_soc_peripherals.sv rtl/soc/qmk_sovereign_soc_sg13g2_asic.sv
verilator --lint-only -Wall -sv --top-module qmk_sovereign_soc_top rtl/stage6_ethical_bootstrap_gate.sv rtl/acpa_physics_oracle_gate.sv rtl/robot_odos_supervisor.sv rtl/soc/qmk_rad_bank_guard.sv rtl/soc/qmk_system_minus1_mmio.sv rtl/soc/qmk_rv32ima_core.sv rtl/soc/qmk_boot_rom.sv rtl/soc/qmk_soc_peripherals.sv rtl/soc/qmk_sovereign_soc_top.sv
verilator --lint-only -Wall -sv rtl/soc/qmk_rad_bank_guard.sv
verilator --lint-only -Wall -sv --top-module qmk_system_minus1_mmio rtl/stage6_ethical_bootstrap_gate.sv rtl/acpa_physics_oracle_gate.sv rtl/robot_odos_supervisor.sv rtl/soc/qmk_rad_bank_guard.sv rtl/soc/qmk_system_minus1_mmio.sv
verilator --lint-only -Wall -sv rtl/stage6_ethical_bootstrap_gate.sv
verilator --lint-only -Wall -sv rtl/acpa_physics_oracle_gate.sv
verilator --lint-only -Wall -sv rtl/robot_odos_supervisor.sv
verilator --lint-only -Wall -sv rtl/qmk_holodeck_avatar_ctrl.sv
verilator --lint-only -Wall -sv rtl/qmk_v12_n_twin_intercom.sv
verilator --lint-only -Wall -sv rtl/qmk_v11_qnd_cavity_controller.sv
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv

iverilog -g2012 -o /tmp/qmk_soc_top_tb.vvp rtl/stage6_ethical_bootstrap_gate.sv rtl/acpa_physics_oracle_gate.sv rtl/robot_odos_supervisor.sv rtl/soc/qmk_rad_bank_guard.sv rtl/soc/qmk_system_minus1_mmio.sv rtl/soc/qmk_rv32ima_core.sv rtl/soc/qmk_boot_rom.sv rtl/soc/qmk_soc_peripherals.sv rtl/soc/qmk_sovereign_soc_top.sv rtl/soc/tb_qmk_sovereign_soc_top.sv && vvp /tmp/qmk_soc_top_tb.vvp
iverilog -g2012 -o /tmp/rad_bank_tb.vvp rtl/soc/qmk_rad_bank_guard.sv rtl/soc/tb_qmk_rad_bank_guard.sv && vvp /tmp/rad_bank_tb.vvp
iverilog -g2012 -o /tmp/soc_mmio_tb.vvp rtl/stage6_ethical_bootstrap_gate.sv rtl/acpa_physics_oracle_gate.sv rtl/robot_odos_supervisor.sv rtl/soc/qmk_rad_bank_guard.sv rtl/soc/qmk_system_minus1_mmio.sv rtl/soc/tb_qmk_system_minus1_mmio.sv && vvp /tmp/soc_mmio_tb.vvp
iverilog -g2012 -o /tmp/stage6_boot_tb.vvp rtl/stage6_ethical_bootstrap_gate.sv rtl/tb_stage6_ethical_bootstrap_gate.sv && vvp /tmp/stage6_boot_tb.vvp
iverilog -g2012 -o /tmp/acpa_oracle_tb.vvp rtl/acpa_physics_oracle_gate.sv rtl/tb_acpa_physics_oracle_gate.sv && vvp /tmp/acpa_oracle_tb.vvp

iverilog -g2012 -o /tmp/vmax12_robot_tb.vvp rtl/robot_odos_supervisor.sv rtl/tb_robot_odos_supervisor.sv && vvp /tmp/vmax12_robot_tb.vvp
iverilog -g2012 -o /tmp/qmk_hda_tb.vvp rtl/qmk_holodeck_avatar_ctrl.sv rtl/tb_qmk_holodeck_avatar_ctrl.sv && vvp /tmp/qmk_hda_tb.vvp
iverilog -g2012 -o /tmp/qmk_v12_tb.vvp rtl/qmk_v12_n_twin_intercom.sv rtl/tb_qmk_v12_n_twin_intercom.sv && vvp /tmp/qmk_v12_tb.vvp
iverilog -g2012 -o /tmp/qmk_v11_tb.vvp rtl/qmk_v11_qnd_cavity_controller.sv rtl/tb_qmk_v11_qnd_cavity_controller.sv && vvp /tmp/qmk_v11_tb.vvp
iverilog -g2012 -o /tmp/qmk_v10_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv && vvp /tmp/qmk_v10_voxel_synthesizer.sv

# Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) Verilator 5.055 Cold-Boot & Ring-3 /init Red-Team + Live Orbital CME Proof
bash soc_linux/build_and_boot_linux.sh
```
