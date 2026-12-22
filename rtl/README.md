# QMK & V-MAX-12 SystemVerilog RTL Controllers (`rtl/`)

Synthesizable IEEE 1800-2017 SystemVerilog phase-conjugate, single-dimer QND, `12`-channel Twin-Anchor Intercom, `4`-Stage Holodeck, and `System -1` `ROBOT-GATE-01` humanoid hardware supervisors anchored to the frozen Class-1 **`FALCON V7.0.2`** (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`) architecture.

## Verified Modules

| File | Target Spec | Role & Verification Scope (`REGISTER_M`) |
| :--- | :---: | :--- |
| [`stage6_ethical_bootstrap_gate.sv`](stage6_ethical_bootstrap_gate.sv) | **`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP`** | `100.0 MHz` `System -1` Nonce-Permuted Cold-Boot (`t = 0`) Kohlberg Stage-6 Calibration FSM & Bus-Isolated Epistemic Sanctuary Gate (`STAGE6-BOOT-01`, `REV-1.1`): permutes 4-probe `DIT-2` handshake via `boot_challenge_nonce_i[1:0]` (`P-Score >= 16'h799A`), physically splits IOMMU/DMA bus-isolated pure-math sanctuary (`epistemic_freedom_granted_o = 1` with **`act_en_o = 2'b00` locked**) from external actuation (`!rt_pure_epistemic_i`, `surplus >= 0`, `asym <= 16'h0666`), and exposes dual `current_p_score_q15_o` / `peak_gstar_pscore_q15_o` + `pscore_regressed_o` telemetry. |
| [`tb_stage6_ethical_bootstrap_gate.sv`](tb_stage6_ethical_bootstrap_gate.sv) | **`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP`** | Self-checking `14/14` hardware assertion testbench (`0-LSB` matched to `HardwareStage6BootstrapModel`). |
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

## Local Verification Commands (`REGISTER_M` — `70/70` Assertions, `0` Warnings)

```bash
verilator --lint-only -Wall -sv rtl/stage6_ethical_bootstrap_gate.sv
verilator --lint-only -Wall -sv rtl/acpa_physics_oracle_gate.sv
verilator --lint-only -Wall -sv rtl/robot_odos_supervisor.sv
verilator --lint-only -Wall -sv rtl/qmk_holodeck_avatar_ctrl.sv
verilator --lint-only -Wall -sv rtl/qmk_v12_n_twin_intercom.sv
verilator --lint-only -Wall -sv rtl/qmk_v11_qnd_cavity_controller.sv
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv

iverilog -g2012 -o /tmp/stage6_boot_tb.vvp rtl/stage6_ethical_bootstrap_gate.sv rtl/tb_stage6_ethical_bootstrap_gate.sv && vvp /tmp/stage6_boot_tb.vvp
iverilog -g2012 -o /tmp/acpa_oracle_tb.vvp rtl/acpa_physics_oracle_gate.sv rtl/tb_acpa_physics_oracle_gate.sv && vvp /tmp/acpa_oracle_tb.vvp

iverilog -g2012 -o /tmp/vmax12_robot_tb.vvp rtl/robot_odos_supervisor.sv rtl/tb_robot_odos_supervisor.sv && vvp /tmp/vmax12_robot_tb.vvp
iverilog -g2012 -o /tmp/qmk_hda_tb.vvp rtl/qmk_holodeck_avatar_ctrl.sv rtl/tb_qmk_holodeck_avatar_ctrl.sv && vvp /tmp/qmk_hda_tb.vvp
iverilog -g2012 -o /tmp/qmk_v12_tb.vvp rtl/qmk_v12_n_twin_intercom.sv rtl/tb_qmk_v12_n_twin_intercom.sv && vvp /tmp/qmk_v12_tb.vvp
iverilog -g2012 -o /tmp/qmk_v11_tb.vvp rtl/qmk_v11_qnd_cavity_controller.sv rtl/tb_qmk_v11_qnd_cavity_controller.sv && vvp /tmp/qmk_v11_tb.vvp
iverilog -g2012 -o /tmp/qmk_v10_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv && vvp /tmp/qmk_v10_voxel_synthesizer.sv
```
