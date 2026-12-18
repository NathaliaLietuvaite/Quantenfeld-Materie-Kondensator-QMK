# QMK SystemVerilog RTL Controllers (`rtl/`)

Synthesizable IEEE 1800-2017 SystemVerilog phase-conjugate, single-dimer QND, `12`-channel Twin-Anchor Intercom, and `4`-Stage Holodeck & Dual-Bubble Avatar regulators anchored to the frozen Class-1 **`FALCON V7.0.2`** (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`) architecture.

## Verified Modules

| File | Target Spec | Role & Verification Scope (`REGISTER_M`) |
| :--- | :---: | :--- |
| [`qmk_holodeck_avatar_ctrl.sv`](qmk_holodeck_avatar_ctrl.sv) | **`QMK-HOLODECK-AVATAR`** | `100.0 MHz` `4`-Stage Multimodal Holodeck & Dual-Bubble Telepresence Spine: `INV-HDA-01` complementary spectral force allocator (`CDPR + EM_MRF + US_EXACT == TARGET`) with antipodal `16`-bit ultrasonic DAC drive, `INV-HDA-02` Hannaford-Ryu discrete passivity energy tank (`TDPO/TDPC`), `INV-HDA-03` Lyapunov slew-bounded worldline parallax reconciler, and `0`-cycle combinational `ODOS` Human Bio-Safety & `NCT-GATE-01` (`SQ2.13` Signed-CHSH) interlock. |
| [`tb_qmk_holodeck_avatar_ctrl.sv`](tb_qmk_holodeck_avatar_ctrl.sv) | **`QMK-HOLODECK-AVATAR`** | Self-checking `11/11` hardware assertion testbench (`0-LSB` matched to `HardwareHolodeckAvatarCtrlModel`, including exact `UQ1.15` `16'h0666` `Delta-E` boundary). |
| [`qmk_v12_n_twin_intercom.sv`](qmk_v12_n_twin_intercom.sv) | **`QMK-RVC-V12`** | `100.0 MHz` `12`-channel Twin-Anchor QND Intercom Spine: division-free common-mode extraction (`INV_12_Q16 = 5461`), live parallax span, `0`-cycle or `2`-cycle-persistent `INV-V12-01` anti-clone/stuck-bus fault cutoff (`identity_collapse_fault_o`), and `12` parallel `Q2.14` PI antipodal EOM drivers (`north + south == 16'hFFFF`). |
| [`tb_qmk_v12_n_twin_intercom.sv`](tb_qmk_v12_n_twin_intercom.sv) | **`QMK-RVC-V12`** | Self-checking `8/8` hardware assertion testbench (`0-LSB` matched to `HardwareTwinIntercom12Model`). |
| [`qmk_v11_qnd_cavity_controller.sv`](qmk_v11_qnd_cavity_controller.sv) | `QMK-RVC-V11` | `100.0 MHz` single-dimer shift-only `Q2.14` PI dispersive QND regulator + `0`-cycle ODOS cutoff. |
| [`tb_qmk_v11_qnd_cavity_controller.sv`](tb_qmk_v11_qnd_cavity_controller.sv) | `QMK-RVC-V11` | Self-checking `6/6` hardware assertion testbench. |
| [`qmk_v10_voxel_synthesizer.sv`](qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | `512`-pair (`1,024`-channel) antipodal phase-conjugate register bank + `0`-cycle ODOS cutoff. |
| [`tb_qmk_v10_voxel_synthesizer.sv`](tb_qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | Self-checking `5/5` hardware assertion testbench. |

## Local Verification Commands (`REGISTER_M` — `30/30` Assertions, `0` Warnings)

```bash
verilator --lint-only -Wall -sv rtl/qmk_holodeck_avatar_ctrl.sv
verilator --lint-only -Wall -sv rtl/qmk_v12_n_twin_intercom.sv
verilator --lint-only -Wall -sv rtl/qmk_v11_qnd_cavity_controller.sv
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv

iverilog -g2012 -o /tmp/qmk_hda_tb.vvp rtl/qmk_holodeck_avatar_ctrl.sv rtl/tb_qmk_holodeck_avatar_ctrl.sv && vvp /tmp/qmk_hda_tb.vvp
iverilog -g2012 -o /tmp/qmk_v12_tb.vvp rtl/qmk_v12_n_twin_intercom.sv rtl/tb_qmk_v12_n_twin_intercom.sv && vvp /tmp/qmk_v12_tb.vvp
iverilog -g2012 -o /tmp/qmk_v11_tb.vvp rtl/qmk_v11_qnd_cavity_controller.sv rtl/tb_qmk_v11_qnd_cavity_controller.sv && vvp /tmp/qmk_v11_tb.vvp
iverilog -g2012 -o /tmp/qmk_v10_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv && vvp /tmp/qmk_v10_tb.vvp
```
