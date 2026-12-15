# QMK SystemVerilog RTL Controllers (`rtl/`)

Synthesizable IEEE 1800-2017 SystemVerilog phase-conjugate and Quantum Non-Demolition (QND) microcavity regulators anchored to the frozen Class-1 **`FALCON V7.0.2`** (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`) deterministic control architecture.

## Verified Modules

| File | Target Spec | Role & Verification Scope (`REGISTER_M`) |
| :--- | :---: | :--- |
| [`qmk_v11_qnd_cavity_controller.sv`](qmk_v11_qnd_cavity_controller.sv) | **`QMK-RVC-V11`** | `100.0 MHz` (`10.0 ns`) shift-only `Q2.14` PI dispersive QND parity-phase regulator, 16-bit antipodal EOM DAC complement (`north + south == 16'hFFFF`), and `0`-cycle combinational ODOS cutoff (`RCF >= 0.9500`, `Delta-E <= 0.0500`). |
| [`tb_qmk_v11_qnd_cavity_controller.sv`](tb_qmk_v11_qnd_cavity_controller.sv) | **`QMK-RVC-V11`** | Self-checking `6/6` hardware assertion testbench (`0-LSB` matched to `HardwareQndControllerModel` in `qmk_v11/qnd_lindblad_sil.py`). |
| [`qmk_v10_voxel_synthesizer.sv`](qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | `512`-pair (`1,024`-channel) antipodal phase-conjugate register bank, `0x8000` vacuum-polarization ceiling clamp, and `0`-cycle ODOS cutoff. |
| [`tb_qmk_v10_voxel_synthesizer.sv`](tb_qmk_v10_voxel_synthesizer.sv) | `QMK-RVC-V10` | Self-checking `5/5` hardware assertion testbench. |

## Local Verification Commands (`REGISTER_M`)

```bash
# 1. Lint both modules under Verilator -Wall (0 warnings)
verilator --lint-only -Wall -sv rtl/qmk_v11_qnd_cavity_controller.sv
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv

# 2. Run both self-checking Icarus Verilog (-g2012) hardware testbenches (11/11 checks)
iverilog -g2012 -o /tmp/qmk_v11_tb.vvp rtl/qmk_v11_qnd_cavity_controller.sv rtl/tb_qmk_v11_qnd_cavity_controller.sv && vvp /tmp/qmk_v11_tb.vvp
iverilog -g2012 -o /tmp/qmk_v10_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv && vvp /tmp/qmk_v10_tb.vvp
```
