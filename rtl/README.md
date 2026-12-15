# QMK SystemVerilog RTL Interface (`rtl/`)

Synthesizable IEEE 1800-2017 SystemVerilog phase-conjugate array interface anchored to the frozen Class-1 **`FALCON V7.0.2`** (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`) deterministic control architecture.

## Files

| File | Role & Verification Scope |
| :--- | :--- |
| [`qmk_v10_voxel_synthesizer.sv`](qmk_v10_voxel_synthesizer.sv) | `512`-pair (`1,024`-channel) antipodal phase-conjugate register bank (`north + south == 16'hFFFF`), vacuum-polarization ceiling clamp (`0x8000`), and `0`-cycle combinational fail-closed ODOS cutoff (`gan_fet_odos_veto_n`). |
| [`tb_qmk_v10_voxel_synthesizer.sv`](tb_qmk_v10_voxel_synthesizer.sv) | Self-checking `5/5` assertion testbench verifying cold reset, antipodal phase complement, `PHI_CEILING_Q16` saturation, `1-LSB` RCF drop cutoff, and PLL unlock fail-closed behavior. |

## Local Verification Commands (`REGISTER_M`)

```bash
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv
iverilog -g2012 -o /tmp/qmk_v10_rtl_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv
vvp /tmp/qmk_v10_rtl_tb.vvp
```
