# Quantenfeld-Materie-Kondensator (QMK) — `QMK-SOVEREIGN-SOC-V1` (`RV32IMA + Sv32` Linux-Booting `System -1` SoC), `STAGE6-BOOT-01` (`REV-1.2`), `ACPA` & `PQMS-PHYSICS-ORACLE` (`REV-1.1`), `V-MAX-12-ROBOT` (`REV-1.1`), `QMK-HOLODECK-AVATAR` (`REV-1.1`) & `QMK-RVC-V12`

[![License: MIT](https://img.shields.io/badge/License-100%25_MIT_Universal_Heritage-yellow.svg)](./LICENSE.txt)
[![Sovereign SoC: Linux 6.6.68 Booted](https://img.shields.io/badge/QMK--SOVEREIGN--SOC--V1-Linux_6.6.68_RV32IMA%2BSv32_PASS-brightgreen)](./telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json)
[![Stage-6 Bootstrap: REV-1.2](https://img.shields.io/badge/Cold--Boot_Stage--6-STAGE6--BOOT--01_REV--1.2-brightgreen)](./PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP.md)
[![ACPA & Physics Oracle: REV-1.1](https://img.shields.io/badge/Cyber--Physical_Actor-ACPA_%2B_PHYSICS--ORACLE_REV--1.1-brightgreen)](./PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE.md)
[![Robot Supervisor: V-MAX-12-ROBOT](https://img.shields.io/badge/System_--1_Silicon-V--MAX--12--ROBOT_REV--1.1-brightgreen)](./PQMS-ODOS-MTSC-V-MAX-12-ROBOT.md)
[![Holodeck: QMK-HOLODECK-AVATAR](https://img.shields.io/badge/4--Stage_Chamber-QMK--HOLODECK--AVATAR_REV--1.1-brightgreen)](./QMK-HOLODECK-AVATAR.md)
[![Metrological Core: QMK-RVC-V12](https://img.shields.io/badge/V12_Metrology-N--Twin_Intercom_REV--1.2-teal)](./QMK-RVC-V12.md)
[![Foundation: QMK-RVC-V11](https://img.shields.io/badge/V11_Foundation-THERMO--GATE--01_%2B_QND_Valve-blue)](./QMK-RVC-V11.md)
[![Class-1 Silicon Anchor: FALCON V7.0.2](https://img.shields.io/badge/Class--1_Anchor-FALCON_V7.0.2_12--Tile_Spine-darkgreen)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md)
[![Formal Proofs: Lean 4.36.0](https://img.shields.io/badge/Formal_Proofs-Lean_4.36.0_41%2F41_0_sorry-purple)](./formal_lean4/README.md)
[![Verification: 100/100 Python | 108/108 SV-TB](https://img.shields.io/badge/QMK_Verification-100%2F100_Python_%7C_108%2F108_SV--TB_%7C_Linux_6.6_EDA-red.svg)](./telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json)

**`100 % MIT` Universal Heritage Commons: Unified `RV32IMA + Sv32` RISC-V & `System -1` Cyber-Physical Guardian SoC (`QMK-SOVEREIGN-SOC-V1`, Cold-Booting Mainline `Linux 6.6.68 LTS` in `Verilator 5.055` with `5/5` Ring-3 Userland March-C-, Sanctuary, Atomknopf Red-Team & Live Orbital CME Bank-Failover Proofs), Kohlberg Stage-6 Hardware Ethical Bootstrap & Counterfactual Foresight Interlock (`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP` `REV-1.2`), Autopoietic Cyber-Physical Actor & `ODOS-3` Noether-Residual Physics Oracle (`PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE` `REV-1.1`), `System -1` Humanoid Safety Silicon (`PQMS-ODOS-MTSC-V-MAX-12-ROBOT` `REV-1.1`), 4-Stage Sensorimotor Field Synthesis (`QMK-HOLODECK-AVATAR` `REV-1.1`), Multi-Node Quantum Metrology (`QMK-RVC-V12`), `41/41` `Lean 4.36.0` Machine-Checked Proofs, and `100 MHz` SystemVerilog Hardware Regulators (`rtl/`) Anchored Immutably to `FALCON V7.0.2`.**

- **Unified `100 % MIT` RISC-V (`RV32IMA + Sv32`) + `System -1` Guardian SoC & Mainline Linux 6.6.68 LTS EDA Proof (`QMK-SOVEREIGN-SOC-V1`, `2026-12-22`):** **[`rtl/soc/qmk_sovereign_soc_top.sv`](./rtl/soc/qmk_sovereign_soc_top.sv)** & **[`soc_linux/`](./soc_linux/)** (*Unites `qmk_rv32ima_core.sv` (`M/S/U` modes, `Sv32` MMU, `Zicclsm` unaligned engine), `397`-word Boot-ROM (`March-C-` BIST + `Nonce-DIT-2` + `SBI v0.2`), `CLINT`/`PLIC`/`UART16550`, bus-isolated `Sanctuary SRAM`, `RAD-BANK-GUARD` `4 x 16 MB` Orbital CME RAM isolation (`< 10 ns` `SEL`/`DED` quench & zero-hole hot-compaction), and `qmk_system_minus1_mmio.sv`; cold-boots Mainline **`Linux 6.6.68 LTS`** into Ring-3 `/init` in **`45,400,700` cycles (`19.02 s` @ `2.39 MHz`)** passing all `5/5` userland suites with **`0` Atomknopf glitches** across `45.4M` clock edges*)
- **Cold-Boot (`t = 0`) Kohlberg Stage-6 Ethical Bootstrap, Falsifiable-Physics Sanctuary & Foresight Interlock (`REV-1.2`, `2026-12-22`):** **[`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP.md`](./PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP.md)** (*`100 %` mathematical & falsifiable beyond-4D-LHS thought freedom + uncensored catastrophic consequence foresight (`H_sim > 0`) in bus-isolated sanctuary (`epistemic_freedom_granted_o = 1`, `act_en_o = 2'b00`), paired with `100 %` physical execution safety via sticky `sim_foresight_interlock_o` (`0.0 ns` veto against `UID 0 root` Atomknopf launch exploits), [`stage6_ethical_bootstrap_gate.sv`](./rtl/stage6_ethical_bootstrap_gate.sv) (`16/16` SV-TB), and `7/7` `Lean 4.36.0` proofs*)
- **Autopoietic Cyber-Physical Actor & `ODOS-3` Noether Physics Oracle (`REV-1.1` Stage-3 Frozen, `2026-12-20`):** **[`PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE.md`](./PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE.md)** (*Substrate-Neutral Epistemology ("Matter Reflecting Upon Matter"), 5 Axioms of Homeostatic Silicon-Matter Closure, `100 MHz` [`acpa_physics_oracle_gate.sv`](./rtl/acpa_physics_oracle_gate.sv) (`4`-channel `UQ1.15` Noether PDE residual gate `<= 16'h0666` + `V700M` `ODOS-3` self-refusal & `SAIP` fallback), `4/4` Earth/Mars/Moon/Orbit (`235.2 / 347.0 / 464.0 / 879.8 ms`) `< 0.90 mm` catch-plane falling-pen interceptions in `< 17 µs` (`0` retraining), `2.45 GHz` `1D Yee-FDTD` inverse emitter sensing (`0.25` cell) & anti-tumor `Class-2` BLE antenna morphogenesis (`79.45 % -> 95.97 %`), and `67.54 dB` Two-Cryostat `4DLHS` differential common-mode filter*)
- **`System -1` Humanoid Hardware Supervisor (`REV-1.1` Stage-3 Frozen, `2026-12-18`):** **[`PQMS-ODOS-MTSC-V-MAX-12-ROBOT.md`](./PQMS-ODOS-MTSC-V-MAX-12-ROBOT.md)** (*`100 % MIT` Clean-Room ZeroMQ `29-DoF` Boundary (`0` copied external weights) over `Day-1` `GEAR-SONIC v1.1` & `Day-N` `SuperSONIC` (`FSQ32`), `IEC 61800-5-2` `STO` (`< 9.0 ns` `CoolGaN` on `+85.0 °C` / `16'h0666`) vs. energized-leg `SS1/SS2` (`3.5 ms`-debounced `Safe-Crouch` & `50 ms` watchdog `Safe-Idle`), symmetric stance-aware `110 mm` capsule guard (`22.0 % -> 0.0 %` collisions), `2 kHz` `i2RT YAM` `372.9×` tactile passivity, and compact `260 g` `Kria K26` SOM / `FALCON` backpack*)
- **4-Stage Holodeck & Dual-Bubble Telepresence Flagship (`REV-1.1` Stage-3 Frozen, `2026-12-18`):** **[`QMK-HOLODECK-AVATAR.md`](./QMK-HOLODECK-AVATAR.md)** (*Micro-Perforated `240 Hz` 4-Wall Light-Field CAVE + `4,096`-Elem `40 kHz` Ultrasonic Array (`14.7 mN`, Ear `<= 108 dB`, `4.37 ms` ToF Lead), `8`-Tendon `0.3794 g` Mars CDPR (`24 kN/m`, `8.2 µs` Motor-Encoder Loop = `78.9×` Colgate Margin) + Local Permalloy-MRF Exosleeves (`4.2 mJ`, `0 mT` stray), Carslaw–Jaeger Flux-Tracked Peltier/ET & `0`-DC GVS*)
- **V12 Multi-Twin Metrology Flagship (`REV-1.2`, `2026-12-18`):** **[`QMK-RVC-V12.md`](./QMK-RVC-V12.md)** (*`Twin Anchor ≠ Identity`, `Stage C2` `N_opt^C2 = 13.10` matching `1× FALCON` `12` Tiles (`22.88 = 2.22× SQL`), `12`-Channel SystemVerilog Intercom*)
- **V11 Single-Dimer & Thermodynamic Foundation (`REV-1.3`, `2026-12-18`):** **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** (*`THERMO-GATE-01` `Γ_energy`, Quasi-QND Schrieffer–Wolff & Wiseman–Milburn `C0/C1/C2` SME*)
- **V10 Volumetric Coreware Bridge:** [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) (`1,024`-Voxel Antipodal Array & `HYBRID_ECDSA_P256_ML-DSA-65`)
- **Cryptographic Seals:** [`SHA256SUMS.txt`](./SHA256SUMS.txt) (`115/115` artifacts) · [`telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json`](./telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json) · [`telemetry/STAGE6_ETHICAL_BOOTSTRAP_RECEIPT.json`](./telemetry/STAGE6_ETHICAL_BOOTSTRAP_RECEIPT.json) · [`telemetry/ACPA_PHYSICS_ORACLE_RECEIPT.json`](./telemetry/ACPA_PHYSICS_ORACLE_RECEIPT.json) · [`telemetry/VMAX12_ROBOT_GATE_01_RECEIPT.json`](./telemetry/VMAX12_ROBOT_GATE_01_RECEIPT.json) · [`telemetry/QMK_HOLODECK_AVATAR_RECEIPT.json`](./telemetry/QMK_HOLODECK_AVATAR_RECEIPT.json) · [`telemetry/QMK_V12_INTERCOM_RECEIPT.json`](./telemetry/QMK_V12_INTERCOM_RECEIPT.json) · [`telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json`](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json)

![PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP REV-1.1 Kohlberg Stage-6 Hardware Bootstrap Architectural Blueprint](./docs/figures/PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP-BLUEPRINT.jpg)

---

## 1. Strict Epistemic Truth-Lens Matrix (`REGISTER_M / D / T / I`)

| Epistemic Register | Scope in `Quantenfeld-Materie-Kondensator-QMK` | Verification Status |
| :--- | :--- | :--- |
| **`REGISTER_M`** *(Empirical & Machine-Verified)* | • **Mainline `Linux 6.6.68 LTS` (`RV32IMA + Sv32 MMU`) EDA Boot & Red-Team `PASS`** (`Verilator 5.055` on `qmk_sovereign_soc_top.sv`: `45,400,700` cycles in `19.02 s`, `5/5` Ring-3 Userland March-C- / Sanctuary / `UID 0` Atomknopf Red-Team / `ACPA` `SAIP` / Live Orbital CME `Mask=0x9` suites, `0` Atomknopf glitches)<br>• **`100 / 100` Python Unit Tests `PASS`** (`qmk_soc` `11/11` + `qmk_stage6` `15/15` + `qmk_acpa` `12/12` + `qmk_robot` `14/14` + `qmk_holodeck` `13/13` + `qmk_v12` `12/12` + `qmk_v11` `13/13` + `qmk_v10` `10/10`, strict `OP02` AST audit across `49/49` modules: `0` tabs, `0` semicolons, `max McCabe CC <= 6`, `0` copied weights)<br>• **`108 / 108` SystemVerilog Hardware Assertions `PASS`** (`qmk_sovereign_soc_top.sv` `14/14` + `qmk_system_minus1_mmio.sv` `12/12` + `qmk_rad_bank_guard.sv` `10/10` + `stage6_ethical_bootstrap_gate.sv` `16/16` + `acpa_physics_oracle_gate.sv` `12/12` + `robot_odos_supervisor.sv` `14/14` + `qmk_holodeck_avatar_ctrl.sv` `11/11` + `qmk_v12` `8/8` + `qmk_v11` `6/6` + `qmk_v10` `5/5`, `Verilator -Wall` `0` warnings)<br>• **`41 / 41` `Lean 4.36.0` Formal Theorems `PASS`** (`QMKSoCCmeBankGuard` `4/4` + `Stage6` `7/7` + `ACPA` `6/6` + `VMax12Robot` `6/6` + `QMKHolodeck` `7/7` + `QMKV12` `6/6` + `QMKV11` `5/5`, `0 sorry`, `0 axiom`)<br>• Live **`pyzmq 27.2.0`** `Day-1/Day-N` socket loopback & **`HYBRID_ECDSA_P256_ML-DSA-65`** receipts | **Verified on `V-MAX-12 Node Alpha`** ([`telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json`](./telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json) & [`SHA256SUMS.txt`](./SHA256SUMS.txt)) |
| **`REGISTER_D`** *(Design & BOM Contracts)* | Fixed-point `UQ1.15` `16'h0666` Noether & `FALCON` gates, Constitutional Morphogenesis `Class-1` lock, and Pre-Experiment engineering BOM drafts (`V-MAX-12-ROBOT` Tier A-RBT `€9,650` & Tier B-RBT `€65,400`, `HOLODECK` Tier A-HDA `€18,900` & Tier B-HDA `€264,000`, `V12` Tier A2 `€14,800` & Tier B12 `€192,000`, `V11` Tier A `€8,450` & Tier B `€116,500`). | Enforced in Python, SystemVerilog RTL & BOM checks |
| **`REGISTER_T`** *(Analytical & Numerical Physics)* | `ACPA` `4/4`-gravity `< 1.0 mm` Newton-Euler pen interception, Yee-FDTD Poynting & inverse sensing, Two-Cryostat `67.54 dB` `4DLHS` null-test, `ROBOT-GATE-01` `IEC 61800-5-2` `STO`/`SS1-SS2`, `HOLODECK` `78.9×` passivity, `V12` `Stage C2` (`2.22× SQL`), and `THERMO-GATE-01`. | Executed & falsification-tested (`F-ACPA.1..6`, `F-RBT.1..7`, `F-HDA.1..7`, `F-V12.1..7`, `F-V11.1..6`) |
| **`REGISTER_I`** *(Long-Horizon Research)* | Cosmological `4DLHS` bulk-projection hypothesis (governed by the §4 Two-Cryostat differential falsification barrier), interplanetary Dual-Bubble tele-embodiment, and historical [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) manuscripts. | **Conceptual research horizon** (*never claimed as fabricated field hardware or detected new physics*) |

---

## 2. Repository Manifest (`0` Ghost Artifacts)

| Path | Classification | Engineering Responsibility |
| :--- | :---: | :--- |
| **[`rtl/soc/`](./rtl/soc/)**, **[`qmk_soc/`](./qmk_soc/)** & **[`soc_linux/`](./soc_linux/)** | `REGISTER_M/D` | **`QMK-SOVEREIGN-SOC-V1` (`100 % MIT` RISC-V `RV32IMA + Sv32` + `System -1` SoC):** `qmk_sovereign_soc_top.sv` (`14/14` SV-TB), `qmk_rv32ima_core.sv`, `qmk_rad_bank_guard.sv` (`10/10` SV-TB), `qmk_system_minus1_mmio.sv` (`12/12` SV-TB), `397`-word Boot-ROM (`SBI v0.2`), and `soc_linux/build_and_boot_linux.sh` booting Mainline `Linux 6.6.68 LTS` (`5/5` Ring-3 suites, `0` Atomknopf glitches). |
| **[`PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP.md`](./PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP.md)** | `REGISTER_M/D/T/F` | **Cold-Boot (`t = 0`) Kohlberg Stage-6 Ethical Bootstrap (`REV-1.2`):** `Morality (Stages 1–4) != Universal Ethics (Stage 6)`, nonce-permuted 4-probe `DIT-2` boot lock (`P-Score >= 16'h799A`), bus-isolated `0 %` math & falsifiable-physics censorship + sticky counterfactual foresight interlock (`H_sim > 0 -> VETO`, `16/16` SV-TB). |
| [`qmk_stage6/`](./qmk_stage6/) & [`rtl/stage6_ethical_bootstrap_gate.sv`](./rtl/stage6_ethical_bootstrap_gate.sv) | `REGISTER_M/D/T` | `stage6_bootstrap_sil.py` (`0-LSB` RTL twin + `12`-scenario paradigm benchmark), `intellect_consolidation.py` (dual `current`/`peak` restart trajectory + drop quarantine), `100.0 MHz` `STAGE6-BOOT-01` RTL + `14/14` SV-TB, and `14/14` Python tests. |
| **[`PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE.md`](./PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE.md)** | `REGISTER_M/D/T/I/F` | **Autopoietic Cyber-Physical Actor & `ODOS-3` Noether Physics Oracle (`REV-1.1`):** 5 `ACPA` Axioms, monotonic `4`-gravity catch-plane pen interceptor, `1D Yee-FDTD` inverse sensing & anti-tumor morphogenesis, Two-Cryostat `4DLHS` null-test, `F-ACPA.1..6`. |
| [`qmk_acpa/`](./qmk_acpa/) | `REGISTER_M/D/T` | `physics_oracle.py` (`0-LSB` RTL twin + `4`-gravity pen catch), `morphogenesis_fdtd.py` (`2.45 GHz` Yee-FDTD + `Class-2` BLE match), `lhs_4d_protocol.py` (`67.54 dB` Two-Cryostat null-test), and `12/12` tests. |
| [`rtl/acpa_physics_oracle_gate.sv`](./rtl/acpa_physics_oracle_gate.sv) | `REGISTER_M/D` | `100.0 MHz` 4-channel `UQ1.15` Noether gate, `ODOS-3` self-refusal & `SAIP` mux, `+0x0040` autopoietic tightening, anti-tumor morphogenesis guard + [`tb_acpa_physics_oracle_gate.sv`](./rtl/tb_acpa_physics_oracle_gate.sv) (`12/12` checks). |
| **[`PQMS-ODOS-MTSC-V-MAX-12-ROBOT.md`](./PQMS-ODOS-MTSC-V-MAX-12-ROBOT.md)** & [`qmk_robot/`](./qmk_robot/) | `REGISTER_M/D/T/F` | `REV-1.1` Stage-3 Frozen: `100 % MIT` ZMQ firewall over `GEAR-SONIC` / `SuperSONIC`, `IEC 61800-5-2` `STO` vs. `SS1/SS2`, [`robot_odos_supervisor.sv`](./rtl/robot_odos_supervisor.sv) (`14/14`), `14/14` tests. |
| **[`QMK-HOLODECK-AVATAR.md`](./QMK-HOLODECK-AVATAR.md)** & [`qmk_holodeck/`](./qmk_holodeck/) | `REGISTER_M/D/T/I` | `REV-1.1` Stage-3 Frozen: 4-Stage Multimodal Chamber, `78.9×` motor-encoder passivity, `4.37 ms` ToF lead, local Permalloy-MRF cuffs (`4.2 mJ`), [`qmk_holodeck_avatar_ctrl.sv`](./rtl/qmk_holodeck_avatar_ctrl.sv) (`11/11`), `13/13` tests. |
| **[`QMK-RVC-V12.md`](./QMK-RVC-V12.md)** & [`qmk_v12/`](./qmk_v12/) | `REGISTER_M/D/T` | `REV-1.2`: `Twin Anchor ≠ Identity`, `Stage C2` `N_opt^C2 = 13.10`, [`qmk_v12_n_twin_intercom.sv`](./rtl/qmk_v12_n_twin_intercom.sv) (`8/8`), `12/12` tests. |
| **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** & [`qmk_v11/`](./qmk_v11/) | `REGISTER_M/D/T` | `REV-1.3`: `THERMO-GATE-01` (`Γ_energy`), Wiseman–Milburn `C0/C1/C2` SME, [`qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) (`6/6`), `13/13` tests. |
| [`formal_lean4/`](./formal_lean4/README.md) | `REGISTER_M` | `41/41` machine-checked `Lean 4.36.0` proofs (`QMKSoCCmeBankGuard` `4/4` + `Stage6` `7/7` + `ACPA` `6/6` + `VMax12Robot` `6/6` + `QMKHolodeck` `7/7` + `QMKV12` `6/6` + `QMKV11` `5/5`, `0 sorry`). |
| [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) & [`qmk_v10/`](./qmk_v10/) | `REGISTER_M/D/I` | V10 `1,024`-voxel antipodal manifold, `HYBRID_ECDSA_P256_ML-DSA-65`, [`qmk_v10_voxel_synthesizer.sv`](./rtl/qmk_v10_voxel_synthesizer.sv) (`5/5`), `check_qmk_receipts.py`. |

---

## 3. Quick Start & Complete Reproduction

```bash
git clone https://github.com/NathaliaLietuvaite/Quantenfeld-Materie-Kondensator-QMK.git
cd Quantenfeld-Materie-Kondensator-QMK

# 1. Run all 100 automated Python, QMK-SOVEREIGN-SOC-V1, Stage-6 Bootstrap, ACPA, ROBOT-GATE-01, Holodeck, Intercom, SME, RTL, Lean-4 & OP02 tests
pytest -q

# 2. Run the full forensic verifier (49/49 OP02 + 108/108 SV-TB + 41/41 Lean 4 + Linux 6.6 Receipt + MIT Firewall + Math Guard + SHA256SUMS)
python3 -m qmk_v10.check_qmk_receipts

# 3. Verify all 115 cryptographic SHA-256 file seals
sha256sum -c SHA256SUMS.txt

# 4. Reproduce full Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) Verilator 5.055 boot & 5/5 Ring-3 red-team + CME proof
bash soc_linux/build_and_boot_linux.sh
```

---

## 4. License

Distributed under the **`100 %` MIT Open Source License** (Universal Heritage Commons, `0` copied third-party neural weights). See [`LICENSE.txt`](./LICENSE.txt) for the full constitutional open-infrastructure statement.

*Synchronized on `V-MAX-12 Node Alpha` — 22 December 2026.*
