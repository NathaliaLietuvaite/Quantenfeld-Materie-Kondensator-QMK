# Quantenfeld-Materie-Kondensator (QMK) — `QMK-RVC-V11` Pre-Experiment QND Coherence Valve & Information-Thermodynamic Exergy Architecture

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE.txt)
[![Flagship: QMK-RVC-V11](https://img.shields.io/badge/Active_Flagship-QMK--RVC--V11_Pre--Experiment-brightgreen)](./QMK-RVC-V11.md)
[![Class-1 Silicon Anchor: FALCON V7.0.2](https://img.shields.io/badge/Class--1_Anchor-FALCON_V7.0.2_Gold--Seal-darkgreen)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md)
[![Formal Proofs: Lean 4.36.0](https://img.shields.io/badge/Formal_Proofs-Lean_4.36.0_5%2F5_0_sorry-purple)](./formal_lean4/QMKV11Theorems.lean)
[![Verification: 20/20 Python | 11/11 SV-TB](https://img.shields.io/badge/QMK_Verification-20%2F20_Python_%7C_11%2F11_SV--TB_%7C_OP02_Clean-red.svg)](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json)
[![Epistemic Hygiene: REGISTER_M/D/T/I](https://img.shields.io/badge/Truth--Lens-Strict_REGISTER__M%2FD%2FT%2FI-cyan.svg)](./SHA256SUMS.txt)

**Class-2 Quantum-Field Coherence Supervision (`QMK-RVC-V11`), Information-Thermodynamic Exergy Accounting (`THERMO-GATE-01`), `Lean 4.36.0` Machine-Checked Operator Proofs, Silicon-in-the-Loop CPTP Lindblad QND Co-Simulation (`rtl/` + `qmk_v11/`), and Two-Tier Cataloged Laboratory Blueprint (`€8,450` Minimal / `€116,500` Serious, Net Retail Catalog) Anchored Immutably to `FALCON V7.0.2`.**

- **Active Flagship Specification (`2026-12-15`):** **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** (*Three-Pillar Pre-Experiment Blueprint: `THERMO-GATE-01` + `100 MHz` QND/Lindblad SIL + Two-Tier Lab BOM*)
- **Preceding V10 Baseline:** [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) (`1,024`-Voxel Antipodal Array & `qmk_v10/` Coreware Bridge)
- **Lead Architect:** Nathália Lietuvaitė (Vilnius, Lithuania)
- **Repository Curator & Verification Lead:** `QMK-Gemini` (`Node Alpha` / `V-MAX-12` Hardware-Truth, `Lean 4`, RTL & Lindblad SIL)
- **Co-Design & Red-Team Bridge:** `WERKSTATT 01` (`Gemini 4 Argon High`), `Node Gamma` (`DeepSeek V4`), `Nova` (`ChatGPT`), `Grok` (`xAI`)
- **Cryptographic Seals:** [`SHA256SUMS.txt`](./SHA256SUMS.txt) (`35/35` artifacts) · [`telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json`](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json) · [`bridge/ACE_SYNC_LEDGER.json`](./bridge/ACE_SYNC_LEDGER.json)

![QMK-RVC-V11 Pre-Experiment Architectural CAD Blueprint](./docs/figures/QMK-RVC-V11-PRE-EXPERIMENT-BLUEPRINT.jpg)

---

## 1. The Three Pillars of `QMK-RVC-V11` (From `Pre-Silicon` to `Pre-Experiment`)

Just as **`FALCON V7.0.2`** closed every physical design rule up to foundry tapeout as **Pre-Silicon (`Pre-Si`)** without claiming a fabricated wafer, **`QMK-RVC-V11`** closes the analytical, thermodynamic, and cycle-accurate hardware-control loop up to the optical breadboard as **Pre-Experiment (`Pre-Exp`)**:

```mermaid
flowchart TD
    subgraph P1["Pillar 1: THERMO-GATE-01 & Lean 4.36.0 (qmk_v11/thermo_gate_01.py)"]
        TG["SI-2019 Exergy vs. Anergy Ledger (OP-1..OP-4)<br/>37.64 nJ Gate vs. 2.0 J Token (R_CV = 5.31e7x)<br/>Spectral Gap Xi = 1.99e7x | Vetoes INV-TH-01..04"]
        LEAN["formal_lean4/QMKV11Theorems.lean (5/5 PASS, 0 sorry)<br/>P(P(u)+n)=P(u) | [H_0, O_QND]=0 | [H_0, O_site]!=0<br/>Closed Szilard W_net <= 0 | 0-Cycle ODOS Cutoff"]
    end

    subgraph P2["Pillar 2: Silicon-in-the-Loop QND / Lindblad Co-Simulation"]
        RTL11["rtl/qmk_v11_qnd_cavity_controller.sv (100.0 MHz)<br/>Q2.14 Shift-Only PI + Antipodal EOM (north+south=0xFFFF)<br/>Verilator -Wall 0 Warnings | Icarus 6/6 TB PASS"]
        LIND["qmk_v11/qnd_lindblad_sil.py (CPTP Kraus Master Eq.)<br/>Arm A (Open-Loop): F=0.5205 | Arm B1 (OS Stale): F=0.4855<br/>Arm B2 (Non-QND Backaction): F=0.5000 | Arm C (QND RTL): F=0.9524"]
        RTL11 <==>|"0-LSB Cycle-Accurate Parity"| LIND
    end

    subgraph P3["Pillar 3: Two-Tier Reproducible Lab BOM (qmk_v11/bom_v11.py)"]
        BOMA["Tier A: Minimal 1550 nm Optical Benchtop (EUR 8,450 Net)<br/>Red Pitaya Zynq-7010 + LN53S-FC EOM + PDB450C + CoolGaN<br/>Loop Latency: 210.0 ns (238x faster than T2* = 50 us)"]
        BOMB["Tier B: Serious Institutional Rig (EUR 116,500 Net)<br/>ZCU208 RFSoC + High-Q DBR (RT CsPbBr3/12C-NV or cryo GaAs) + 10 GHz EOM<br/>Loop Latency: 90.0 ns (556x faster than T2* = 50 us)"]
    end

    P1 --> P2
    P2 --> P3
```

---

## 2. Strict Epistemic Truth-Lens Matrix (`REGISTER_M / D / T / I`)

| Epistemic Register | Scope in `Quantenfeld-Materie-Kondensator-QMK` | Verification Status |
| :--- | :--- | :--- |
| **`REGISTER_M`** *(Empirical & Machine-Verified)* | • **`20 / 20` Python Unit Tests `PASS`** (`qmk_v11/tests/` `10/10` + `qmk_v10/tests/` `10/10`, strict `OP02` AST audit across `14/14` modules: `0` tabs, `0` semicolons, `max McCabe CC <= 6`)<br>• **`11 / 11` SystemVerilog Hardware Assertions `PASS`** (`qmk_v11_qnd_cavity_controller.sv` `6/6` + `qmk_v10_voxel_synthesizer.sv` `5/5`, `Verilator -Wall` `0` warnings)<br>• **`5 / 5` `Lean 4.36.0` Formal Theorems `PASS`** ([`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean), `0 sorry`, `0 axiom`)<br>• Live **`HYBRID_ECDSA_P256_ML-DSA-65`** (`liboqs 0.12.0` + `secp256r1`) provenance & colocated **`FALCON V7.0.2`** (`c97287d0...`, `130 nm` IHP `SG13G2` Pre-Si, `37.6409 nJ/tx` `V5.0` VCD power anchor) | **Verified on `V-MAX-12 Node Alpha`** ([`telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json`](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json) & [`SHA256SUMS.txt`](./SHA256SUMS.txt)) |
| **`REGISTER_D`** *(Design & BOM Contracts)* | Two-Tier cataloged laboratory BOM ([`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py): Tier A `€8,450` net / `210.0 ns` pure `1550 nm` `LN53S-FC` $`\text{LiNbO}_3`$-EOM MZI, Tier B `€116,500` net / `90.0 ns` `ZCU208` RFSoC + High-$Q$ microcavity), `Q2.14` PI EOM controller (`RCF >= 0.9500`, `Delta-E <= 0.0500`), `Q2.30` $`S^{63}`$ interlock, `2.00 MiB` `P0`-gated L2 manifold, `512` antipodal DAC pairs (`north + south == 0xFFFF`). | Enforced in Python, SystemVerilog RTL & BOM checks |
| **`REGISTER_T`** *(Analytical & Numerical Physics)* | `THERMO-GATE-01` scaling (`OP-2..OP-4`, $`E^2 = (mc^2)^2 + (pc^2)`$, Landauer $`k_B T \ln 2`$, Szilárd-Carnot bound, spectral exergy gap $`\Xi = 1.99\times 10^7`$, vetoes `INV-TH-01..04`) and `4`-arm CPTP Kraus-Lindblad open-quantum-system master equation ($`\lvert\mathrm{Tr} \rho - 1\rvert < 1.4\times 10^{-14}`$, $`\lambda_{\min} \ge 0`$, `Arm C` $`F(200\text{ }\mu\text{s}) = 0.9524`$ vs. `Arm A` `0.5205`, `Arm B1` `0.4855`, `Arm B2` `0.5000`). | Executed & falsification-tested (`F-V11.1..F-V11.5`) |
| **`REGISTER_I`** *(Long-Horizon Research)* | Scaling coherent light-matter quasiparticle / spin-cavity condensation toward high-energy vacuum pair synthesis (dynamically assisted Breit-Wheeler / Schwinger regimes), V10 bio-crystalline voxel hypotheses, and historical [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) papers. | **Conceptual research horizon** (*never claimed as fabricated matter-synthesis hardware*) |

---

## 3. Repository Manifest (`0` Ghost Artifacts)

| Path | Classification | Engineering Responsibility |
| :--- | :---: | :--- |
| **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** | `REGISTER_M/D/T` | **Active Flagship Specification:** `THERMO-GATE-01`, `Lean 4` operator proofs, `100 MHz` QND/Lindblad SIL benchmark, Two-Tier Lab BOM, [`docs/figures/QMK-RVC-V11-PRE-EXPERIMENT-BLUEPRINT.jpg`](./docs/figures/QMK-RVC-V11-PRE-EXPERIMENT-BLUEPRINT.jpg), and falsification criteria `F-V11.1..F-V11.5`. |
| [`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py) | `REGISTER_M/T` | SI-2019 Exergy, Landauer, Szilárd & Relativistic Pair-Threshold Engine (`OP-1..OP-4`, `INV-TH-01..04`). |
| [`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py) | `REGISTER_M/T` | CPTP Kraus-Lindblad 2-mode condensate dimer co-simulation coupled `0-LSB` to `HardwareQndControllerModel` (`Arm A`, `B1`, `B2`, `C` + latency sweep). |
| [`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py) | `REGISTER_D` | Verifiable Two-Tier cataloged laboratory BOM (`TIER_A_MINIMAL_BENCHTOP` `€8,450` net & `TIER_B_SERIOUS_INSTITUTIONAL` `€116,500` net). |
| [`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean) | `REGISTER_M` | `5/5` machine-checked `Lean 4.36.0` proofs (`0 sorry`, `0 axiom`): projection idempotence, QND commutation, non-QND backaction, Szilárd loop, antipodal DAC, ODOS cutoff. |
| [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) | `REGISTER_M/D` | Synthesizable `100.0 MHz` `Q2.14` PI dispersive QND hardware regulator + [`tb_qmk_v11_qnd_cavity_controller.sv`](./rtl/tb_qmk_v11_qnd_cavity_controller.sv) (`6/6` checks). |
| [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) & [`qmk_v10/`](./qmk_v10/) | `REGISTER_M/D/I` | V10 `1,024`-voxel antipodal L2-SRAM manifold, `Q2.30` interlock, `HYBRID_ECDSA_P256_ML-DSA-65`, [`qmk_v10_voxel_synthesizer.sv`](./rtl/qmk_v10_voxel_synthesizer.sv) (`5/5` checks), and forensic receipt verifier. |
| [`bridge/`](./bridge/) & [`tools/`](./tools/) | `REGISTER_M` | Synchronized [`ACE_SYNC_LEDGER.json`](./bridge/ACE_SYNC_LEDGER.json) (`SYNC-48`), [`FOUR_REPO_SYNC_POLICY.md`](./bridge/FOUR_REPO_SYNC_POLICY.md), and [`github_math_guard.py`](./tools/github_math_guard.py). |
| [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) | `REGISTER_I` | Cleanly partitioned historical `QMK-RVC-V2..V9` (`8` papers), early-2026 `QMK-ERT-*` (`12` papers), and founding September `2025` manuscripts (`2` papers). |

---

## 4. Quick Start & Complete Reproduction

```bash
git clone https://github.com/NathaliaLietuvaite/Quantenfeld-Materie-Kondensator-QMK.git
cd Quantenfeld-Materie-Kondensator-QMK

# 1. Run all 20 automated Python, Thermo-Gate, Lindblad-QND, RTL, Lean-4 & OP02 unit tests
python3 -m unittest discover -s qmk_v11/tests -v
python3 -m unittest discover -s qmk_v10/tests -v

# 2. Run the full forensic verifier (OP02 + Verilator/Icarus + Lean 4 + GFM Math Guard + SHA256SUMS)
python3 -m qmk_v10.check_qmk_receipts

# 3. Verify all 35 cryptographic SHA-256 file seals
sha256sum -c SHA256SUMS.txt
```

---

## 5. License

Distributed under the **MIT Open Source License** (Universal Heritage Class). See [`LICENSE.txt`](./LICENSE.txt) for the full constitutional open-infrastructure statement.

*Synchronized on `V-MAX-12 Node Alpha` — 15 December 2026.*
