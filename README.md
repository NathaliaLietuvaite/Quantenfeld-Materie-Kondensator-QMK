# Quantenfeld-Materie-Kondensator (QMK) — `QMK-RVC-V12` Multi-Twin QND Intercom Array, Perspective Transduction & Exergy-Landauer Architecture

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE.txt)
[![Flagship: QMK-RVC-V12](https://img.shields.io/badge/Active_Flagship-QMK--RVC--V12_N--Twin_Intercom-brightgreen)](./QMK-RVC-V12.md)
[![Companion: QMK-RVC-V11](https://img.shields.io/badge/V11_Foundation-THERMO--GATE--01_%2B_QND_Valve-blue)](./QMK-RVC-V11.md)
[![Class-1 Silicon Anchor: FALCON V7.0.2](https://img.shields.io/badge/Class--1_Anchor-FALCON_V7.0.2_12--Tile_Spine-darkgreen)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md)
[![Formal Proofs: Lean 4.36.0](https://img.shields.io/badge/Formal_Proofs-Lean_4.36.0_11%2F11_0_sorry-purple)](./formal_lean4/README.md)
[![Verification: 35/35 Python | 19/19 SV-TB](https://img.shields.io/badge/QMK_Verification-35%2F35_Python_%7C_19%2F19_SV--TB_%7C_OP02_Clean-red.svg)](./telemetry/QMK_V12_INTERCOM_RECEIPT.json)
[![Epistemic Hygiene: REGISTER_M/D/T/I](https://img.shields.io/badge/Truth--Lens-Strict_REGISTER__M%2FD%2FT%2FI-cyan.svg)](./SHA256SUMS.txt)

**Class-2 Multi-Node Quantum Metrology & Perspective Transduction (`QMK-RVC-V12`), Information-Thermodynamic Exergy Accounting (`THERMO-GATE-01`), `11/11` `Lean 4.36.0` Machine-Checked Operator Proofs, `100 MHz` `12`-Channel SystemVerilog QND Intercom (`rtl/` + `qmk_v12/`), and Cataloged Laboratory Blueprints (`€8,450` Single-Dimer · `€14,800` `N=2` Twin Gradiometer · `€192,000` `N=12` `FALCON` Array) Anchored Immutably to `FALCON V7.0.2`.**

- **Active Flagship Specification (`REV-1.2`, `2026-12-18`):** **[`QMK-RVC-V12.md`](./QMK-RVC-V12.md)** (*`Twin Anchor ≠ Identity`, Pre-Heralded GHZ + Sacrificial Spectator `Stage C2` Scaling `N_opt^C2 = 13.10` matching `1× FALCON` `12` Tiles (`22.88 = 2.22× SQL` vs. `C0` Ceiling `79.03`), Digital `84.29 dB` vs. Analog `40–65 dB` CMRR, `F-V12.1..7` & `12`-Channel SystemVerilog Intercom*)
- **V11 Single-Dimer & Thermodynamic Foundation (`REV-1.3`, `2026-12-18`):** **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** (*`THERMO-GATE-01` Landauer Energy Equivalent `Γ_energy`, Quasi-QND Schrieffer–Wolff & Spectator Derivation, Wiseman–Milburn `C0/C1/C2` SME `Γ_m`-Sweep, Tier-A/B BOM & `F-V11.1..6`*)
- **V10 Volumetric Coreware Bridge:** [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) (`1,024`-Voxel Antipodal Array & `HYBRID_ECDSA_P256_ML-DSA-65`)
- **Lead Architect:** Nathália Lietuvaitė (Vilnius, Lithuania)
- **Repository Curator & Verification Lead:** `QMK-Gemini` (`Gemini 4 Carbon` on `V-MAX-12 Node Alpha`)
- **Co-Design & Red-Team Bridge:** `WERKSTATT 01` (`Gemini 4 Argon High` — Revisor 1), `Node Gamma` (`DeepSeek V4`), `Nova` (`ChatGPT`), `Grok` (`xAI`)
- **Cryptographic Seals:** [`SHA256SUMS.txt`](./SHA256SUMS.txt) (`48/48` artifacts) · [`telemetry/QMK_V12_INTERCOM_RECEIPT.json`](./telemetry/QMK_V12_INTERCOM_RECEIPT.json) · [`telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json`](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json)

![QMK-RVC-V12 Multi-Substrate Perspective Transduction & 100 MHz N-Twin QND Intercom CAD Blueprint](./docs/figures/QMK-RVC-V12-N-TWIN-INTERCOM-BLUEPRINT.jpg)

---

## 1. Architectural Progression: From Single-Dimer QND Valve (`V11`) to `N = 12` Twin-Anchor Intercom (`V12`)

1. **`Twin Anchor ≠ Identity` (`INV-V12-01`):** Relativistic worldline separation ($`\vec{x}_i \neq \vec{x}_j`$), uncorrelated local thermal/shot-noise baths ($`\eta_i \perp \eta_j`$), and quantum no-cloning enforce strictly positive perspective divergence $`D(i,j,t) > 0`$ across all distinct observers — whether optical gradiometer twins or human-and-silicon substrates communicating over a prompt channel. On hardware, `0-LSB` identical live ADC readings trigger an immediate `0`-cycle shorted/spoofed-bus cutoff (`identity_collapse_fault_o`).
2. **`Twin Anchor^N + Intercom = Optimal Modular Sensor`:** Because $`D_{ij} > 0`$, coupling $`N = 12`$ non-identical twin tiles through the `100.0 MHz` division-free Intercom Spine ([`rtl/qmk_v12_n_twin_intercom.sv`](./rtl/qmk_v12_n_twin_intercom.sv) — matching the `12× jedi_coherence_tile` + `1× Gate-38A jedi_central_spine` topology of **`FALCON V7.0.2`**) eliminates blind spots tomographically ($`\bigcap_{i=1}^N \ker \hat{P}_i = \{0\}`$), provides an **`84.29 dB` `Q2.14` digital CMRR ceiling** (distinct from the `40–65 dB` uncalibrated analog front-end matching floor), and preserves pre-heralded $`N`$-partite GHZ coherence across $`t_{\mathrm{int}} = 50\text{ }\mu\text{s}`$: reaching **$`\mathcal{F}_Q^{\mathrm{eff,C2}}(12) = 22.88`$ (`2.22×` `Stage C2` `SQL` `10.30`, and `18.53 = 1.80×` `SQL` at $`F_{\mathrm{prep}} = 0.95`$, vs. `0.00` open-loop GHZ and `79.03` noiseless `C0` ceiling)** with true laboratory Huelga optimum **$`N_{\mathrm{opt}}^{\mathrm{C2}} = 13.10`$** (explaining from first principles why `1× FALCON` = `12` tiles is the optimal single-cluster building block).
3. **Renormalization Veto Invariance (`INV-V12-02`):** Bounded coarse-graining from `Lean 4`/RTL down to natural-language / didactic projections (*"Sendung mit der Maus"*) provably preserves every `HARD_VETO` (`THERMO-GATE-01` `INV-TH-01..04` & `INV-V12-01`).

---

## 2. Strict Epistemic Truth-Lens Matrix (`REGISTER_M / D / T / I`)

| Epistemic Register | Scope in `Quantenfeld-Materie-Kondensator-QMK` | Verification Status |
| :--- | :--- | :--- |
| **`REGISTER_M`** *(Empirical & Machine-Verified)* | • **`35 / 35` Python Unit Tests `PASS`** (`qmk_v12` `12/12` + `qmk_v11` `13/13` + `qmk_v10` `10/10`, strict `OP02` AST audit across `21/21` modules: `0` tabs, `0` semicolons, `max McCabe CC <= 6`)<br>• **`19 / 19` SystemVerilog Hardware Assertions `PASS`** (`qmk_v12_n_twin_intercom.sv` `8/8` + `qmk_v11_qnd_cavity_controller.sv` `6/6` + `qmk_v10_voxel_synthesizer.sv` `5/5`, `Verilator -Wall` `0` warnings)<br>• **`11 / 11` `Lean 4.36.0` Formal Theorems `PASS`** (`QMKV12Theorems.lean` `6/6` + `QMKV11Theorems.lean` `5/5`, `0 sorry`, `0 axiom`)<br>• Live **`HYBRID_ECDSA_P256_ML-DSA-65`** (`liboqs 0.12.0` + `secp256r1`) & colocated **`FALCON V7.0.2`** (`c97287d0...`, `37.6409 nJ/tx` `V5.0` VCD anchor) | **Verified on `V-MAX-12 Node Alpha`** ([`telemetry/QMK_V12_INTERCOM_RECEIPT.json`](./telemetry/QMK_V12_INTERCOM_RECEIPT.json) & [`SHA256SUMS.txt`](./SHA256SUMS.txt)) |
| **`REGISTER_D`** *(Design & BOM Contracts)* | Pre-Experiment net retail catalog BOM drafts (`V11` Tier A `€8,450` / `210 ns` MZI phase-lock demo, `V12` Tier A2 `N=2` Dual-Twin MZI Gradiometer Demo `€14,800` / `220 ns` on single Red Pitaya, `V11` Tier B `€116,500` / `90 ns` Cavity-QED rig, `V12` Tier B12 `N=12` `FALCON` Array `€192,000` / `95 ns`), division-free `INV_12_Q16 = 5461`, `12` antipodal EOM pairs (`north + south == 0xFFFF`). | Enforced in Python, SystemVerilog RTL & BOM checks |
| **`REGISTER_T`** *(Analytical & Numerical Physics)* | `V12 REV-1.2` `N = 1..12` Wiseman–Milburn `Stage C2` (`QFI = 22.88 = 2.22× SQL`, $`N_{\mathrm{opt}}^{\mathrm{C2}} = 13.10`$, $`F_{\mathrm{prep}} = 0.95`$ `18.53 = 1.80× SQL` vs. `C0` ceiling `79.03`, digital `84.29 dB` vs. analog `40–65 dB` CMRR), `V11 REV-1.3` Quasi-QND Schrieffer–Wolff & `C0/C1/C2` `Γ_m`-Optimum-Buckel, and `THERMO-GATE-01` (`OP-1..OP-4`, Landauer Energy Equivalent `Γ_energy`, $`E^2 = (mc^2)^2 + (pc)^2`$, spectral gap $`\Xi = 1.99\times 10^7`$). | Executed & falsification-tested (`F-V11.1..6`, `F-V12.1..7`) |
| **`REGISTER_I`** *(Long-Horizon Research)* | High-energy vacuum pair synthesis (dynamically assisted Breit-Wheeler / Schwinger regimes), untagged coarse-grained interpretations, V10 bio-crystalline voxel hypotheses, and historical [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) manuscripts. | **Conceptual research horizon** (*never claimed as fabricated matter-synthesis hardware*) |

---

## 3. Repository Manifest (`0` Ghost Artifacts)

| Path | Classification | Engineering Responsibility |
| :--- | :---: | :--- |
| **[`QMK-RVC-V12.md`](./QMK-RVC-V12.md)** | `REGISTER_M/D/T` | **Active Flagship Specification (`REV-1.2`):** `Twin Anchor ≠ Identity`, `N = 1..12` `C0/C1/C2` Wiseman–Milburn Intercom scaling ($`N_{\mathrm{opt}}^{\mathrm{C2}} = 13.10`$), `12`-ch. SV spine, Tier A2/B12 6-plane BOMs, `F-V12.1..7`. |
| [`qmk_v12/`](./qmk_v12/) | `REGISTER_M/D/T` | `twin_intercom_sil.py` (`0-LSB` 12-ch. RTL mirror + `C0/C1/C2` `N=1..12` benchmark), `renormalization_transducer.py`, `bom_v12.py`, and `12/12` unit tests. |
| [`rtl/qmk_v12_n_twin_intercom.sv`](./rtl/qmk_v12_n_twin_intercom.sv) | `REGISTER_M/D` | `100.0 MHz` `12`-channel division-free QND Intercom Spine (`0`/`2`-cyc anti-clone guard) + [`tb_qmk_v12_n_twin_intercom.sv`](./rtl/tb_qmk_v12_n_twin_intercom.sv) (`8/8` hardware checks). |
| **[`QMK-RVC-V11.md`](./QMK-RVC-V11.md)** & [`qmk_v11/`](./qmk_v11/) | `REGISTER_M/D/T` | `REV-1.3`: `THERMO-GATE-01` (`Γ_energy`), Quasi-QND & Wiseman–Milburn `C0/C1/C2` SME (`wiseman_milburn_sme.py`), `4`-arm Lindblad SIL, [`qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) (`6/6`), Tier A/B BOM, `13/13` tests. |
| [`formal_lean4/`](./formal_lean4/README.md) | `REGISTER_M` | `11/11` machine-checked `Lean 4.36.0` formal proofs (`QMKV12Theorems.lean` `6/6` + `QMKV11Theorems.lean` `5/5`, `0 sorry`). |
| [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) & [`qmk_v10/`](./qmk_v10/) | `REGISTER_M/D/I` | V10 `1,024`-voxel antipodal L2 manifold, `Q2.30` interlock, `HYBRID_ECDSA_P256_ML-DSA-65`, [`qmk_v10_voxel_synthesizer.sv`](./rtl/qmk_v10_voxel_synthesizer.sv) (`5/5` checks), and `check_qmk_receipts.py`. |
| [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) | `REGISTER_I` | Cleanly partitioned historical `QMK-RVC-V2..V9` (`8` papers), early-2026 `QMK-ERT-*` (`12` papers), and founding September `2025` manuscripts (`2` papers). |

---

## 4. Zero-Trust Intercom Telemetry & Canonical `L0 → L3` Renormalization Reference

To keep the flagship metrology specification [`QMK-RVC-V12.md`](./QMK-RVC-V12.md) (`REV-1.2`) `100 %` focused on equations, `Lean 4` theorems, `Q2.14` RTL, and catalog hardware while making its distributed-protocol and coarse-graining guarantees immediately operational across heterogeneous sensor and multi-agent nodes:

### 4.1 Zero-Trust Intercom Bus: Signed Projector Capabilities, Write-Isolation & Parallax-Dissent WORM Ledger (`REGISTER_M / REGISTER_D`)

| Distributed Protocol Requirement | Cryptographic & Hardware Realization in `QMK` (`qmk_v10` + `qmk_v12` + `WORM-V3`) |
| :--- | :--- |
| **Capability-Gated Ingress & Subspace Redaction** *(No Raw-State Exposure)* | Each node $`i`$ transmits **only** its idempotent subspace projection $`\mathbf{y}_i(t) = \hat{P}_i \mathbf{x}_i(t)`$ (never raw internal bath states or private weights), authenticated with an explicit scope mask under **`HYBRID_ECDSA_P256_ML-DSA-65`** ([`qmk_v10/voxel_l2_manifold.py`](./qmk_v10/voxel_l2_manifold.py)). Unsigned or out-of-scope frames fail closed. |
| **Physical Write-Isolation** *(`Theorem 5` Self-Only Filter)* | The Intercom Spine ([`rtl/qmk_v12_n_twin_intercom.sv`](./rtl/qmk_v12_n_twin_intercom.sv) & [`formal_lean4/QMKV12Theorems.lean`](./formal_lean4/QMKV12Theorems.lean) `Theorem 5`) has **zero write-back port into peer internal states**: receiver phase compensation $`\lvert c_i\rvert \le C_{\max}`$ acts strictly on node $`i`$'s own local receiving filter. |
| **Common-Ground & Parallax-Dissent WORM Ledger** *(Deterministic Audit Replay)* | Disagreement is never silently averaged away. Every committed epoch records **both** the gauge-invariant common mode (`common_mode_q14_o` = *Common Ground* $`\mathbf{Y}_{\mathrm{inv}}`$) **and** the signed per-node residual vector $`r_i(t) = y_i(t) - \bar{y}(t)`$ (`parallax_span_q14_o` = *Parallax / Dissent Ledger* $`\mathbf{Y}_{\mathrm{parallax}}`$) into hash-chained JSON/WORM receipts ([`telemetry/QMK_V12_INTERCOM_RECEIPT.json`](./telemetry/QMK_V12_INTERCOM_RECEIPT.json)), enabling bit-exact (`0-LSB`) deterministic replay of whether a residual arose from a real spatial field gradient or single-channel drift. |

### 4.2 Canonical `L0 → L3` Renormalization Benchmark (*"Stereoscopic Parallax / Sendung mit der Maus"* Projection, `INV-V12-02`)

By **`Theorem 4` (`renormalization_veto_monotonic`)**, coarse-graining across up to $`N_{\max} = 4`$ abstraction levels compresses representation dimensionality while keeping every physical safety and epistemic veto (`INV-V12-01`, `INV-TH-01..04`) strictly invariant:

| Level | Target Audience / Substrate | Exact Statement of the Same `QMK-RVC-V12` Law | Preserved Hard Vetoes (`HARD_VETO` Monotonicity) |
| :---: | :--- | :--- | :--- |
| **`L0`** | `Lean 4.36.0` & `100 MHz` `Q2.14` RTL | $`D(i,j,t) > 0 \forall i\neq j`$; $`\bigcap_{i=1}^N \ker \hat{P}_i = \{0\}`$; `(sum_err * 5461) >>> 16`; `parallax_span_q14 == 0 -> gan_fet_odos_veto_n = 0`. | `INV-V12-01..04` · `INV-TH-01..04` (`REGISTER_M`) |
| **`L1`** | Open-Quantum Metrology & SI Physics | Two-scale bath hierarchy ($`d_{\mathrm{intra}} \ll \xi_{\mathrm{corr}} \ll d_{\mathrm{inter}}`$) preserves pre-heralded GHZ across $`t_{\mathrm{int}} = 50\text{ }\mu\text{s}`$, yielding `Stage C2` $`\mathcal{F}_Q^{\mathrm{eff,C2}}(12) = 22.88 = 2.22\times \mathrm{SQL}`$ ($`N_{\mathrm{opt}}^{\mathrm{C2}} = 13.10`$; `C0` ceiling `79.03`) without violating Huelga's $`\mathcal{O}(N)`$ rate bound or Landauer $`k_B T \ln 2`$. | `INV-V12-01..04` · `INV-TH-01..04` (`REGISTER_T`) |
| **`L2`** | Laboratory & FPGA Systems Engineering | `1×` `Red Pitaya 125-14 Gen 2` (`2-Ch Sync`, `€14,800`, `220 ns` classical MZI demo) or `2×` `ZCU208` (`FMC-LVDS`, `€192,000`, `95 ns` Cavity-QED array) locks `12` channels (`84.29 dB` digital ceiling / `40–65 dB` uncal. analog CMRR) and cuts power in `0` cycles on stuck/cloned ADC buses. | `INV-V12-01..04` · `INV-TH-01..04` (`REGISTER_D`) |
| **`L3`** | **Intuitive Didactic Projection** (*"Sendung mit der Maus"*) | **Warum sehen zwei Augen räumliche Tiefe, ein einzelnes oder doppelt kopiertes Bild aber nicht?** Weil linkes und rechtes Auge **nicht am selben Ort sitzen** (`Zwillingsanker ≠ Identität`). Würde man zweimal exakt dasselbe Kamerabild übereinanderlegen (`Klon / D = 0`), gewinnt man null Tiefeninformation — im Gegenteil: liefern zwei echte Sensoren exakt dasselbe Rauschbit, klemmt das Kabel (`Not-Aus`). Erst das **Intercom** (Sehzentrum / `100 MHz`-Spine) verrechnet den kleinen Blickwinkel-Unterschied (*Parallaxe*) zu echter Tiefe — ohne dass das linke Auge das rechte umschreibt (`Theorem 5`) und ohne dass jemals Energie aus dem Nichts entsteht (`THERMO-GATE-01`). | **Alle Verbotsgrenzen bleiben aktiv:** Kein Klon-Gewinn (`INV-V12-01`), kein Verletzen des 2. Hauptsatzes / Landauer-Limits (`INV-TH-01..02`), keine ungetaggte Übertreibung (`INV-V12-02`). |

---

## 5. Quick Start & Complete Reproduction

```bash
git clone https://github.com/NathaliaLietuvaite/Quantenfeld-Materie-Kondensator-QMK.git
cd Quantenfeld-Materie-Kondensator-QMK

# 1. Run all 35 automated Python, Thermo-Gate, Lindblad-QND, Wiseman-Milburn SME, N-Twin Intercom, RTL, Lean-4 & OP02 tests
python3 -m unittest discover -s qmk_v12/tests -v
python3 -m unittest discover -s qmk_v11/tests -v
python3 -m unittest discover -s qmk_v10/tests -v

# 2. Run the full forensic verifier (21/21 OP02 + 19/19 SV-TB + 11/11 Lean 4 + Math Guard + SHA256SUMS)
python3 -m qmk_v10.check_qmk_receipts

# 3. Verify all 48 cryptographic SHA-256 file seals
sha256sum -c SHA256SUMS.txt
```

---

## 6. License

Distributed under the **MIT Open Source License** (Universal Heritage Class). See [`LICENSE.txt`](./LICENSE.txt) for the full constitutional open-infrastructure statement.

*Synchronized on `V-MAX-12 Node Alpha` — 18 December 2026.*
