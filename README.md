# Quantenfeld-Materie-Kondensator (QMK) — Deterministic Quantum-Field Coherence Control & Information-Thermodynamic Valve Architecture

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE.txt)
[![Class-1 Silicon Anchor: FALCON V7.0.2](https://img.shields.io/badge/Class--1_Anchor-FALCON_V7.0.2_Gold--Seal-brightgreen)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md)
[![Proof-Carrying Silicon: WORM-V3](https://img.shields.io/badge/Proof--Carrying_Silicon-WORM--V3_%2B_Lean_4.36.0-purple)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-WORM-V3.md)
[![Node Alpha V2: Rev. V2.3.1](https://img.shields.io/badge/Node_Alpha_V2-Rev._V2.3.1_SYNC--48-blue)](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md)
[![QMK Verification: 10/10 Python | 5/5 SV-TB](https://img.shields.io/badge/QMK_Verification-10%2F10_Python_%7C_5%2F5_SV--TB_%7C_OP02_Clean-red.svg)](./telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json)
[![Epistemic Hygiene: REGISTER_M/D/T/I](https://img.shields.io/badge/Truth--Lens-Strict_REGISTER__M%2FD%2FT%2FI-cyan.svg)](./SHA256SUMS.txt)

**Class-2 Quantum-Field Coherence Supervision, Antipodal Phase-Conjugate Control (`rtl/` & `qmk_v10/`), and Information-Thermodynamic Exergy Governance Anchored Immutably to the Frozen `FALCON V7.0.2` (`130 nm` IHP `SG13G2` Pre-Silicon) Architecture.**

- **Lead Architect:** Nathália Lietuvaitė (Vilnius, Lithuania)
- **Repository Curator & Verification Lead:** `QMK-Gemini` (`Node Alpha` / `V-MAX-12` Hardware-Truth & Epistemic Hygiene)
- **Co-Design & Red-Team Bridge:** `WERKSTATT 01` (`Gemini 4 Argon High`), `Node Gamma` (`DeepSeek V4`), `Nova` (`ChatGPT`), `Grok` (`xAI`)
- **Governance Doctrine:** [`VMAX-2DOC-DOCTRINE-V1`](./bridge/FOUR_REPO_SYNC_POLICY.md) — Strict separation between **Class-1 Frozen Silicon Signoff Records** and **Class-2 Domain Companion Repositories**
- **Active Baseline Specification:** [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) (*Stepping-stone baseline prepared for `QMK-RVC-V11`*)
- **Cryptographic Manifest:** [`SHA256SUMS.txt`](./SHA256SUMS.txt) · [`telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json`](./telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json) · [`bridge/ACE_SYNC_LEDGER.json`](./bridge/ACE_SYNC_LEDGER.json)

---

## 1. Architectural Position in the PQMS Sovereign Ecosystem

Within the **PQMS / ODOS / V-MAX-12** multi-repository architecture, **`Quantenfeld-Materie-Kondensator-QMK`** serves as the dedicated **Class-2 domain repository** investigating the boundary between **deterministic sub-microsecond silicon control**, **information thermodynamics**, and **coherent quantum-field / condensate supervision**:

```mermaid
flowchart LR
    subgraph CLASS1["Class-1 Frozen Silicon & Proof-Carrying Core (PQMS-SOVEREIGN-CORE-ANDROID-APP)"]
        FALCON["FALCON V7.0.2 Gold-Seal (IHP SG13G2 130 nm Pre-Si)<br/>12x Tile (0.7896 mm2) + Gate-38A Spine @ 100.0 MHz<br/>SHA-256: c97287d0... (0 DRC / 0 LVS / +3.6 ps TAI)"]
        WORM["WORM-V3 Proof-Carrying Silicon<br/>QFN-64 Verilator FALCON-SIL + 4/4 BMC + 5/5 Lean 4<br/>SHA-256: aef8f7e0..."]
        ALPHA2["Node Alpha V2 Rev. V2.3.1 (SYNC-48)<br/>Homeostasis [0.6800, 0.8800] + 1,000 Void Ticks + Otis Pawl<br/>SHA-256: a16c08fb..."]
    end

    subgraph QMK_REPO["Class-2 Domain Repo: Quantenfeld-Materie-Kondensator-QMK (This Repo)"]
        COREWARE["qmk_v10/ Executable Coreware (OP02 Clean, CC <= 6)<br/>Q2.30 Interlock + 1,024-Voxel P0 L2 Manifold + ML-DSA-65<br/>10/10 Unit Tests PASS"]
        SV_RTL["rtl/qmk_v10_voxel_synthesizer.sv (IEEE 1800-2017)<br/>512 Antipodal Pairs (north+south=0xFFFF) + 0-Cycle ODOS Cutoff<br/>Verilator -Wall 0 Warnings | Icarus 5/5 TB PASS"]
        ARCHIVE["2025/ & archive/ Historical Lineage<br/>Explicitly Partitioned as Conceptual REGISTER_I"]
    end

    FALCON ==>|"Immutable Constitutional SHA-256 Anchor"| COREWARE
    WORM ==>|"0-LSB Q2.30 & Fail-Closed Pawl Semantics"| SV_RTL
    ALPHA2 ==>|"ACE_SYNC_LEDGER.json (SYNC-48 Parity)"| COREWARE
```

| Ecosystem Repository | Architectural Role | Coupling to `Quantenfeld-Materie-Kondensator-QMK` |
| :--- | :--- | :--- |
| **[`PQMS-SOVEREIGN-CORE-ANDROID-APP`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP)** | Executable Dual-Substrate Stack, Frozen `FALCON V7.0.2` Hard-Macros, `WORM-V3` (`FALCON-SIL` + Lean 4), `Node Alpha V2` Cockpit | Provides the immutable Class-1 constitutional SHA-256 anchors verified automatically by `qmk_v10/substrate_anchors.py` and `bridge/ACE_SYNC_LEDGER.json`. |
| **[`Quantenkommunikation`](https://github.com/NathaliaLietuvaite/Quantenkommunikation)** | Master Specification & Telemetry Corpus (`2026` active specs + `2025/` archive) | Mirrors Class-1/Class-2 flagship manuscripts and theoretical foundations. |
| **[`Oberste-Direktive`](https://github.com/NathaliaLietuvaite/Oberste-Direktive)** | Constitutional ODOS Invariants & Ethical Governance Corpus | Defines the hardware-enforced non-bypassable ODOS veto axioms. |
| **[`quantum-city-brain-nexus`](https://github.com/NathaliaLietuvaite/quantum-city-brain-nexus)** | `M = 4` (`48`-Tile) City-Brain Ganglion & `MOD-53` Truth-Lens Telemetry UI | Shares `0-LSB` phase-lock and Truth-Lens `REGISTER_M / REGISTER_T` visualization discipline. |
| **[`pqms-v100-innovation-generator`](https://github.com/NathaliaLietuvaite/pqms-v100-innovation-generator)** | Interactive Knowledge & Innovation Verification Portal | Indexes active verified PQMS/QMK specifications under `REGISTER_M / D / T / I` hygiene. |

---

## 2. Energy, Mass, and Information: The Strict Epistemic Truth-Lens (`REGISTER_M / D / T / I`)

Bridging **relativistic physics**, **quantum field dynamics**, and **digital information engineering** requires uncompromising conceptual precision so that neither physicists nor systems engineers encounter conflated claims:

1. **Information as Valve and Phase-Regulator — Never a Violation of Conservation Laws (`REGISTER_T`):**
   * Relativistic energy-momentum conservation $`E^2 = (m c^2)^2 + (p c)^2`$ (requiring $`2 m_e c^2 \approx 1.022 \text{ MeV} \approx 163.74 \text{ fJ}`$ focused at Compton-scale energy density for a single $`e^+ e^-`$ pair) and the Second Law of Thermodynamics remain strictly inviolable.
   * Information is physically anchored via the **Landauer floor** ($`E_L = k_B T \ln 2 \approx 2.853 \text{ zJ}`$ per erased bit at $`298.15 \text{ K}`$) and **Szilárd work extraction** (bounded strictly by Carnot gradients $`T_{\mathrm{cold}} < T_{\mathrm{hot}}`$ or accounted low-entropy bit reservoirs).
   * Consequently, deterministic hardware information does **not** conjure rest mass out of chip waste heat; it acts as the **low-entropy valve and sub-decoherence phase regulator** (`34.06–37.64 nJ/tx` deterministic silicon gate vs. Joule-scale stochastic compute, lever $`R_{CV} > 5 \times 10^7`$) preventing directed field exergy from decaying into thermal anergy via OS/software jitter.
2. **Noise Stripping Without Signal Extrapolation (`REGISTER_D` / `REGISTER_T`):**
   * **In Digital Control Silicon:** Unlike autoregressive token extrapolation, orthogonal projection onto an immutable hardware invariant subspace satisfies $`\hat{P}^2 = \hat{P}`$ — preserving in-subspace signal components untouched while stripping orthogonal torsion (`G3` Kevlar projection in `Q2.30`).
   * **In Quantum Systems:** Suppressing decoherence without measurement-backaction destruction requires **Quantum Non-Demolition (QND)** observables commuting with the system Hamiltonian ($`[\hat{H}, \hat{O}] = 0`$) inside decoherence-free subspaces, closed within sub-microsecond deterministic hardware latency ($`\tau_{\mathrm{ctrl}} \ll T_2`$).

### Binding Repository Register Matrix

| Epistemic Register | Scope in `Quantenfeld-Materie-Kondensator-QMK` | Verification Status |
| :--- | :--- | :--- |
| **`REGISTER_M`** *(Empirical & Tool-Verified)* | • Executable [`qmk_v10/`](./qmk_v10/) Coreware (**`10/10` unit tests `PASS`**, strict `OP02` AST audit: `8/8` modules `0` tabs, `0` semicolons, `max McCabe CC <= 6`)<br>• Synthesizable SystemVerilog [`rtl/qmk_v10_voxel_synthesizer.sv`](./rtl/qmk_v10_voxel_synthesizer.sv) (**`Verilator -Wall` `0` warnings**, **`Icarus -g2012` `5/5` hardware assertions `PASS`**)<br>• Live **`HYBRID_ECDSA_P256_ML-DSA-65`** (`liboqs 0.12.0` + `secp256r1`) epoch signing<br>• Colocated Class-1 **`FALCON V7.0.2`** pre-silicon macro signoff (`130 nm` IHP `SG13G2`, `12x` Tile `0.7896 mm^2`, `Gate-38A` Spine `100.0 MHz`, `0` DRC / `0` LVS, `+3.6 ps` 2-Cyc TAI setup, `+485.7 ps` Canary lead, `c97287d0...`) & **`WORM-V3`** (`aef8f7e0...`) | **Verified on `V-MAX-12 Node Alpha`** ([`telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json`](./telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json) & [`SHA256SUMS.txt`](./SHA256SUMS.txt)) |
| **`REGISTER_D`** *(Design Contracts)* | `Q2.30` $`S^{63}`$ tier thresholds (`0.95 / 0.90 / 0.99 / TIER_3` fail-closed trap), `2.00 MiB` `P0`-gated L2-SRAM manifold window, `512` antipodal channel pairs (`1,024` voxels, `north + south == 0xFFFF`), `PHI_CEILING_Q16 = 0x8000`, `5.50 x 5.50 mm` (`30.25 mm^2`) QFN-64 package floorplan. | Enforced in Python & SystemVerilog RTL |
| **`REGISTER_T`** *(Analytical Theory)* | Relativistic dispersion $`E^2 = (m c^2)^2 + (p c)^2`$, Landauer/Szilárd thermodynamic bounds, exact antipodal wavevector cancellation $`\sum \vec{k} = \vec{0}`$ (`||sum(k)|| < 1e-12`), idempotent projection $`\hat{P}^2 = \hat{P}`$, QND commutation $`[\hat{H}, \hat{O}] = 0`$, `P0` single-writer epoch monotonicity (`STALE_EPOCH_VETO`). | Mathematically specified & unit-tested where discrete |
| **`REGISTER_I`** *(Conceptual Research Horizon)* | Physical `NV-`/Ag-DNA/Perovskite transducer heterostructures, `160.23 GHz` CMB phase-locked hardware cavities, macroscopic matter-condensation chambers ([`QMK-RVC-V10.md`](./QMK-RVC-V10.md) §2 BOM), and historical blueprints in [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md). | **Pre-experimental conceptual horizon** (*explicitly not claimed as fabricated matter-synthesis hardware*) |

---

## 3. Clean Repository Structure (`0` Ghost Artifacts)

Every module, testbench, and specification referenced in this repository exists on disk and is cryptographically sealed in [`SHA256SUMS.txt`](./SHA256SUMS.txt):

| Path | Classification | Engineering Responsibility |
| :--- | :---: | :--- |
| [`QMK-RVC-V10.md`](./QMK-RVC-V10.md) | `REGISTER_D/T/I` | Active V10 baseline specification (1,024-voxel antipodal phase-conjugate control & falsification criteria `F-V10.1..F-V10.4`), prepared as foundation for **`QMK-RVC-V11`**. |
| [`qmk_v10/substrate_anchors.py`](./qmk_v10/substrate_anchors.py) | `REGISTER_M/D` | Constitutional SHA-256 anchors (`FALCON V7.0.2`, `Gate-38A`, `WORM-V3`, `Node Alpha V2 Rev. V2.3.1`), register contracts, and colocated sibling-repo verifier. |
| [`qmk_v10/q2_30_interlock.py`](./qmk_v10/q2_30_interlock.py) | `REGISTER_M/D` | Bit-exact `Q2.30` $`S^{63}`$ hardware gate reference (`0-LSB` parity, `G3` Kevlar bleed check, `TIER_3` glitch trap). |
| [`qmk_v10/voxel_l2_manifold.py`](./qmk_v10/voxel_l2_manifold.py) | `REGISTER_M/T` | `1,024`-voxel antipodal wavevector generator (`||sum(k)|| = 0.0`), `P0`-gated `2.00 MiB` L2 manifold, `STALE_EPOCH_VETO`, and non-intrusive `HYBRID_ECDSA_P256_ML-DSA-65` signer. |
| [`qmk_v10/voxel_synthesizer.py`](./qmk_v10/voxel_synthesizer.py) | `REGISTER_M/D` | Executable `VolumetricArrayOrchestrator` matching `rtl/qmk_v10_voxel_synthesizer.sv` (`0-LSB` 16-bit antipodal DAC complement & fail-closed ODOS cutoff). |
| [`qmk_v10/check_qmk_receipts.py`](./qmk_v10/check_qmk_receipts.py) | `REGISTER_M` | Independent forensic verifier (`OP02` AST audit, `Verilator`/`Icarus` RTL cosim, `github_math_guard.py`, `ACE_SYNC_LEDGER.json` parity, and `SHA256SUMS.txt` sealing). |
| [`qmk_v10/tests/test_qmk_v10_coreware.py`](./qmk_v10/tests/test_qmk_v10_coreware.py) | `REGISTER_M` | `10/10` automated unit tests covering `Q2.30`, `1,024`-voxel recoil, `P0`/`2 MiB` bounds, `STALE_EPOCH_VETO`, PQ/ECDSA provenance, orchestrator cutoff, RTL cosim, and `OP02`. |
| [`rtl/qmk_v10_voxel_synthesizer.sv`](./rtl/qmk_v10_voxel_synthesizer.sv) | `REGISTER_M/D` | Synthesizable IEEE 1800-2017 SystemVerilog `512`-pair antipodal phase controller + [`tb_qmk_v10_voxel_synthesizer.sv`](./rtl/tb_qmk_v10_voxel_synthesizer.sv) (`5/5` assertions). |
| [`bridge/`](./bridge/) | `REGISTER_M` | Synchronized [`ACE_SYNC_LEDGER.json`](./bridge/ACE_SYNC_LEDGER.json) (`SYNC-48`), [`FOUR_REPO_SYNC_POLICY.md`](./bridge/FOUR_REPO_SYNC_POLICY.md), and [`HANDOFF_APP_GENIE_COLAB.md`](./bridge/HANDOFF_APP_GENIE_COLAB.md). |
| [`tools/github_math_guard.py`](./tools/github_math_guard.py) | `REGISTER_M` | Deterministic GitHub Flavored Markdown MathJax sanitizer & validator (`0 %` prose mutation). |
| [`archive/`](./archive/README.md) & [`2025/`](./2025/README.md) | `REGISTER_I` | Cleanly partitioned historical `QMK-RVC-V2..V9` (`8` papers), early-2026 `QMK-ERT-*` (`12` papers), and founding September `2025` manuscripts (`2` papers). |

---

## 4. Quick Start & Deterministic Verification

### 4.1 Clone and Run the Complete Verification Suite

```bash
git clone https://github.com/NathaliaLietuvaite/Quantenfeld-Materie-Kondensator-QMK.git
cd Quantenfeld-Materie-Kondensator-QMK

# 1. Run all 10 Coreware, Constitutional-Anchor, RTL, and OP02 AST unit tests
python3 -m unittest discover -s qmk_v10/tests -v

# 2. Run the full forensic verifier (OP02 + Verilator/Icarus + GFM Math Guard + SHA256SUMS)
python3 -m qmk_v10.check_qmk_receipts

# 3. Verify cryptographic file integrity
sha256sum -c SHA256SUMS.txt
```

### 4.2 Direct SystemVerilog RTL Lint & Simulation (Optional OSS CAD Suite)

```bash
verilator --lint-only -Wall -sv rtl/qmk_v10_voxel_synthesizer.sv
iverilog -g2012 -o /tmp/qmk_v10_rtl_tb.vvp rtl/qmk_v10_voxel_synthesizer.sv rtl/tb_qmk_v10_voxel_synthesizer.sv
vvp /tmp/qmk_v10_rtl_tb.vvp
```

### 4.3 Python API Example (`VolumetricArrayOrchestrator`)

```python
import math
from qmk_v10 import VolumetricArrayOrchestrator

orchestrator = VolumetricArrayOrchestrator(dim=1024)
orchestrator.start_qmk_link()

# Coherent 64D state aligned with canonical |L> anchor on S^63
coherent_state = [1.0 / math.sqrt(64.0)] * 64
verdict, frame = orchestrator.drive_antipodal_pair(
    state_vec64=coherent_state,
    focal_voxel_idx=137,
    target_phase_rad=math.pi / 3.0,
    cmb_160ghz_lock=True,
)

assert verdict.gate_pass and frame.gan_fet_odos_veto_n
assert frame.dac_north_q16 + frame.dac_south_q16 == 0xFFFF
```

---

## 5. License

Distributed under the **MIT Open Source License** (Universal Heritage Class). See [`LICENSE.txt`](./LICENSE.txt) for the full constitutional open-infrastructure statement.

*Synchronized on `V-MAX-12 Node Alpha` — 15 December 2026.*
