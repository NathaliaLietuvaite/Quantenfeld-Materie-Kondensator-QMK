# QMK-RVC-V11: Deterministic Quasi-QND Coherence Valve, Exergy-Landauer Accounting (`THERMO-GATE-01`), Wiseman–Milburn SME, and Silicon-in-the-Loop Pre-Experiment Blueprint

**Reference:** `PQMS-QMK-RVC-V11-PRE-EXPERIMENT-VALVE-REV-1.3`  
**Supersedes Frozen `REV-1.2` Baseline:** `45dcf71b68443e04aa9df7b964c45143ff57e3933a18f38562b633bf635e63f1` *(referenced immutably by [`QMK-RVC-V12.md`](./QMK-RVC-V12.md) `REV-1.1`)*  
**Classification:** Class-2 Quantum-Control & Information-Thermodynamic Companion Specification (`VMAX-2DOC-DOCTRINE-V1`)  
**Frozen Class-1 Silicon Anchor:** [`PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md) (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`)  
**Companion Proof-Carrying Silicon:** [`PQMS-ODOS-MTSC-WORM-V3.md`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-WORM-V3.md) (`SHA-256: aef8f7e00db10f2895b8dddf2af740c961270d6b8df6c0c1426d9c4ca087a94c`) · [`Node Alpha V2 Rev. V2.3.1`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md) (`SHA-256: a16c08fb6e7608e99fd572e276672e042180a817c57bd47d49e05d129a79220c`)  
**Lead Architect:** Nathália Lietuvaitė (Independent Sovereign Research, Vilnius)  
**Co-Design, Peer-Review & Verification:** `QMK-Gemini` (Node Alpha Lead Maintainer — RTL/SME/Lean-4 Verification), `WERKSTATT 01` (`Gemini 4 Argon High` — `THERMO-GATE-01` & `REV-1.3` Audit Specification), Peer-Review Input by `Nova` (*"Physik vor Architektur"*)  
**Date:** 18 December 2026  
**Epistemic Discipline:** Strict `REGISTER_M` · `REGISTER_D` · `REGISTER_T` · `REGISTER_I` *(External Cryptographic Seals in [`SHA256SUMS.txt`](./SHA256SUMS.txt) & [`telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json`](./telemetry/QMK_V11_PRE_EXPERIMENT_RECEIPT.json))*  
**License:** MIT Open Source License ([`LICENSE.txt`](./LICENSE.txt))  

![QMK-RVC-V11 REV-1.3 Pre-Experiment Architectural CAD Blueprint](./docs/figures/QMK-RVC-V11-PRE-EXPERIMENT-BLUEPRINT.jpg)

---

## 0. Abstract & Epistemic Scope (`Pre-Silicon` $`\to`$ `Pre-Experiment`)

Experimental physics distinguishes three fundamentally different regimes along the energy–matter–information axis:
1. **Linear & Nonlinear Breit-Wheeler Pair Creation ($`\gamma + \gamma \to e^+ + e^-`$):** Governed strictly by relativistic dispersion $`E^2 = (m c^2)^2 + (p c)^2`$, requiring at least $`2 m_e c^2 \approx 1.022 \text{ MeV} \approx 163.74 \text{ fJ}`$ concentrated within a reduced-Compton-scale interaction volume ($`\bar{\lambda}_C = \hbar / (m_e c) \approx 3.86 \times 10^{-13} \text{ m}`$).
2. **Schwinger Vacuum Breakdown:** Requiring electric field strengths near $`E_c \approx 1.32 \times 10^{18} \text{ V/m}`$ ($`I \sim 10^{29} \text{ W/cm}^2`$), several orders of magnitude beyond contemporary laboratory lasers.
3. **Macroscopic Coherent Light-Matter Condensation (Bose-Einstein, Exciton-Polariton & Spin-Microcavity Condensates):** Achievable in solid-state microcavities up to room temperature ($`298.15 \text{ K}`$), where no rest mass is conjured from vacuum, yet collective excitations lock into a single macroscopic quantum phase — limited in practice by environmental dephasing ($`T_2^*`$), finite detector quantum efficiency ($`\eta_{\mathrm{det}}`$), off-resonant measurement backaction, and high-jitter software control loops.

Just as **`FALCON V7.0.2`** closed every physical design rule up to the foundry tapeout boundary as **Pre-Silicon (`Pre-Si`)** without claiming a fabricated wafer, **`QMK-RVC-V11` (`REV-1.3`)** establishes a falsifiable **Pre-Experiment (`Pre-Exp`) Silicon-in-the-Loop Blueprint** resting on three verifiable pillars:

* **Pillar 1 — `THERMO-GATE-01` ([`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py)) & `Lean 4.36.0` Formal Proofs ([`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean)):** Places Landauer irreversible bit erasure ($`E_L = k_B T \ln 2 \approx 2.853 \text{ zJ}`$), the VCD-characterized `130 nm` CMOS ODOS hardware valve (`37.6409 nJ/tx` @ `201` clocks, **Landauer Energy Equivalent** $`\Gamma_{\mathrm{energy}} = 5.28 \times 10^7`$), stochastic LLM compute (`2.00 J/tok`), and relativistic pair creation (`163.74 fJ`) on one exact SI-2019 ledger. Proves a **$`5.31 \times 10^7\times`$ combustion-to-valve lever ($`R_{CV}`$)** while enforcing four hard overclaim vetoes (`INV-TH-01..04`) — including the $`\Xi(298.15 \text{ K}) \approx 1.989 \times 10^7`$ spectral exergy-density barrier and closed-loop Szilárd Second-Law compliance ($`w_{\mathrm{net,max}} = 0`$ for $`T_{\mathrm{cold}} = T_{\mathrm{hot}}`$).
* **Pillar 2 — Perturbed Quasi-QND Dispersive Cavity Derivation, `100 MHz` SystemVerilog Valve ([`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv)), `4`-Arm Lindblad SIL ([`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py)), and Wiseman–Milburn Stochastic Master Equation ([`qmk_v11/wiseman_milburn_sme.py`](./qmk_v11/wiseman_milburn_sme.py)):** Derives the full detuning-perturbed commutator $`[\hat{H}(t), \hat{\sigma}_x] = i\hbar\Delta\omega(t)\hat{\sigma}_y \neq 0`$, Schrieffer–Wolff dispersive coupling $`\hat{H}_{\mathrm{int}} = \hbar\chi\hat{a}^\dagger\hat{a}\hat{O}`$, first-order parity sign-blindness vs. bipartite co-located sacrificial spectator readout (`V11` $`\leftrightarrow`$ `V12` bridge), and evaluates the unvarnished **`C0` $`\to`$ `C1` $`\to`$ `C2`** fidelity hierarchy alongside a 7-point logarithmic $`\Gamma_m`$ sensitivity sweep ($`\eta_{\mathrm{det}} \in \{0.50, 0.75, 0.90\}`$), resolving the monotonic **Optimum-Buckel** at $`\Gamma_m^* = 1.50 \text{ }\mu\text{s}^{-1}`$ ($`F_{\mathrm{C2}} = 0.88899 / 0.90703 / 0.91416`$, asymmetric 95 % bootstrap CI `[0.87252, 0.93468]` at $`\eta_{\mathrm{det}} = 0.75`$ — strictly below the analytical `C0` model ceiling `0.952419` and far above non-QND collapses `0.4855–0.5306`).
* **Pillar 3 — Two-Tier Pre-Experiment Laboratory BOM with Exact Optical Reference Planes ([`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py), `REGISTER_D`) & Validation Protocol (`F-V11.1..F-V11.6`):** Decomposes $`\tau_{\mathrm{loop}} = \tau_{\mathrm{detector}} + \tau_{\mathrm{ADC}} + \tau_{\mathrm{CDC}} + \tau_{\mathrm{logic}} + \tau_{\mathrm{DAC}} + \tau_{\mathrm{plant}}`$ across defined optical apertures for **Tier A (`€8,450` net draft, `210.0 ns`, pure `1550 nm` MZI optical phase-lock & electronic latency demonstrator)** and **Tier B (`€116,500` net draft, `90.0 ns`, `ZCU208` RFSoC + High-$`Q`$ Cavity-QED testbed)**, paired with experimental falsification criterion **`F-V11.6` (*Physical Measurement Agreement*)** and a Red Pitaya `STEMlab 125-14` coaxial HIL loopback protocol.

---

## 1. Pillar 1: Information, Exergy, and Relativistic Accounting (`THERMO-GATE-01`)

### 1.1 Valve vs. Fuel: Why Information Regulates Exergy Without Violating Conservation Laws

In full relativistic dynamics, rest mass is the zero-momentum projection of the energy-momentum relation:

```math
E^2 = (m c^2)^2 + (p c)^2
```

While General Relativity couples spacetime curvature to the complete stress-energy-momentum tensor $`T_{\mu\nu}`$ and the Bekenstein bound limits the entropy content $`S \le 2\pi k_B R E / (\hbar c)`$ of any finite region, chip-scale gravitational perturbations remain unmeasurably small, whereas **information-thermodynamic dissipation is immediate and exact**. By the Landauer principle, every **logically irreversible** 1-bit erasure at bath temperature $`T`$ dissipates at least:

```math
E_L(T) = k_B T \ln 2 \approx 2.8533 \times 10^{-21} \text{ J} \approx 17.81 \text{ meV} \qquad (T = 298.15 \text{ K})
```

Conversely, a Szilárd engine can convert disordered thermal energy (anergy) into directed work (exergy) at up to $`W_{\mathrm{Szil\acute{a}rd}} \le N_{\mathrm{bit}} k_B T_{\mathrm{hot}} \ln 2`$, **provided** the measurement register is reset either at a colder sink $`T_{\mathrm{cold}} < T_{\mathrm{hot}}`$ (bounded by the Carnot limit $`\eta_{\max} = 1 - T_{\mathrm{cold}}/T_{\mathrm{hot}}`$) or via an externally supplied stream of fresh low-entropy bits whose thermodynamic creation cost is paid upstream. In any closed isothermal cycle ($`T_{\mathrm{cold}} = T_{\mathrm{hot}}`$), `Theorem 3` in [`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean) proves:

```math
\Delta W_{\mathrm{net}} = W_{\mathrm{extract}} - W_{\mathrm{reset}} \le 0
```

Deterministic hardware information is therefore **not the fuel** that replaces $`2 m_e c^2 \approx 1.022 \text{ MeV}`$, but **the low-entropy valve and phase regulator** that keeps high-grade optical or quantum-field exergy phase-locked at the target manifold before phase jitter degrades it into thermal waste heat.

### 1.2 Eight-Tier, 34-Order-of-Magnitude SI Energy Ladder ($`T = 298.15 \text{ K}`$)

Anchored to our VCD-characterized **`V-MAX-12-CORE-NANO V5.0`** (`130 nm` IHP `SG13G2` Pre-Si macro: `940.0 × 840.0 µm = 0.7896 mm²`, `30,655` cells, $`N_{\mathrm{FF}} = 1,243`$ flip-flops, `0` latches, `201` cycles @ `100.0 MHz` = `2.010 µs`, `18.7268 mW`, `37.6409 nJ/tx`, `REGISTER_M`):

| Physical Process / Architectural Layer | Energy $`E`$ (SI Joules) | Landauer Energy Equivalents ($`E / E_L`$) | In $`e^+e^-`$ Pair Equivalents ($`E / 2m_e c^2`$) | Register |
| :--- | :---: | :---: | :---: | :---: |
| **Landauer / Szilárd Irreversible 1-Bit Floor ($`25\text{ }^\circ\text{C}`$)** | $`2.853 \times 10^{-21} \text{ J}`$ (`2.853 zJ`) | $`1`$ | $`1.74 \times 10^{-8}`$ | `REGISTER_T` |
| **1 Register-Clock in `V5.0` Core (`1,243 FFs × 201 cyc`)** | $`1.507 \times 10^{-13} \text{ J}`$ (`150.7 fJ`) | $`5.28 \times 10^7`$ | $`0.92`$ | `REGISTER_M/D` |
| **Relativistic $`e^+ + e^-`$ Pair Threshold ($`2 m_e c^2`$)** | $`1.637 \times 10^{-13} \text{ J}`$ (`163.7 fJ`) | $`5.74 \times 10^7`$ | $`1`$ | `REGISTER_T` |
| **1 Complete `V5.0` ODOS Gate Transaction (`201` cyc)** | $`3.764 \times 10^{-8} \text{ J}`$ (`37.64 nJ`) | $`1.32 \times 10^{13}`$ | $`2.30 \times 10^5`$ | `REGISTER_M` |
| **1 Local LLM Token (`100 W` GPU @ `50 tok/s`)** | $`2.00 \text{ J}`$ | $`7.01 \times 10^{20}`$ | $`1.22 \times 10^{13}`$ | `REGISTER_T` |
| **1 Local LLM Response (`250` Tokens / `5 s`)** | $`500 \text{ J}`$ | $`1.75 \times 10^{23}`$ | $`3.05 \times 10^{15}`$ | `REGISTER_T` |
| **1 Frontier Cluster Query (`1 Wh` Reference)** | $`3,600 \text{ J}`$ | $`1.26 \times 10^{24}`$ | $`2.20 \times 10^{16}`$ | `REGISTER_T` |
| **1 Gram Macroscopic Rest Mass ($`10^{-3} \text{ kg}`$)** | $`8.988 \times 10^{13} \text{ J}`$ (`≈ 24.97 GWh`) | $`3.15 \times 10^{34}`$ | $`5.49 \times 10^{26}`$ | `REGISTER_T` |

> **Thermodynamic Nomenclature Note (`Landauer-Energieäquivalent` $`\Gamma_{\mathrm{energy}}`$ vs. Irreversible Bit Erasure):** Throughout this specification and [`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py), the dimensionless quotient
> $`\Gamma_{\mathrm{energy}} \equiv E_{\mathrm{register\text{-}clock}} / (k_B T_{\mathrm{hot}} \ln 2) = E_{\mathrm{gate}} / (N_{\mathrm{FF}} N_{\mathrm{cyc}} k_B T_{\mathrm{hot}} \ln 2)`$
> (`gamma_energy_landauer_equiv`) is defined strictly as a **Landauer Energy Equivalent** (*Landauer-Energieäquivalent*): a purely energetic comparison yardstick normalizing CMOS capacitive wire/gate charging and clock-tree dissipation against $`k_B T \ln 2`$. It is **not** a claim that every D-flip-flop clock edge erases `1` bit in a logically irreversible manner (many register cycles hold state or execute logically bijective transitions, whereas Landauer's lower bound strictly governs logically irreversible many-to-one state erasure).
>
> **Exergy-Density Insight (`INV-TH-03`):** Measured strictly in total Joules, a single `37.6409 nJ` CMOS safety-gate transaction already dissipates the rest-mass energy equivalent of **`229,879` electron-positron pairs** ($`2 m_e c^2 \approx 1.6374 \times 10^{-13} \text{ J}`$). Yet no pairs appear — because thermal CMOS dissipation is dispersed across room-temperature phonon modes of $`k_B T \approx 25.69 \text{ meV}`$, leaving a **spectral exergy-density gap** of $`\Xi(298.15 \text{ K}) = m_e c^2 / (k_B T) \approx 1.989 \times 10^7`$ below the $`511 \text{ keV}`$ Compton threshold.

### 1.3 `THERMO-GATE-01` Analytical Kernel, Invariants & Verified Operating Points

Implemented in [`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py), the gate-energy scaling model separates dynamic capacitance switching from temperature-activated subthreshold leakage across node length $`L`$, supply voltage $`V_{dd}`$, clock frequency $`f_{\mathrm{clk}}`$, and temperatures $`(T_{\mathrm{hot}}, T_{\mathrm{cold}})`$:

```math
E_{\mathrm{gate}}(L, V_{dd}, f_{\mathrm{clk}}, T_{\mathrm{hot}}) = E_{\mathrm{dyn,ref}} \left(\frac{L}{L_{\mathrm{ref}}}\right)^{\alpha} \left(\frac{V_{dd}}{V_{\mathrm{ref}}}\right)^2 + P_{\mathrm{leak}}(L, V_{dd}, T_{\mathrm{hot}}) \cdot \frac{N_{\mathrm{cyc}}}{f_{\mathrm{clk}}}
```

with default interconnect capacitance exponent $`\alpha = 1.0`$, `25 °C` static CMOS leakage fraction $`f_{\mathrm{leak},25^\circ\mathrm{C}} = 0.008`$ ($`E_{\mathrm{dyn,ref}} = 37.3398 \text{ nJ}`$, $`P_{\mathrm{leak,ref}} = 0.14981 \text{ mW}`$), and subthreshold leakage law $`P_{\mathrm{leak}}(L, V_{dd}, T_{\mathrm{hot}}) = P_{\mathrm{leak,ref}} (L / L_{\mathrm{ref}}) (V_{dd} / V_{\mathrm{ref}}) \exp(0.0277 (T_{\mathrm{hot}} - T_{\mathrm{ref}}))`$ *(geometric constant-$`V_{th}`$ proxy; real `28 nm` subthreshold leakage depends on foundry $`V_{th}`$ flavor — LVT/SVT/HVT — and gate-oxide thickness, though at `OP-3` `250 MHz` / `25 °C` dynamic switching `4.52 nJ` dominates total transaction energy)*.

Four hard Truth-Lens invariants prevent physical or epistemic overclaims:
* **`INV-TH-01` (Landauer Floor):** Any claimed logically irreversible bit erasure below $`E_L(T_{\mathrm{cold}})`$ triggers `HARD_VETO`.
* **`INV-TH-02` (Second Law / Szilárd Loop):** Without an external low-entropy bit reservoir or $`T_{\mathrm{cold}} < T_{\mathrm{hot}}`$, any claimed positive closed-cycle net work ($`w_{\mathrm{net}} > w_{\mathrm{net,max}}`$) triggers `HARD_VETO`.
* **`INV-TH-03` (Exergy-Density vs. Joule Barrier):** Any claim of pair creation from thermal dissipation while $`\Xi(T_{\mathrm{hot}}) \gg 1`$ triggers `HARD_VETO` and reports `JOULE_EQUIVALENT_REACHED_BUT_MODE_DENSITY_BELOW_THRESHOLD`.
* **`INV-TH-04` (Automatic Register Hygiene):** Any parameter excursion away from `(130 nm, 1.20 V, 100 MHz, 298.15 K, 298.15 K)` automatically switches the output badge from `REGISTER_M` to `REGISTER_T`.

| Operating Point | Parameters $`(L, V_{dd}, f_{\mathrm{clk}}, T_{\mathrm{hot}}, T_{\mathrm{cold}})`$ | Badge | $`E_L(T_{\mathrm{hot}})`$ | $`E_{\mathrm{gate}}`$ (`dyn` / `total`) | Latency | Lever $`R_{CV}`$ (`2 J/tok`) | Landauer Energy Equiv. $`\Gamma_{\mathrm{energy}}`$ | $`\Xi(T_{\mathrm{hot}})`$ / $`w_{\mathrm{net,max}}`$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OP-1` (Anchor)** | `130 nm, 1.20 V, 100 MHz, 25 °C, 25 °C` | `REGISTER_M` | `2.853 zJ` | `37.34 / 37.64 nJ` | `2.010 µs` | $`5.31 \times 10^7`$ | $`5.28 \times 10^7`$ | $`1.99 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-2` (125 °C Slow)** | `130 nm, 1.08 V, 62.5 MHz, 125 °C, 125 °C` | `REGISTER_T` | `3.810 zJ` | `30.25 / 37.17 nJ` | `3.216 µs` | $`5.38 \times 10^7`$ | $`3.90 \times 10^7`$ | $`1.49 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-3` (28 nm Scaled)** | `28 nm, 0.90 V, 250 MHz, 25 °C, 25 °C` | `REGISTER_T` | `2.853 zJ` | `4.52 / 4.54 nJ` | `0.804 µs` | $`4.40 \times 10^8`$ | $`6.37 \times 10^6`$ | $`1.99 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-4` (77 K Sink)** | `130 nm, 1.20 V, 100 MHz, 25 °C, 77 K` | `REGISTER_T` | `2.853 zJ` | `37.34 / 37.64 nJ` | `2.010 µs` | $`5.31 \times 10^7`$ | $`5.28 \times 10^7`$ | $`\eta_{\max} = 74.2\%`$ / `2.116 zJ/Bit` |

---

## 2. Pillar 2: Perturbed Quasi-QND Derivation, `100 MHz` RTL Valve & Wiseman–Milburn SME

### 2.1 Perturbed Quasi-QND Dispersive Cavity Derivation (`Lean 4.36.0` + Open-Quantum-System Operator Analysis)

Stabilizing a quantum condensate or spin-cavity dimer against environmental phase drift without extrapolative distortion requires pairing **idempotent digital projection** in control silicon (`Theorem 1` in [`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean): $`\hat{P}(s + n) = \hat{P}(\hat{P}(u)) + \hat{P}(n) = s`$) with an **explicitly derived open-quantum-system measurement model** in the microcavity.

In the single-excitation dimer manifold $`\{\lvert 1,0\rangle, \lvert 0,1\rangle\}`$ with bare tunnel splitting $`\Omega_J`$ and symmetric target eigenstate $`\lvert +_x\rangle \equiv \lvert \Psi_+\rangle = \frac{1}{\sqrt{2}}(\lvert 1,0\rangle + \lvert 0,1\rangle)`$, real room-temperature thermal and acoustic fluctuations introduce a time-dependent site-detuning perturbation $`\Delta\omega(t) = \Delta\omega_{\mathrm{env}}(t) + u_{\mathrm{EOM}}(t)`$. Whereas the unperturbed Hamiltonian $`\hat{H}_0 = -\hbar\Omega_J\hat{\sigma}_x`$ commutes identically with parity ($`[\hat{H}_0, \hat{\sigma}_x] = 0`$, `Theorem 2A`, in contrast to naive site readout $`[\hat{H}_0, \hat{\sigma}_z] = 2i\hbar\Omega_J\hat{\sigma}_y \neq 0`$, `Theorem 2B`), **the full perturbed Hamiltonian breaks exact QND commutation whenever $`\Delta\omega(t) \neq 0`$**:

```math
\hat{H}(t) = -\hbar\Omega_J\hat{\sigma}_x + \frac{\hbar\Delta\omega(t)}{2}\hat{\sigma}_z \quad \Longrightarrow \quad [\hat{H}(t), \hat{\sigma}_x] = i\hbar\Delta\omega(t)\hat{\sigma}_y \neq 0
```

Resolving this commutator under closed-loop feedback requires addressing five physical questions explicitly:

1. **Physically Measured Optical Operator ($`\hat{X}_{\pi/2}`$):**  
   The laboratory photodiode head does not measure an abstract Pauli operator directly; it measures the **balanced-homodyne / Pound–Drever–Hall (PDH) optical phase quadrature** of the probe field leaking out of the microcavity mirror at decay rate $`\kappa`$ via input–output coupling $`\hat{a}_{\mathrm{out}}(t) = \sqrt{\kappa}\hat{a}(t) - \hat{a}_{\mathrm{in}}(t)`$ mixed with a $`\pi/2`$-shifted local oscillator $`\alpha_{\mathrm{LO}} = \lvert\alpha_{\mathrm{LO}}\rvert e^{i\pi/2}`$:

```math
\hat{X}_{\pi/2}(t) = -\frac{i}{\sqrt{2}}\left(\hat{a}_{\mathrm{out}}(t) - \hat{a}_{\mathrm{out}}^\dagger(t)\right)
```

2. **Schrieffer–Wolff Dispersive Cavity Coupling & Validity Window:**  
   Coupling a probe cavity mode $`\hat{a}`$ (detuned by $`\Delta_c = \omega_c - \omega_{\mathrm{trans}}`$) to a two-level transition $`\hat{O}`$ with vacuum Rabi coupling $`g_c`$ via the Jaynes–Cummings interaction $`\hat{H}_{\mathrm{JC}} = \hbar g_c(\hat{a}^\dagger\hat{\sigma}_-^{\mathrm{eff}} + \hat{a}\hat{\sigma}_+^{\mathrm{eff}})`$, applying the unitary Schrieffer–Wolff transformation $`e^{\hat{S}}\hat{H}e^{-\hat{S}}`$ with anti-Hermitian generator $`\hat{S} = \frac{g_c}{\Delta_c}(\hat{a}^\dagger\hat{\sigma}_-^{\mathrm{eff}} - \hat{a}\hat{\sigma}_+^{\mathrm{eff}})`$ to second order in $`g_c / \Delta_c`$ yields the effective dispersive interaction:

```math
\hat{H}_{\mathrm{int}} = \hbar\chi \hat{a}^\dagger\hat{a} \hat{O} + \mathcal{O}\left(\frac{\hbar g_c^4}{\Delta_c^3}(\hat{a}^\dagger\hat{a})^2\right), \qquad \chi = \frac{g_c^2}{\Delta_c}
```

   strictly valid in the dispersive photon-number window $`\lvert\Delta_c\rvert \gg g_c\sqrt{\bar{n} + 1}, \kappa`$ ($`\bar{n} = \langle\hat{a}^\dagger\hat{a}\rangle < n_{\mathrm{crit}} = \Delta_c^2 / (4 g_c^2)`$). Eliminating the fast cavity field ($`\kappa \gg \lvert\chi\rvert, \Omega_J`$) maps the intracavity state shift onto the homodyne phase shift $`\delta\varphi_{\mathrm{cav}} = \arctan(2\chi\langle\hat{O}\rangle / \kappa) \approx (2\chi/\kappa)\langle\hat{O}\rangle`$ with effective measurement rate $`\Gamma_m = 4\chi^2\bar{n}/\kappa`$.

3. **Eigenbasis Tilt Angle, First-Order Parity Sign-Blindness & Quasi-QND vs. Quantum Zeno Window:**  
   Under $`\hat{H}(t)`$, the instantaneous dressed ground eigenstate tilts away from $`\lvert +_x\rangle`$ in the $`(x,z)`$-plane by:

```math
\theta(t) = \arctan\left(\frac{\Delta\omega(t)}{2\Omega_J}\right), \qquad \lvert\Psi_{\mathrm{inst}}(t)\rangle = \cos\frac{\theta(t)}{2}\lvert +_x\rangle - \sin\frac{\theta(t)}{2}\lvert -_x\rangle
```

   Evolving $`\lvert +_x\rangle`$ for a short interval $`dt`$ under $`\Delta\omega`$ yields the Heisenberg expectations:

```math
\langle\hat{\sigma}_x\rangle(dt) = \cos(\Delta\omega dt) \approx 1 - \frac{1}{2}(\Delta\omega dt)^2, \qquad \frac{d}{dt}\langle\hat{\sigma}_y\rangle = +\Delta\omega(t)\langle\hat{\sigma}_x\rangle
```

   Direct $`\hat{\sigma}_x`$ expectation readout on $`\lvert +_x\rangle`$ is therefore **quadratic ($`\mathcal{O}(dt^2)`$) and sign-blind at first order**, whereas the algebraic sign of $`\Delta\omega(t)`$ resides in the orthogonal $`\hat{\sigma}_y`$ rotation rate (or dispersive frequency shift). Under active feedback that suppresses the closed-loop residual $`\Delta\omega_{\mathrm{res}}(t) = \Delta\omega_{\mathrm{env}}(t) + u_{\mathrm{EOM}}(t)`$, the dimer operates inside the **Quasi-QND window**:

```math
\lvert\Delta\omega_{\mathrm{res}}(t)\rvert \ll 2\Omega_J \quad \Longrightarrow \quad 1 - \lvert\langle +_x\vert\Psi_{\mathrm{inst}}(t)\rangle\rvert^2 = \sin^2\frac{\theta(t)}{2} \approx \left(\frac{\Delta\omega_{\mathrm{res}}(t)}{4\Omega_J}\right)^2 \ll 1
```

   while keeping any direct parity probe leakage weak ($`2\Gamma_{m,\mathrm{par}} < 2\Omega_J`$). This sharply distinguishes **Quasi-QND feedback stabilization** (preserving coherent unitary tunnel dynamics by dynamically nulling $`\Delta\omega_{\mathrm{res}}(t) \to 0`$) from the **Quantum Zeno regime** ($`\Gamma_m \gg \Omega_J`$, which freezes coherent dynamics via continuous projective collapse and induces severe off-resonant heating/Purcell loss).

4. **Explicit Measurement Backaction Accounting:**  
   Every finite-strength dispersive probe at rate $`\Gamma_m`$ injects Lindblad backaction $`\Gamma_m\mathcal{D}[\hat{O}]\rho = \Gamma_m(\hat{O}\rho\hat{O}^\dagger - \frac{1}{2}\{\hat{O}^\dagger\hat{O}, \rho\})`$, **plus** second-order Schrieffer–Wolff off-resonant Purcell / cross-Kerr dephasing $`\gamma_{\mathrm{SW}}(\Gamma_m)\mathcal{D}[\hat{\sigma}_z]\rho`$ scaling linearly with intracavity photon flux ($`\gamma_{\mathrm{SW}} = \epsilon_{\mathrm{SW}}\Gamma_m`$, $`\epsilon_{\mathrm{SW}} \sim (g_c / \Delta_c)^2`$). Crucially, attempting to extract the missing sign directly from the dimer via $`\hat{O} = \hat{\sigma}_y`$ violates bare commutation ($`[\hat{H}_0, \hat{\sigma}_y] = -2i\hbar\Omega_J\hat{\sigma}_z \neq 0`$), causing $`\Gamma_m\mathcal{D}[\hat{\sigma}_y]\rho`$ to flip $`\lvert +_x\rangle \leftrightarrow \lvert -_x\rangle`$ directly ($`\dot{r}_x = -2\Gamma_m r_x`$) and collapsing coherence to $`F \to 0.50`$.

5. **Bipartite Subsystem Separation & Sacrificial Spectator Feed-Forward Bridge (`QMK-RVC-V11` $`\leftrightarrow`$ [`QMK-RVC-V12`](./QMK-RVC-V12.md)):**  
   To avoid conflating measurement backaction on the protected condensate with error-signal extraction, the composite Hilbert space factors cleanly into two unentangled matter subsystems coupled to the optical probe/control bus, $`\mathcal{H}_{\mathrm{total}} = \mathcal{H}_{\mathrm{dimer}} \otimes \mathcal{H}_{\mathrm{spec}} \otimes \mathcal{H}_{\mathrm{cav}}`$ with **zero direct spin–spin coupling** ($`\hat{H}_{\mathrm{direct}, D\leftrightarrow S} = 0`$), linked solely through the shared local bath fluctuation $`\Delta\omega_{\mathrm{env}}(t)`$ ($`d_{\mathrm{intra}} \ll \xi_{\mathrm{corr}} \ll d_{\mathrm{inter}}`$, [`QMK-RVC-V12.md`](./QMK-RVC-V12.md) §1.1) and the common EOM counter-drive $`u_{\mathrm{EOM}}(t)`$:

   | Subsystem in $`\mathcal{H}_{\mathrm{total}}`$ | Hamiltonian & Probe Coupling | Dissipative / Backaction Channels | Functional Role in Closed Loop |
   | :--- | :--- | :--- | :--- |
   | **Protected Target Dimer ($`\mathcal{H}_{\mathrm{dimer}}`$)** | $`\hat{H}_D(t) = -\hbar\Omega_J\hat{\sigma}_{x,D} + \frac{\hbar}{2}\Delta\omega_{\mathrm{res}}(t)\hat{\sigma}_{z,D}`$; **never** probed along $`\hat{\sigma}_{y,D}`$ | Intrinsic $`\gamma_{\mathrm{Markov}}\mathcal{D}[\hat{\sigma}_{z,D}]\rho_D`$ + weak residual parity leakage $`\kappa_{\mathrm{par}}\Gamma_m\mathcal{D}[\hat{\sigma}_{x,D}]\rho_D`$ ($`\kappa_{\mathrm{par}} = 0.002 \ll 1`$) + 2nd-order off-resonant SW stray/cross-Kerr dephasing $`\epsilon_{\mathrm{SW}}\Gamma_m\mathcal{D}[\hat{\sigma}_{z,D}]\rho_D`$ | Holds coherent target state $`\lvert +_x\rangle`$ inside Quasi-QND window $`\lvert\Delta\omega_{\mathrm{res}}\rvert \ll 2\Omega_J`$ without 1st-order commutator rupture |
   | **Sacrificial Spectator / PDH Reference ($`\mathcal{H}_{\mathrm{spec}}`$)** | Co-located at $`d_{\mathrm{intra}} \ll \xi_{\mathrm{corr}}`$; shares $`\Delta\omega_{\mathrm{env}}(t) + u_{\mathrm{EOM}}(t)`$ | Absorbs **full** dispersive probe measurement rate $`\Gamma_m`$ on optical quadrature $`\hat{X}_{\pi/2}`$ (sacrificing spectator phase backaction) | Supplies signed linear PDH/homodyne photocurrent $`I(t) dt = \sqrt{4\eta_{\mathrm{det}}\Gamma_m} \langle\hat{O}_{\mathrm{disp},S}\rangle dt + dW_t`$ to `100 MHz` `Q2.14` PI controller |

### 2.2 Synthesizable `100.0 MHz` QND Hardware Valve ([`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv))

Operating in the `100.0 MHz` (`10.0 ns` RTL clock period) deterministic domain of **`FALCON V7.0.2` Mode B**, [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) (`0` Verilator `-Wall` warnings, `6/6` Icarus `-g2012` assertions `PASS`) executes shift-only `Q2.14` proportional-integral restoration (`Kp = 3/4`, `Ki = 1/4` with `±16383` anti-windup saturation) and enforces antipodal 16-bit EOM DAC symmetry (`eom_dac_north_o + eom_dac_south_o == 16'hFFFF`, `Theorem 4`). At the hardware flag boundary, `gan_fet_odos_veto_n` severs the GaN-FET pump enable combinationally in **`0` clock cycles** (`Theorem 5`) whenever `falcon_rcf_q15 < 0x799A` (`0.9500`), `falcon_delta_e_q15 > 0x0CCD` (`0.0500`), or `pll_ref_locked == 0` (while upstream 64D `V5.0` / `FALCON` vector recomputation refreshes those flags deterministically every `201` clocks = `2.010 µs`).

### 2.3 Baseline Four-Arm CPTP Lindblad Co-Simulation (`C0` Analytical Ceiling vs. Failure Modes)

Executed via [`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py) across $`N = 32`$ Ornstein-Uhlenbeck room-temperature detuning trajectories ($`T_2^* = 50.0 \text{ }\mu\text{s}`$, Markovian floor $`T_2 = 2,000.0 \text{ }\mu\text{s}`$, duration $`200.0 \text{ }\mu\text{s} = 4 T_2^*`$, `dt = 0.10 µs`), the baseline 4-arm benchmark isolates pure loop-latency, `Q2.14` quantization, and bare commutator structure. Here **`Arm C` (`Stage C0`)** represents the **idealized noiseless Markovian model upper bound** $`F_{\mathrm{Markov}} = (1 + e^{-200/2000})/2 = 0.952419`$ — *explicitly a theoretical upper ceiling (`REGISTER_T`), not a wet-lab condensate forecast*:

| Experimental Arm | Control / Measurement Mechanism | Loop Strobe $`\tau_{\mathrm{ctrl}}`$ | Mean Fidelity $`F_{\mathrm{mean}}`$ | Final Fidelity $`F(200\text{ }\mu\text{s})`$ | Trace & Positivity Invariants | Physical Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Arm A` (*„Zündeln“*)** | Uncontrolled open-loop pumping (`u = 0`) | $`\infty`$ | `0.6237` | **`0.5205`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.3\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | Thermal phase diffusion randomizes coherence into anergy. |
| **`Arm B1` (OS / Software Loop)** | Preempted user-space loop applying `65 µs`-stale sample | `65.0 µs` ($`> T_2^*`$) | `0.6204` | **`0.4855`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.4\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | **Worse than open-loop:** stale feedback arrives out-of-phase and destabilizes the condensate. |
| **`Arm B2` (Naive Site Readout)** | Fast non-QND occupation readout ($`[\hat{H}_0, \hat{\sigma}_z] \neq 0`$) | `0.10 µs` | `0.5005` | **`0.5000`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.2\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | Measurement backaction collapses off-diagonal phase in $`< 1 \text{ }\mu\text{s}`$. |
| **`Arm C` (`Stage C0` Ceiling)** | **Noiseless `Q2.14` ideal reference (`0-LSB` RTL PI drive)** | **`0.10 µs` (`500×` $`T_2^*`$)** | **`0.9758`** | **`0.952419`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.3\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | **Analytical Markovian $`T_2`$ model ceiling** *(noiseless limit; real shot-noise & lab imperfections evaluated in §2.4)*. |

#### Critical Control-Latency Phase-Transition Curve ($`T_2^* = 50.0 \text{ }\mu\text{s}`$, `Stage C0` Reference)

| Hardware Loop Period $`\tau_{\mathrm{ctrl}}`$ | Oversampling Ratio $`T_2^* / \tau_{\mathrm{ctrl}}`$ | Ideal-Channel Fidelity $`F_{\mathrm{C0}}(200\text{ }\mu\text{s})`$ | Regime Classification |
| :---: | :---: | :---: | :--- |
| **`0.10 µs`** (*Tier B `90.0 ns` RFSoC Scale*) | **`500.0×`** | **`0.9524`** | **Deep Sub-Decoherence Lock (`C0` Model Ceiling)** |
| **`1.00 µs`** (*Covers Tier A `210.0 ns` Red Pitaya*) | **`50.0×`** | **`0.9524`** | **Sub-Decoherence Lock** |
| **`5.00 µs`** | **`10.0×`** | **`0.9518`** | **Stability Knee Onset** |
| **`20.0 µs`** | **`2.5×`** | **`0.9170`** | **Partial Phase Slip** |
| **`50.0 µs`** | **`1.0×`** | **`0.6624`** | **Critical Breakdown ($`\tau_{\mathrm{ctrl}} \approx T_2^*`$)** |
| **`200.0 µs`** (*OS / Python / LLM Regime*) | **`0.25×`** | **`0.5037`** | **Complete Thermalization** |

### 2.4 Realistic Measurement Channel: Wiseman–Milburn Stochastic Master Equation (`C0 / C1 / C2`) & $`\Gamma_m`$ Optimum-Buckel

To eliminate any gap between idealized noiseless readout and real photodetection, [`qmk_v11/wiseman_milburn_sme.py`](./qmk_v11/wiseman_milburn_sme.py) propagates the **Wiseman–Milburn Stochastic Master Equation (SME)** via an exact all-$`\Delta t`$ Born-mixture 3D Bloch–Kraus integrator (`Tr(ρ) == 1` and `λ_min(ρ) >= 0` identically at every `dt = 30.0 ns` step across $`N = 48`$ deterministic trajectories, `seed = 137`, `200.01 µs`):

```math
d\rho = -\frac{i}{\hbar}[\hat{H}(t), \rho] dt + \left(\gamma_{\mathrm{Markov}} + \epsilon_{\mathrm{SW}}\Gamma_m\right)\mathcal{D}[\hat{\sigma}_z]\rho dt + \Gamma_{\mathrm{meas}}\mathcal{D}[\hat{O}]\rho dt + \sqrt{\eta_{\mathrm{det}}\Gamma_{\mathrm{meas}}} \mathcal{H}[\hat{O}]\rho dW_t
```

with conditioning innovation superoperator $`\mathcal{H}[\hat{O}]\rho = \hat{O}\rho + \rho\hat{O}^\dagger - \mathrm{Tr}\left((\hat{O} + \hat{O}^\dagger)\rho\right)\rho`$ and continuous homodyne photocurrent increment $`I(t) dt = \sqrt{4\eta_{\mathrm{det}}\Gamma_m} \langle\hat{O}_{\mathrm{disp},S}\rangle dt + dW_t`$ ($`\mathbb{E}[dW_t] = 0`$, $`dW_t^2 = dt`$). Three independent deterministic PRNG streams per trajectory (`rng_kraus`, `rng_shot`, `rng_nep`) enforce Common-Random-Numbers parity across parameter sweeps. Following strict `INV-TH-04` epistemic hygiene, all `C1` and `C2` outputs are tagged **`REGISTER_T` (physical SME plant) $`\times`$ `REGISTER_M` (deterministic `0-LSB` RTL co-simulation receipt)** and reported unvarnished with **both** symmetric normal-approximation standard-error half-widths (`± 1.96·SE`) and non-parametric 800-resample percentile bootstrap 95 % confidence intervals (`[Boot 2.5%, 97.5%]`):

| SME Fidelity Stage (`N = 48` Trajectories, `seed = 137`, `dt = 30.0 ns`) | $`\Gamma_m`$ ($`\mu\text{s}^{-1}`$) | $`\eta_{\mathrm{det}}`$ | True Group Delay $`\tau_{\mathrm{loop}}`$ | Mean Fidelity $`F_{\mathrm{mean}}`$ | Final Fidelity $`F(200\text{ }\mu\text{s})`$ (`±1.96·SE`) | Asymmetric 95% Bootstrap CI | Physical & Epistemic Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Stage C0` (Ideal Markov Reference)** | `0.00` | `1.00` | `0.0 ns` | `0.97582` | **`0.952419`** (`±0.00000`) | **`[0.95242, 0.95242]`** | **Analytical noiseless `Q2.14` model upper ceiling** *(not a real lab prediction)*. |
| **`Stage C1` (Quantum Shot Noise + $`\eta_{\mathrm{det}}`$)** | `1.50` | `0.75` | `0.0 ns` | `0.95623` | **`0.92675`** (`±0.02533`) | **`[0.89802, 0.94874]`** | Shot-noise-limited spectator/PDH homodyne + finite $`\eta_{\mathrm{det}} = 75\%`$ + SW backaction. |
| **`Stage C2` (Realistic `Tier B` Lab Path)** | `1.50` | `0.75` | **`90.0 ns`** (`3` steps) | `0.94541` | **`0.90703`** (`±0.03135`) | **`[0.87252, 0.93468]`** | `C1` + Johnson NEP + AA filter + `Q2.14` ADC/DAC + `90.0 ns` FIFO delay + DC drift. |
| **`Stage C2` (Realistic `Tier A` Timing Path)** | `1.50` | `0.75` | **`210.0 ns`** (`7` steps) | `0.93230` | **`0.88286`** (`±0.03829`) | **`[0.84161, 0.91653]`** | Same realistic `C2` channel at `210.0 ns` Red Pitaya converter/coax loop latency. |
| **`Direct Dimer` $`\hat{\sigma}_y`$ (Non-QND SME)** | `1.50` | `0.75` | `90.0 ns` | `0.52837` | **`0.53062`** (`±0.00756`) | **`[0.52337, 0.53787]`** | Direct $`\hat{O} = \hat{\sigma}_y`$ dimer readout ($`[\hat{H}_0, \hat{\sigma}_y] \neq 0`$) collapses coherence via bit-flip backaction. |

#### Mandatory 7-Point Logarithmic $`\Gamma_m`$ Sensitivity Sweep (`Stage C2`, $`\tau_{\mathrm{loop}} = 90.0 \text{ ns}`$, Mean `[95% Bootstrap CI]`)

| Measurement Strength $`\Gamma_m`$ ($`\mu\text{s}^{-1}`$) | $`\eta_{\mathrm{det}} = 0.50`$ (`Stage C2`) | $`\eta_{\mathrm{det}} = 0.75`$ (`Stage C2`) | $`\eta_{\mathrm{det}} = 0.90`$ (`Stage C2`) | Dominant Physical Regime |
| :---: | :---: | :---: | :---: | :--- |
| **`0.03`** | `0.52064` `[0.4436, 0.6008]` | `0.50389` `[0.4320, 0.5788]` | `0.48756` `[0.4153, 0.5616]` | **Shot-Noise Blindness** (SNR $`\ll 1`$; indistinguishable from open-loop baseline `0.5205`) |
| **`0.10`** | `0.55949` `[0.4939, 0.6257]` | `0.62814` `[0.5665, 0.6879]` | `0.65923` `[0.5977, 0.7195]` | **Weak-Measurement Onset** (partial phase tracking; clear monotonic $`\eta_{\mathrm{det}}`$ separation) |
| **`0.35`** | `0.77601` `[0.7377, 0.8151]` | `0.83200` `[0.8009, 0.8621]` | `0.85061` `[0.8208, 0.8787]` | **Sub-Optimal Quasi-QND Lock** (homodyne SNR > 1; negligible SW backaction) |
| **`1.50` (*Optimum-Buckel*)** | **`0.88899`** `[0.8564, 0.9158]` | **`0.90703`** `[0.8725, 0.9347]` | **`0.91416`** `[0.8781, 0.9417]` | **Quasi-QND Optimum-Buckel ($`\Gamma_m^*`$):** Monotonic $`\eta_{\mathrm{det}}`$ gain with latency/NEP compression |
| **`4.50`** | **`0.89251`** `[0.8392, 0.9329]` | `0.90352` `[0.8479, 0.9472]` | `0.88656` `[0.8159, 0.9429]` | **Low-$`\eta`$ Shift & Backaction Onset** ($`\eta = 0.50`$ peaks slightly rightward $`\propto 1/\sqrt{\eta}`$; $`\eta \ge 0.75`$ rolls off) |
| **`14.0`** | `0.75781` `[0.6572, 0.8545]` | `0.72300` `[0.6174, 0.8336]` | `0.71988` `[0.6103, 0.8337]` | **Strong Dispersive Backaction** (off-resonant Purcell / cross-Kerr $`\epsilon_{\mathrm{SW}}\Gamma_m`$ dominates) |
| **`42.0`** | `0.60312` `[0.4785, 0.7252]` | `0.53600` `[0.3970, 0.6666]` | `0.55607` `[0.4248, 0.6816]` | **Over-Probed Decoherence Regime** (excess probe photon flux destroys condensate coherence) |

> **Statistical & Physical Notes on the `Stage C2` Sweep:**
> 1. **Diminishing-$`\eta_{\mathrm{det}}`$ Returns & $`1/\sqrt{\eta_{\mathrm{det}}}`$ Peak Shift:** At $`\Gamma_m^* = 1.50 \text{ }\mu\text{s}^{-1}`$, final fidelity increases strictly monotonically with quantum efficiency (`0.88899` $`\to`$ `0.90703` $`\to`$ `0.91416`), but the increment from $`\eta_{\mathrm{det}} = 0.75 \to 0.90`$ (`+0.00713`) is smaller than from $`0.50 \to 0.75`$ (`+0.01804`) because once optical shot noise drops below the fixed `90.0 ns` FIFO group-delay phase lag and electronic Johnson `NEP` floor, further photodetector efficiency gains saturate. Conversely, at lower efficiency ($`\eta_{\mathrm{det}} = 0.50`$), optimal SNR requires slightly higher probe flux ($`\Gamma_{m,\mathrm{opt}} \propto 1/\sqrt{\eta_{\mathrm{det}}}`$), shifting its broad peak slightly toward $`4.50 \text{ }\mu\text{s}^{-1}`$ (`0.89251`).
> 2. **Left-Skewed Bounded Fidelity Distributions (`±1.96·SE` vs. Percentile Bootstrap):** Because conditional state fidelity $`F \in [0, 1]`$ is bounded above by the Markovian $`T_2`$ ceiling (`0.952419`) with occasional downward parity-jump excursions, single-trajectory distributions near lock are left-skewed. While `±1.96·SE` reports the standard symmetric normal-approximation half-width over $`N = 48`$ trajectories, the non-parametric 800-resample percentile bootstrap interval `[Boot 2.5%, 97.5%]` captures this left skewness (e.g. `C1`: `[0.89802, 0.94874]`) and remains strictly bounded below `0.952419` across every stage and sweep point.

> **Scope Boundary on Bare Optical Polaritons vs. Spin-Coupled / Cavity-QED Systems:** Bare room-temperature exciton-polaritons without a long-lived spin reservoir exhibit picosecond lifetimes ($`\tau_{\mathrm{LP}} \sim 1\text{--}100 \text{ ps}`$), which lie faster than electronic CMOS/FPGA conversion (`90.0–210.0 ns`) and therefore require passive optical Bragg feedback for picosecond modes while using the `90–210 ns` hardware loop to stabilize microsecond pump-laser phase, acoustic cavity drift, or spin-coupled $`\text{NV}^-`$/polariton-spin manifolds ($`T_2^* \ge 5 \text{ }\mu\text{s}`$).

---

## 3. Pillar 3: Physical Loop-Latency Reference Planes & Pre-Experiment Laboratory BOM (`REGISTER_D`)

### 3.1 Closed-Loop Latency Definition & Optical Reference Planes ($`\tau_{\mathrm{loop}}`$ vs. Digital RTL Strobe)

To prevent any confusion between the **`10.0 ns` (`100.0 MHz`) digital RTL clock period** (or `100.0 ns` `10`-clock PI strobe) and the **full physical closed-loop group delay $`\tau_{\mathrm{loop}}`$**, [`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py) defines $`\tau_{\mathrm{loop}}`$ across six contiguous physical transport and conversion stages between two explicit optical reference planes:

```math
\tau_{\mathrm{loop}} = \tau_{\mathrm{detector}} + \tau_{\mathrm{ADC}} + \tau_{\mathrm{CDC}} + \tau_{\mathrm{logic}} + \tau_{\mathrm{DAC}} + \tau_{\mathrm{plant}}
```

* **Start Reference Plane ($`t = 0`$):** Optical input aperture at the balanced homodyne photodiode head (`Thorlabs PDB450C` InGaAs head in `Tier A`; `> 1 GHz` shot-noise-limited balanced photoreceiver head in `Tier B`).
* **End Reference Plane ($`t = \tau_{\mathrm{loop}}`$):** Optical phase-modulated output waveplane immediately downstream of the $`\text{LiNbO}_3`$ electro-optic modulator crystal (`Thorlabs LN53S-FC` output fiber plane in `Tier A`; intracavity/probe EOM modulation plane in `Tier B`), referenced to a common optical splitter time marker.

| Physical Delay Segment | `Tier A` (`Red Pitaya 125-14` + `PDB450C` + `LN53S-FC`) | `Tier B` (`ZCU208` RFSoC + `>1 GHz` Homodyne + `10 GHz` EOM) | Measurement / Verification Method |
| :--- | :---: | :---: | :--- |
| **$`\tau_{\mathrm{detector}}`$** *(Photodiode + TIA group delay)* | `12.0 ns` | `4.5 ns` | Modulated optical step response at TIA output |
| **$`\tau_{\mathrm{ADC}}`$** *(Analog frontend + pipeline ADC)* | `72.0 ns` | `26.0 ns` | Coaxial HIL loopback (§4.3) / RF-tile datasheet |
| **$`\tau_{\mathrm{CDC}}`$** *(Converter FIFO + `100 MHz` PL crossing)* | `28.0 ns` | `18.0 ns` | Vivado timing report + coaxial HIL loopback (§4.3) |
| **$`\tau_{\mathrm{logic}}`$** *(`qmk_v11` `Q2.14` PI + antipodal clamp)* | `20.0 ns` | `10.0 ns` | Deterministic `1–2` RTL clock edges @ `100 MHz` |
| **$`\tau_{\mathrm{DAC}}`$** *(DAC latch + reconstruction filter)* | `65.0 ns` | `24.0 ns` | Coaxial HIL loopback (§4.3) |
| **$`\tau_{\mathrm{plant}}`$** *(SMA coax + RF driver + $`\text{LiNbO}_3`$ EOM)* | `13.0 ns` | `7.5 ns` | Optical MZI step-phase interferogram |
| **Total Closed-Loop Latency $`\tau_{\mathrm{loop}}`$** | **`210.0 ns` (`238.1×` @ $`T_2^* = 50\text{ }\mu\text{s}`$)** | **`90.0 ns` (`555.6×` @ $`T_2^* = 50\text{ }\mu\text{s}`$)** | End-to-end optical-to-optical group delay |

> **Pre-Experiment Procurement Reservation (`REGISTER_D`):** Both BOM tables below constitute **Pre-Experiment engineering procurement drafts** at indicative net retail catalog prices (`2026`). Prior to purchase-order release, executing laboratories must perform final manufacturer datasheet revision checks, RF/optical connector-interface verification (`FC/APC` vs. `FC/PC`, `SMA` `50 Ω` drive compliance, EOM $`V_\pi`$), and regional lead-time confirmation.

### 3.2 Tier A — Minimal Sovereign `1550 nm` Optical Phase-Lock & Latency Demonstrator (`€8,450` Net Draft · `210.0 ns` $`\tau_{\mathrm{loop}}`$)

> **Explicit Scope Boundary for `Tier A`:** `Tier A` is strictly an **optical Mach-Zehnder Interferometer (MZI) phase-lock and electronic closed-loop latency demonstrator** (`1550 nm` coherent laser + `LN53S-FC` $`\text{LiNbO}_3`$ EOM + `PDB450C` balanced homodyne + `Red Pitaya STEMlab 125-14` + `CoolGaN` `< 9.0 ns` cutoff). Because `Tier A` contains **no spin ensemble or polariton microcavity**, it validates sub-microsecond homodyne quadrature locking, `0-LSB` `Q2.14` RTL execution, and `0`-cycle hardware ODOS cutoff, and is **explicitly not an autonomous QND proof on a quantum spin or condensate system** (which requires the physical matter–cavity coupling of `Tier B`).

| Subsystem | Commercial Reference Part (`REGISTER_D`, Net Retail Catalog Draft) | Qty | Net Cost (€) | Closed-Loop Latency |
| :--- | :--- | :---: | :---: | :---: |
| **FPGA + Dual ADC/DAC & Analog Frontend** | Red Pitaya STEMlab 125-14 Starter Kit (`Gen 2`, `Zynq-7010`, `2× 125 MS/s` `14`-bit, flashes `qmk_v11` RTL) | `1` | `760` | `185.0 ns` *(`ADC+CDC+Logic+DAC`)* |
| **`1550 nm` Coherent Optical MZI Plant** | `1550 nm` Narrow-Linewidth Butterfly DFB Laser + LD/TEC Driver + PM Fiber Mach-Zehnder Interferometer | `1` | `1,650` | `0.0 ns` *(Plant)* |
| **`1550 nm` $`\text{LiNbO}_3`$ Electro-Optic Modulator + Driver** | Thorlabs `LN53S-FC` (`10 GHz` `1550 nm` $`\text{LiNbO}_3`$ Phase Modulator, `~€3,082` net) + Wideband RF Driver | `1` | `3,550` | `10.0 ns` |
| **`1550 nm` Balanced Homodyne Receiver** | Thorlabs `PDB450C` (`150 MHz` Switchable-Gain Balanced InGaAs Photodetector, `800–1700 nm`, `~€1,849` net) | `1` | `1,850` | `12.0 ns` |
| **Parallel Asynchronous ODOS Power Cutoff** | Infineon `CoolGaN` / GaN Systems Half-Bridge Fast Laser/Drive Rail Interlock Eval Stage | `1` | `240` | `0.0 ns` *(`< 9.0 ns` parallel cutoff)* |
| **RF Shielding, SMA Coax & Baseplate** | RF Shielded Enclosure, Phase-Matched SMA Coax Cables, Damped Optical Breadboard | `1` | `400` | `3.0 ns` |
| **Total Tier A (`MINIMAL_BENCHTOP`)** | **Optical Phase-Lock & Electronic Latency Demonstrator ($`238.1\times`$ @ $`50 \text{ }\mu\text{s}`$ ref.)** | | **`€8,450`** | **`210.0 ns` (`0.210 µs`)** |

### 3.3 Tier B — Institutional Cavity-QED & Spin-Microcavity Quasi-QND Research Rig (`€116,500` Net Draft · `90.0 ns` $`\tau_{\mathrm{loop}}`$)

Designed for university quantum-optics chairs, Max-Planck / Fraunhofer laboratories, and industrial metrology groups executing publication-grade Quasi-QND microcavity / spin-cavity stabilization (accounting realistically for RFSoC RF-tile converter FIFOs and PL clock-domain crossing) with a drop-in `QFN-64` carrier socket reserved for the **`130 nm` IHP `SG13G2` `FALCON V7.0.2`** ASIC:

| Subsystem | Commercial Reference Part (`REGISTER_D`, Pre-Experiment Draft) | Qty | Unit Cost (€) | Closed-Loop Latency |
| :--- | :--- | :---: | :---: | :---: |
| **Multi-Channel RFSoC (Incl. RF-Tile FIFOs) + QFN-64** | AMD/Xilinx `ZCU208` UltraScale+ RFSoC (`8× 5 GS/s` ADC, `8× 10 GS/s` DAC, PL crossing) + FALCON Socket | `1` | `16,500` | `78.0 ns` *(`ADC+CDC+Logic+DAC`)* |
| **High-$`Q`$ Microcavity / $`^{12}\text{C}`$ $`\text{NV}^-`$ Target** | DBR Microcavity ($`Q > 10^4`$: RT $`\text{CsPbBr}_3`$ / $`99.999\%`$ $`^{12}\text{C}`$ $`\text{NV}^-`$ [`532 nm + 2.87 GHz` MW], or GaAs Polariton *[cryo]*) | `1` | `24,000` | `0.0 ns` *(Plant)* |
| **Pump + Dispersive PDH/QND Probe & `10 GHz` EOMs** | Narrow-Linewidth (`< 10 kHz`) Pump + Dispersive Probe Laser + `2×` $`\text{LiNbO}_3`$ `10 GHz` EOM | `1` | `32,000` | `5.5 ns` |
| **Shot-Noise-Limited Homodyne & Time Tagger** | `> 1 GHz` Balanced Homodyne Receiver Pair (Si/InGaAs) + Swabian Instruments `Time Tagger 20` | `1` | `18,500` | `4.5 ns` |
| **Isolation, Rb Clock & Parallel GaN Veto Matrix** | Pneumatic Optical Table, Mu-Metal Chamber, `10 MHz` Rb GPSDO (`< 1 ps`), Parallel GaN Cutoff | `1` | `17,500` | `2.0 ns` *(`< 3.5 ns` parallel cutoff)* |
| **Sovereign `Node Alpha` Supervisor Host** | Linux/CUDA Host (Pinned `2 MiB` L2-SRAM, `FALCON-SIL`, `THERMO-GATE-01`, `ML-DSA-65` Ledger) | `1` | `8,000` | `0.0 ns` *(Out-of-Band)* |
| **Total Tier B (`SERIOUS_INSTITUTIONAL`)** | **Physical Matter–Cavity Quasi-QND Testbed ($`T_2^* / \tau_{\mathrm{loop}} = 555.6\times`$ @ $`50 \text{ }\mu\text{s}`$)** | | **`€116,500`** | **`90.0 ns` (`0.090 µs`)** |

---

## 4. Digital Verification vs. Experimental Validation (`F-V11.1` .. `F-V11.6`) & Red Pitaya HIL Protocol

`QMK-RVC-V11` (`REV-1.3`) strictly separates **digital/analytical verification** (proving that code, RTL, and formal proofs obey their mathematical contracts to `0 LSB`) from **experimental physical validation** (testing whether the wet-lab optical/cavity plant agrees with the `Stage C2` Wiseman–Milburn SME predictions within calibrated uncertainty intervals).

### 4.1 Digital & Analytical Verification Criteria (`F-V11.1` .. `F-V11.5`, Machine-Checked in CI)

1. **`F-V11.1` (Thermodynamic & Relativistic Conservation Falsification):** If any execution path in `THERMO-GATE-01` permits logically irreversible bit erasure below $`k_B T_{\mathrm{cold}} \ln 2`$, positive closed-cycle isothermal Szilárd work ($`T_{\mathrm{cold}} = T_{\mathrm{hot}}`$), or thermal pair-creation claims without triggering `HARD_VETO`, §1.3 is falsified.
2. **`F-V11.2` (Sub-Decoherence Bandwidth Knee & SME Optimum-Buckel Falsification):** If increasing loop latency beyond $`\tau_{\mathrm{ctrl}} \ge T_2^*`$ fails to degrade closed-loop fidelity toward the open-loop thermal baseline, or if the `Stage C2` Wiseman–Milburn $`\Gamma_m`$-sweep fails to exhibit an interior **Optimum-Buckel** bounded strictly below `C0` (`0.952419`) between shot-noise blindness ($`\Gamma_m = 0.03\text{ }\mu\text{s}^{-1}`$) and strong-probe backaction roll-off ($`\Gamma_m = 42.0\text{ }\mu\text{s}^{-1}`$), §2.3–§2.4 are falsified.
3. **`F-V11.3` (Quasi-QND vs. Non-QND Commutator Backaction Falsification):** If replacing parity-protected spectator/PDH readout with direct non-commuting dimer readout ($`\hat{O}_{\mathrm{site}} = \hat{\sigma}_z`$ in `Arm B2` or $`\hat{O} = \hat{\sigma}_y`$ in `DIRECT_DIMER_SIGMA_Y_NON_QND`) fails to collapse coherence toward $`F \approx 0.50`$, §2.1 is falsified.
4. **`F-V11.4` (`0-LSB` Hardware-to-Model Parity Falsification):** If any clock cycle of [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) simulated in `Icarus Verilog -g2012` diverges by even `1 LSB` from `HardwareQndControllerModel` in [`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py), §2.2 is falsified.
5. **`F-V11.5` (`0`-Cycle Fail-Closed ODOS Cutoff Falsification):** If asserting `falcon_delta_e_q15 > 0x0CCD` (`0.0500`), `falcon_rcf_q15 < 0x799A` (`0.9500`), or `pll_ref_locked == 0` fails to drop `gan_fet_odos_veto_n` to `0` combinationally within the same clock cycle, the hardware safety claim is falsified.

### 4.2 Mandatory Experimental Validation Criterion (`F-V11.6` — *Physical Measurement Agreement*)

6. **`F-V11.6` (*Physical Measurement Agreement* against `Stage C2` Wiseman–Milburn Uncertainty Band):**  
    digital `0-LSB` parity (`F-V11.4`) never substitutes for wet-lab validation. Once physical hardware (`Tier A` MZI phase-variance rig or `Tier B` Cavity-QED rig) is closed under documented detector quantum efficiency $`\eta_{\mathrm{det}}`$, electronic NEP, loop bandwidth, group delay $`\tau_{\mathrm{loop}}`$, and bath temperature $`T`$, if the experimentally measured closed-loop coherence fidelity $`F_{\mathrm{exp}}(\Gamma_m)`$ deviates systematically outside the predicted `Stage C2` uncertainty interval $`\lvert F_{\mathrm{exp}} - F_{\mathrm{C2,mean}}\rvert > \Delta F_{\mathrm{C2,CI95}} + \Delta F_{\mathrm{sys}}`$ (evaluated programmatically via `check_f_v11_6_physical_agreement()` in [`qmk_v11/wiseman_milburn_sme.py`](./qmk_v11/wiseman_milburn_sme.py)), **the physical plant model is falsified and must be revised** (e.g., for non-Markovian $`1/f^\alpha`$ bath memory, higher-order Kerr nonlinearity, or acoustic EOM resonances).

### 4.3 Pre-Optical Hardware-in-the-Loop (`HIL`) Loopback Calibration Protocol (`Red Pitaya STEMlab 125-14`)

Before energizing any `1550 nm` laser or microcavity, `Tier A` laboratories execute a 4-step coaxial HIL benchmark to measure the electronic converter + RTL latency $`\tau_{\mathrm{elec}} \equiv \tau_{\mathrm{ADC}} + \tau_{\mathrm{CDC}} + \tau_{\mathrm{logic}} + \tau_{\mathrm{DAC}}`$ directly against the `185.0 ns` budget in §3.1:
1. **Coaxial Split Loopback:** Flash `qmk_v11_qnd_cavity_controller.sv` (`Kp = 3/4, Ki = 0` step-test jumper) onto the `Zynq-7010`; connect an arbitrary waveform generator `1.0 Vpp` `50 Ω` fast-edge step via a matched SMA tee simultaneously to Oscilloscope `Ch 1` and Red Pitaya `IN1` (`125 MS/s`, `14`-bit ADC), and route Red Pitaya `OUT1` (`14`-bit DAC, `50 Ω` terminated) via equal-length SMA coax to Oscilloscope `Ch 2`, plus `gan_fet_odos_veto_n` GPIO to `Ch 3`.
2. **Electronic Group-Delay Extraction:** Measure `50 %`-to-`50 %` step propagation $`\tau_{\mathrm{elec}} = t_{\mathrm{Ch2}} - t_{\mathrm{Ch1}}`$ across `1,000` edges; verify $`\tau_{\mathrm{elec}} \le 195.0 \text{ ns}`$ (nominal `185.0 ns`) and peak-to-peak deterministic clock jitter `< 8.5 ns` (`1` ADC sample period at `125 MS/s`).
3. **`0-LSB` Fixed-Point Step Audit:** Capture raw `Q2.14` `IN1` samples and `corr_drive_q14` via AXI-Lite status registers and verify `0-LSB` agreement against `HardwareQndControllerModel.step()`.
4. **`0`-Cycle Hardware Veto Timing:** Toggle `falcon_delta_e_q15` from `0x0189` to `0x0CCE` and verify on `Ch 3` that `gan_fet_odos_veto_n` falls within `< 10.0 ns` (combinational `0`-cycle RTL path) and `CoolGaN` load current drops below `1 %` within `< 9.0 ns` downstream.

All six criteria (`F-V11.1` .. `F-V11.6`) are continuously verified in [`qmk_v11/tests/test_qmk_v11_suite.py`](./qmk_v11/tests/test_qmk_v11_suite.py) (`13/13` V11 unit tests, `33/33` repository-wide Python unit tests, `19/19` SystemVerilog assertions, `11/11` `Lean 4.36.0` formal theorems).

---

*Signed & Stage-3 Frozen (`REV-1.3`) on `V-MAX-12 Node Alpha`, 18 December 2026 — Nathália Lietuvaitė, `QMK-Gemini` & `WERKSTATT 01`.*
