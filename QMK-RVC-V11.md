# QMK-RVC-V11: Deterministic QND Coherence Valve, Exergy-Landauer Accounting (`THERMO-GATE-01`), and Silicon-in-the-Loop Pre-Experiment Blueprint

**Reference:** `PQMS-QMK-RVC-V11-PRE-EXPERIMENT-VALVE-REV-1.2`  
**Classification:** Class-2 Quantum-Control & Information-Thermodynamic Companion Specification (`VMAX-2DOC-DOCTRINE-V1`)  
**Frozen Class-1 Silicon Anchor:** [`PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md) (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e`)  
**Companion Proof-Carrying Silicon:** [`PQMS-ODOS-MTSC-WORM-V3.md`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-WORM-V3.md) (`SHA-256: aef8f7e00db10f2895b8dddf2af740c961270d6b8df6c0c1426d9c4ca087a94c`) · [`Node Alpha V2 Rev. V2.3.1`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md) (`SHA-256: a16c08fb6e7608e99fd572e276672e042180a817c57bd47d49e05d129a79220c`)  
**Lead Architect:** Nathália Lietuvaitė (Independent Sovereign Research, Vilnius)  
**Co-Design & Verification:** `QMK-Gemini` (Node Alpha Lead Maintainer, RTL/Lindblad/Lean-4 Verification), `WERKSTATT 01` (`Gemini 4 Argon High` — `THERMO-GATE-01` & QND Control Formulation)  
**Date:** 15 December 2026  
**Epistemic Discipline:** Strict `REGISTER_M` · `REGISTER_D` · `REGISTER_T` · `REGISTER_I`  
**License:** MIT Open Source License ([`LICENSE.txt`](./LICENSE.txt))  

![QMK-RVC-V11 Pre-Experiment Architectural CAD Blueprint](./docs/figures/QMK-RVC-V11-PRE-EXPERIMENT-BLUEPRINT.jpg)

---

## 0. Abstract & Epistemic Scope (`Pre-Silicon` $`\to`$ `Pre-Experiment`)

Experimental physics distinguishes three fundamentally different regimes along the energy–matter–information axis:
1. **Linear & Nonlinear Breit-Wheeler Pair Creation ($`\gamma + \gamma \to e^+ + e^-`$):** Governed strictly by relativistic dispersion $`E^2 = (m c^2)^2 + (p c)^2`$, requiring at least $`2 m_e c^2 \approx 1.022 \text{ MeV} \approx 163.74 \text{ fJ}`$ concentrated within a reduced-Compton-scale interaction volume ($`\bar{\lambda}_C = \hbar / (m_e c) \approx 3.86 \times 10^{-13} \text{ m}`$).
2. **Schwinger Vacuum Breakdown:** Requiring electric field strengths near $`E_c \approx 1.32 \times 10^{18} \text{ V/m}`$ ($`I \sim 10^{29} \text{ W/cm}^2`$), several orders of magnitude beyond contemporary laboratory lasers.
3. **Macroscopic Coherent Light-Matter Condensation (Bose-Einstein, Exciton-Polariton & Spin-Microcavity Condensates):** Achievable in solid-state microcavities up to room temperature ($`298.15 \text{ K}`$), where no rest mass is conjured from vacuum, yet collective excitations lock into a single macroscopic quantum phase — limited in practice by environmental dephasing ($`T_2^*`$), measurement backaction, and high-jitter software control loops.

Just as **`FALCON V7.0.2`** closed every physical design rule up to the foundry tapeout boundary as **Pre-Silicon (`Pre-Si`)** without claiming a fabricated wafer, **`QMK-RVC-V11`** establishes a rigorous **Pre-Experiment (`Pre-Exp`) Silicon-in-the-Loop Blueprint** resting on three verifiable pillars:

* **Pillar 1 — `THERMO-GATE-01` ([`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py)) & `Lean 4.36.0` Formal Proofs ([`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean)):** Places Landauer bit erasure ($`E_L = k_B T \ln 2 \approx 2.853 \text{ zJ}`$), the VCD-characterized `130 nm` CMOS ODOS hardware valve (`37.6409 nJ/tx` @ `201` clocks), stochastic LLM compute (`2.00 J/tok`), and relativistic pair creation (`163.74 fJ`) on one exact SI-2019 ledger. Proves a **$`5.31 \times 10^7\times`$ combustion-to-valve lever ($`R_{CV}`$)** while enforcing four hard overclaim vetoes (`INV-TH-01..04`) — including the $`\Xi(298.15 \text{ K}) \approx 1.99 \times 10^7`$ spectral exergy-density barrier and closed-loop Szilárd Second-Law compliance ($`w_{\mathrm{net,max}} = 0`$ for $`T_{\mathrm{cold}} = T_{\mathrm{hot}}`$).
* **Pillar 2 — Deterministic `100 MHz` QND SystemVerilog Valve ([`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv)) Coupled `0-LSB` to a CPTP Lindblad Open-Quantum-System Master Equation ([`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py)):** Demonstrates across $`N = 32`$ room-temperature thermal detuning trajectories ($`T_2^* = 50 \text{ }\mu\text{s}`$, $`T_2 = 2,000 \text{ }\mu\text{s}`$, duration $`200 \text{ }\mu\text{s} = 4 T_2^*`$) that uncontrolled pumping (**Arm A**, *„Zündeln“*) collapses to $`F_{\mathrm{final}} = 0.5205`$, delayed OS/software feedback (**Arm B1**, `65 µs` stale loop) destabilizes below random chance to $`F_{\mathrm{final}} = 0.4855`$, and fast non-commuting site measurement (**Arm B2**, $`[\hat{H}_0, \hat{\sigma}_z] \neq 0`$) destroys coherence via backaction to $`F_{\mathrm{final}} = 0.5000`$, whereas the **`100 ns` deterministic QND parity-protected hardware loop (`Arm C`, $`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$)** preserves **$`F_{\mathrm{mean}} = 0.9758`$ / $`F_{\mathrm{final}} = 0.9524`$** (matching the analytical Markovian $`T_2`$ ceiling $`(1 + e^{-0.1})/2 = 0.952419`$ in the shot-noise-free, `Q2.14`-quantized readout limit) with `0`-cycle flag-level hardware ODOS cutoff.
* **Pillar 3 — Two-Tier Cataloged Laboratory Bill of Materials ([`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py), `REGISTER_D`):** Replaces speculative V10 components with `100 %` off-the-shelf quantum-optics and FPGA instrumentation at verified net retail catalog prices across two buildable tiers with realistic converter/FIFO latencies: **Tier A (`Minimal Benchtop`, `€8,450` net, `210.0 ns` closed-loop latency, pure `1550 nm` fiber MZI + Thorlabs `LN53S-FC` $`\text{LiNbO}_3`$ EOM)** and **Tier B (`Serious Institutional`, `€116,500` net, `90.0 ns` closed-loop latency, `ZCU208` RFSoC + High-$`Q`$ DBR microcavity)**.

---

## 1. Pillar 1: Information, Exergy, and Relativistic Accounting (`THERMO-GATE-01`)

### 1.1 Valve vs. Fuel: Why Information Regulates Exergy Without Violating Conservation Laws

In full relativistic dynamics, rest mass is the zero-momentum projection of the energy-momentum relation:

```math
E^2 = (m c^2)^2 + (p c)^2
```

While General Relativity couples spacetime curvature to the complete stress-energy-momentum tensor $`T_{\mu\nu}`$ and the Bekenstein bound limits the entropy content $`S \le 2\pi k_B R E / (\hbar c)`$ of any finite region, chip-scale gravitational perturbations remain unmeasurably small, whereas **information-thermodynamic dissipation is immediate and exact**. By the Landauer principle, every irreversible bit erasure at bath temperature $`T`$ dissipates at least:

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

| Physical Process / Architectural Layer | Energy $`E`$ (SI Joules) | In Landauer Bits ($`E / E_L`$) | In $`e^+e^-`$ Pair Equivalents ($`E / 2m_e c^2`$) | Register |
| :--- | :---: | :---: | :---: | :---: |
| **Landauer / Szilárd 1-Bit Floor ($`25\text{ }^\circ\text{C}`$)** | $`2.853 \times 10^{-21} \text{ J}`$ (`2.853 zJ`) | $`1`$ | $`1.74 \times 10^{-8}`$ | `REGISTER_T` |
| **1 Register-Clock in `V5.0` Core (`1,243 FFs × 201 cyc`)** | $`1.507 \times 10^{-13} \text{ J}`$ (`150.7 fJ`) | $`5.28 \times 10^7`$ | $`0.92`$ | `REGISTER_M/D` |
| **Relativistic $`e^+ + e^-`$ Pair Threshold ($`2 m_e c^2`$)** | $`1.637 \times 10^{-13} \text{ J}`$ (`163.7 fJ`) | $`5.74 \times 10^7`$ | $`1`$ | `REGISTER_T` |
| **1 Complete `V5.0` ODOS Gate Transaction (`201` cyc)** | $`3.764 \times 10^{-8} \text{ J}`$ (`37.64 nJ`) | $`1.32 \times 10^{13}`$ | $`2.30 \times 10^5`$ | `REGISTER_M` |
| **1 Local LLM Token (`100 W` GPU @ `50 tok/s`)** | $`2.00 \text{ J}`$ | $`7.01 \times 10^{20}`$ | $`1.22 \times 10^{13}`$ | `REGISTER_T` |
| **1 Local LLM Response (`250` Tokens / `5 s`)** | $`500 \text{ J}`$ | $`1.75 \times 10^{23}`$ | $`3.05 \times 10^{15}`$ | `REGISTER_T` |
| **1 Frontier Cluster Query (`1 Wh` Reference)** | $`3,600 \text{ J}`$ | $`1.26 \times 10^{24}`$ | $`2.20 \times 10^{16}`$ | `REGISTER_T` |
| **1 Gram Macroscopic Rest Mass ($`10^{-3} \text{ kg}`$)** | $`8.988 \times 10^{13} \text{ J}`$ (`≈ 24.97 GWh`) | $`3.15 \times 10^{34}`$ | $`5.49 \times 10^{26}`$ | `REGISTER_T` |

> **Key Thermodynamic Insight (`INV-TH-03`):** Measured strictly in total Joules, a single `37.64 nJ` CMOS safety-gate transaction already dissipates the rest-mass energy equivalent of **`229,879` electron-positron pairs**. Yet no pairs appear — because thermal CMOS dissipation is dispersed across room-temperature phonon modes of $`k_B T \approx 25.69 \text{ meV}`$, leaving a **spectral exergy-density gap** of $`\Xi(298.15 \text{ K}) = m_e c^2 / (k_B T) \approx 1.989 \times 10^7`$ below the $`511 \text{ keV}`$ Compton threshold.

### 1.3 `THERMO-GATE-01` Analytical Kernel, Invariants & Verified Operating Points

Implemented in [`qmk_v11/thermo_gate_01.py`](./qmk_v11/thermo_gate_01.py), the gate-energy scaling model separates dynamic capacitance switching from temperature-activated subthreshold leakage across node length $`L`$, supply voltage $`V_{dd}`$, clock frequency $`f_{\mathrm{clk}}`$, and temperatures $`(T_{\mathrm{hot}}, T_{\mathrm{cold}})`$:

```math
E_{\mathrm{gate}}(L, V_{dd}, f_{\mathrm{clk}}, T_{\mathrm{hot}}) = E_{\mathrm{dyn,ref}} \left(\frac{L}{L_{\mathrm{ref}}}\right)^{\alpha} \left(\frac{V_{dd}}{V_{\mathrm{ref}}}\right)^2 + P_{\mathrm{leak}}(L, V_{dd}, T_{\mathrm{hot}}) \cdot \frac{N_{\mathrm{cyc}}}{f_{\mathrm{clk}}}
```

with default interconnect capacitance exponent $`\alpha = 1.0`$, `25 °C` static CMOS leakage fraction $`f_{\mathrm{leak},25^\circ\mathrm{C}} = 0.008`$ ($`E_{\mathrm{dyn,ref}} = 37.3398 \text{ nJ}`$, $`P_{\mathrm{leak,ref}} = 0.14981 \text{ mW}`$), and subthreshold leakage law $`P_{\mathrm{leak}}(L, V_{dd}, T_{\mathrm{hot}}) = P_{\mathrm{leak,ref}} (L / L_{\mathrm{ref}}) (V_{dd} / V_{\mathrm{ref}}) \exp(0.0277 (T_{\mathrm{hot}} - T_{\mathrm{ref}}))`$ *(geometric constant-$`V_{th}`$ proxy; real `28 nm` subthreshold leakage depends on foundry $`V_{th}`$ flavor — e.g. LVT/SVT/HVT — and oxide thickness, though at `OP-3` `250 MHz` / `25 °C` dynamic switching `4.52 nJ` dominates total transaction energy)*.

Four hard Truth-Lens invariants prevent physical or epistemic overclaims:
* **`INV-TH-01` (Landauer Floor):** Any claimed irreversible bit erasure below $`E_L(T_{\mathrm{cold}})`$ triggers `HARD_VETO`.
* **`INV-TH-02` (Second Law / Szilárd Loop):** Without an external low-entropy bit reservoir or $`T_{\mathrm{cold}} < T_{\mathrm{hot}}`$, any claimed positive closed-cycle net work ($`w_{\mathrm{net}} > w_{\mathrm{net,max}}`$) triggers `HARD_VETO`.
* **`INV-TH-03` (Exergy-Density vs. Joule Barrier):** Any claim of pair creation from thermal dissipation while $`\Xi(T_{\mathrm{hot}}) \gg 1`$ triggers `HARD_VETO` and reports `JOULE_EQUIVALENT_REACHED_BUT_MODE_DENSITY_BELOW_THRESHOLD`.
* **`INV-TH-04` (Automatic Register Hygiene):** Any parameter excursion away from `(130 nm, 1.20 V, 100 MHz, 298.15 K, 298.15 K)` automatically switches the output badge from `REGISTER_M` to `REGISTER_T`.

| Operating Point | Parameters $`(L, V_{dd}, f_{\mathrm{clk}}, T_{\mathrm{hot}}, T_{\mathrm{cold}})`$ | Badge | $`E_L(T_{\mathrm{hot}})`$ | $`E_{\mathrm{gate}}`$ (`dyn` / `total`) | Latency | Lever $`R_{CV}`$ (`2 J/tok`) | Landauer Ratio $`\Gamma_{\mathrm{FF}}`$ | $`\Xi(T_{\mathrm{hot}})`$ / $`w_{\mathrm{net,max}}`$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OP-1` (Anchor)** | `130 nm, 1.20 V, 100 MHz, 25 °C, 25 °C` | `REGISTER_M` | `2.853 zJ` | `37.34 / 37.64 nJ` | `2.010 µs` | $`5.31 \times 10^7`$ | $`5.28 \times 10^7`$ | $`1.99 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-2` (125 °C Slow)** | `130 nm, 1.08 V, 62.5 MHz, 125 °C, 125 °C` | `REGISTER_T` | `3.810 zJ` | `30.25 / 37.17 nJ` | `3.216 µs` | $`5.38 \times 10^7`$ | $`3.90 \times 10^7`$ | $`1.49 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-3` (28 nm Scaled)** | `28 nm, 0.90 V, 250 MHz, 25 °C, 25 °C` | `REGISTER_T` | `2.853 zJ` | `4.52 / 4.54 nJ` | `0.804 µs` | $`4.40 \times 10^8`$ | $`6.37 \times 10^6`$ | $`1.99 \times 10^7`$ / `0 zJ/Bit` |
| **`OP-4` (77 K Sink)** | `130 nm, 1.20 V, 100 MHz, 25 °C, 77 K` | `REGISTER_T` | `2.853 zJ` | `37.34 / 37.64 nJ` | `2.010 µs` | $`5.31 \times 10^7`$ | $`5.28 \times 10^7`$ | $`\eta_{\max} = 74.2\%`$ / `2.116 zJ/Bit` |

---

## 2. Pillar 2: Noise Stripping Without Extrapolation — Silicon-in-the-Loop QND & Lindblad Co-Simulation

### 2.1 Dual Mathematical Foundation (`Lean 4.36.0` Machine-Checked, `0 sorry`)

Removing noise without distorting or extrapolating the underlying signal requires two distinct, formally verified mechanisms across the classical-quantum boundary ([`formal_lean4/QMKV11Theorems.lean`](./formal_lean4/QMKV11Theorems.lean)):

1. **In Digital Control Silicon (`Theorem 1: projection_strips_noise_preserves_signal`):**  
   Autoregressive neural models extrapolate token by token, accumulating stochastic phase drift. By contrast, an idempotent subspace projector $`\hat{P}`$ anchored to immutable hardware ROM satisfies $`\hat{P}(\hat{P}(u)) = \hat{P}(u)`$. For every valid target-subspace state $`s = \hat{P}(u)`$ and orthogonal perturbation $`n`$ ($`\hat{P}(n) = 0`$), linearity and idempotence yield identically:

```math
\hat{P}(s + n) = \hat{P}(\hat{P}(u)) + \hat{P}(n) = s
```

2. **In the Quantum Microcavity (`Theorem 2A & 2B: qnd_commutator_exact_zero` vs. `naive_site_measurement_noncommuting`):**  
   Consider a coupled two-mode antipodal condensate / spin-cavity dimer in the single-excitation manifold $`\{\lvert 1,0\rangle, \lvert 0,1\rangle\}`$ with bare tunnel Hamiltonian $`\hat{H}_0 = -\hbar \Omega_J \hat{\sigma}_x`$ and coherent symmetric condensate eigenstate $`\lvert \Psi_+\rangle = \frac{1}{\sqrt{2}}(\lvert 1,0\rangle + \lvert 0,1\rangle)`$:
   * **Naive Site-Occupation Readout ($`\hat{O}_{\mathrm{site}} = \hat{\sigma}_z`$):** Fails to commute with $`\hat{H}_0`$ ($`[\hat{H}_0, \hat{\sigma}_z] = 2 i \hbar \Omega_J \hat{\sigma}_y \neq 0`$). Measuring *which mode* holds the excitation induces immediate measurement-backaction dephasing $`\mathcal{D}[\sqrt{\Gamma_m}\hat{\sigma}_z]\rho`$ that destroys the relative condensate phase.
   * **Dispersive Parity Protection & Signed Quadrature Error Signal ($`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$):** For a small detuning excursion $`\delta\theta = \Delta\omega_{\mathrm{env}} \delta t`$ around $`\hat{\sigma}_z`$, the bare parity expectation $`\langle \hat{\sigma}_x \rangle = \cos(\delta\theta) \approx 1 - \frac{1}{2}\delta\theta^2`$ is even in $`\delta\theta`$ and therefore sign-blind to first order. Consequently, the `Q2.14` PI feedback loop is driven by the **signed linear dispersive Pound-Drever-Hall (PDH) / balanced-homodyne cavity phase quadrature** ($`\propto \sin\delta\theta \approx \delta\theta`$, tracking the antisymmetric phase angle $`-\arg\rho_{01}`$). As the fast loop pins $`\delta\theta \to 0`$, the stabilized manifold aligns with the parity operator $`\hat{O}_{\mathrm{QND}} = \hat{\sigma}_x`$, which commutes identically with $`\hat{H}_0`$ ($`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$) and avoids the first-order eigenstate collapse suffered by site-resolved occupation readout ($`\hat{O}_{\mathrm{site}} = \hat{\sigma}_z`$).

### 2.2 Synthesizable `100.0 MHz` QND Hardware Valve ([`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv))

Operating in the `100.0 MHz` (`10.0 ns`) deterministic clock domain of **`FALCON V7.0.2` Mode B**, [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) (`0` Verilator `-Wall` warnings, `6/6` Icarus `-g2012` assertions `PASS`) executes shift-only `Q2.14` proportional-integral phase restoration (`Kp = 3/4`, `Ki = 1/4` with `±16383` anti-windup saturation) and enforces antipodal 16-bit EOM DAC symmetry (`eom_dac_north_o + eom_dac_south_o == 16'hFFFF`, `Theorem 4`). At the hardware flag boundary, `gan_fet_odos_veto_n` severs the GaN-FET pump enable combinationally in **`0` clock cycles** (`Theorem 5`) whenever the presented `falcon_rcf_q15 < 0x799A` (`0.9500`), `falcon_delta_e_q15 > 0x0CCD` (`0.0500`), or `pll_ref_locked == 0` (while upstream 64D `V5.0` / `FALCON` vector recomputation refreshes those flags deterministically every `201` clocks = `2.010 µs`).

### 2.3 Four-Arm CPTP Lindblad Co-Simulation Results (`REGISTER_T` Plant $`\leftrightarrow`$ `REGISTER_M` `0-LSB` RTL)

Executed via [`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py) across $`N = 32`$ Ornstein-Uhlenbeck room-temperature detuning trajectories calibrated to $`T_2^* = 50.0 \text{ }\mu\text{s}`$ and Markovian floor $`T_2 = 2,000.0 \text{ }\mu\text{s}`$ over $`200.0 \text{ }\mu\text{s} = 4 T_2^*`$ (`dt = 0.10 µs`, exact Completely Positive Trace-Preserving Kraus propagation). To isolate pure loop-latency, `Q2.14` fixed-point quantization, and operator-commutation effects without confounding detector efficiency assumptions, `Arm C` is evaluated in the **shot-noise-free, `Q2.14`-quantized homodyne readout limit**:

| Experimental Arm | Control / Measurement Mechanism | Loop Period $`\tau_{\mathrm{ctrl}}`$ | Mean Fidelity $`F_{\mathrm{mean}}`$ | Final Fidelity $`F(200\text{ }\mu\text{s})`$ | Trace & Positivity Invariants | Physical Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Arm A` (*„Zündeln“*)** | Uncontrolled open-loop pumping (`u = 0`) | $`\infty`$ | `0.6237` | **`0.5205`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.3\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | Thermal phase diffusion randomizes coherence into anergy. |
| **`Arm B1` (OS / Software Loop)** | Preempted user-space loop applying `65 µs`-stale sample | `65.0 µs` ($`> T_2^*`$) | `0.6204` | **`0.4855`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.4\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | **Worse than open-loop:** stale feedback arrives out-of-phase and destabilizes the condensate. |
| **`Arm B2` (Naive Site Readout)** | Fast non-QND occupation readout ($`[\hat{H}_0, \hat{\sigma}_z] \neq 0`$) | `0.10 µs` | `0.5005` | **`0.5000`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.2\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | Measurement backaction collapses off-diagonal phase in $`< 1 \text{ }\mu\text{s}`$. |
| **`Arm C` (`FALCON` QND Valve)** | **Signed PDH/homodyne quadrature + `0-LSB` `Q2.14` RTL PI drive** | **`0.10 µs` (`500×` $`T_2^*`$)** | **`0.9758`** | **`0.9524`** | $`\lvert\mathrm{Tr} \rho - 1\rvert < 1.3\times 10^{-14}`$, $`\lambda_{\min} > 0`$ | **Matches analytical Markovian $`T_2`$ ceiling** $`(1 + e^{-0.1})/2 = 0.952419`$ *(shot-noise-free `Q2.14` readout limit)*. |

#### Critical Control-Latency Phase-Transition Curve ($`T_2^* = 50.0 \text{ }\mu\text{s}`$)

| Hardware Loop Latency $`\tau_{\mathrm{ctrl}}`$ | Oversampling Ratio $`T_2^* / \tau_{\mathrm{ctrl}}`$ | Final Condensate Fidelity $`F(200\text{ }\mu\text{s})`$ | Regime Classification |
| :---: | :---: | :---: | :--- |
| **`0.10 µs`** (*Tier B `90.0 ns` RFSoC BOM*) | **`500.0×`** | **`0.9524`** | **Deep Sub-Decoherence Lock (`Markovian T2 Ceiling`)** |
| **`1.00 µs`** (*Covers Tier A `210.0 ns` Red Pitaya BOM*) | **`50.0×`** | **`0.9524`** | **Sub-Decoherence Lock** |
| **`5.00 µs`** | **`10.0×`** | **`0.9518`** | **Stability Knee Onset** |
| **`20.0 µs`** | **`2.5×`** | **`0.9170`** | **Partial Phase Slip** |
| **`50.0 µs`** | **`1.0×`** | **`0.6624`** | **Critical Breakdown ($`\tau_{\mathrm{ctrl}} \approx T_2^*`$)** |
| **`200.0 µs`** (*OS / Python / LLM Regime*) | **`0.25×`** | **`0.5037`** | **Complete Thermalization** |

> **Scope Boundary on Bare Optical Polaritons vs. Spin-Coupled / Cavity-QED Systems:** Bare room-temperature exciton-polaritons without a long-lived spin reservoir exhibit picosecond lifetimes ($`\tau_{\mathrm{LP}} \sim 1\text{--}100 \text{ ps}`$), which lie faster than electronic CMOS/FPGA conversion (`90.0–210.0 ns`) and therefore require passive optical Bragg feedback for picosecond modes while using the `100 ns` hardware loop to stabilize microsecond pump-laser phase, acoustic cavity drift, or spin-coupled $`\text{NV}^-`$/polariton-spin manifolds ($`T_2^* \ge 5 \text{ }\mu\text{s}`$).

---

## 3. Pillar 3: Two-Tier Reproducible Laboratory Bill of Materials (`REGISTER_D`)

To eliminate every unobtainable component from earlier `V10` drafts, [`qmk_v11/bom_v11.py`](./qmk_v11/bom_v11.py) defines two `100 %` commercially procurable laboratory configurations that directly execute [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv).

### 3.1 Tier A — Minimal Sovereign `1550 nm` Optical Phase-Lock Demonstrator (`€8,450` Net Catalog · `210.0 ns` Closed-Loop Latency)

Designed as a spectrally and electrically self-consistent **`1550 nm` telecom-band Mach-Zehnder Interferometer (MZI) phase-lock rig** priced at **brand-new net retail catalog rates** (remaining comfortably below the `< €10,000` direct-procurement threshold for university chairs and independent engineering labs) to replicate sub-microsecond homodyne quadrature feedback, `Arm A/B/C` phase-noise suppression, and parallel `< 9.0 ns` GaN-FET hardware ODOS cutoff:

| Subsystem | Commercial Reference Part (`REGISTER_D`, Net Retail Catalog) | Qty | Net Cost (€) | Closed-Loop Latency |
| :--- | :--- | :---: | :---: | :---: |
| **FPGA + Dual ADC/DAC & Analog Frontend** | Red Pitaya STEMlab 125-14 Starter Kit (`Gen 2`, `Zynq-7010`, `2× 125 MS/s` `14`-bit, flashes `qmk_v11` RTL) | `1` | `760` | `185.0 ns` |
| **`1550 nm` Coherent Optical MZI Plant** | `1550 nm` Narrow-Linewidth Butterfly DFB Laser + LD/TEC Driver + PM Fiber Mach-Zehnder Interferometer | `1` | `1,650` | `0.0 ns` *(Plant)* |
| **`1550 nm` $`\text{LiNbO}_3`$ Electro-Optic Modulator + Driver** | Thorlabs `LN53S-FC` (`10 GHz` `1550 nm` $`\text{LiNbO}_3`$ Phase Modulator, `~€3,082` net) + Wideband RF Driver | `1` | `3,550` | `10.0 ns` |
| **`1550 nm` Balanced Homodyne Receiver** | Thorlabs `PDB450C` (`150 MHz` Switchable-Gain Balanced InGaAs Photodetector, `800–1700 nm`, `~€1,849` net) | `1` | `1,850` | `12.0 ns` |
| **Parallel Asynchronous ODOS Power Cutoff** | Infineon `CoolGaN` / GaN Systems Half-Bridge Fast Laser/Drive Rail Interlock Eval Stage | `1` | `240` | `0.0 ns` *(`< 9.0 ns` parallel cutoff)* |
| **RF Shielding, SMA Coax & Baseplate** | RF Shielded Enclosure, Phase-Matched SMA Coax Cables, Damped Optical Breadboard | `1` | `400` | `3.0 ns` |
| **Total Tier A (`MINIMAL_BENCHTOP`)** | **Oversampling $`T_2^* / \tau_{\mathrm{loop}} = 238.1\times`$ (at $`T_2^* = 50 \text{ }\mu\text{s}`$ reference)** | | **`€8,450`** | **`210.0 ns` (`0.210 µs`)** |

> **Note on Migrating Tier A from `1550 nm` Optical MZI to Room-Temperature $`\text{NV}^-`$ Diamond Spin Readout:** Because $`\text{NV}^-`$ centers require `532 nm` green optical pumping, `637–800 nm` visible fluorescence / dispersive readout (Si balanced detector `PDB450A`), and a `2.87 GHz` I/Q microwave spin drive, Tier A intentionally uses a pure `1550 nm` $`\text{LiNbO}_3`$-EOM optical plant (avoiding slow mechanical kHz piezo stretchers), while full spin-cavity / polariton spectroscopy is addressed in Tier B.

### 3.2 Tier B — "Serious" Institutional Cavity-QED & Condensate Research Rig (`€116,500` · `90.0 ns` Closed-Loop Latency)

Designed for university quantum-optics chairs, Max-Planck / Fraunhofer laboratories, and industrial metrology groups executing publication-grade multi-channel QND microcavity condensate stabilization (accounting realistically for RFSoC RF-tile converter FIFOs and PL clock-domain crossing) with a drop-in `QFN-64` carrier socket reserved for the **`130 nm` IHP `SG13G2` `FALCON V7.0.2`** ASIC:

| Subsystem | Commercial Reference Part (`REGISTER_D`) | Qty | Unit Cost (€) | Closed-Loop Latency |
| :--- | :--- | :---: | :---: | :---: |
| **Multi-Channel RFSoC (Incl. RF-Tile FIFOs) + QFN-64** | AMD/Xilinx `ZCU208` UltraScale+ RFSoC (`8× 5 GS/s` ADC, `8× 10 GS/s` DAC, PL crossing) + FALCON Socket | `1` | `16,500` | `78.0 ns` |
| **High-$`Q`$ Microcavity / $`^{12}\text{C}`$ $`\text{NV}^-`$ Target** | DBR Microcavity ($`Q > 10^4`$: RT $`\text{CsPbBr}_3`$ / $`99.999\%`$ $`^{12}\text{C}`$ $`\text{NV}^-`$ [`532 nm + 2.87 GHz` MW], or GaAs Polariton *[cryo]*) | `1` | `24,000` | `0.0 ns` *(Plant)* |
| **Pump + Dispersive PDH/QND Probe & `10 GHz` EOMs** | Narrow-Linewidth (`< 10 kHz`) Pump + Dispersive Probe Laser + `2×` $`\text{LiNbO}_3`$ `10 GHz` EOM | `1` | `32,000` | `5.5 ns` |
| **Shot-Noise-Limited Homodyne & Time Tagger** | `> 1 GHz` Balanced Homodyne Receiver Pair (Si/InGaAs) + Swabian Instruments `Time Tagger 20` | `1` | `18,500` | `4.5 ns` |
| **Isolation, Rb Clock & Parallel GaN Veto Matrix** | Pneumatic Optical Table, Mu-Metal Chamber, `10 MHz` Rb GPSDO (`< 1 ps`), Parallel GaN Cutoff | `1` | `17,500` | `2.0 ns` *(`< 3.5 ns` parallel cutoff)* |
| **Sovereign `Node Alpha` Supervisor Host** | Linux/CUDA Host (Pinned `2 MiB` L2-SRAM, `FALCON-SIL`, `THERMO-GATE-01`, `ML-DSA-65` Ledger) | `1` | `8,000` | `0.0 ns` *(Out-of-Band)* |
| **Total Tier B (`SERIOUS_INSTITUTIONAL`)** | **Oversampling $`T_2^* / \tau_{\mathrm{loop}} = 555.6\times`$ (at $`T_2^* = 50 \text{ }\mu\text{s}`$)** | | **`€116,500`** | **`90.0 ns` (`0.090 µs`)** |

---

## 4. Falsification Criteria (`F-V11.1` .. `F-V11.5`)

1. **`F-V11.1` (Thermodynamic & Relativistic Conservation Falsification):** If any execution path in `THERMO-GATE-01` permits irreversible bit erasure below $`k_B T_{\mathrm{cold}} \ln 2`$, positive closed-cycle isothermal Szilárd work ($`T_{\mathrm{cold}} = T_{\mathrm{hot}}`$), or thermal pair-creation claims without triggering `HARD_VETO`, §1.3 is falsified.
2. **`F-V11.2` (Sub-Decoherence Bandwidth Knee Falsification):** If increasing loop latency beyond $`\tau_{\mathrm{ctrl}} \ge T_2^*`$ fails to degrade closed-loop condensate fidelity toward the open-loop thermal baseline, or if sub-microsecond QND feedback ($`T_2^* / \tau_{\mathrm{ctrl}} \ge 50`$) fails to maintain $`F > 0.90`$ over $`4 T_2^*`$, §2.3 is falsified.
3. **`F-V11.3` (QND vs. Non-QND Backaction Falsification):** If replacing the commuting parity observable $`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$ with a strong site-occupation observable $`[\hat{H}_0, \hat{\sigma}_z] \neq 0`$ at identical `100 ns` sampling fails to induce rapid phase collapse toward $`F \approx 0.50`$, §2.1 is falsified.
4. **`F-V11.4` (`0-LSB` Hardware-to-Model Parity Falsification):** If any clock cycle of [`rtl/qmk_v11_qnd_cavity_controller.sv`](./rtl/qmk_v11_qnd_cavity_controller.sv) simulated in `Icarus Verilog -g2012` diverges by even `1 LSB` from `HardwareQndControllerModel` in [`qmk_v11/qnd_lindblad_sil.py`](./qmk_v11/qnd_lindblad_sil.py), §2.2 is falsified.
5. **`F-V11.5` (`0`-Cycle Fail-Closed ODOS Cutoff Falsification):** If asserting `falcon_delta_e_q15 > 0x0CCD` (`0.0500`), `falcon_rcf_q15 < 0x799A` (`0.9500`), or `pll_ref_locked == 0` fails to drop `gan_fet_odos_veto_n` to `0` combinationally within the same clock cycle, the hardware safety claim is falsified.

All five falsification criteria are continuously tested in [`qmk_v11/tests/test_qmk_v11_suite.py`](./qmk_v11/tests/test_qmk_v11_suite.py); **zero criteria have been triggered**.

---

*Signed on `V-MAX-12 Node Alpha`, 15 December 2026 — Nathália Lietuvaitė, `QMK-Gemini` & `WERKSTATT 01`.*
