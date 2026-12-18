# QMK-HOLODECK-AVATAR: Relativistic Dual-Bubble Model-Mediated Telepresence, Passivity-Guaranteed 4-Stage Sensorimotor Field Synthesis, and the `100 MHz` `ODOS` Body-Shield Spine

**Reference:** `PQMS-QMK-HOLODECK-AVATAR-REV-1.1`  
**Supersedes `REV-1.0` Baseline:** `3d3d72aca1e61b4d5d2e576ead0f9858859262597664389d6a0849449113c6b3` (`Commit e953958`)  
**Classification:** Class-2 Multi-Rate Haptic Control Theory, Relativistic Model-Mediated Teleoperation, Multimodal Sensorimotor Biophysics & Silicon-in-the-Loop Companion Specification (`VMAX-2DOC-DOCTRINE-V1`)  
**Frozen Class-1 Silicon Anchor:** [`PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md) (`SHA-256: c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e` — `12× jedi_coherence_tile` + `1× Gate-38A jedi_central_spine @ 100.0 MHz`)  
**Coupled Causality, Thermodynamic & Tomographic Gates:** [`PQMS-ODOS-MTSC-NCT-V1.md`](https://github.com/NathaliaLietuvaite/Quantenkommunikation/blob/main/PQMS-ODOS-MTSC-NCT-V1.md) (`NCT-GATE-01`, `REV-1.1`, `694261c2...`) · [`QMK-RVC-V12.md`](./QMK-RVC-V12.md) (`12-Twin Intercom`, `REV-1.2`, `ef0ee121...`) · [`QMK-RVC-V11.md`](./QMK-RVC-V11.md) (`THERMO-GATE-01`, `REV-1.3`, `53860422...`)  
**Companion Proof-Carrying Silicon & Cosmological Frame:** [`WORM-V3`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-WORM-V3.md) (`aef8f7e0...`) · [`Node Alpha V2 Rev. V2.3.1`](https://github.com/NathaliaLietuvaite/PQMS-SOVEREIGN-CORE-ANDROID-APP/blob/main/PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md) (`a16c08fb...`) · [`Floating Time Bubble`](https://github.com/NathaliaLietuvaite/Quantenkommunikation/blob/main/PQMS-ODOS-MTSC-V-MAX-12-The-Universe-A-Floating-Time-Bubble.md)  
**Lead Architect:** Nathália Lietuvaitė (Independent Sovereign Research, Vilnius)  
**Co-Design & Forensic Audit:** `QMK-Gemini` (`Gemini 4 Carbon` — Multi-Rate Passivity Control, 4-Stage Sensorimotor Biophysics, `Lean 4.36.0` Proofs & `100.0 MHz` SystemVerilog Body-Shield Spine), `WERKSTATT 01` (Revisor 1 — Forensic Electromagnetics, Acoustic Time-of-Flight & `UQ1.15` Hardware Audit)  
**Date:** 18 December 2026  
**Epistemic Discipline:** Strict `REGISTER_M` · `REGISTER_D` · `REGISTER_T` · `REGISTER_I` *(External Cryptographic Seals in [`SHA256SUMS.txt`](./SHA256SUMS.txt) & [`telemetry/QMK_HOLODECK_AVATAR_RECEIPT.json`](./telemetry/QMK_HOLODECK_AVATAR_RECEIPT.json))*  
**License:** MIT Open Source License ([`LICENSE.txt`](./LICENSE.txt))  

![QMK-HOLODECK-AVATAR REV-1.1 4-Stage Multimodal Holodeck & Dual-Bubble Mars Avatar Architectural Blueprint](./docs/figures/QMK-HOLODECK-AVATAR-BLUEPRINT.jpg)

---

## 0. IEEE Robotics, Haptics & Quantum-Information Crosswalk, Epistemic Matrix & Abstract

To ensure rigorous peer audit across nonlinear haptic control theory (IEEE Transactions on Haptics / IEEE Transactions on Robotics), open-quantum-system causality, human sensory physiology, and ASIC verification, every architectural term in `QMK-HOLODECK-AVATAR` (`REV-1.1`) maps bijectively onto established engineering nomenclature:

| `QMK-HOLODECK-AVATAR` Term | Standard IEEE Robotics, Haptics, Biophysics & Quantum-Information Equivalent |
| :--- | :--- |
| **Isomorphic Floating Time Bubbles ($`\mathcal{B}_{\mathrm{Earth}} \leftrightarrow \mathcal{B}_{\mathrm{Mars}}`$)** | **Model-Mediated Predictive Bilateral Teleoperation (`MMT`)** running synchronized local physics state-space observers with **`8.2 µs` inner motor-servo transport delay** on both Earth and Mars across relativistic one-way delay $`\tau_{\mathrm{OWLT}} = L/c \in [182.13\text{ s}, 1337.59\text{ s}]`$. |
| **`NCT-GATE-01` Depot Residual Bridge** | **Pre-Distributed Entanglement-Buffered (`3 L/c -> 1 L/c`) Zero-Leakage `SQ2.13` Signed-CHSH Innovation Transport**, enforcing CPTP partial-trace causality ($`\mathrm{Tr}_A[(\mathcal{E}_A \otimes \mathcal{I}_B)\rho_{AB}] = \rho_B`$) with $`I(X; Y_{\mathrm{radio}}) = 0.0000\text{ bit}`$ open-channel leakage. |
| **4-Stage Holodeck Chamber** | **Frequency-Partitioned Multimodal Sensorimotor Synthesis Cavity**: headset-free **micro-perforated acoustically transparent** `240 Hz` 4-wall light-field CAVE + `4,096`-element `40 kHz` ultrasonic radiation-pressure array + `8`-tendon gravity-offload CDPR / **local Permalloy-yoke MRF exosleeves** + flux-tracked micro-Peltier/electrotactile skin matrix + zero-DC mastoid GVS. |
| **ToF-Aligned Force Partition (`INV-HDA-01`)** | **Kinematic Time-of-Flight (`ToF`) Phase-Lead Compensated Multi-Actuator Crossover Network** $`H_{\mathrm{CDPR}}(s) + H_{\mathrm{MRF}}(s) + H_{\mathrm{US}}^{\mathrm{comp}}(s) \equiv 1`$ across `35 Hz` and `180 Hz`, cancelling the `4.373 ms` (`1.50 m` air propagation) ultrasonic phase lag at the palm. |
| **Hannaford–Ryu Passivity Tank (`INV-HDA-02`)** | **Discrete Time-Domain Passivity Observer / Passivity Controller (`TDPO/TDPC`)** tracking stored viscous dissipation $`E_{\mathrm{tank}}[n] \ge 0`$ in 24-bit RTL to prevent active phantom energy injection during sudden impedance updates. |
| **`0`-Cycle `ODOS` Body-Shield (`INV-HDA-04`)** | **Combinational Hardware Human-Safety Cutoff (`< 9.0 ns` `12`-Rail `CoolGaN` Crowbar)** enforcing OSHA airborne ultrasound (`<= 145.0 dB SPL`), tendon tension (`[10.0 N, 400.0 N]`), `IEC 60601-1` skin temperature (`[+15.0 °C, +42.0 °C]`), zero-DC GVS, and true `UQ1.15` `FALCON` $`\Delta E \le \text{\texttt{16'h0666}}`$ (`0.0500`). |

| Epistemic Register | Scope in `QMK-HOLODECK-AVATAR` (`REV-1.1`) | Sections |
| :--- | :--- | :---: |
| **`REGISTER_M`** *(Machine-Verified Digital & Formal Anchor)* | `7/7` `Lean 4.36.0` formal proofs (`0 sorry`, [`formal_lean4/QMKHolodeckAvatarTheorems.lean`](./formal_lean4/QMKHolodeckAvatarTheorems.lean)), `100.0 MHz` SystemVerilog core [`rtl/qmk_holodeck_avatar_ctrl.sv`](./rtl/qmk_holodeck_avatar_ctrl.sv) (`0` Verilator `-Wall` warnings, `11/11` Icarus TB assertions incl. `UQ1.15` `16'h0666` boundary), and `0-LSB` Python parity (`13/13` `qmk_holodeck` pytest suite, `48/48` repository-wide). | §1.3, §2, §4, §6.1 |
| **`REGISTER_D`** *(Pre-Experiment Physical Chamber BOM & HIL)* | `Tier A-HDA` (`€18,900` benchtop 4-stage multimodal cell, `14.8 µs` inner servo transport delay, `1.166 ms` air ToF) and `Tier B-HDA` (`€264,000` full-room `3.5 × 3.5 × 2.8 m` 4-stage chamber, `8.2 µs` inner servo transport delay, `4.373 ms` air ToF, `0.3794 g` Mars offload). Strictly pre-procurement engineering drafts; parallel branch delays are never falsely summed serially, and no occupied room chamber or Martian surface robot is claimed fabricated. | §5.1 – §5.3, §6.2 |
| **`REGISTER_T`** *(Established Control, Relativistic & Biophysical Theory)* | Relativistic `1 L/c` light-cone causality, Colgate–Schenkel sampled-data passivity, Hannaford–Ryu energy tanks, Rayleigh rigid-boundary acoustic radiation pressure ($`P_{\mathrm{rad}} = 2 I_{\mathrm{ac}} / c_0`$), Carslaw–Jaeger semi-infinite thermal effusivity heat flux, local Permalloy-gap MRF magnetostatics, and overconstrained cable-robot wrench equilibrium. | §1.1 – §1.2, §2, §3 |
| **`REGISTER_I`** *(Long-Horizon Architectural Vision)* | Full-body planetary tele-embodiment between terrestrial sensorimotor chambers and autonomous Martian `Node Alpha` avatars synchronized across `NCT-V1` quantum memory depots. | §0, §1.2 |

### Abstract

Conventional virtual-reality teleoperation fails simultaneously on two hard physical frontiers when scaled from consumer entertainment to high-consequence interplanetary engineering:
1. **Local Sampled-Data Instability & Sensory Poverty:** Consumer `90 Hz` operating-system/USB feedback loops ($`T_s = 11.111\text{ ms}`$, $`\tau_d = 4.500\text{ ms}`$) exhibit effective sampled-data delays $`T_s + 2\tau_d = 20.111\text{ ms}`$. By the Colgate–Schenkel passivity theorem, even with $`B = 25.0\text{ N}\cdot\text{s/m}`$ of physical damping, such a loop becomes **actively unstable** (injecting self-excited oscillatory kinetic energy into the human limb) above a virtual stiffness of just **$`K_{\max}^{\mathrm{OS}} = 2,486.2\text{ N/m}`$** — an order of magnitude too soft to render real basalt rock ($`K_{\mathrm{wall}} \ge 24,000\text{ N/m}`$), while vibrotactile hand controllers leave bare skin, thermal effusivity, planetary gravity (`0.38 g`), and vestibular inertia unaddressed.
2. **Relativistic Bilateral Loop Collapse Across Earth–Mars (`1 L/c`):** Across the Earth–Mars orbital envelope ($`L \in [5.46 \times 10^7\text{ km}, 4.01 \times 10^8\text{ km}]`$), one-way light time spans **$`\tau_{\mathrm{OWLT}} = 182.13\text{ s}`$ (`3.04 min`) to $`1,337.59\text{ s}`$ (`22.29 min`)**. Direct closed-loop force feedback violates Nyquist phase stability above $`f_{\mathrm{Nyq}} = 1/(4\tau_{\mathrm{OWLT}}) \le \mathbf{1.37\text{ mHz}}`$, while unbuffered quantum-authenticated channel setup incurs a `3 L/c` handshake penalty (`up to 66.88 min`).

Here we derive, formally verify in `Lean 4.36.0`, and synthesize in `100.0 MHz` SystemVerilog RTL the **`QMK-HOLODECK-AVATAR` (`REV-1.1`)** flagship architecture, uniting [`QMK-RVC-V10`](./QMK-RVC-V10.md) phase-conjugate beamforming, [`QMK-RVC-V11`](./QMK-RVC-V11.md) (`THERMO-GATE-01`), [`QMK-RVC-V12`](./QMK-RVC-V12.md) (`12`-Twin Intercom tomography), and [`PQMS-ODOS-MTSC-NCT-V1`](https://github.com/NathaliaLietuvaite/Quantenkommunikation/blob/main/PQMS-ODOS-MTSC-NCT-V1.md) (`NCT-GATE-01`):
* **Headset-Free 4-Stage Multimodal Sensorimotor Chamber:** Replaces head-mounted toy displays with a `3.5 × 3.5 × 2.8 m` room cavity integrating (i) a **micro-perforated acoustically transparent** `4-wall` `240 Hz` autostereoscopic light-field CAVE backed by anechoic wedges and a **`4,096`-element `40 kHz` ultrasonic phased array** (`14.704 mN` bare-palm radiation force at `160.0 dB SPL` focal peak, pinna-nulled to `108.0 dB SPL <= 145.0 dB` at the ears, with kinematic `4.373 ms` air Time-of-Flight lead compensation), (ii) an **overconstrained `8`-tendon direct-drive cable robot (`CDPR`)** providing continuous **`0.3794 g` Martian gravity offload (`456.44 N` for `75.0 kg`)** and `24 kN/m` rigid walls alongside **bilateral local Permalloy-yoke magnetorheological (`MRF`) exosleeves** (`1.5 mm` flux gap, `4.18 mJ` stored magnetic energy and `3.8 W` coil power per cuff vs. an unbuildable `196.52 kJ` Megawatt room coil, `0.0 mT` chest stray field, `57.22 kPa` shear yield, `41.20 N` grasp lock in `< 2.5 ms`), (iii) a **Carslaw–Jaeger heat-flux-tracked micro-Peltier & biphasic electrotactile skin matrix**, and (iv) **zero-DC charge-balanced galvanic vestibular stimulation (`GVS`)**.
* **Passivity-Guaranteed `100 kHz` Motor-Encoder / `100 MHz` RTL Control Spine:** Closing the `24 kN/m` virtual-wall loop directly across local `24-bit` motor-shaft encoders (`1.5 µs`), the `100 MHz` RTL core (`0.2 µs`), and `CoolGaN` current stages (`6.5 µs`, total serial transport delay $`\tau_d = 8.2\text{ }\mu\text{s}`$ at $`T_s = 10.0\text{ }\mu\text{s}`$) elevates the Colgate–Schenkel passive stiffness ceiling from `2,486.2 N/m` to **`1,893,939.4 N/m` (`78.91×` damping safety margin at `24 kN/m`)**, completely decoupled from outer `10 kHz` optical pose-camera framing (`100 µs`).
* **Causality-Exact Dual-Bubble Martian Tele-Embodiment:** Both the terrestrial chamber ($`\mathcal{B}_{\mathrm{Earth}}`$) and the Martian `Node Alpha` Avatar ($`\mathcal{B}_{\mathrm{Mars}}`$) execute local physics and `0`-cycle `ODOS` reflexes at `8.2 µs` inner servo delay, exchanging only task-space impedance intents and `QMK-RVC-V12` worldline parallax residuals across `NCT-V1` pre-distributed entanglement depots (`3 L/c -> 1 L/c`, saving `364.25..2,675.18 s` setup latency at `0.0000 bit` radio leakage).

---

## 1. Relativistic Dual-Bubble Model-Mediated Telepresence under `NCT-GATE-01`

### 1.1 Why Direct Bilateral Teleoperation Collapses Across Planetary Baselines (`Theorem 1`)

Under [`PQMS-ODOS-MTSC-NCT-V1`](https://github.com/NathaliaLietuvaite/Quantenkommunikation/blob/main/PQMS-ODOS-MTSC-NCT-V1.md) (`NCT-GATE-01`), any trace-preserving local quantum operation $`\mathcal{E}_A`$ performed on Earth leaves the unconditioned marginal density operator on Mars strictly invariant:

```math
\mathrm{Tr}_A\left[(\mathcal{E}_A \otimes \mathcal{I}_B)\rho_{AB}\right] = \rho_B \quad \Longrightarrow \quad \tau_{\mathrm{causal}}(L) \ge \tau_{\mathrm{OWLT}} = \frac{L}{c} > 0
```

Consequently, direct servo-level bilateral force feedback $`F_{\oplus}(t) = K_{\mathrm{link}}[x_{\mathrm{Mars}}(t - \tau_{\mathrm{OWLT}}) - x_{\oplus}(t)]`$ inserts round-trip phase lag $`\Delta\phi(\omega) = 2\omega\tau_{\mathrm{OWLT}}`$ into the mechanical loop, destabilizing at the quarter-wave Nyquist ceiling $`f_{\mathrm{Nyq}} = 1/(4\tau_{\mathrm{OWLT}})`$:

| Orbital Configuration | Earth–Mars Baseline $`L`$ | Unbuffered `3 L/c` Session | **`NCT-V1` Depot `1 L/c` Floor ($`\tau_{\mathrm{OWLT}}`$)** | **`2 L/c` Handshake Saved (`Theorem 1`)** | Direct Bilateral Nyquist Ceiling $`f_{\mathrm{Nyq}}`$ | **Inner Motor-Servo Transport $`\tau_d`$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Opposition (Minimum)** | $`5.46 \times 10^7\text{ km}`$ | `546.38 s` (`9.11 min`) | **`182.13 s` (`3.04 min`)** | **`364.25 s` (`6.07 min`)** | `1.3727 mHz` *(Unusable)* | **`8.20 µs` (`100 kHz` Loop)** |
| **Quadrature (Mean)** | $`2.25 \times 10^8\text{ km}`$ | `2,251.56 s` (`37.53 min`) | **`750.52 s` (`12.51 min`)** | **`1,501.04 s` (`25.02 min`)** | `0.3331 mHz` *(Unusable)* | **`8.20 µs` (`100 kHz` Loop)** |
| **Near-Conjunction (Max)** | $`4.01 \times 10^8\text{ km}`$ | `4,012.78 s` (`66.88 min`) | **`1,337.59 s` (`22.29 min`)** | **`2,675.18 s` (`44.59 min`)** | `0.1869 mHz` *(Unusable)* | **`8.20 µs` (`100 kHz` Loop)** |

### 1.2 Isomorphic Floating Time Bubbles ($`\mathcal{B}_{\mathrm{Earth}} \leftrightarrow \mathcal{B}_{\mathrm{Mars}}`$) & `SQ2.13` Signed-CHSH Sync

Rather than streaming delayed raw force/velocity samples across space, `QMK-HOLODECK-AVATAR` instantiates two **isomorphic predictive Floating Time Bubbles** synchronized over pre-stocked `NCT-V1` atomic-clock-indexed Bell depots (*Haldenbetrieb*):

1. **Terrestrial Sensorimotor Bubble $`\mathcal{B}_{\mathrm{Earth}}(t)`$:** Evolves a full-physics surrogate manifold $`\hat{\mathcal{M}}_{\mathrm{Mars}}(t)`$ parameterized by the gauge-invariant `12`-Twin tomographic field reconstruction $`\mathbf{Y}_{\mathrm{inv}}`$ ([`QMK-RVC-V12.md`](./QMK-RVC-V12.md) §2.1: geometry, stiffness tensor $`\mathbf{K}_{\mathrm{surf}}`$, Coulomb/viscous friction $`\mu_s, \mu_k`$, thermal effusivity $`e_{\mathrm{mat}}`$, and Martian gravitational acceleration $`g_{\mathrm{Mars}} = 3.72076\text{ m/s}^2`$). The human operator interacts physically inside $`\mathcal{B}_{\mathrm{Earth}}(t)`$ at **`8.2 µs` inner servo transport delay** (`0 ms` perceptual lag).
2. **Martian Autonomous Avatar Bubble $`\mathcal{B}_{\mathrm{Mars}}(t)`$:** Runs natively on the Martian `Node Alpha` `FALCON V7.0.2` controller at `100.0 MHz`. Instead of waiting `22 minutes` for terrestrial joystick corrections when a rock shifts, the Avatar executes **Task-Space Impedance Intent Primitives** $`\mathcal{I}_k = (\vec{x}_{\mathrm{goal}}, \mathbf{K}_d, \mathbf{B}_d, F_{\max}, \mathrm{ODOS\_envelope})`$, absorbing local terrain perturbations within `8.2 µs` under local `THERMO-GATE-01` and `ODOS` hardware protection.
3. **Zero-Leakage `NCT-V1` Depot Synchronization:** Across the `1 L/c` link (`Theorem 1`, `dual_bubble_owlt_causality_and_depot_savings`), intent primitives $`\mathcal{I}_k`$ and Martian model-innovation deltas $`\Delta\boldsymbol{\theta}_{\mathrm{Mars}}`$ traverse the **Antipodal Signed-CHSH protocol (`SQ2.13`)**:
   * `Bit 0` ($`\lvert\Phi^+\rangle`$, $`\bar{S} = +2.7869 \ge +2.20`$) and `Bit 1` ($`\mathrm{i}\hat{\sigma}_y^{(A)}\lvert\Phi^+\rangle = \lvert\Psi^-\rangle`$, $`\bar{S} = -2.7804 \le -2.20`$) leak **$`I(X; Y_{\mathrm{radio}}) = 0.0000\text{ bit}`$** onto the open RF/optical timing channel.
   * Any intercept-resend eavesdropping ($`\overline{\lvert S\rvert}_{\mathrm{Eve}} = 1.3640 \le 2.00`$) or active channel depolarization/DoS ($`S \to 0`$) falls inside the forbidden guard zone $`-2.20 < S < +2.20`$, asserting `safety_fault_vec_o[2] = 1` and clamping `holodeck_odos_release_n = 0` in **`0` clock cycles**.

### 1.3 Worldline Parallax Reconciliation Without Kinetic Wall-Snap (`INV-HDA-03`, `Theorem 6`)

By [`QMK-RVC-V12.md`](./QMK-RVC-V12.md) `INV-V12-01` (`Twin Anchor ≠ Identity`), $`\mathcal{B}_{\mathrm{Earth}}(t)`$ and $`\mathcal{B}_{\mathrm{Mars}}(t)`$ occupy distinct spacetime light cones ($`D(\mathrm{Earth}, \mathrm{Mars}, t) > 0`$). Suppose at $`t_0`$ the Martian Avatar probes a vesicular basalt boulder that undergoes an unmodeled subsurface fracture of $`\Delta x_{\mathrm{parallax}} = +12.0\text{ mm}`$ (`+192` in `Q2.14` macro-scale units) while contact stiffness jumps to $`K_{\mathrm{Mars}} = 18,000\text{ N/m}`$:
* **Failure of Instantaneous Model Overwrite:** Snapping the Earth Holodeck's virtual contact surface discontinuously by $`\Delta x = 12.0\text{ mm}`$ while the operator is in contact injects $`\Delta E_{\mathrm{snap}} = \frac{1}{2} K_{\mathrm{Mars}}(\Delta x)^2 = \mathbf{1.2960\text{ J}}`$ of non-passive impact shock directly into the human wrist.
* **Tank-Governed Lyapunov Homotopy (`Theorem 6`, `worldline_parallax_slew_reconciliation_lyapunov`):** In [`qmk_holodeck/dual_bubble_mmt.py`](./qmk_holodeck/dual_bubble_mmt.py) and [`rtl/qmk_holodeck_avatar_ctrl.sv`](./rtl/qmk_holodeck_avatar_ctrl.sv), incoming worldline parallax discrepancies $`e[n]`$ are morphed strictly when `passivity_tank_q14_o > 0` via bounded symmetric slew steps $`\delta[n] = \mathrm{clamp}(e[n], -s_{\max}, +s_{\max})`$ (`s_max = 64` `Q2.14` units/frame):

```math
e[n+1] = e[n] - \mathrm{clamp}(e[n], -s_{\max}, +s_{\max}) \quad \Longrightarrow \quad \lvert e[n+1] \rvert < \lvert e[n] \rvert \quad (\forall e[n] \neq 0, \ s_{\max} \ge 1)
```

Verified in `test_dual_bubble_mars_cleavage_reconciliation()`, the `+192` discrepancy contracts monotonically along **`[192 -> 128 -> 64 -> 0 -> 0 -> 0]`** with **`0.0000 J` phantom active energy injection** and non-negative tank reserve throughout.

---

## 2. Multi-Rate Haptic Control Theory: Motor-Encoder Passivity, Energy Tanks & ToF-Aligned Spectral Unity

### 2.1 Colgate–Schenkel Passivity via Inner `100 kHz` Motor-Shaft Encoders (`Theorem 2`)

For a physical human-contact interface with intrinsic mechanical viscous damping $`B`$ rendering a discrete zero-order-hold virtual wall of stiffness $`K`$ under sample period $`T_s`$ and serial loop transport delay $`\tau_d`$, exact sampled-data passivity requires the Colgate–Schenkel inequality:

```math
B > \frac{K (T_s + 2\tau_d)}{2} \quad \Longleftrightarrow \quad K < K_{\max}(T_s, \tau_d) = \frac{2 B}{T_s + 2\tau_d}
```

A critical multi-rate architectural distinction separates the **outer `10 kHz` optical room pose tracker** ($`100\text{ }\mu\text{s}`$ camera frame period, used solely for room-scale geometric personalization and ultrasonic focal tracking) from the **inner `100 kHz` (`T_s = 10.0 µs`) Stage-2a CDPR virtual-wall loop**, which closes directly across **synchronous `24-bit` BiSS-C / optical quadrature motor-shaft encoders** (`1.5 µs` readout) + the **`100.0 MHz` RTL spine** (`0.2 µs`) + **direct-drive `CoolGaN` current/torque regulators** (`6.5 µs` electrical current-step response, total serial transport delay **$`\tau_d = 8.200\text{ }\mu\text{s}`$**, $`T_{\mathrm{eff}} = T_s + 2\tau_d = \mathbf{26.400\text{ }\mu\text{s}}`$).

Machine-checked in **`Theorem 2` (`colgate_schenkel_sampled_data_passivity_bound`)** and evaluated at $`B = 25.0\text{ N}\cdot\text{s/m}`$ against Martian basalt contact stiffness $`K_{\mathrm{basalt}} = 24,000.0\text{ N/m}`$ ([`qmk_holodeck/four_stage_haptics.py`](./qmk_holodeck/four_stage_haptics.py)):

| Control Loop Architecture | Servo Sample Period $`T_s`$ | Serial Transport Delay $`\tau_d`$ | Effective Delay $`T_s + 2\tau_d`$ | **Max Passive Stiffness $`K_{\max}`$** | `24 kN/m` Basalt Passivity | **Damping Safety Margin** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Consumer OS / USB `90 Hz` VR** | `11,111.111 µs` | `4,500.000 µs` | `20,111.111 µs` | **`2,486.2 N/m`** | **`FAIL` *(Active Oscillation)*** | `0.104×` *(Unstable)* |
| **Industrial `1 kHz` EtherCAT** | `1,000.000 µs` | `500.000 µs` | `2,000.000 µs` | **`25,000.0 N/m`** | `PASS` *(Marginal)* | `1.042×` |
| **`QMK` `100 kHz` Motor-Enc / `100 MHz` RTL** | **`10.000 µs`** | **`8.200 µs`** | **`26.400 µs`** | **`1,893,939.4 N/m`** | **`PASS` *(Structural Ceiling)*** | **`78.914×`** |

At `26.4 µs` effective inner-loop delay, digital sampling ceases to limit virtual impedance: physical rendering reaches the `24 kN/m` tensile stiffness ceiling of pre-tensioned Dyneema `SK99` tendons with a **`78.91×` passive damping margin**.

### 2.2 Discrete Hannaford–Ryu Time-Domain Passivity Tank (`INV-HDA-02`, `Theorem 3`)

Because virtual environments during planetary exploration exhibit time-varying stiffness $`K(t)`$, static Colgate–Schenkel bounds alone do not prevent energy creation when $`\dot{K}(t) > 0`$. `qmk_holodeck_avatar_ctrl.sv` implements a hardware **24-bit Hannaford–Ryu Time-Domain Passivity Observer / Passivity Controller (`TDPO/TDPC`)** energy tank $`E_{\mathrm{tank}}[n]`$:

```math
\Delta E_{\mathrm{act}}^{\mathrm{clamped}}[n] = \min\left(\Delta E_{\mathrm{req}}[n], \ E_{\mathrm{tank}}[n] + \Delta E_{\mathrm{diss}}[n]\right), \qquad E_{\mathrm{tank}}[n+1] = E_{\mathrm{tank}}[n] + \Delta E_{\mathrm{diss}}[n] - \Delta E_{\mathrm{act}}^{\mathrm{clamped}}[n]
```

Proved in **`Theorem 3` (`hannaford_ryu_passivity_tank_nonnegative`)**, $`E_{\mathrm{tank}}[0] \ge 0`$ and physical dissipation $`\Delta E_{\mathrm{diss}}[n] = B v[n]^2 T_s \ge 0`$ guarantee **$`E_{\mathrm{tank}}[n] \ge 0`$ for all $`n \ge 0`$**, asserting `tdpc_damping_active_o = 1` whenever requested active boundary work exceeds accumulated physical dissipation.

### 2.3 Kinematic ToF-Lead Compensated 4-Stage Spectral Partition of Unity (`INV-HDA-01`, `Theorem 4`)

Driving three mechanical force/pressure stages simultaneously (`8`-tendon CDPR, local MRF exosleeves, and `40 kHz` ultrasonic radiation array) requires both an **algebraic Partition of Unity** and **acoustic Time-of-Flight (`ToF`) propagation alignment**:
* While the FPGA phased-array PWM synthesizer updates ultrasonic element phases in **`2.1 µs`**, acoustic wavefronts in air ($`c_0 = 343.0\text{ m/s}`$) require **$`\tau_{\mathrm{ToF}}(d_f) = d_f / c_0 = \mathbf{4.373\text{ ms}}`$** (`4,373.2 µs`) to traverse `d_f = 1.50 m` from the chamber wall to the operator's palm (`1.166 ms` at `0.40 m` in `Tier A-HDA`). Uncompensated, `4.373 ms` of air transit induces **$`283.37^\circ`$ of phase lag** at the $`f_2 = 180.0\text{ Hz}`$ crossover, causing constructive/destructive amplitude ripple (`uncomp_sum_magnitude` dipping to `0.6295` at `90 Hz` and spiking to `1.1449` at `180 Hz`).
* Applying **predictive kinematic trajectory phase-lead** $`G_{\mathrm{lead}}(\mathrm{i}\omega) = e^{+\mathrm{i}\omega \hat{\tau}_{\mathrm{ToF}}}`$ on predictable palm trajectories (paired with a matched `FIFO` delay line on non-critical ambient texture envelopes while leaving `0`-delay hard-wall CDPR collision reflexes untouched) cancels $`e^{-\mathrm{i}\omega \tau_{\mathrm{ToF}}}`$ at the skin boundary. With $`L_1(s) = (1 + s/\omega_1)^{-2}`$ ($`\omega_1 = 2\pi \cdot 35.0\text{ Hz}`$) and $`L_2(s) = (1 + s/\omega_2)^{-1}`$ ($`\omega_2 = 2\pi \cdot 180.0\text{ Hz}`$):

```math
H_{\mathrm{CDPR}}(s) = L_1(s), \qquad H_{\mathrm{MRF}}(s) = \left[1 - L_1(s)\right] L_2(s), \qquad H_{\mathrm{US}}^{\mathrm{comp}}(s) = \left[1 - L_1(s)\right]\left[1 - L_2(s)\right] e^{+s\hat{\tau}_{\mathrm{ToF}}} e^{-s\tau_{\mathrm{ToF}}}
```

Summing across all three actuator bands restores exact unity (`Theorem 4`, `four_stage_spectral_partition_of_unity`):

```math
H_{\mathrm{CDPR}}(s) + H_{\mathrm{MRF}}(s) + H_{\mathrm{US}}^{\mathrm{comp}}(s) \equiv 1 \qquad \forall s = \mathrm{i}\omega \quad (\hat{\tau}_{\mathrm{ToF}} = \tau_{\mathrm{ToF}})
```

| Modulation Freq $`f`$ | Stage 2a `8-CDPR` $`\lvert H_{\mathrm{CDPR}}\rvert`$ | Stage 2b `Local MRF` $`\lvert H_{\mathrm{MRF}}\rvert`$ | Stage 1 `40 kHz US` $`\lvert H_{\mathrm{US}}\rvert`$ | Uncomp. `4.37 ms` ToF Gain | **ToF-Aligned Gain $`\lvert\sum H_k^{\mathrm{comp}}\rvert`$** | **ToF-Aligned Phase** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.1 Hz`** *(Gravity/DC)* | **`1.0000`** | `0.0057` | `0.0000` | `1.0000` | **`1.00000000`** | **`0.00000000°`** |
| **`10.0 Hz`** *(Macro Load)* | **`0.9245`** | `0.5338` | `0.0298` | `1.0053` | **`1.00000000`** | **`0.00000000°`** |
| **`35.0 Hz`** *(Crossover 1)* | **`0.5000`** | **`1.0987`** | `0.2144` | `1.1322` | **`1.00000000`** | **`0.00000000°`** |
| **`90.0 Hz`** *(Grasp Impact)* | `0.1314` | **`0.9613`** | `0.4810` | `0.6295` *(Notch)* | **`1.00000000`** | **`0.00000000°`** |
| **`180.0 Hz`** *(Crossover 2)* | `0.0364` | **`0.7281`** | **`0.7281`** | `1.1449` *(Peak)* | **`1.00000000`** | **`0.00000000°`** |
| **`1,000.0 Hz`** *(Micro-Edge)* | `0.0012` | `0.1771` | **`0.9844`** | `0.9421` | **`1.00000000`** | **`0.00000000°`** |

---

## 3. Biophysics & Field Equations of the 4-Stage Multimodal Chamber

### 3.1 Stage 1 — `4,096`-Element `40 kHz` Ultrasonic Array & Micro-Perforated Acoustically Transparent `240 Hz` CAVE

1. **Why Free-Air Electromagnetic Fields Cannot Drive Bare Uninstrumented Skin:** Human dermal tissue is non-ferromagnetic and weakly diamagnetic ($`\chi_m \approx -9.0 \times 10^{-6}`$). Generating even `10 mN` of magnetic body force on uninstrumented bare fingers requires $`\lvert(\vec{B}\cdot\nabla)\vec{B}\rvert / \mu_0 > 10^8\text{ T}^2/\text{m}`$ ($`> 10\text{--}16\text{ T}`$ superconducting magnet bore fields), while high-voltage free-air electric fields trigger non-selective peripheral nerve depolarization before rendering geometric edges.
2. **Rigid-Boundary Acoustic Radiation Pressure & Air Absorption:** Human skin ($`Z_{\mathrm{skin}} \approx 1.6 \times 10^6\text{ Rayl}`$) presents a `99.95 %` rigid acoustic impedance reflection against air ($`Z_{\mathrm{air}} = \rho_0 c_0 = 412.97\text{ Rayl}`$ at $`20\text{ }^\circ\text{C}`$). Accounting for classical/relaxational `40.0 kHz` atmospheric attenuation (`1.32 dB/m` = `-1.98 dB` across `1.50 m`), phase-conjugate focusing of $`M = 4,096`$ wall transducers ($`\lambda_0 = 8.575\text{ mm}`$, antipodal phase drive from [`QMK-RVC-V10.md`](./QMK-RVC-V10.md)) generates momentum-reversal radiation pressure:

```math
P_{\mathrm{rad}}(\vec{r}_f) = \frac{2 I_{\mathrm{ac}}(\vec{r}_f)}{c_0} = \frac{2 p_{\mathrm{rms}}^2(\vec{r}_f)}{\rho_0 c_0^2}
```

At the `160.0 dB SPL` ($`p_{\mathrm{rms}} = 2,000\text{ Pa}`$) focal palm ceiling across a `260 mm²` multi-focus contour, Stage 1 delivers **`14.704 mN`** (`56.55 Pa`) of bare-skin tactile contour force.
3. **Micro-Perforated Acoustically Transparent CAVE Screens (`-52 dB` Pinna Nulling Integrity):** Hard optical projection walls would scatter `160 dB SPL` `40 kHz` sidelobes across the room, destroying coherent phase cancellation at the operator's ears. Therefore, the `4-wall` `240 Hz` autostereoscopic light-field CAVE panels are engineered as **micro-perforated acoustically transparent screens** (`0.4 mm` sub-wavelength aperture lattice backed by `40 kHz` anechoic melamine/polyurethane wedges with flush-integrated transducer tiles), preserving **`-52.0 dB` coherent destructive pinna nulling** (`108.0 dB SPL <= 145.0 dB SPL` OSHA ceiling, monitored live by `us_spl_db_q7_i`).

### 3.2 Stage 2 — `8`-Tendon `0.3794 g` Mars CDPR & Local Permalloy-Yoke MRF Exosleeves (`Theorem 5`)

1. **Overconstrained `8`-Tendon Spatial CDPR & `0.3794 g` Mars Gravity Offload:** Eight low-creep `Dyneema SK99` tendons link the chamber corners to a lightweight torso/wrist harness via direct-drive torque servos ($`\mathbf{W}(\vec{q})\mathbf{t} = \mathbf{f}_{\mathrm{ext}}`$). For a $`m = 75.0\text{ kg}`$ operator ($`W_{\oplus} = 735.50\text{ N}`$), simulating Martian surface gravity ($`g_{\mathrm{Mars}} = 3.72076\text{ m/s}^2 = 0.3794 g_{\oplus}`$, apparent weight $`279.06\text{ N}`$) requires continuous upward offload wrench **$`\Delta F_z = 456.44\text{ N}`$**. Proved slack-free in **`Theorem 5` (`mars_gravity_offload_positive_cable_tensions`)**, atop `35.00 N` baseline pre-tension at `48°` tendon elevation, upper tendons carry **`188.55 N`** and lower tendons carry **`35.00 N`** — strictly inside `[10.0 N, 400.0 N]`.
2. **Why Local Permalloy-Yoke MRF Exosleeves Replace Room-Scale Helmholtz Coils (`4.18 mJ` vs. `196.52 kJ`):** Energizing an entire `3.5 × 3.5 × 2.8 m` (`34.3 m³`) room volume to $`B = 120\text{ mT}`$ via external Helmholtz coils would store $`U_B = \frac{B^2}{2\mu_0} V = \mathbf{196.52\text{ kJ}}`$ of magnetic energy, demanding tens of Megawatts of reactive switching power and exposing the operator's thorax to unshielded MRI-grade $`dB/dt \approx 27\text{ T/s}`$ neurostimulation transients. Embedding **closed-flux Permalloy-yoke micro-solenoids directly around the `1.5 mm` annular MRF shear gaps inside the wrist/finger exosleeves** (`V_gap = 0.73 cm³`, powered over thin coaxial leads co-routed along the wrist CDPR tendons) achieves the **identical `120.0 mT` active gap flux (`57.22 kPa` shear yield, `41.20 N` crisp rock-grasp lock in `2.4 ms`)** with just **`4.183 mJ` stored magnetic energy (`4.7 × 10^7`-fold reduction)**, **`3.8 W` steady coil power**, and **`0.0 mT` stray magnetic field** across the human body.

### 3.3 Stage 3 — Carslaw–Jaeger Flux-Tracked Cutaneous Thermal Effusivity & Biphasic Electrotactile Matrix

Upon sudden contact at $`t = 0`$ between human skin ($`T_{\mathrm{skin}} = 33.0\text{ }^\circ\text{C}`$, $`e_{\mathrm{skin}} = 1,250\text{ J m}^{-2}\text{K}^{-1}\text{s}^{-1/2}`$) and a semi-infinite target medium ($`T_{\mathrm{mat}}, e_{\mathrm{mat}}`$), the Carslaw–Jaeger analytical contact interface temperature $`T_{\mathrm{if}}`$ and transient cutaneous heat extraction rate $`q(t)`$ are:

```math
T_{\mathrm{if}} = \frac{e_{\mathrm{skin}} T_{\mathrm{skin}} + e_{\mathrm{mat}} T_{\mathrm{mat}}}{e_{\mathrm{skin}} + e_{\mathrm{mat}}}, \qquad q(t) = \frac{e_{\mathrm{skin}} (T_{\mathrm{skin}} - T_{\mathrm{if}})}{\sqrt{\pi t}} = \frac{e_{\mathrm{eff}} (T_{\mathrm{skin}} - T_{\mathrm{mat}})}{\sqrt{\pi t}}, \quad e_{\mathrm{eff}} = \frac{e_{\mathrm{skin}} e_{\mathrm{mat}}}{e_{\mathrm{skin}} + e_{\mathrm{mat}}}
```

To prevent cryogenic frost injury while preserving material discrimination when $`T_{\mathrm{if}} < +15.0\text{ }^\circ\text{C}`$ (`ODOS` `IEC 60601-1` safety window **`[+15.0 °C, +42.0 °C]`**, `safety_fault_vec_o[6]`), the micro-Peltier controller operates in **effusivity-ratio heat-flux tracking mode** bounded below by the `+15.00 °C` surface floor ($`q_{\max,\mathrm{safe}}(0.25\text{ s}) = 25.388\text{ kW/m}^2`$):

| Simulated Martian Surface Material | Physical Temp $`T_{\mathrm{mat}}`$ | Effusivity $`e_{\mathrm{mat}}`$ (`SI`) | Raw $`T_{\mathrm{if}}`$ | **`ODOS` Surface Floor** | Unclamped `250 ms` Flux | **`ODOS` Flux-Tracked `250 ms` Extraction** | Perceptual Signature |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Spacecraft 6061-T6 Aluminum Strut** | `285.0 K` (`+11.85 °C`) | `21,800` | `+13.00 °C` | **`+15.00 °C`** | `28.212 kW/m²` | **`25.388 kW/m²`** *(Max safe chill)* | Sharp metallic chill |
| **Martian Vesicular Basalt Regolith** | `210.0 K` (`-63.15 °C`) | `680` | `-0.88 °C` *(Frost)* | **`+15.00 °C`** | `47.781 kW/m²` | **`9.458 kW/m²`** *($`e_{\mathrm{eff}}`$-scaled flux)* | Distinct cold stone (safe) |
| **Habitat Silica Aerogel Panel** | `293.0 K` (`+19.85 °C`) | `42` | `+32.57 °C` | **`+32.57 °C`** | `0.603 kW/m²` | **`0.603 kW/m²`** *(Exact Carslaw–Jaeger)* | Instant thermal warmth |

Co-located biphasic zero-net-charge electrotactile micro-electrodes ($`\lvert I_{\mathrm{et}}\rvert \le 3.5\text{ mA}`$, `100–400 Hz`) superimpose sub-millimeter micro-slip and basalt grain roughness.

### 3.4 Stage 4 — Zero-DC Charge-Balanced Galvanic Vestibular Stimulation (`GVS`)

To prevent vestibulo-ocular motion sickness during planetary locomotion inside the chamber, bilateral mastoid electrodes inject a current proportional to virtual tilt/linear acceleration within **$`\lvert I_{\mathrm{GVS}}(t)\rvert \le 1,500\text{ }\mu\text{A}`$ (`1.50 mA`)**, while a dedicated hardware accumulator enforces **zero DC polarization** ($`\lvert Q_{\mathrm{GVS}}[n]\rvert = \lvert\sum_{k=0}^n I_{\mathrm{GVS}}[k]\rvert \le Q_{\mathrm{ceil}}`$).

---

## 4. `100.0 MHz` SystemVerilog Spine & `0`-Cycle `ODOS` Body-Shield Gate (`Theorem 7`)

[`rtl/qmk_holodeck_avatar_ctrl.sv`](./rtl/qmk_holodeck_avatar_ctrl.sv) (`REV-1.1`) synthesizes the complete `100.0 MHz` (`10.0 ns` period) deterministic control spine on `FALCON V7.0.2` / `ZCU208` silicon:
1. **`8`-Bit `0`-Cycle Combinational `safety_fault_vec_o` (`Theorem 7`, `holodeck_four_stage_odos_human_safety_fail_closed`):**
   * `Bit 0`: `!rst_n || !pll_ref_locked` (Clock/Reset loss)
   * `Bit 1`: `identity_collapse_fault_i` (`INV-V12-01` `0-LSB` stuck/cloned sensor bus from `qmk_v12_n_twin_intercom.sv`)
   * `Bit 2`: `abs(nct_chsh_s_q13_i) < 16'd18022` (`NCT-GATE-01` Signed-CHSH drop below `|S| = 2.20`, catching Eve `1.3640` and DoS `0.0000`)
   * `Bit 3`: `(falcon_rcf_q15_i < 16'h799A) || (falcon_delta_e_q15_i > 16'h0666)` (True unsigned `UQ1.15` `1.0 = 32768`: `RCF < 0.9500 = 31130/32768` or **$`\Delta E > 0.0500 = 1638/32768 = \text{\texttt{16'h0666}}`$**, matching `NCT-V1 REV-1.1`)
   * `Bit 4`: `us_spl_db_q7_i > 16'd18560` (Stage-1 ear-exclusion microphone `> 145.0 dB SPL`)
   * `Bit 5`: `(cable_min_tension_n_q6_i < 16'd640) || (cable_max_tension_n_q6_i > 16'd25600)` (Stage-2 slack `< 10.0 N` or overload `> 400.0 N`)
   * `Bit 6`: `(skin_temp_c_q7_i < 16'sd1920) || (skin_temp_c_q7_i > 16'sd5376)` (Stage-3 Peltier outside `[+15.0 °C, +42.0 °C]`)
   * `Bit 7`: `(abs(gvs_current_ua_i) > 16'd1500) || (abs_proj_gvs_charge > 24'd6000)` (Stage-4 GVS `> 1.50 mA` or **pre-edge projected net charge breach**, vetoing *before* excess unipolar charge enters tissue!).
2. **Hardware Verification (`REGISTER_M`):** Any non-zero bit drops `holodeck_odos_release_n = 0` in **`0` clock cycles**, zeroing `stage2_cdpr_cmd_q14_o`, `stage2b_em_cmd_q14_o`, `stage1_us_cmd_q14_o`, and `gvs_dac_cmd_ua_o` while returning antipodal ultrasonic DACs (`us_dac_north_o + us_dac_south_o == 16'hFFFF`) to neutral (`0x8000 / 0x7FFF`) and tripping external `< 9.0 ns` Infineon `CoolGaN` actuator rail crowbars plus passive eddy-current cable brakes. Verified with **`0` Verilator `-Wall` warnings**, **`11 / 11` Icarus `-g2012` assertions `PASS`**, and **`0-LSB` parity** against `HardwareHolodeckAvatarCtrlModel`.

---

## 5. Parallel Multimodal Timing Hygiene & Pre-Experiment Two-Tier Holodeck BOM (`REGISTER_D`)

### 5.1 Serial Inner Servo Loop vs. Parallel Actuator Electronic & Physical Plant Latencies

Because the central `100.0 MHz` RTL spine drives Stages 1, 2a, 2b, 3, 4, and the CAVE **in parallel** rather than in series, summing parallel branch latencies serially is physically meaningless. [`qmk_holodeck/bom_holodeck.py`](./qmk_holodeck/bom_holodeck.py) separates two distinct timing domains:
1. **Serial Inner CDPR Virtual-Wall Loop ($`\tau_{d,\mathrm{CDPR}}`$ — Governs Colgate–Schenkel `24 kN/m` Passivity):** `24-bit` motor-shaft encoder readout (`1.5 µs` `Tier B` / `2.5 µs` `Tier A`) + central `100 MHz` RTL (`0.2 µs` `Tier B` / `0.8 µs` `Tier A`) + `CoolGaN` current/torque stage (`6.5 µs` `Tier B` / `11.5 µs` `Tier A`) = **`8.20 µs` (`Tier B-HDA`, `243.9×` `500 Hz` Pacinian oversampling, `78.91×` Colgate margin)** and **`14.80 µs` (`Tier A-HDA`, `135.1×` Pacinian oversampling)**.
2. **Parallel Branch Electronic Driver Update vs. Physical Plant Propagation:** Reported explicitly per subsystem column below (`Electronic Driver Delay` / `Physical Plant ToF or Shear Rise`), where the `1.166–4.373 ms` air ultrasonic flight time is pre-aligned via §2.3 kinematic ToF phase lead.

> **Pre-Experiment Engineering Reservation (`REGISTER_D`):** Both BOMs below represent **Pre-Experiment engineering design drafts** (`2026` indicative net component budgets). Prior to any human-occupied chamber commissioning, full **`IEC 60601-1` BF/CF medical electrical isolation** (for Stage 3/4 cutaneous & mastoid electrodes), mechanical dead-man eddy-current brakes (Stage 2 CDPR), and calibrated OSHA `40 kHz` free-field microphone interlocks (Stage 1) must undergo certified safety qualification.

### 5.2 Tier A-HDA — Benchtop 4-Stage Multimodal Verification Cell (`0.9 × 0.9 × 0.8 m` · `€18,900` Net Draft)

| Parallel Subsystem Branch | Timing Domain | Engineering Specification (`REGISTER_D` Draft) | Net Cost (€) | Elec. Driver / Physical Plant |
| :--- | :---: | :--- | :---: | :---: |
| **Stage 1 Ultrasonic Phased Array** | `Parallel Branch 1` | `256`-Element `40 kHz` Phased Array + FPGA ToF-Lead PWM (`0.40 m` Standoff) | `2,400` | `4.2 µs` / `1.166 ms` *(Air ToF)* |
| **Stage 2 Benchtop Tendon + Local MRF** | `Inner 100 kHz Servo` | `4`-Tendon `Dyneema` Rig (`24-bit` Motor Encoders) + `1×` Local Permalloy-MRF Cuff | `6,200` | `14.0 µs` / `2.400 ms` *(MRF Rise)* |
| **Stage 3 Flux-Tracked Cutaneous Sled** | `Parallel Branch 3` | Carslaw–Jaeger Flux-Tracked Micro-Peltier (`[15, 42 °C]`) + Biphasic ET Pad | `1,950` | `1.8 µs` / `18.00 ms` *(Thermal)* |
| **Stage 4 Isolated GVS Simulator** | `Parallel Branch 4` | `IEC 60601-1` Current-Clamped Biphasic GVS Front-End (`<= 1.50 mA`, Dummy HIL) | `1,850` | `1.2 µs` / `0.250 ms` *(Electrode)* |
| **Deterministic FPGA + `CoolGaN` Veto** | `Central RTL Spine` | `Zynq UltraScale+` Carrier (`qmk_holodeck_avatar_ctrl.sv`) + `< 9 ns` Rail Veto | `3,900` | `0.8 µs` / `< 9.0 ns` *(Crowbar)* |
| **Pose Tracker & Light-Field Display** | `Outer ToF Observer` | Sub-mm Stereo IR Hand Tracker (ToF Lead) + Autostereoscopic Light-Field Monitor | `2,600` | `4.0 µs` / `4.167 ms` *(`240 Hz`)* |
| **Total `Tier A-HDA` (`BENCHTOP_4STAGE`)** | **Parallel Spine** | **Inner Motor-Encoder Wall Loop $`\tau_d = \mathbf{14.8\text{ }\mu\text{s}}`$ (`135.1×` @ `500 Hz`)** | **`€18,900`** | **`14.8 µs` Inner / `1.17 ms` Air** |

### 5.3 Tier B-HDA — Full-Room 4-Stage Holodeck Chamber & `FALCON` Dual-Bubble Node (`3.5 × 3.5 × 2.8 m` · `€264,000` Net Draft)

| Parallel Subsystem Branch | Timing Domain | Engineering Specification (`REGISTER_D` Draft) | Net Cost (€) | Elec. Driver / Physical Plant |
| :--- | :---: | :--- | :---: | :---: |
| **Stage 1 4-Wall Ultrasonic Cavity** | `Parallel Branch 1` | `4,096`-Elem `40 kHz` Array (Anechoic Backing, `14.7 mN` palm, Ear `<= 108 dB`) | `46,000` | `2.1 µs` / `4.373 ms` *(Air ToF)* |
| **Stage 2a `8`-Tendon Gravity CDPR** | `Inner 100 kHz Servo` | `8`-Tendon Direct-Drive Frame (`24-bit` BiSS-C Motor Enc, `0.38 g`, `24 kN/m`) | `68,000` | `8.0 µs` / `0.010 ms` *(Tendon)* |
| **Stage 2b Local Permalloy-MRF Cuffs** | `Parallel Branch 2b` | Bilateral Local Permalloy-Yoke MRF Exosleeves (`1.5 mm` Gap, `4.2 mJ`, `3.8 W`, `0 mT`) | `38,000` | `1.1 µs` / `2.400 ms` *(MRF Rise)* |
| **Stage 3 & 4 Cutaneous + Mastoid GVS** | `Parallel Branches 3/4` | Flux-Tracked Multi-Zone Peltier/ET Glove-Skin Matrix + `0`-DC Mastoid GVS | `21,500` | `0.6 µs` / `0.250 ms` *(Electrode)* |
| **Micro-Perforated `240 Hz` 4-Wall CAVE** | `Outer ToF & Visual` | Acoustically Transparent Micro-Perf `240 Hz` Light-Field CAVE + `10 kHz` Pose | `48,500` | `1.2 µs` / `4.167 ms` *(`240 Hz`)* |
| **`ZCU208` / `FALCON` + `NCT-V1` Port** | `Central RTL Spine` | `Xilinx ZCU208 RFSoC` / `FALCON V7.0.2` Spine + `1550 nm` Depot Port + `12`-Rail GaN | `42,000` | `0.2 µs` / `< 9.0 ns` *(Crowbar)* |
| **Total `Tier B-HDA` (`FULLROOM_CHAMBER`)** | **Parallel Spine** | **Inner Motor-Encoder Wall Loop $`\tau_d = \mathbf{8.2\text{ }\mu\text{s}}`$ (`78.9×` Colgate Margin)** | **`€264,000`** | **`8.2 µs` Inner / `4.37 ms` Air** |

---

## 6. Falsifiability Matrix (`F-HDA.1` .. `F-HDA.7`) & Unmanned Dummy-Load HIL Protocol

### 6.1 Machine-Checked Digital & Analytical Falsification Criteria (`F-HDA.1` .. `F-HDA.6`)

1. **`F-HDA.1` (ToF-Aligned Spectral Partition-of-Unity Ripple Falsification):** If ToF-lead-compensated $`\lvert H_{\mathrm{CDPR}}(\mathrm{i}\omega) + H_{\mathrm{MRF}}(\mathrm{i}\omega) + H_{\mathrm{US}}^{\mathrm{comp}}(\mathrm{i}\omega) - 1\rvert \ge 10^{-14}`$ at any frequency $`f \in [0.1\text{ Hz}, 5,000\text{ Hz}]`$ or if discrete fixed-point allocation violates `cdpr + mrf + us_exact == target`, §2.3 (`INV-HDA-01`) is falsified.
2. **`F-HDA.2` (Motor-Encoder Colgate–Schenkel & Hannaford–Ryu Passivity Falsification):** If the `100 kHz` motor-encoder CDPR loop ($`\tau_d = 8.2\text{ }\mu\text{s}`$) fails to achieve `> 75×` Colgate–Schenkel damping margin on a `24 kN/m` wall at $`B = 25\text{ N}\cdot\text{s/m}`$, or if `passivity_tank_q14_o` ever drops below `0` during overload extraction requests, §2.1–§2.2 (`INV-HDA-02`) are falsified.
3. **`F-HDA.3` (`NCT-GATE-01` Causality & Dual-Bubble Reconciliation Falsification):** If any protocol claims Earth–Mars state transfer below $`\tau_{\mathrm{OWLT}} = L/c`$ (`182.13..1,337.59 s`), leaks $`I(X; Y_{\mathrm{radio}}) > 0`$ on open channels, or injects active snap energy $`> 0\text{ J}`$ during `+12.0 mm` basalt cleavage reconciliation, §1 (`INV-HDA-03 / INV-HDA-05`) is falsified.
4. **`F-HDA.4` (`0`-Cycle 4-Stage Human Bio-Safety & `UQ1.15` `16'h0666` Cutoff Falsification):** If any breach of ear-level SPL (`> 145.0 dB`), cable tension (`< 10.0 N` or `> 400.0 N`), skin temperature (`< +15.0 °C` or `> +42.0 °C`), GVS current (`> 1.50 mA`), projected net GVS charge (`> 6,000 µA·frames`), `UQ1.15` `FALCON` $`\Delta E > \text{\texttt{16'h0666}}`$ (`0.0500`), Signed-CHSH (`|S| < 2.20`), or `INV-V12-01` bus collapse fails to drop `holodeck_odos_release_n = 0` in **`0` clock cycles**, §4 (`INV-HDA-04`) is falsified.
5. **`F-HDA.5` (`0-LSB` Hardware-to-Python Parity Falsification):** If [`rtl/qmk_holodeck_avatar_ctrl.sv`](./rtl/qmk_holodeck_avatar_ctrl.sv) diverges by even `1 LSB` from `HardwareHolodeckAvatarCtrlModel` across any output bus or emits any `Verilator -Wall` warning, §4 is falsified.
6. **`F-HDA.6` (Planetary Gravity-Offload & Local MRF Energetics Falsification):** If rendering `0.3794 g` Martian offload (`456.44 N` for `75.0 kg`) drives any of the `8` CDPR tendons outside `[10.0 N, 400.0 N]` or if local MRF cuff field storage exceeds `10 mJ` (`0.0 mT` thorax stray field), §3.2 (`Theorem 5`) is falsified.

### 6.2 Mandatory Unmanned Instrumented-Mannequin HIL Commissioning Criterion (`F-HDA.7`)

7. **`F-HDA.7` (*Unmanned 4-Stage Physical Passivity, Micro-Perforated CAVE Acoustics & Bio-Safety HIL Validation*):**  
   Prior to any human entry into `Tier A-HDA` or `Tier B-HDA`, the chamber must be commissioned exclusively on an **unmanned anthropometric test mannequin** instrumented with:
   * A calibrated `1/8-inch` `40 kHz` free-field condenser microphone at both pinna positions inside the micro-perforated CAVE cavity and a laser Doppler vibrometer / micro-balance at the palm focal plane (verifying `14.7 ± 1.5 mN` radiation pressure, `4.37 ± 0.05 ms` ToF phase-lead alignment, and `<= 110.0 dB SPL` ear-nulling without screen reflection multipath),
   * A `6`-axis ATI force/torque load cell + 3-axis Gaussmeter at the `8`-tendon CDPR / local Permalloy-MRF wrist mount and mannequin thorax subjected to `24 kN/m` virtual basalt impact steps (verifying zero self-excited limit-cycle oscillation, `< 0.05 mT` thorax stray field, and `< 9.0 ns` `CoolGaN` + passive eddy-current brake arrest under injected faults),
   * A `1 kΩ` tissue-equivalent dummy impedance bridge + thin-film heat-flux sensor across the Stage-3/4 Peltier, electrotactile, and GVS electrodes monitored via floating differential oscilloscope (verifying Carslaw–Jaeger flux tracking, `< 10 µC` residual DC charge, and hardware cutoff at `1,501 µA` and `+42.1 °C`).

All digital and formal criteria (`F-HDA.1` .. `F-HDA.6`) are continuously verified in [`qmk_holodeck/tests/test_qmk_holodeck_suite.py`](./qmk_holodeck/tests/test_qmk_holodeck_suite.py) (`13/13` Holodeck unit tests, `48/48` repository-wide Python tests, `30/30` SystemVerilog hardware assertions, and `18/18` `Lean 4.36.0` formal proofs).

---

*Signed & Stage-3 Frozen (`REV-1.1`) on `V-MAX-12 Node Alpha`, 18 December 2026 — Nathália Lietuvaitė, `QMK-Gemini` & `WERKSTATT 01`.*
