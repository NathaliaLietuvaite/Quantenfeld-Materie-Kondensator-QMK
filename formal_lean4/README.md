# QMK & V-MAX-12 Formal Verification Suite (`formal_lean4/`)

Machine-checked **`Lean 4.36.0`** proofs (**`24 / 24` theorems, `0 sorry`, `0 axiom`, `0 native_decide`**) verifying the algebraic, thermodynamic, metrological, multi-rate passivity, relativistic Dual-Bubble causality, `IEC 61800-5-2` `ROBOT-GATE-01` humanoid supervision, and hardware bio-safety invariants of **`QMK-RVC-V11`**, **`QMK-RVC-V12`**, **`QMK-HOLODECK-AVATAR`**, and **`PQMS-ODOS-MTSC-V-MAX-12-ROBOT`**.

## 1. `VMax12RobotTheorems.lean` (`6 / 6` Theorems — `System -1` `ROBOT-GATE-01` Humanoid Hardware Supervisor, `REV-1.1`)

1. **`hannaford_ryu_robot_tank_nonnegative` (`INV-RBT-01`):** Inductive multi-step proof that discrete joint-group `TDPO/TDPC` energy-tank clamping keeps $`E_{\mathrm{tank}}[n] \ge 0`$ across arbitrary action trajectories whenever $`E_0 \ge 0`$ and $`\Delta E_{\mathrm{diss}} \ge 0`$.
2. **`stance_aware_capsule_clearance_projection` (`INV-RBT-02`):** Symmetric stance-leg-aware fixed-point shank/ankle capsule projection (`stanceRight = false` or `true`) gated by sagittal overlap guarantees $`y_L^{\mathrm{safe}} - y_R^{\mathrm{safe}} \ge d_{\min} > 0`$ (`0` self-collisions), keeps the loaded stance foot `100 %` invariant, and acts transparently when sagittally separated.
3. **`robot_iec61800_sto_vs_ss1_split_soundness` (`INV-RBT-03`, `IEC 61800-5-2`):** `0`-cycle combinational split between `powerStoReleaseN` (`STO` `< 9.0 ns` `CoolGaN` crowbar on fatal hardware/thermal/integrity faults `Bit 0, 2, 4, 5`) and `policyBypassN` (`SS1/SS2` policy decoupling with **energized leg actuators** on `Bit 1` watchdog, `Bit 3` teleop CHSH drop, `Bit 6` gripper overload, and `Bit 7` sole slip) plus isolated `gripperPowerReleaseN`.
4. **`heartbeat_watchdog_monotonic_safe_idle`:** Missing `System 0/1/2` heartbeats strictly increment the watchdog counter to timeout and deterministically multiplex joint targets onto the balanced `qSafeIdle` stance with energized leg power.
5. **`sole_slip_debounce_rejects_heel_transient` (`INV-RBT-04`):** `7`-sample (`3.5 ms` @ `2.0 kHz`) sole-slip persistence filter rides through `1–2 ms` heel-strike micro-impact transients ($`< 7`$ samples) without false `Safe-Crouch` trips while asserting `Safe-Crouch` immediately upon sustained slip ($`\ge 7`$ samples).
6. **`local_tactile_loop_dominates_50hz_mlp_passivity`:** Local `1–10 kHz` `System -1` tactile impedance control ($`T_{\mathrm{fast}} < T_{\mathrm{slow}}`$) strictly enlarges the Colgate-Schenkel passivity margin and stabilizes rigid contact stiffnesses that actively destabilize a `50 Hz` MLP loop.

## 2. `QMKHolodeckAvatarTheorems.lean` (`7 / 7` Theorems — 4-Stage Holodeck Passivity, Dual-Bubble MMT & `ODOS` Bio-Safety)

1. **`dual_bubble_owlt_causality_and_depot_savings` (`NCT-GATE-01`):** Pre-distributed entanglement depots eliminate the $`2 L/c`$ two-way heralding setup ($`3 L/c \to 1 L/c`$, saving $`2 \cdot \mathrm{owlt}`$) while strictly respecting positive relativistic one-way light-time causality ($`0 < \mathrm{owlt}`$).
2. **`colgate_schenkel_sampled_data_passivity_bound`:** Reducing discrete control loop delay ($`T_{\mathrm{fast}} < T_{\mathrm{slow}}`$) strictly enlarges the Colgate-Schenkel virtual-wall physical damping margin $`2 B - K T > 0`$ for every contact stiffness $`K > 0`$.
3. **`hannaford_ryu_passivity_tank_nonnegative` (`INV-HDA-02`):** Discrete Time-Domain Passivity Controller (`TDPC`) energy-tank clamping guarantees non-negative work extraction bounded by $`E_{\mathrm{tank}} + \Delta E_{\mathrm{diss}}`$ and preserves $`E_{\mathrm{next}} \ge 0`$.
4. **`four_stage_spectral_partition_of_unity` (`INV-HDA-01`):** Complementary force allocation across Stage-2 Cable-Rig, Stage-2b Local MRF, and Stage-1 Ultrasonic/Cutaneous sums identically to target wrench $`F_{\mathrm{target}}`$ with zero ripple.
5. **`mars_gravity_offload_positive_cable_tensions`:** Planetary gravity offload $`\Delta F_z = m (g_{\oplus} - g_{\mathrm{target}})`$ satisfies $`0 < \Delta F_z < m g_{\oplus}`$ for $`0 < g_{\mathrm{target}} < g_{\oplus}`$ and maintains slack-free tendon tension $`t_{\min} \le t_i`$.
6. **`worldline_parallax_slew_reconciliation_lyapunov` (`INV-HDA-03`):** Bounded slew-rate reconciliation of Earth-Mars Dual-Bubble parallax divergence strictly reduces Lyapunov magnitude $`\lvert e' \rvert < \lvert e \rvert`$ without sign overshoot.
7. **`holodeck_four_stage_odos_human_safety_fail_closed` (`INV-HDA-04 / INV-HDA-05`):** `0`-cycle combinational human bio-safety & causality interlock drops `holodeckOdosReleaseN = false` upon any Stage 1..4 breach.

## 3. `QMKV12Theorems.lean` (`6 / 6` Theorems — Multi-Twin Intercom & Perspective Transduction)

1. **`twin_non_identity_positive_divergence` (`INV-V12-01`):** Distinct local bath / worldline offsets ($`\eta_1 \neq \eta_2`$) guarantee strictly positive squared perspective divergence $`((s+\eta_1)-(s+\eta_2))^2 > 0`$.
2. **`complementary_projectors_full_tomography`:** Non-identical idempotent projections intersect to zero blind spot ($`\ker \hat{P}_A \cap \ker \hat{P}_B = \{(0,0)\}`$).
3. **`heisenberg_qfi_dominates_sql_and_clones`:** For all $`N \ge 2`$, ideal Heisenberg QFI scaling $`N^2`$ strictly dominates classical SQL scaling $`N`$, which strictly dominates clone echo-chambers $`1`$.
4. **`renormalization_preserves_hard_veto` (`INV-V12-02`):** Veto-monotonic coarse-graining across $`k`$ bounded simplification levels never converts `HARD_VETO` into `PASS`.
5. **`self_only_bounded_compensation`:** Receiver-side phase compensation clamped to $`[-C_{\max}, +C_{\max}]`$ stays strictly bounded and leaves peer twin states untouched.
6. **`intercom_odos_and_clone_fault_fail_closed`:** `0`-cycle combinational cutoff drops immediately on reset, PLL unlock, RCF underflow, Delta-E breach, or `identityCollapseFault`.

## 4. `QMKV11Theorems.lean` (`5 / 5` Theorems — Single-Dimer QND & Thermodynamic Bounds)

1. **`projection_strips_noise_preserves_signal`:** Idempotent projection ($`\hat{P}^2 = \hat{P}`$) strips orthogonal noise with zero signal distortion.
2. **`qnd_commutator_exact_zero` & `naive_site_measurement_noncommuting`:** Exact commutation $`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$ vs. non-QND backaction $`[\hat{H}_0, \hat{O}_{\mathrm{site}}] \neq 0`$.
3. **`szilard_closed_cycle_second_law` (`INV-TH-02`):** $`W_{\mathrm{extract}} - W_{\mathrm{reset}} \le 0`$ in closed isothermal memory loops.
4. **`antipodal_recoil_and_dac_complement`:** Exact $`\vec{k} + (-\vec{k}) = \vec{0}`$ and $`\phi + (65535 - \phi) = 65535`$.
5. **`odos_cutoff_fail_closed`:** `0`-cycle combinational ODOS safety cutoff.

## Verification Commands (`REGISTER_M`)

```bash
cd formal_lean4 && lean QMKV11Theorems.lean && lean QMKV12Theorems.lean && lean QMKHolodeckAvatarTheorems.lean && lean VMax12RobotTheorems.lean
```
