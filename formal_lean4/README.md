# QMK Formal Verification Suite (`formal_lean4/`)

Machine-checked **`Lean 4.36.0`** proofs (**`11 / 11` theorems, `0 sorry`, `0 axiom`, `0 native_decide`**) verifying the algebraic, thermodynamic, metrological, and hardware-safety invariants of **`QMK-RVC-V11`** and **`QMK-RVC-V12`**.

## 1. `QMKV12Theorems.lean` (`6 / 6` Theorems — Multi-Twin Intercom & Perspective Transduction)

1. **`twin_non_identity_positive_divergence` (`INV-V12-01`):** Distinct local bath / worldline offsets ($`\eta_1 \neq \eta_2`$) guarantee strictly positive squared perspective divergence $`((s+\eta_1)-(s+\eta_2))^2 > 0`$.
2. **`complementary_projectors_full_tomography`:** Non-identical idempotent projections intersect to zero blind spot ($`\ker \hat{P}_A \cap \ker \hat{P}_B = \{(0,0)\}`$) and reconstruct the full state vector via Intercom, whereas identical clones remain blind on $`\ker \hat{P}_A`$.
3. **`heisenberg_qfi_dominates_sql_and_clones`:** For all $`N \ge 2`$, ideal Heisenberg QFI scaling $`N^2`$ strictly dominates classical SQL scaling $`N`$, which strictly dominates clone echo-chambers $`1`$.
4. **`renormalization_preserves_hard_veto` (`INV-V12-02`):** Veto-monotonic coarse-graining across $`k`$ bounded simplification levels (*"Lean-4 down to Sendung mit der Maus"*) never converts `HARD_VETO` into `PASS`.
5. **`self_only_bounded_compensation`:** Receiver-side phase compensation clamped to $`[-C_{\max}, +C_{\max}]`$ stays strictly bounded and leaves peer twin states untouched.
6. **`intercom_odos_and_clone_fault_fail_closed`:** `0`-cycle combinational cutoff drops immediately on reset, PLL unlock, RCF underflow, Delta-E breach, or `identityCollapseFault` (`D == 0` shorted/cloned bus).

## 2. `QMKV11Theorems.lean` (`5 / 5` Theorems — Single-Dimer QND & Thermodynamic Bounds)

1. **`projection_strips_noise_preserves_signal`:** Idempotent projection ($`\hat{P}^2 = \hat{P}`$) strips orthogonal noise with zero signal distortion.
2. **`qnd_commutator_exact_zero` & `naive_site_measurement_noncommuting`:** Exact commutation $`[\hat{H}_0, \hat{O}_{\mathrm{QND}}] = 0`$ vs. non-QND backaction $`[\hat{H}_0, \hat{O}_{\mathrm{site}}] \neq 0`$.
3. **`szilard_closed_cycle_second_law` (`INV-TH-02`):** $`W_{\mathrm{extract}} - W_{\mathrm{reset}} \le 0`$ in closed isothermal memory loops.
4. **`antipodal_recoil_and_dac_complement`:** Exact $`\vec{k} + (-\vec{k}) = \vec{0}`$ and $`\phi + (65535 - \phi) = 65535`$.
5. **`odos_cutoff_fail_closed`:** `0`-cycle combinational ODOS safety cutoff.

## Verification Commands (`REGISTER_M`)

```bash
cd formal_lean4 && lean QMKV11Theorems.lean && lean QMKV12Theorems.lean
```
