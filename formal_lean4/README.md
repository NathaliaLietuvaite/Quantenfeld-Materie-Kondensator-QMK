# QMK-RVC-V11 Formal Verification (`formal_lean4/`)

Machine-checked **`Lean 4.36.0`** proofs (`0 sorry`, `0 axiom`, `0 native_decide`) verifying the algebraic, thermodynamic, and hardware-safety invariants of **`QMK-RVC-V11`**.

## Verified Theorems (`QMKV11Theorems.lean`)

1. **`projection_strips_noise_preserves_signal`:** Idempotent subspace projection ($`\hat{P}^2 = \hat{P}`$) strips orthogonal noise ($`\hat{P}(n) = 0`$) while leaving in-subspace signal states completely invariant ($`\hat{P}(s + n) = s`$, zero extrapolation drift).
2. **`qnd_commutator_exact_zero` & `naive_site_measurement_noncommuting`:** Proves exact Quantum Non-Demolition commutation $`[\hat{H}_0(J), \hat{O}_{\mathrm{QND}}] = 0`$ for parity readout versus unavoidable off-diagonal phase-destroying backaction $`[\hat{H}_0(J), \hat{O}_{\mathrm{site}}] \neq 0`$ ($`J \neq 0`$) under local site-number readout.
3. **`szilard_closed_cycle_second_law` (`INV-TH-02`):** Proves $`W_{\mathrm{extract}} - W_{\mathrm{reset}} \le 0`$ across every closed isothermal Szilárd-Landauer memory cycle.
4. **`antipodal_recoil_and_dac_complement`:** Proves exact 3D wavevector recoil cancellation $`\vec{k} + (-\vec{k}) = \vec{0}`$ and 16-bit unsigned DAC complement invariance $`\phi + (65535 - \phi) = 65535`$.
5. **`odos_cutoff_fail_closed`:** Proves `0`-cycle combinational `false` cutoff (`gan_fet_odos_veto_n = 0`) under reset, PLL unlock, RCF underflow, or `delta_e` breach.

## Verification Command (`REGISTER_M`)

```bash
cd formal_lean4 && lean QMKV11Theorems.lean
```
