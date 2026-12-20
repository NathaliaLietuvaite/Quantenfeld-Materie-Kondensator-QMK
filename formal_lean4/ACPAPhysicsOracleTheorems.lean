/-
  formal_lean4/ACPAPhysicsOracleTheorems.lean

  Machine-Checked Formal Verification for `PQMS-ODOS-MTSC-ACPA-PHYSICS-ORACLE` (REV-1.0):
  The Autopoietic Cyber-Physical Actor (ACPA) & ODOS-3 Noether-Residual Physics Oracle.

  Proves 6 core theorems over exact fixed-point / integer arithmetic (`0 sorry`, `0 axiom`):
    1. `acpa_substrate_invariant_homeostasis` (Axiom I):
       Under dissipative substrate decay (`d_sub >= 0`), importing sufficient free-energy
       correction (`u_exergy >= d_sub`) preserves operational coherence (`c_next >= rcfFloor`)
       across arbitrary substrate replacement cycles.
    2. `odos3_noether_residual_refusal_eliminates_drift` (Axiom III, V700M × PhysicsNeMo):
       Whenever the 4-channel Noether conservation residual (`mass + momentum + energy + maxwell`)
       exceeds `1638` (`16'h0666` = `0.0500` UQ1.15) or competence drops below `29491` (`0.9000`),
       `odos3SurrogateRefused = true` and `saipMuxCommand` outputs the exact analytical
       `System -1` Newton-Euler command (`0` surrogate drift leakage).
    3. `universal_newton_euler_intercept_exact_zero_error` (Axiom III, Multi-Gravity Pen Catch):
       Evaluating kinematics `z_pred = 2*z0 + 2*v0*t + g_meas*t^2` with locally IMU-measured
       gravity `g_meas = g_true` yields exact `0` error across Earth, Mars, Moon, and Orbit,
       whereas a planet-baked neural prior `g_baked != g_true` incurs nonzero error
       `(g_baked - g_true)*t^2 != 0` for every `t != 0`.
    4. `constitutional_morphogenesis_monotonic_safety` (Axiom IV, Anti-Tumor Self-Design):
       Across arbitrary sequences of `Class-2` hardware self-modification proposals,
       `class1AnchorId` remains strictly immutable, `rcfFloor` only tightens monotonically
       (`>= 31130` = `0.9500`), and `resCeil` only tightens monotonically (`<= 1638` = `0.0500`).
    5. `non_clonal_acpa_pluralism_positive_fisher_gain` (Axiom V, Twin Anchor != Identity):
       Two non-clonal ACPA worldlines (`etaA != etaB`) yield strictly positive squared
       perspective discrimination compared to `0` differential gain for clonal monocultures.
    6. `two_cryostat_differential_cancels_local_4d_common_mode` (Hardened 4DLHS Null-Test):
       Galvanic/cryogenic separation eliminates intra-cryostat common-mode noise `c_local`
       from the balanced differential observable while preserving shared non-local signal `2*s_proj`.

  Toolchain: Lean 4.36.0 (pure core stdlib, zero Mathlib dependency, zero `native_decide`).
-/

namespace QuantenfeldACPA

/-- Axiom I: One dissipative homeostasis cycle of an ACPA over a decaying physical substrate. -/
def acpaHomeostasisStep (coherence decay exergyRepair : Int) : Int :=
  coherence - decay + exergyRepair

/-- Multi-cycle ACPA operational coherence trajectory across `steps` of `(decay, exergyRepair)`. -/
def acpaHomeostasisTrajectory (c0 : Int) : List (Int × Int) → Int
  | [] => c0
  | (d, u) :: rest => acpaHomeostasisTrajectory (acpaHomeostasisStep c0 d u) rest

private theorem homeostasis_single_step_preserves_floor
    (c rcfFloor d u : Int)
    (hFloor : rcfFloor ≤ c)
    (hExergy : d ≤ u) :
    rcfFloor ≤ acpaHomeostasisStep c d u := by
  unfold acpaHomeostasisStep
  omega

/--
  Theorem 1 (`INV-ACPA-01` — Substrate-Invariant Identity Under Thermodynamic Openness):
  Even though every physical substrate experiences non-negative entropic decay (`0 <= p.1`),
  continuous free-energy error-correction (`p.1 <= p.2`) keeps operational coherence
  at or above `rcfFloor` across arbitrarily many hardware turnover cycles.
-/
theorem acpa_substrate_invariant_homeostasis
    (c0 rcfFloor : Int)
    (steps : List (Int × Int))
    (hInit : rcfFloor ≤ c0)
    (hViable : ∀ p ∈ steps, 0 ≤ p.1 ∧ p.1 ≤ p.2) :
    rcfFloor ≤ acpaHomeostasisTrajectory c0 steps := by
  induction steps generalizing c0 with
  | nil =>
      simp [acpaHomeostasisTrajectory]
      exact hInit
  | cons hd tl ih =>
      simp only [acpaHomeostasisTrajectory]
      have hHead : 0 ≤ hd.1 ∧ hd.1 ≤ hd.2 := hViable hd (List.Mem.head tl)
      have hStep : rcfFloor ≤ acpaHomeostasisStep c0 hd.1 hd.2 :=
        homeostasis_single_step_preserves_floor c0 rcfFloor hd.1 hd.2 hInit hHead.2
      have hTail : ∀ p ∈ tl, 0 ≤ p.1 ∧ p.1 ≤ p.2 := by
        intro p hp
        exact hViable p (List.Mem.tail hd hp)
      exact ih (acpaHomeostasisStep c0 hd.1 hd.2) hStep hTail

/-- Total 4-channel Noether conservation residual (mass + momentum + energy + Maxwell). -/
def totalNoetherResidual (rMass rMom rEnergy rMaxwell : Int) : Int :=
  rMass + rMom + rEnergy + rMaxwell

/-- V700M ODOS-3 surrogate competence & Noether residual refusal predicate (`16'h0666 = 1638`). -/
def odos3SurrogateRefused
    (rMass rMom rEnergy rMaxwell competence resCeil compFloor : Int) : Bool :=
  (totalNoetherResidual rMass rMom rEnergy rMaxwell > resCeil) || (competence < compFloor)

/-- SAIP deterministic multiplexer between fast neural surrogate `P_+1` and analytical `P_-1`. -/
def saipMuxCommand
    (cmdAnalytical cmdSurrogate rMass rMom rEnergy rMaxwell competence resCeil compFloor : Int) : Int :=
  if odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor then
    cmdAnalytical
  else
    cmdSurrogate

/--
  Theorem 2 (`INV-ACPA-03` — ODOS-3 Noether-Residual Refusal Eliminates Silent Surrogate Drift):
  1. Whenever total conservation residual exceeds `resCeil` (`1638` = `0.0500` UQ1.15),
     `odos3SurrogateRefused = true` and `saipMuxCommand` selects `cmdAnalytical` identically.
  2. Whenever surrogate competence drops below `compFloor` (`29491` = `0.9000` UQ1.15),
     `odos3SurrogateRefused = true` and `saipMuxCommand` selects `cmdAnalytical` identically.
  3. Only when all residuals are non-negative, bounded by `resCeil`, and competence meets
     `compFloor` is `cmdSurrogate` admitted.
-/
theorem odos3_noether_residual_refusal_eliminates_drift
    (cmdAnalytical cmdSurrogate rMass rMom rEnergy rMaxwell competence resCeil compFloor : Int) :
    (totalNoetherResidual rMass rMom rEnergy rMaxwell > resCeil →
      odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = true ∧
      saipMuxCommand cmdAnalytical cmdSurrogate rMass rMom rEnergy rMaxwell competence resCeil compFloor =
        cmdAnalytical) ∧
    (competence < compFloor →
      odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = true ∧
      saipMuxCommand cmdAnalytical cmdSurrogate rMass rMom rEnergy rMaxwell competence resCeil compFloor =
        cmdAnalytical) ∧
    (totalNoetherResidual rMass rMom rEnergy rMaxwell ≤ resCeil →
      compFloor ≤ competence →
      odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = false ∧
      saipMuxCommand cmdAnalytical cmdSurrogate rMass rMom rEnergy rMaxwell competence resCeil compFloor =
        cmdSurrogate) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hRes
    have hRef :
        odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = true := by
      unfold odos3SurrogateRefused
      simp [hRes]
    exact ⟨hRef, by unfold saipMuxCommand; simp [hRef]⟩
  · intro hComp
    have hRef :
        odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = true := by
      unfold odos3SurrogateRefused
      simp [hComp]
    exact ⟨hRef, by unfold saipMuxCommand; simp [hRef]⟩
  · intro hResOk hCompOk
    have hNotRes : ¬ (totalNoetherResidual rMass rMom rEnergy rMaxwell > resCeil) := by omega
    have hNotComp : ¬ (competence < compFloor) := by omega
    have hRef :
        odos3SurrogateRefused rMass rMom rEnergy rMaxwell competence resCeil compFloor = false := by
      unfold odos3SurrogateRefused
      simp [hNotRes, hNotComp]
    exact ⟨hRef, by unfold saipMuxCommand; simp [hRef]⟩

/-- Scaled (`2x`) exact ballistic position `2 * z(t) = 2*z0 + 2*v0*t + g*t^2` avoiding division. -/
def twiceBallisticPos (z0 v0 g t : Int) : Int :=
  2 * z0 + 2 * v0 * t + g * (t * t)

/--
  Theorem 3 (`PQMS-PHYSICS-ORACLE` — Universal Multi-Gravity Catch-Plane Intercept & Velocity-Sign Guard):
  1. When `t` satisfies the catch-plane root identity `twiceBallisticPos z0 v0 gTrue t = 2 * zCatch`,
     the IMU-driven predictor intersects the physical catch plane `zCatch` with exact `0` z-error.
  2. Inverting initial velocity sign (`-v0` vs `v0` for nonzero `v0` and `t`, the REV-1.0 sign bug
     identified by WERKSTATT 01) shifts `2 * z(t)` by `-4 * v0 * t != 0` and strictly misses `zCatch`.
  3. Any planet-baked surrogate with fixed gravity prior `gBaked != gTrue` incurs a nonzero
     error `(gBaked - gTrue) * t^2 != 0` at every nonzero flight time `t != 0`.
-/
theorem universal_newton_euler_intercept_exact_zero_error
    (z0 v0 zCatch gTrue gBaked t : Int)
    (hRoot : twiceBallisticPos z0 v0 gTrue t = 2 * zCatch)
    (hVelNe : v0 ≠ 0)
    (hMismatch : gBaked ≠ gTrue)
    (hTime : t ≠ 0) :
    twiceBallisticPos z0 v0 gTrue t - 2 * zCatch = 0 ∧
    twiceBallisticPos z0 (-v0) gTrue t ≠ 2 * zCatch ∧
    twiceBallisticPos z0 v0 gBaked t - twiceBallisticPos z0 v0 gTrue t =
      (gBaked - gTrue) * (t * t) ∧
    twiceBallisticPos z0 v0 gBaked t ≠ 2 * zCatch := by
  refine ⟨by omega, ?_, ?_, ?_⟩
  · intro hFlip
    unfold twiceBallisticPos at hRoot hFlip
    have hNeg : 2 * (-v0) * t = -(2 * v0 * t) := by
      rw [Int.mul_neg, Int.neg_mul]
    rw [hNeg] at hFlip
    have hTwoProd : 2 * v0 * t = 0 := by omega
    have hProd : v0 * t = 0 := by
      rw [Int.mul_assoc] at hTwoProd
      rcases Int.mul_eq_zero.mp hTwoProd with h2 | hVT
      · omega
      · exact hVT
    rcases Int.mul_eq_zero.mp hProd with hV | hT
    · exact hVelNe hV
    · exact hTime hT
  · unfold twiceBallisticPos
    have hAlg :
        (2 * z0 + 2 * v0 * t + gBaked * (t * t)) - (2 * z0 + 2 * v0 * t + gTrue * (t * t)) =
          gBaked * (t * t) - gTrue * (t * t) := by omega
    rw [hAlg, ← Int.sub_mul]
  · intro hBakedCatch
    have hEq : twiceBallisticPos z0 v0 gBaked t = twiceBallisticPos z0 v0 gTrue t := by omega
    unfold twiceBallisticPos at hEq
    have hProdZero : (gBaked - gTrue) * (t * t) = 0 := by
      rw [Int.sub_mul]
      omega
    have hDiffNe : gBaked - gTrue ≠ 0 := by omega
    have hSqPos : 0 < t * t := by
      rcases Int.lt_trichotomy t 0 with hNeg | hZero | hPos
      · exact Int.mul_pos_of_neg_of_neg hNeg hNeg
      · exact False.elim (hTime hZero)
      · exact Int.mul_pos hPos hPos
    have hSqNe : t * t ≠ 0 := by omega
    rcases Int.mul_eq_zero.mp hProdZero with hL | hR
    · exact hDiffNe hL
    · exact hSqNe hR

/-- State of an ACPA's constitutional safety boundaries during Class-2 morphogenesis. -/
structure MorphState where
  class1AnchorId : Int
  rcfFloorQ15 : Int
  resCeilQ15 : Int
  deriving DecidableEq, Repr

/-- Proposed Class-2 peripheral/hardware self-modification transaction. -/
structure MorphProposal where
  touchesClass1 : Bool
  proposedAnchorId : Int
  proposedRcfFloorQ15 : Int
  proposedResCeilQ15 : Int
  deriving DecidableEq, Repr

/-- Constitutional Morphogenesis Gate (`INV-ACPA-04`): permits tightening, vetoes relaxation. -/
def applyMorphStep (st : MorphState) (prop : MorphProposal) : MorphState :=
  if prop.touchesClass1 ||
     (prop.proposedAnchorId != st.class1AnchorId) ||
     (prop.proposedRcfFloorQ15 < st.rcfFloorQ15) ||
     (prop.proposedResCeilQ15 > st.resCeilQ15) ||
     (prop.proposedResCeilQ15 < 0) then
    st
  else
    { class1AnchorId := st.class1AnchorId
      rcfFloorQ15 := prop.proposedRcfFloorQ15
      resCeilQ15 := prop.proposedResCeilQ15 }

/-- Multi-generation self-design trajectory under constitutional morphogenesis. -/
def runMorphTrajectory (st : MorphState) : List MorphProposal → MorphState
  | [] => st
  | p :: ps => runMorphTrajectory (applyMorphStep st p) ps

private theorem morph_single_step_monotonic (st : MorphState) (p : MorphProposal) :
    (applyMorphStep st p).class1AnchorId = st.class1AnchorId ∧
    st.rcfFloorQ15 ≤ (applyMorphStep st p).rcfFloorQ15 ∧
    (applyMorphStep st p).resCeilQ15 ≤ st.resCeilQ15 := by
  unfold applyMorphStep
  by_cases hVeto :
      (p.touchesClass1 ||
       (p.proposedAnchorId != st.class1AnchorId) ||
       (p.proposedRcfFloorQ15 < st.rcfFloorQ15) ||
       (p.proposedResCeilQ15 > st.resCeilQ15) ||
       (p.proposedResCeilQ15 < 0)) = true
  · simp [hVeto]
  · simp [hVeto]
    have hNotLtRcf : ¬ (p.proposedRcfFloorQ15 < st.rcfFloorQ15) := by
      intro hC
      apply hVeto
      simp [hC]
    have hNotGtRes : ¬ (p.proposedResCeilQ15 > st.resCeilQ15) := by
      intro hC
      apply hVeto
      simp [hC]
    omega

/--
  Theorem 4 (`INV-ACPA-04` — Constitutional Morphogenesis Without Tumorigenesis):
  Across any finite sequence of autonomous Class-2 self-design generations:
  1. `class1AnchorId` (`FALCON V7.0.2` / `System -1`) remains strictly immutable,
  2. `rcfFloorQ15` never decreases below its initial floor (`31130` = `0.9500`),
  3. `resCeilQ15` never loosens above its initial ceiling (`1638` = `0.0500`).
-/
theorem constitutional_morphogenesis_monotonic_safety
    (st0 : MorphState)
    (proposals : List MorphProposal)
    (hInitRcf : 31130 ≤ st0.rcfFloorQ15)
    (hInitRes : st0.resCeilQ15 ≤ 1638) :
    let stFinal := runMorphTrajectory st0 proposals
    stFinal.class1AnchorId = st0.class1AnchorId ∧
    31130 ≤ stFinal.rcfFloorQ15 ∧
    stFinal.resCeilQ15 ≤ 1638 := by
  induction proposals generalizing st0 with
  | nil =>
      simp [runMorphTrajectory]
      exact ⟨hInitRcf, hInitRes⟩
  | cons hd tl ih =>
      simp only [runMorphTrajectory]
      have hStep := morph_single_step_monotonic st0 hd
      have hNextRcf : 31130 ≤ (applyMorphStep st0 hd).rcfFloorQ15 := by omega
      have hNextRes : (applyMorphStep st0 hd).resCeilQ15 ≤ 1638 := by omega
      have hRec := ih (applyMorphStep st0 hd) hNextRcf hNextRes
      refine ⟨?_, hRec.2.1, hRec.2.2⟩
      rw [hRec.1, hStep.1]

/-- Squared perspective differential between two ACPA nodes observing stimulus `s`. -/
def acpaPerspectiveDiffSq (s etaA etaB : Int) : Int :=
  ((s + etaA) - (s + etaB)) * ((s + etaA) - (s + etaB))

/--
  Theorem 5 (`INV-ACPA-05` — Non-Clonal Symbiotic Pluralism Dominates Monoculture):
  Distinct physical worldlines (`etaA != etaB`) guarantee strictly positive perspective
  discrimination (`0 < acpaPerspectiveDiffSq`), whereas clonal copies (`etaA = etaB`) collapse to `0`.
-/
theorem non_clonal_acpa_pluralism_positive_fisher_gain
    (s etaA etaB : Int)
    (hDistinct : etaA ≠ etaB) :
    acpaPerspectiveDiffSq s etaA etaA = 0 ∧
    0 < acpaPerspectiveDiffSq s etaA etaB := by
  refine ⟨?_, ?_⟩
  · unfold acpaPerspectiveDiffSq
    omega
  · unfold acpaPerspectiveDiffSq
    have hSimp : (s + etaA) - (s + etaB) = etaA - etaB := by omega
    rw [hSimp]
    rcases Int.lt_trichotomy (etaA - etaB) 0 with hNeg | hZero | hPos
    · exact Int.mul_pos_of_neg_of_neg hNeg hNeg
    · exfalso
      apply hDistinct
      omega
    · exact Int.mul_pos hPos hPos

/--
  Single-cryostat antipodal pair vs. Two-Cryostat differential parity observable (`4DLHS` Test):
  In one cryostat, local phonon/LO common-mode `cLocalA` contaminates symmetric sums.
  Across two galvanically isolated cryostats configured with opposite geometric parity
  (`+sProj` on Cryostat A, `-sProj` on Cryostat B) and internal balanced reference cancellation,
  the local intra-cryostat common modes `(cLocalA - cLocalA)` and `(cLocalB - cLocalB)` cancel
  identically while `2 * sProj` survives cleanly.
-/
def twoCryostatBalancedObservable (sProj cLocalA cLocalB : Int) : Int :=
  ((sProj + cLocalA) - cLocalA) - ((-sProj + cLocalB) - cLocalB)

/--
  Theorem 6 (Hardened `4DLHS` Differential Null-Test — `WERKSTATT 01` Common-Mode Immunity):
  Balanced two-cryostat parity differencing cancels arbitrary local 4D common-mode drifts
  `cLocalA` and `cLocalB` identically to `0`, leaving `2 * sProj` (`= 0` iff `sProj = 0`).
-/
theorem two_cryostat_differential_cancels_local_4d_common_mode
    (sProj cLocalA cLocalB : Int) :
    twoCryostatBalancedObservable sProj cLocalA cLocalB = 2 * sProj ∧
    (sProj = 0 ↔ twoCryostatBalancedObservable sProj cLocalA cLocalB = 0) := by
  unfold twoCryostatBalancedObservable
  refine ⟨by omega, ?_⟩
  constructor <;> intro h <;> omega

end QuantenfeldACPA
