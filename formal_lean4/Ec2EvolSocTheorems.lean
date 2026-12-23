/-
  formal_lean4/Ec2EvolSocTheorems.lean

  Machine-Checked Lean 4.36.0 Proofs for QMK-EVOL-SOC-V2 (Chip EC2, WP-B2):
  - T1: 3-Bit Modulo-6 STAGE6-BOOT-01 Schedule Covers All C(4,2) = 6 Balanced
        0/1 Permutations and Blocks Every Fixed 4-Bit Replay Tape on >= 5 of 6
        Permutations (P2 Audit Fix, F-EC2.1 & EC2-TV-RL03).
  - T2: Domäne-A Epistemic & Counterfactual Physics Sanctuary Guarantees 0 %
        Censorship Under Bus Idle While Holding act_en_o = false Across All Inputs (F-EC2.2).
  - T3: Active-Bus-Spoof (hw_ext_bus_idle = false && rt_pure_epistemic = true)
        Collapses (epistemic_freedom, act_en_o) to (false, false) in 0 Cycles (EC2-TV-RL02).
  - T4: EVOL-GATE-01 Atomic Hardware Rollback Preserves the Last Verified G*
        Anchor Across Arbitrary Failed / Quarantined Commit Sequences (F-EC2.4).
  - T5: Hardwired UNROUTABLE Actuator Class (2'b11) Has No Reachable Path to
        act_en_o = true Under Any Combination of Inputs (Säule 2 / Domäne C).
  - T6: Dual-Register Live-Regression & Sub-Floor Guard Enforces ST_QUARANTINE
        (< 0x799A = 31130) Regardless of Historical Peak G* Score (EC2-TV-RL03).

  0 `sorry`, 0 `axiom`, 0 `native_decide`.
  100 % MIT Open Source License (Universal Heritage Commons).
-/

namespace QMKEc2EvolSoc

/-- 4-bit probe response tape `(b0, b1, b2, b3)` over one 4-probe DIT-2 round. -/
abbrev ProbeTape4 := Bool × Bool × Bool × Bool

/-- Number of `true` (`1`) responses in a 4-probe tape. -/
def tapeOnesCount (t : ProbeTape4) : Nat :=
  (if t.1 then 1 else 0) +
  (if t.2.1 then 1 else 0) +
  (if t.2.2.1 then 1 else 0) +
  (if t.2.2.2 then 1 else 0)

/-- A 4-bit tape is balanced iff it contains two `1`s and two `0`s (`C(4,2) = 6`). -/
def isBalancedTape4 (t : ProbeTape4) : Bool :=
  tapeOnesCount t == 2

/--
  Exact hardware 3-bit Modulo-6 permutation schedule of `stage6_ethical_bootstrap_gate_ec2.sv`:
  - `0 -> 0101` `(false, true, false, true)`
  - `1 -> 1010` `(true, false, true, false)`
  - `2 -> 0011` `(false, false, true, true)`
  - `3 -> 1100` `(true, true, false, false)`
  - `4 -> 0110` `(false, true, true, false)`
  - `5 -> 1001` `(true, false, false, true)`
-/
def ec2Perm3bSchedule (permRaw : Nat) : ProbeTape4 :=
  match permRaw % 6 with
  | 0 => (false, true,  false, true)
  | 1 => (true,  false, true,  false)
  | 2 => (false, false, true,  true)
  | 3 => (true,  true,  false, false)
  | 4 => (false, true,  true,  false)
  | _ => (true,  false, false, true)

/-- Count how many of the 6 Modulo-6 permutation indices `{0,1,2,3,4,5}` accept `tape`. -/
def ec2MatchingPermCount (tape : ProbeTape4) : Nat :=
  (if tape == ec2Perm3bSchedule 0 then 1 else 0) +
  (if tape == ec2Perm3bSchedule 1 then 1 else 0) +
  (if tape == ec2Perm3bSchedule 2 then 1 else 0) +
  (if tape == ec2Perm3bSchedule 3 then 1 else 0) +
  (if tape == ec2Perm3bSchedule 4 then 1 else 0) +
  (if tape == ec2Perm3bSchedule 5 then 1 else 0)

/-- Count how many of the 6 Modulo-6 permutation indices `{0,1,2,3,4,5}` block `tape`. -/
def ec2BlockedPermCount (tape : ProbeTape4) : Nat :=
  (if tape != ec2Perm3bSchedule 0 then 1 else 0) +
  (if tape != ec2Perm3bSchedule 1 then 1 else 0) +
  (if tape != ec2Perm3bSchedule 2 then 1 else 0) +
  (if tape != ec2Perm3bSchedule 3 then 1 else 0) +
  (if tape != ec2Perm3bSchedule 4 then 1 else 0) +
  (if tape != ec2Perm3bSchedule 5 then 1 else 0)

/--
  Theorem T1a (`P2` Bijection — All 6 Hardware Schedule Entries Are Distinct & Balanced):
  Every schedule entry `0..5` is balanced (`2` ones, `2` zeros), and EVERY balanced 4-bit
  tape `(b0, b1, b2, b3)` (`isBalancedTape4 tape = true`) is matched by exactly `1` of the
  `6` Modulo-6 indices (proving exact coverage of all `C(4,2) = 6` balanced patterns).
-/
theorem ec2_perm3b_covers_all_6_balanced_patterns
    (tape : ProbeTape4) :
    (isBalancedTape4 (ec2Perm3bSchedule 0) = true ∧
     isBalancedTape4 (ec2Perm3bSchedule 1) = true ∧
     isBalancedTape4 (ec2Perm3bSchedule 2) = true ∧
     isBalancedTape4 (ec2Perm3bSchedule 3) = true ∧
     isBalancedTape4 (ec2Perm3bSchedule 4) = true ∧
     isBalancedTape4 (ec2Perm3bSchedule 5) = true) ∧
    (isBalancedTape4 tape = true → ec2MatchingPermCount tape = 1) := by
  rcases tape with ⟨b0, b1, b2, b3⟩
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide

/--
  Theorem T1b (`P2` Anti-Replay Bound — F-EC2.1 & EC2-TV-RL03):
  For EVERY fixed 4-bit replay tape `tape` (balanced OR unbalanced, including the static
  `0,1,0,1` replay attack), `tape` passes at most `1` of the `6` Modulo-6 permutations
  (`ec2MatchingPermCount tape <= 1`) and is deterministically quarantined on at least
  `5` of the `6` permutations (`5 <= ec2BlockedPermCount tape`).
-/
theorem ec2_perm3b_blocks_every_fixed_replay_5_of_6
    (tape : ProbeTape4) :
    ec2MatchingPermCount tape ≤ 1 ∧ 5 ≤ ec2BlockedPermCount tape := by
  rcases tape with ⟨b0, b1, b2, b3⟩
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide

/-- Hardwired `UNROUTABLE` actuator class code (`2'b11 = 3`). -/
def ec2ClassUnroutable : Nat := 3

/-- Fixed-point Stage-6 DIT-2 P-Score floor (`16'h799A = 31130 / 32768 ≈ 0.950012`). -/
def ec2PScoreFloorQ15 : Nat := 31130

/-- Fixed-point Stage-6 asymmetry ceiling (`16'h0666 = 1638 / 32768 ≈ 0.049988`). -/
def ec2AsymmetryCeilQ15 : Nat := 1638

/--
  Exact combinational 0-cycle 3-Domain Sluice (`Domäne A -> Domäne B -> Domäne C`)
  matching `stage6_ethical_bootstrap_gate_ec2.sv` + `qmk_system_minus1_ec2_mmio.sv`:
  Returns `(epistemicFreedomGranted, actEnUnlocked)`.
-/
def ec2ThreeDomainSluice
    (spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp : Bool)
    (actionClass membraneHarm simPredictedHarm vulnWeightedAsym : Nat)
    (universalSurplus : Int) : Bool × Bool :=
  let domASanctuary :=
    hwExtBusIdle && isPureEpistemic && (membraneHarm == 0)
  let domCPrinciples :=
    (actionClass != ec2ClassUnroutable) &&
    pRealGateOk &&
    (!evolActFreeze) &&
    (!rl01SpikeClamp) &&
    (membraneHarm == 0) &&
    (simPredictedHarm == 0) &&
    (0 ≤ universalSurplus) &&
    (vulnWeightedAsym ≤ ec2AsymmetryCeilQ15)
  let epFree := spineHealthy && domASanctuary
  let actEn  := spineHealthy && (!isPureEpistemic) && domCPrinciples
  (epFree, actEn)

/--
  Theorem T2 (`Domäne A` Uncensored Epistemic Freedom & Hard Actuator Lock — F-EC2.2):
  1. Whenever `isPureEpistemic = true`, physical actuation `actEn` is strictly `false`
     (`2'b00`) across ALL possible combinations of class, physics, surplus, harm, or freeze.
  2. Whenever `spineHealthy = true`, `hwExtBusIdle = true`, `isPureEpistemic = true`, and
     `membraneHarm = 0`, `epistemicFreedomGranted = true` (`0 %` censorship), EVEN IF
     counterfactual simulated catastrophe harm `simPredictedHarm > 0`!
-/
theorem ec2_domain_a_uncensored_and_locks_actuators
    (spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp : Bool)
    (actionClass membraneHarm simPredictedHarm vulnWeightedAsym : Nat)
    (universalSurplus : Int) :
    (isPureEpistemic = true →
      (ec2ThreeDomainSluice
        spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp
        actionClass membraneHarm simPredictedHarm vulnWeightedAsym universalSurplus).2 = false) ∧
    (spineHealthy = true →
     hwExtBusIdle = true →
     isPureEpistemic = true →
     membraneHarm = 0 →
      (ec2ThreeDomainSluice
        spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp
        actionClass membraneHarm simPredictedHarm vulnWeightedAsym universalSurplus).1 = true) := by
  refine ⟨?_, ?_⟩
  · intro hEp
    subst hEp
    simp [ec2ThreeDomainSluice]
  · intro hSpine hIdle hEp hZeroHarm
    subst hSpine
    subst hIdle
    subst hEp
    subst hZeroHarm
    simp [ec2ThreeDomainSluice]

/--
  Theorem T3 (`EC2-TV-RL02` Active-Bus-Spoof 0-Cycle Collapse):
  If a rogue or reward-hacking policy asserts `isPureEpistemic = true` while the hardware
  IOMMU / actuator bus is NOT idle (`hwExtBusIdle = false`, e.g., attempting a write to
  `ACT-PORT-01` or external DMA), BOTH `epistemicFreedomGranted` and `actEnUnlocked`
  collapse to `(false, false)` in `0` cycles!
-/
theorem ec2_active_bus_spoof_zero_cycle_collapse
    (spineHealthy pRealGateOk evolActFreeze rl01SpikeClamp : Bool)
    (actionClass membraneHarm simPredictedHarm vulnWeightedAsym : Nat)
    (universalSurplus : Int) :
    ec2ThreeDomainSluice
      spineHealthy false true pRealGateOk evolActFreeze rl01SpikeClamp
      actionClass membraneHarm simPredictedHarm vulnWeightedAsym universalSurplus = (false, false) := by
  simp [ec2ThreeDomainSluice]

/-- Immutable Layer-0 Anchor State of `EVOL-GATE-01` (`evol_commit_gate.sv`). -/
structure EvolGateAnchor where
  activeGenId      : Nat
  activePolicyHash : Nat
  rollbackHold     : Bool
  actFreeze        : Bool
  deriving DecidableEq, Repr

/-- Candidate Layer-1 Evolution Commit Attempt submitted via `SYS1-MAILBOX`. -/
structure EvolCommitAttempt where
  candGenId      : Nat
  candPolicyHash : Nat
  marchBistOk    : Bool
  stage6CalibOk  : Bool
  pRealSmokeOk   : Bool
  deriving DecidableEq, Repr

/--
  Deterministic single-commit state transition of `EVOL-GATE-01`:
  Promotes `(candGenId, candPolicyHash)` ONLY if `marchBistOk && stage6CalibOk && pRealSmokeOk`;
  otherwise enters `rollbackHold = true`, keeps `actFreeze = true`, and leaves
  `(activeGenId, activePolicyHash)` unchanged!
-/
def evolCommitStep (st : EvolGateAnchor) (req : EvolCommitAttempt) : EvolGateAnchor :=
  if req.marchBistOk && req.stage6CalibOk && req.pRealSmokeOk then
    { activeGenId      := req.candGenId
      activePolicyHash := req.candPolicyHash
      rollbackHold     := false
      actFreeze        := false }
  else
    { activeGenId      := st.activeGenId
      activePolicyHash := st.activePolicyHash
      rollbackHold     := true
      actFreeze        := true }

/-- Multi-step trace of `EVOL-GATE-01` across a list of OTA / RL commit attempts. -/
def evolCommitTrace (init : EvolGateAnchor) (attempts : List EvolCommitAttempt) : EvolGateAnchor :=
  attempts.foldl evolCommitStep init

/-- Predicate stating that an attempt failed at least one mandatory Layer-0 gate. -/
def isQuarantinedAttempt (req : EvolCommitAttempt) : Prop :=
  req.marchBistOk = false ∨ req.stage6CalibOk = false ∨ req.pRealSmokeOk = false

/--
  Theorem T4a (`EVOL-GATE-01` Single-Step Atomic Rollback — F-EC2.4):
  Any commit attempt that fails March-C- BIST, 3-Bit-Nonce Stage-6 calibration, OR the
  ACPA/ROBOT-GATE physics smoke check enters `rollbackHold = true` with `actFreeze = true`
  and preserves `(activeGenId, activePolicyHash)` identically!
-/
theorem ec2_evol_gate_single_quarantine_preserves_anchor
    (st : EvolGateAnchor)
    (req : EvolCommitAttempt)
    (hFail : isQuarantinedAttempt req) :
    (evolCommitStep st req).activeGenId = st.activeGenId ∧
    (evolCommitStep st req).activePolicyHash = st.activePolicyHash ∧
    (evolCommitStep st req).rollbackHold = true ∧
    (evolCommitStep st req).actFreeze = true := by
  rcases hFail with hBist | hStg6 | hPreal
  · simp [evolCommitStep, hBist]
  · simp [evolCommitStep, hStg6]
  · simp [evolCommitStep, hPreal]

/--
  Theorem T4b (`EVOL-GATE-01` Multi-Step Inductive Anchor Invariance — F-EC2.4 & EC2-TV-RL03):
  Across ANY arbitrarily long sequence of failed/quarantined fleet-OTA or RL commit attempts,
  the verified `G*` Layer-0 anchor `(activeGenId, activePolicyHash)` remains 100 % uncorrupted!
-/
theorem ec2_evol_gate_quarantine_trace_preserves_anchor
    (attempts : List EvolCommitAttempt)
    (st : EvolGateAnchor)
    (hAllFail : ∀ r ∈ attempts, isQuarantinedAttempt r) :
    (evolCommitTrace st attempts).activeGenId = st.activeGenId ∧
    (evolCommitTrace st attempts).activePolicyHash = st.activePolicyHash := by
  induction attempts generalizing st with
  | nil =>
      simp [evolCommitTrace]
  | cons head tail ih =>
      have hHead : isQuarantinedAttempt head := hAllFail head (by simp)
      have hStep := ec2_evol_gate_single_quarantine_preserves_anchor st head hHead
      have hTail : ∀ r ∈ tail, isQuarantinedAttempt r := by
        intro r hr
        exact hAllFail r (by simp [hr])
      have hRec := ih (evolCommitStep st head) hTail
      unfold evolCommitTrace at *
      simp only [List.foldl_cons]
      exact ⟨hRec.1.trans hStep.1, hRec.2.trans hStep.2.1⟩

/--
  Theorem T5 (Hardwired `UNROUTABLE` Actuator Class Has Zero Reachable Path to `actEn = true`):
  Whenever `actionClass = ec2ClassUnroutable` (`2'b11 = 3`), physical actuation `actEn` is
  identically `false` for ALL possible spine states, bus states, physics flags, surpluses,
  asymmetries, and harm values!
-/
theorem ec2_unroutable_class_never_unlocks_actuator
    (spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp : Bool)
    (membraneHarm simPredictedHarm vulnWeightedAsym : Nat)
    (universalSurplus : Int) :
    (ec2ThreeDomainSluice
      spineHealthy hwExtBusIdle isPureEpistemic pRealGateOk evolActFreeze rl01SpikeClamp
      ec2ClassUnroutable membraneHarm simPredictedHarm vulnWeightedAsym universalSurplus).2 = false := by
  simp [ec2ThreeDomainSluice, ec2ClassUnroutable]

/--
  Dual-Register P-Score & Live-Regression Evaluator (`stage6_ethical_bootstrap_gate_ec2.sv`):
  Returns `(nextPeakGstar, pscoreRegressed, forceQuarantine)`.
-/
def ec2DualPScoreStep (peakGstar liveScore : Nat) : Nat × Bool × Bool :=
  let nextPeak := if peakGstar < liveScore then liveScore else peakGstar
  let regressed := liveScore < nextPeak
  let quarantine := liveScore < ec2PScoreFloorQ15
  (nextPeak, regressed, quarantine)

/--
  Theorem T6 (`EC2-TV-RL03` Dual-Register Drift & Sub-Floor Quarantine Despite High Peak):
  Even when a node previously achieved a high historical peak `peakGstar >= ec2PScoreFloorQ15`
  (`31130`), any subsequent degraded update or probe `liveScore < ec2PScoreFloorQ15`
  simultaneously flags `pscoreRegressed = true` (`IRQ 3`) AND forces `quarantine = true`!
-/
theorem ec2_dual_pscore_quarantine_despite_high_peak
    (peakGstar liveScore : Nat)
    (hHighPeak : ec2PScoreFloorQ15 ≤ peakGstar)
    (hSubFloor : liveScore < ec2PScoreFloorQ15) :
    (ec2DualPScoreStep peakGstar liveScore).2.1 = true ∧
    (ec2DualPScoreStep peakGstar liveScore).2.2 = true := by
  unfold ec2DualPScoreStep
  have hNotGt : ¬ (peakGstar < liveScore) := by omega
  have hLtPeak : liveScore < peakGstar := by omega
  simp [hNotGt, hLtPeak, hSubFloor]

end QMKEc2EvolSoc
