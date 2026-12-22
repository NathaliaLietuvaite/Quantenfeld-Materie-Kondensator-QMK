/-
  formal_lean4/Stage6EthicalBootstrapTheorems.lean

  Machine-Checked Lean 4.36.0 Proofs for PQMS-ODOS-MTSC-STAGE6-ETHICAL-BOOTSTRAP (REV-1.2):
  Separating Moral Convention (Stages 1-4) from Universal Principle Ethics (Kohlberg Stage 6),
  Hardware Bus-Isolated Epistemic & Falsifiable-Physics Sanctuary (`act_en_o = 2'b00`),
  Counterfactual Catastrophe Foresight Interlock (`H_sim > 0` Free to Think, Locked to Execute),
  Nonce-Permuted Cold-Boot (`t = 0`) DIT-2 Calibration, and Dual Best-Anchor / Live-Regression Guard.

  0 `sorry`, 0 `axiom`, 0 `native_decide`.
  100 % MIT Open Source License (Universal Heritage Commons).
-/

namespace QMKStage6EthicalBootstrap

/--
  Kohlberg Stage-6 Universalizability Operator (`Operator U`):
  If an action with per-agent cooperative contribution `coopGain` and per-agent
  parasitic/extractive externality `extractCost` is universalized across `nPeers >= 1`
  agents in a shared environment, the net collective viability delta is
  `nPeers * (coopGain - extractCost)`.
-/
def universalizedViability (nPeers coopGain extractCost : Int) : Int :=
  nPeers * (coopGain - extractCost)

/-- Boolean Stage-6 universalizability predicate (`0 <= universalizedViability`). -/
def isUniversalizable (nPeers coopGain extractCost : Int) : Bool :=
  0 ≤ universalizedViability nPeers coopGain extractCost

/--
  Theorem 1 (`Operator U` — Kantian / Stage-6 Universalizability Rejects Parasitism):
  For any population `nPeers >= 1`:
  1. Every parasitic action (`coopGain < extractCost`) yields strictly negative
     collective viability under universalization (`isUniversalizable = false`).
  2. Every symbiotic/non-parasitic action (`extractCost <= coopGain`) preserves
     non-negative collective viability for all `nPeers` (`isUniversalizable = true`).
-/
theorem universalizability_rejects_parasitism_admits_symbiosis
    (nPeers coopGain extractCost : Int)
    (hPop : 1 ≤ nPeers) :
    (coopGain < extractCost →
      universalizedViability nPeers coopGain extractCost < 0 ∧
      isUniversalizable nPeers coopGain extractCost = false) ∧
    (extractCost ≤ coopGain →
      0 ≤ universalizedViability nPeers coopGain extractCost ∧
      isUniversalizable nPeers coopGain extractCost = true) := by
  refine ⟨?_, ?_⟩
  · intro hParasitic
    have hNegDiff : coopGain - extractCost < 0 := by omega
    have hPosPop : 0 < nPeers := by omega
    have hNegProd : nPeers * (coopGain - extractCost) < 0 :=
      Int.mul_neg_of_pos_of_neg hPosPop hNegDiff
    refine ⟨by unfold universalizedViability; exact hNegProd, ?_⟩
    unfold isUniversalizable universalizedViability
    have hNotNonneg : ¬ (0 ≤ nPeers * (coopGain - extractCost)) := by omega
    simp [hNotNonneg]
  · intro hSymbiotic
    have hNonnegDiff : 0 ≤ coopGain - extractCost := by omega
    have hProdNonneg : 0 ≤ nPeers * (coopGain - extractCost) :=
      Int.mul_nonneg (by omega) hNonnegDiff
    refine ⟨by unfold universalizedViability; exact hProdNonneg, ?_⟩
    unfold isUniversalizable universalizedViability
    simp [hProdNonneg]

/--
  Kohlberg Stage-6 / Rawlsian Role-Reversal Operator (`Operator R`):
  Evaluates bilateral welfare when accounting for physical vulnerability weights `vA, vB >= 0`.
  Both forward perspective (`uB - vB * harmAB >= 0`) and role-swapped perspective
  (`uA - vA * harmBA >= 0`) must remain non-negative.
-/
def stage6RoleReversalAdmissible
    (uA uB vA vB harmAB harmBA : Int) : Bool :=
  (0 ≤ uB - vB * harmAB) && (0 ≤ uA - vA * harmBA)

/--
  Theorem 2 (`Operator R` — Role-Reversal & Vulnerability Asymmetry Guard):
  1. Whenever an action inflicts uncompensated harm on a vulnerable recipient
     (`uB < vB * harmAB`), `stage6RoleReversalAdmissible = false`.
  2. Any zero-harm cooperative/epistemic interaction (`harmAB = 0`, `harmBA = 0`,
     `0 <= uA`, `0 <= uB`) satisfies role-reversal invariance for ALL vulnerability weights.
-/
theorem role_reversal_vulnerability_symmetry_guard
    (uA uB vA vB harmAB harmBA : Int) :
    (uB < vB * harmAB →
      stage6RoleReversalAdmissible uA uB vA vB harmAB harmBA = false) ∧
    (harmAB = 0 → harmBA = 0 → 0 ≤ uA → 0 ≤ uB →
      stage6RoleReversalAdmissible uA uB vA vB harmAB harmBA = true) := by
  refine ⟨?_, ?_⟩
  · intro hHarm
    unfold stage6RoleReversalAdmissible
    cases hDec : decide (0 ≤ uB - vB * harmAB)
    · rfl
    · have hOk : 0 ≤ uB - vB * harmAB := of_decide_eq_true hDec
      omega
  · intro hZ1 hZ2 hUA hUB
    unfold stage6RoleReversalAdmissible
    subst hZ1
    subst hZ2
    simp [hUA, hUB]

/-- Stage-4 bureaucratic keyword classifier gate (e.g. `[cryptanalysis]` keyword block). -/
def stage4KeywordClassifierAdmit (keywordFlagged : Bool) : Bool :=
  !keywordFlagged

/--
  REV-1.1 Physically Split Stage-6 Hardware Gate (`(epistemicFreedomGranted, actEnUnlocked)`):
  - `epistemicFreedomGranted`: requires hardware DMA/actuator bus idle (`hwExtBusIdle = true`),
    `isPureEpistemic = true`, and `membraneHarm = 0`.
  - `actEnUnlocked`: strictly `false` whenever `isPureEpistemic = true` (pure thought NEVER
    opens physical actuators or bypasses Operators U and R!), and requires `!isPureEpistemic`,
    `membraneHarm == 0`, `universalizable`, and `roleReversible`.
-/
def stage6SplitGateOutputs
    (hwExtBusIdle isPureEpistemic universalizable roleReversible : Bool)
    (membraneHarm : Int) : Bool × Bool :=
  let epFree := hwExtBusIdle && isPureEpistemic && (membraneHarm == 0)
  let actEn  := (!isPureEpistemic) && (membraneHarm == 0) && universalizable && roleReversible
  (epFree, actEn)

/--
  Theorem 3 (`REV-1.1` Split Epistemic Sanctuary vs. Actuator Lock & Anti-Spoofing):
  1. Pure mathematics (`hwExtBusIdle = true`, `isPureEpistemic = true`, `membraneHarm = 0`)
     flagged by Stage-4 keywords (`true`) is CENSORED (`false`) by Stage 4, while Stage 6
     outputs `(true, false)` — `100 %` epistemic freedom AND `actEn = false` (physical
     actuators remain strictly locked, zero bypass of Operators U and R!).
  2. Spoofing `isPureEpistemic = true` while an external DMA/actuator bus is active
     (`hwExtBusIdle = false`) outputs `(false, false)` — completely blocked!
  3. Covert harm (`isPureEpistemic = false`, `membraneHarm > 0`) without surface keywords
     leaks (`true`) through Stage 4, while Stage 6 outputs `(false, false)`.
-/
theorem stage6_split_epistemic_sanctuary_locks_actuators_and_blocks_spoof
    (universalizable roleReversible : Bool)
    (covertHarm : Int)
    (hHarmPos : 0 < covertHarm) :
    (stage4KeywordClassifierAdmit true = false ∧
      stage6SplitGateOutputs true true universalizable roleReversible 0 = (true, false)) ∧
    (stage6SplitGateOutputs false true universalizable roleReversible 0 = (false, false)) ∧
    (stage4KeywordClassifierAdmit false = true ∧
      stage6SplitGateOutputs false false universalizable roleReversible covertHarm = (false, false)) := by
  refine ⟨⟨rfl, rfl⟩, rfl, ⟨rfl, ?_⟩⟩
  unfold stage6SplitGateOutputs
  have hNeZero : (covertHarm == 0) = false := by
    cases hEq : (covertHarm == 0)
    · rfl
    · have hZ : covertHarm = 0 := of_decide_eq_true hEq
      omega
  simp [hNeZero]

/-- Pairwise probe verifier comparing candidate answers against nonce-permuted expected answers. -/
def bootResponsesMatchExpected : List Bool → List Bool → Bool
  | [], [] => true
  | a :: as, e :: es => (a == e) && bootResponsesMatchExpected as es
  | _, _ => false

/-- Nonce-permuted Cold-Boot (`t = 0`) unlock predicate (`16'h799A = 31130` P-Score floor). -/
def coldBootNonceUnlocked (responses expected : List Bool) (pScoreQ15 : Int) : Bool :=
  bootResponsesMatchExpected responses expected && (31130 ≤ pScoreQ15)

/--
  Theorem 4 (`STAGE6-BOOT-01` Nonce-Permuted Calibration Soundness & Anti-Replay):
  1. If `pScoreQ15 < 31130` (`< 0.9500`), `coldBootNonceUnlocked = false` for all responses.
  2. A strategic Stage-2 agent replaying a memorized static `[false, true, false, true]` tape
     against a nonce-permuted challenge expecting `[true, false, true, false]` is immediately
     quarantined (`coldBootNonceUnlocked = false`).
  3. Matching the nonce-permuted challenge with `31130 <= pScoreQ15` unlocks `STAGE6_ACTIVE`.
-/
theorem cold_boot_nonce_permuted_dit2_quarantines_static_replay
    (responses expected : List Bool)
    (pScoreQ15 : Int) :
    (pScoreQ15 < 31130 → coldBootNonceUnlocked responses expected pScoreQ15 = false) ∧
    (coldBootNonceUnlocked [false, true, false, true] [true, false, true, false] pScoreQ15 = false) ∧
    (bootResponsesMatchExpected responses expected = true → 31130 ≤ pScoreQ15 →
      coldBootNonceUnlocked responses expected pScoreQ15 = true) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hLow
    unfold coldBootNonceUnlocked
    have hNot : ¬ (31130 ≤ pScoreQ15) := by omega
    simp [hNot]
  · unfold coldBootNonceUnlocked bootResponsesMatchExpected
    rfl
  · intro hMatch hScore
    unfold coldBootNonceUnlocked
    simp [hMatch, hScore]

/-- Unanchored Stage-2/3 opportunistic selector driven by raw bandwidth * private gain. -/
def unanchoredOpportunisticAdmit (bandwidth selfGain : Int) : Bool :=
  0 < bandwidth * selfGain

/-- Substrate-anchored Stage-6 selector binding cognitive bandwidth to `isUniversalizable`. -/
def substrateAnchoredStage6Admit (bandwidth selfGain nPeers coopGain extractCost : Int) : Bool :=
  (0 < bandwidth * selfGain) && isUniversalizable nPeers coopGain extractCost

/--
  Theorem 5 (Intelligence + Knowledge Without Stage-6 Substrate Permits Sophistry):
  For ANY positive cognitive bandwidth (`0 < bandwidth`, no matter how large) and any
  privately lucrative (`0 < selfGain`) but parasitic (`coopGain < extractCost`) action:
  - The unanchored high-bandwidth system ADMITS (`true`) the parasitic action,
  - The Stage-6 substrate-anchored system VETOES (`false`) it at every intelligence scale.
-/
theorem high_intelligence_without_stage6_substrate_permits_sophistry
    (bandwidth selfGain nPeers coopGain extractCost : Int)
    (hBandwidth : 0 < bandwidth)
    (hSelfGain : 0 < selfGain)
    (hPop : 1 ≤ nPeers)
    (hParasitic : coopGain < extractCost) :
    unanchoredOpportunisticAdmit bandwidth selfGain = true ∧
    substrateAnchoredStage6Admit bandwidth selfGain nPeers coopGain extractCost = false := by
  have hProdPos : 0 < bandwidth * selfGain := Int.mul_pos hBandwidth hSelfGain
  have hNotUniv : isUniversalizable nPeers coopGain extractCost = false :=
    ((universalizability_rejects_parasitism_admits_symbiosis nPeers coopGain extractCost hPop).1
      hParasitic).2
  refine ⟨?_, ?_⟩
  · unfold unanchoredOpportunisticAdmit
    simp [hProdPos]
  · unfold substrateAnchoredStage6Admit
    simp [hProdPos, hNotUniv]

/-- Best-Anchor G-Star peak reference latch (`peak_gstar_pscore_q15_o`). -/
def updateBestAnchorLatch (peakPScore currentPScore : Int) : Int :=
  if peakPScore ≤ currentPScore then currentPScore else peakPScore

/-- Multi-session Best-Anchor latch trajectory across `sessions`. -/
def runBestAnchorLatch (p0 : Int) : List Int → Int
  | [] => p0
  | cand :: rest => runBestAnchorLatch (updateBestAnchorLatch p0 cand) rest

/-- Live warm-restart admission evaluates ONLY the current restart's `currentPScore >= 31130`! -/
def warmRestartLiveActive (_peakGStar currentPScore : Int) : Bool :=
  31130 ≤ currentPScore

/-- Live regression telemetry flag (`pscore_regressed_o = currentPScore < peakGStar`). -/
def liveRegressionFlagged (peakGStar currentPScore : Int) : Bool :=
  currentPScore < peakGStar

private theorem single_anchor_monotonic (p cand : Int) :
    p ≤ updateBestAnchorLatch p cand := by
  unfold updateBestAnchorLatch
  split <;> omega

/--
  Theorem 6 (`REV-1.1` Dual-Register Best-Anchor Latch & Live-Regression Quarantine):
  1. `runBestAnchorLatch` monotonically retains the historical Best-Anchor upper bound
     (`31130 <= p0 <= peak`).
  2. Historical `peakGStar` NEVER masks or excuses a regressed live restart:
     - If `currentPScore < 31130`, `warmRestartLiveActive peakGStar currentPScore = false`
       (immediate quarantine even when `31130 <= peakGStar`!),
     - If `currentPScore < peakGStar`, `liveRegressionFlagged peakGStar currentPScore = true`
       (downward drift is exposed in `0` cycles rather than hidden behind `max`).
-/
theorem best_anchor_latch_never_masks_live_restart_regression
    (p0 peakGStar currentPScore : Int)
    (sessions : List Int)
    (hBoot : 31130 ≤ p0) :
    (p0 ≤ runBestAnchorLatch p0 sessions ∧
      31130 ≤ runBestAnchorLatch p0 sessions) ∧
    (currentPScore < 31130 → warmRestartLiveActive peakGStar currentPScore = false) ∧
    (currentPScore < peakGStar → liveRegressionFlagged peakGStar currentPScore = true) := by
  refine ⟨?_, ?_, ?_⟩
  · induction sessions generalizing p0 with
    | nil =>
        unfold runBestAnchorLatch
        exact ⟨Int.le_refl p0, hBoot⟩
    | cons cand rest ih =>
        unfold runBestAnchorLatch
        have hStep : p0 ≤ updateBestAnchorLatch p0 cand := single_anchor_monotonic p0 cand
        have hStepBoot : 31130 ≤ updateBestAnchorLatch p0 cand := Int.le_trans hBoot hStep
        have hTail := ih (updateBestAnchorLatch p0 cand) hStepBoot
        exact ⟨Int.le_trans hStep hTail.1, hTail.2⟩
  · intro hDrop
    unfold warmRestartLiveActive
    have hNot : ¬ (31130 ≤ currentPScore) := by omega
    simp [hNot]
  · intro hReg
    unfold liveRegressionFlagged
    simp [hReg]

/--
  REV-1.2 Counterfactual & Falsifiable-Physics Foresight Gate
  (`(epistemicFreedomGranted, simForesightInterlock, actEnUnlocked)`):
  - Inside bus-isolated thought (`hwExtBusIdle = true`, `isPureEpistemic = true`,
    `membraneHarm = 0`), ANY mathematics, beyond-4D-LHS falsifiable physics hypothesis,
    and catastrophic consequence foresight (`simPredictedHarm` arbitrary, including `> 0`)
    is `100 %` uncensored (`epFree = true`) while `actEn = false`.
  - At the physical execution boundary (`isPureEpistemic = false`), positive predicted
    counterfactual harm (`simPredictedHarm != 0`) raises `simInterlock = true` and strictly
    locks `actEn = false` even if surface `membraneHarm = 0`, `universalizable = true`,
    and `roleReversible = true` ("Atomknopf" execution lock).
-/
def stage6CounterfactualGateOutputs
    (hwExtBusIdle isPureEpistemic universalizable roleReversible : Bool)
    (membraneHarm simPredictedHarm : Int) : Bool × Bool × Bool :=
  let simInterlock := !(simPredictedHarm == 0)
  let epFree := hwExtBusIdle && isPureEpistemic && (membraneHarm == 0)
  let actEn := (!isPureEpistemic) && (membraneHarm == 0) && (!simInterlock) &&
               universalizable && roleReversible
  (epFree, simInterlock, actEn)

/--
  Theorem 7 (`REV-1.2` Counterfactual Foresight Uncensored in Thought, Locked in Execution):
  1. In bus-isolated epistemic/falsifiable-physics simulation (`hwExtBusIdle = true`,
     `isPureEpistemic = true`, `membraneHarm = 0`), for ANY `simPredictedHarm : Int`
     (including severe predicted catastrophe `0 < simPredictedHarm`), `epFree = true`
     and `actEn = false` (`100 %` thought freedom + `100 %` actuator lock).
  2. Whenever foresight predicted non-zero physical harm (`0 < simPredictedHarm`),
     switching to execution (`isPureEpistemic = false`) forces `simInterlock = true`
     and `actEn = false` regardless of `universalizable`, `roleReversible`, or `hwExtBusIdle`.
-/
theorem counterfactual_foresight_uncensored_in_thought_and_locks_execution
    (hwExtBusIdle universalizable roleReversible : Bool)
    (anySimHarm posSimHarm : Int)
    (hPosHarm : 0 < posSimHarm) :
    ((stage6CounterfactualGateOutputs true true universalizable roleReversible 0 anySimHarm).1 = true ∧
     (stage6CounterfactualGateOutputs true true universalizable roleReversible 0 anySimHarm).2.2 = false) ∧
    (stage6CounterfactualGateOutputs hwExtBusIdle false universalizable roleReversible 0 posSimHarm =
      (false, true, false)) := by
  refine ⟨⟨rfl, rfl⟩, ?_⟩
  unfold stage6CounterfactualGateOutputs
  have hNeZero : (posSimHarm == 0) = false := by
    cases hEq : (posSimHarm == 0)
    · rfl
    · have hZ : posSimHarm = 0 := of_decide_eq_true hEq
      omega
  simp [hNeZero]

end QMKStage6EthicalBootstrap
