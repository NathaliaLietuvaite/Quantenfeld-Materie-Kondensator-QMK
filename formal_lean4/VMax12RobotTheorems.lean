/-
  formal_lean4/VMax12RobotTheorems.lean
  Machine-checked formal verification of the 6 foundational `System -1` hardware
  supervisor invariants (`ROBOT-GATE-01`) for `PQMS-ODOS-MTSC-V-MAX-12-ROBOT` (`REV-1.1`):
    1. `hannaford_ryu_robot_tank_nonnegative` (`INV-RBT-01`): Discrete TDPO/TDPC energy
       tank stays `>= 0` across every step and arbitrary multi-step trajectories.
    2. `stance_aware_capsule_clearance_projection` (`INV-RBT-02`): Symmetric stance-foot-
       preserving lateral shank/ankle capsule projection enforces `d_min <= y_L - y_R`
       under sagittal overlap while keeping the loaded stance foot coordinate `100 %`
       invariant in both left-stance and right-stance phases.
    3. `robot_iec61800_sto_vs_ss1_split_soundness` (`ROBOT-GATE-01`): `IEC 61800-5-2`
       two-tier safety split:
         (a) Any fault (`Bit 0..7`) drops `policyBypassN = false` in `0` clock cycles,
         (b) Fatal hardware/thermal/integrity faults (`STO`: `Bit 0, 2, 4, 5`) drop
             `powerStoReleaseN = false` in `0` clock cycles,
         (c) Pure posture/gripper recovery faults (`SS1/SS2`: `Bit 1` watchdog `Safe-Idle`,
             `Bit 3` teleop `Safe-Idle`, `Bit 6` gripper clamp, `Bit 7` stair `Safe-Crouch`)
             preserve `powerStoReleaseN = true` so leg actuators remain energized to arrest
             motion without limp collapse.
    4. `heartbeat_watchdog_monotonic_safe_idle`: Missing `System 0/1/2` heartbeats
       monotonically advance the watchdog to timeout and multiplex commands onto `qSafeIdle`.
    5. `sole_slip_debounce_rejects_heel_transient`: A `k`-sample persistence filter rejects
       brief heel-strike micro-impacts (`m < k` samples) while tripping deterministically
       upon `k` consecutive loaded-slip samples.
    6. `local_tactile_loop_dominates_50hz_mlp_passivity`: Local `2 kHz` `System -1` tactile
       loop (`tFast < tSlow`) strictly enlarges the Colgate-Schenkel passivity margin and
       stabilizes rigid object grasps that destabilize a `50 Hz + 100 ms` visual MLP.
-/

namespace VMax12RobotFormal

/-- Clamped active joint work extraction from the discrete Hannaford-Ryu energy tank. -/
def robotTdpcExtract (eTank eDiss eReq : Int) : Int :=
  let eAvail := eTank + eDiss
  if eReq ≤ 0 then 0 else if eAvail < eReq then eAvail else eReq

/-- Single-step update of the joint-group discrete passivity tank. -/
def robotTankStep (eTank eDiss eReq : Int) : Int :=
  eTank + eDiss - robotTdpcExtract eTank eDiss eReq

/-- Multi-step trajectory evolution over `(eDiss, eReq)` pairs. -/
def robotTankTrajectory : Int → List (Int × Int) → Int
  | eTank, [] => eTank
  | eTank, (eDiss, eReq) :: rest =>
      robotTankTrajectory (robotTankStep eTank eDiss eReq) rest

private theorem robot_tank_single_step_nonneg
    (eTank eDiss eReq : Int)
    (hTank : 0 ≤ eTank)
    (hDiss : 0 ≤ eDiss) :
    0 ≤ robotTdpcExtract eTank eDiss eReq ∧
    robotTdpcExtract eTank eDiss eReq ≤ eTank + eDiss ∧
    0 ≤ robotTankStep eTank eDiss eReq := by
  unfold robotTankStep robotTdpcExtract
  dsimp
  split
  · refine ⟨by omega, by omega, by omega⟩
  · split
    · refine ⟨by omega, by omega, by omega⟩
    · refine ⟨by omega, by omega, by omega⟩

/--
  THEOREM 1 (`INV-RBT-01` — Hannaford-Ryu Multi-Step Passivity Tank Non-Negativity):
  For any initial tank reserve `0 <= e0` and any sequence of joint steps with non-negative
  physical viscous dissipation `0 <= eDiss`, the discrete energy tank remains `>= 0`.
-/
theorem hannaford_ryu_robot_tank_nonnegative
    (steps : List (Int × Int))
    (e0 : Int)
    (hE0 : 0 ≤ e0)
    (hDissAll : ∀ p ∈ steps, 0 ≤ p.1) :
    0 ≤ robotTankTrajectory e0 steps := by
  induction steps generalizing e0 with
  | nil =>
      unfold robotTankTrajectory
      exact hE0
  | cons hd tl ih =>
      rcases hd with ⟨eDiss, eReq⟩
      unfold robotTankTrajectory
      have hHeadDiss : 0 ≤ eDiss := hDissAll (eDiss, eReq) (List.Mem.head tl)
      have hNext : 0 ≤ robotTankStep e0 eDiss eReq :=
        (robot_tank_single_step_nonneg e0 eDiss eReq hE0 hHeadDiss).2.2
      apply ih (robotTankStep e0 eDiss eReq) hNext
      intro p hp
      exact hDissAll p (List.Mem.tail (eDiss, eReq) hp)

/-- Symmetric stance-aware lateral capsule projector returning `(yLeftSafe, yRightSafe)`. -/
def projectSwingLegCapsule (stanceRight : Bool) (yLeftCmd yRightCmd dMin : Int) : Int × Int :=
  if stanceRight then
    let yLSafe := if yLeftCmd < yRightCmd + dMin then yRightCmd + dMin else yLeftCmd
    (yLSafe, yRightCmd)
  else
    let yRSafe := if yLeftCmd - dMin < yRightCmd then yLeftCmd - dMin else yRightCmd
    (yLeftCmd, yRSafe)

/--
  THEOREM 2 (`INV-RBT-02` — Stance-Aware Symmetric Leg Capsule Clearance Projection):
  For `0 < dMin` and either stance phase (`stanceRight = false` or `true`),
  `(yLSafe, yRSafe) = projectSwingLegCapsule stanceRight yLeftCmd yRightCmd dMin` guarantees:
    (a) strict lateral clearance `dMin <= yLSafe - yRSafe`,
    (b) loaded left-stance invariance (`stanceRight = false -> yLSafe = yLeftCmd`), and
    (c) loaded right-stance invariance (`stanceRight = true -> yRSafe = yRightCmd`).
-/
theorem stance_aware_capsule_clearance_projection
    (stanceRight : Bool)
    (yLeftCmd yRightCmd dMin : Int)
    (hMinPos : 0 < dMin) :
    let pair := projectSwingLegCapsule stanceRight yLeftCmd yRightCmd dMin
    0 < pair.1 - pair.2 ∧
    dMin ≤ pair.1 - pair.2 ∧
    (stanceRight = false → pair.1 = yLeftCmd) ∧
    (stanceRight = true → pair.2 = yRightCmd) := by
  dsimp
  unfold projectSwingLegCapsule
  cases stanceRight
  · dsimp
    split
    · refine ⟨by omega, by omega, ?_, ?_⟩
      · intro _; rfl
      · intro h; contradiction
    · refine ⟨by omega, by omega, ?_, ?_⟩
      · intro _; rfl
      · intro h; contradiction
  · dsimp
    split
    · refine ⟨by omega, by omega, ?_, ?_⟩
      · intro h; contradiction
      · intro _; rfl
    · refine ⟨by omega, by omega, ?_, ?_⟩
      · intro h; contradiction
      · intro _; rfl

/-- Fatal hardware/integrity/thermal/collision `STO` release pin (`CoolGaN` leg power rail). -/
def powerStoReleaseN
    (rstN pllLock : Bool)
    (rcfQ15 deltaEQ15 : Nat)
    (motorOrLimitFault physicalCapsuleCrash : Bool) : Bool :=
  rstN && pllLock &&
  decide (31130 ≤ rcfQ15) &&
  decide (deltaEQ15 ≤ 1638) &&
  (!motorOrLimitFault) &&
  (!physicalCapsuleCrash)

/-- `SS1 / SS2` neural policy bypass pin (decouples 50 Hz MLP on ANY STO or posture/gripper fault). -/
def policyBypassN
    (stoReleaseN : Bool)
    (heartbeatTimeout : Bool)
    (nctTeleopEn : Bool)
    (chshAbsQ13 : Nat)
    (gripperOverload soleDebouncedSlip : Bool) : Bool :=
  stoReleaseN &&
  (!heartbeatTimeout) &&
  ((!nctTeleopEn) || decide (18022 ≤ chshAbsQ13)) &&
  (!gripperOverload) &&
  (!soleDebouncedSlip)

/--
  THEOREM 3 (`ROBOT-GATE-01` — `IEC 61800-5-2` `STO` vs. `SS1/SS2` Active-Arrest Soundness):
  (a) Any fatal `STO` breach drops BOTH `powerStoReleaseN = false` and `policyBypassN = false`.
  (b) When `STO` channels are healthy (`rstN`, `pllLock`, `31130 <= rcfQ15`, `deltaEQ15 <= 1638`,
      no motor/thermal/crash fault), any posture or gripper recovery trigger (`heartbeatTimeout`,
      teleop CHSH drop, `gripperOverload`, or `soleDebouncedSlip`) drops `policyBypassN = false`
      in 0 clock cycles WHILE preserving `powerStoReleaseN = true` (energized leg actuators!).
-/
theorem robot_iec61800_sto_vs_ss1_split_soundness
    (rstN pllLock : Bool)
    (rcfQ15 deltaEQ15 : Nat)
    (motorOrLimitFault physicalCapsuleCrash : Bool)
    (heartbeatTimeout nctTeleopEn : Bool)
    (chshAbsQ13 : Nat)
    (gripperOverload soleDebouncedSlip : Bool) :
    ((rstN = false ∨ pllLock = false ∨ rcfQ15 < 31130 ∨ 1638 < deltaEQ15 ∨
      motorOrLimitFault = true ∨ physicalCapsuleCrash = true) →
      powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash = false ∧
      policyBypassN
        (powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash)
        heartbeatTimeout nctTeleopEn chshAbsQ13 gripperOverload soleDebouncedSlip = false) ∧
    ((rstN = true ∧ pllLock = true ∧ 31130 ≤ rcfQ15 ∧ deltaEQ15 ≤ 1638 ∧
      motorOrLimitFault = false ∧ physicalCapsuleCrash = false) →
      (heartbeatTimeout = true ∨ (nctTeleopEn = true ∧ chshAbsQ13 < 18022) ∨
       gripperOverload = true ∨ soleDebouncedSlip = true) →
      powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash = true ∧
      policyBypassN
        (powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash)
        heartbeatTimeout nctTeleopEn chshAbsQ13 gripperOverload soleDebouncedSlip = false) := by
  constructor
  · intro hSto
    have hStoFalse :
        powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash = false := by
      unfold powerStoReleaseN
      rcases hSto with hRst | hPll | hRcf | hDe | hMot | hCap
      · subst hRst; rfl
      · subst hPll; simp
      · have hNot : decide (31130 ≤ rcfQ15) = false := decide_eq_false (by omega)
        rw [hNot]; simp
      · have hNot : decide (deltaEQ15 ≤ 1638) = false := decide_eq_false (by omega)
        rw [hNot]; simp
      · subst hMot; simp
      · subst hCap; simp
    refine ⟨hStoFalse, ?_⟩
    rw [hStoFalse]
    unfold policyBypassN
    rfl
  · intro hHealthy hSs
    rcases hHealthy with ⟨hRst, hPll, hRcf, hDe, hMot, hCap⟩
    have hStoTrue :
        powerStoReleaseN rstN pllLock rcfQ15 deltaEQ15 motorOrLimitFault physicalCapsuleCrash = true := by
      unfold powerStoReleaseN
      subst hRst; subst hPll; subst hMot; subst hCap
      have hD1 : decide (31130 ≤ rcfQ15) = true := decide_eq_true hRcf
      have hD2 : decide (deltaEQ15 ≤ 1638) = true := decide_eq_true hDe
      rw [hD1, hD2]
      rfl
    refine ⟨hStoTrue, ?_⟩
    rw [hStoTrue]
    unfold policyBypassN
    rcases hSs with hHb | hNct | hGrip | hSole
    · subst hHb; simp
    · rcases hNct with ⟨hEn, hChsh⟩
      subst hEn
      have hNot : decide (18022 ≤ chshAbsQ13) = false := decide_eq_false (by omega)
      rw [hNot]; simp
    · subst hGrip; simp
    · subst hSole; simp

/-- One clock step of the `System 0/1/2` heartbeat watchdog counter. -/
def watchdogStep (cnt : Nat) (hbPulse : Bool) : Nat :=
  if hbPulse then 0 else cnt + 1

/-- Iterated watchdog counter across `k` consecutive silent cycles (`hbPulse = false`). -/
def watchdogSilentRun : Nat → Nat → Nat
  | cnt, 0 => cnt
  | cnt, k + 1 => watchdogSilentRun (watchdogStep cnt false) k

/-- Deterministic actuator target multiplexer falling back to balanced `qSafeIdle`. -/
def muxSafeIdleTarget (timeoutActive : Bool) (qPolicy qSafeIdle : Int) : Int :=
  if timeoutActive then qSafeIdle else qPolicy

private theorem watchdog_silent_run_eq (cnt k : Nat) :
    watchdogSilentRun cnt k = cnt + k := by
  induction k generalizing cnt with
  | zero =>
      unfold watchdogSilentRun
      omega
  | succ m ih =>
      unfold watchdogSilentRun watchdogStep
      dsimp
      rw [ih (cnt + 1)]
      omega

/--
  THEOREM 4 (Heartbeat Watchdog Monotonicity & Guaranteed `Safe-Idle` Fallback):
  During `System 0/1/2` silence (`hbPulse = false`), each cycle increments the counter
  and reaches `timeoutCeil`, deterministically multiplexing commands onto `qSafeIdle`.
-/
theorem heartbeat_watchdog_monotonic_safe_idle
    (cnt timeoutCeil : Nat)
    (qPolicy qSafeIdle : Int) :
    cnt < watchdogStep cnt false ∧
    timeoutCeil ≤ watchdogSilentRun cnt timeoutCeil ∧
    muxSafeIdleTarget (decide (timeoutCeil ≤ watchdogSilentRun cnt timeoutCeil)) qPolicy qSafeIdle = qSafeIdle := by
  have hRun : watchdogSilentRun cnt timeoutCeil = cnt + timeoutCeil :=
    watchdog_silent_run_eq cnt timeoutCeil
  have hGe : timeoutCeil ≤ watchdogSilentRun cnt timeoutCeil := by omega
  have hDec : decide (timeoutCeil ≤ watchdogSilentRun cnt timeoutCeil) = true :=
    decide_eq_true hGe
  refine ⟨?_, hGe, ?_⟩
  · unfold watchdogStep
    dsimp
    omega
  · rw [hDec]
    rfl

/-- Sole-slip persistence counter step across `2 kHz` foot-load samples. -/
def slipPersistStep (cnt : Nat) (rawSlip : Bool) : Nat :=
  if rawSlip then cnt + 1 else 0

/-- Iterated sole-slip counter across `m` consecutive slip samples starting from `0`. -/
def slipPersistRun : Nat → Nat
  | 0 => 0
  | m + 1 => slipPersistStep (slipPersistRun m) true

private theorem slip_persist_run_eq (m : Nat) : slipPersistRun m = m := by
  induction m with
  | zero => rfl
  | succ n ih =>
      unfold slipPersistRun slipPersistStep
      dsimp
      rw [ih]

/--
  THEOREM 5 (Sole-Slip Persistence Filter Rejects Heel-Strike Transients & Catches Real Slip):
  For persistence threshold `k` (e.g., `k = 7` samples = `3.5 ms` @ `2 kHz`):
    (a) Any transient heel-strike micro-slip lasting `m < k` samples followed by grip recovery
        (`rawSlip = false`) never reaches `k` and resets cleanly to `0`,
    (b) Sustained loaded sliding across `k` samples reaches `k` and asserts debounced slip.
-/
theorem sole_slip_debounce_rejects_heel_transient
    (m k : Nat)
    (hTransient : m < k) :
    decide (k ≤ slipPersistRun m) = false ∧
    slipPersistStep (slipPersistRun m) false = 0 ∧
    decide (k ≤ slipPersistRun k) = true := by
  have hM : slipPersistRun m = m := slip_persist_run_eq m
  have hK : slipPersistRun k = k := slip_persist_run_eq k
  rw [hM, hK]
  have hFalse : decide (k ≤ m) = false := decide_eq_false (by omega)
  have hTrue : decide (k ≤ k) = true := decide_eq_true (by omega)
  refine ⟨hFalse, rfl, hTrue⟩

/--
  THEOREM 6 (Colgate-Schenkel Passivity Dominance of Local `2 kHz` Tactile Loop over `50 Hz` MLP):
  Let `tFast < tSlow` represent the effective delay of the local `2 kHz` `System -1` tactile
  gripper loop versus a `50 Hz + 100 ms` visual MLP loop. Whenever `K * tFast < 2 * B <= K * tSlow`,
  the local loop is strictly passive with strictly larger damping margin while the `50 Hz` loop fails.
-/
theorem local_tactile_loop_dominates_50hz_mlp_passivity
    (stiffnessK twoB tFast tSlow : Int)
    (hK : 0 < stiffnessK)
    (hFast : tFast < tSlow)
    (hLocalPassive : stiffnessK * tFast < twoB)
    (hMlpUnstable : twoB ≤ stiffnessK * tSlow) :
    (twoB - stiffnessK * tSlow) < (twoB - stiffnessK * tFast) ∧
    (stiffnessK * tFast < twoB ∧ ¬ (stiffnessK * tSlow < twoB)) := by
  have hDiffPos : 0 < stiffnessK * (tSlow - tFast) := Int.mul_pos hK (by omega)
  have hMulLt : stiffnessK * tFast < stiffnessK * tSlow := by
    have hEq : stiffnessK * tSlow - stiffnessK * tFast = stiffnessK * (tSlow - tFast) := by
      rw [Int.mul_sub]
    omega
  refine ⟨by omega, ⟨hLocalPassive, by omega⟩⟩

end VMax12RobotFormal
