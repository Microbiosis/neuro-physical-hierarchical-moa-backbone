import Std

/-!
# Lean formal audit of mathematical claims in this repository

This file is deliberately self-contained (Lean core only).  It mirrors the
algebraic formulas used by the implementation; it does not claim to verify
PyTorch/Triton, floating-point rounding, or the whole neural operators.

Source anchors:
- quantum_resource_phasing_operators.py:1207-1241 (small-angle Rodrigues branch)
- quantum_resource_phasing_operators.py:1410-1423 (exact CPTP / SU(2) claim)
- vacuum_zpe_fluctuation_operators.py:1895-1910 (epsilon-regularized Stokes S)
- vacuum_zpe_fluctuation_operators.py:2219-2226 (P2 tests an ideal cos/sin S)
- payload/viral_operator.py:197-222 (projected damped fixed-point iteration)
- audit/operator_independence_verification.py:225-245, 742-758
-/

namespace FormalAudit

/-! ## F1: the small-angle Rodrigues branch is not an exact rotation -/

def smallAlpha (s : Rat) : Rat :=
  1 - s / 6 + s ^ 2 / 120 - s ^ 3 / 5040

def smallBeta (s : Rat) : Rat :=
  1 / 2 - s / 24 + s ^ 2 / 720 - s ^ 3 / 40320

/-- For v = (a,0,0), r = (0,1,0), the implemented small branch gives
    y' = 1 - beta*a^2 and z' = alpha*a.  Exact SO(3) requires y'^2+z'^2 = 1. -/
def smallRotationNormSq (a : Rat) : Rat :=
  (1 - smallBeta (a ^ 2) * a ^ 2) ^ 2 + (smallAlpha (a ^ 2) * a) ^ 2

theorem small_branch_threshold :
    (1 / 200 : Rat) ^ 2 < 1 / 10000 := by
  grind

theorem small_branch_norm_drift :
    smallRotationNormSq (1 / 200) < 1 := by
  unfold smallRotationNormSq smallAlpha smallBeta
  grind

theorem small_branch_not_exact_rotation :
    ¬ (∀ a : Rat, a ^ 2 < 1 / 10000 → smallRotationNormSq a = 1) := by
  intro h
  have heq := h (1 / 200) small_branch_threshold
  have hne : smallRotationNormSq (1 / 200) ≠ 1 := by
    intro heq'
    have hlt := small_branch_norm_drift
    rw [heq'] at hlt
    grind
  exact hne heq

/-- Exact rational residual for the witness above. -/
theorem small_branch_norm_residual :
    smallRotationNormSq (1 / 200) - 1 =
      -516094208001919999 / 10654203248640000000000000000000000000000000000 := by
  unfold smallRotationNormSq smallAlpha smallBeta
  grind

/-! ## F2: the epsilon-regularized Stokes matrix is not in Sp(2,R) -/

/-- Determinant of the ideal squeezing matrix tested by P2. -/
def idealSqueezeDet (cr sr c2 s2 : Rat) : Rat :=
  (cr - sr * c2) * (cr + sr * c2) - (-sr * s2) * (-sr * s2)

theorem ideal_squeeze_det_eq_one
    (cr sr c2 s2 : Rat)
    (hcr : cr ^ 2 - sr ^ 2 = 1)
    (hcs : c2 ^ 2 + s2 ^ 2 = 1) :
    idealSqueezeDet cr sr c2 s2 = 1 := by
  unfold idealSqueezeDet
  grind

/-- The actual Stage-A normalization has an extra +1e-8 under the square root,
    hence c2^2+s2^2 is this strict fraction, not 1. -/
def stokesQ (sx sy eps : Rat) : Rat :=
  (sx ^ 2 + sy ^ 2) / (sx ^ 2 + sy ^ 2 + eps)

theorem stokesQ_lt_one
    (sx sy eps : Rat)
    (heps : 0 < eps) :
    stokesQ sx sy eps < 1 := by
  unfold stokesQ
  have hden : 0 < sx ^ 2 + sy ^ 2 + eps := by
    have hsx : 0 ≤ sx ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
    have hsy : 0 ≤ sy ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
    grind
  apply (Rat.div_lt_iff hden).2
  grind

/-- Determinant after substituting the actual Stokes normalization. -/
def actualSqueezeDet (cr sr q : Rat) : Rat :=
  cr ^ 2 - sr ^ 2 * q

theorem actual_squeeze_det_gt_one
    (cr sr sx sy eps : Rat)
    (hcr : cr ^ 2 - sr ^ 2 = 1)
    (hsr : 0 < sr)
    (heps : 0 < eps) :
    1 < actualSqueezeDet cr sr (stokesQ sx sy eps) := by
  have hq := stokesQ_lt_one sx sy eps heps
  have hsr2 : 0 < sr ^ 2 := by
    apply Lean.Grind.OrderedRing.sq_pos
    intro hx
    subst sr
    grind
  have h1q : 0 < 1 - stokesQ sx sy eps := by
    grind
  have hprod : 0 < sr ^ 2 * (1 - stokesQ sx sy eps) := by
    exact Lean.Grind.OrderedRing.mul_pos hsr2 h1q
  have hid : actualSqueezeDet cr sr (stokesQ sx sy eps) =
      1 + sr ^ 2 * (1 - stokesQ sx sy eps) := by
    unfold actualSqueezeDet
    grind
  rw [hid]
  grind

/-- Fully rational witness: cosh(ln 2)=5/4, sinh(ln 2)=3/4, eps=1e-8. -/
theorem actual_squeeze_det_concrete :
    1 < actualSqueezeDet (5 / 4) (3 / 4)
      (stokesQ ((1 - 1 / 100000000) / 2) 0 (1 / 100000000)) := by
  apply actual_squeeze_det_gt_one
  · grind
  · grind
  · grind

/-! ## F3: projected fixed-point convergence is not an equilibrium of the original field -/

/-- Mirrors gq = max(state + dt*flux(q), 0). -/
def projectedStep (state : Rat) (flux : Rat → Rat) (q : Rat) : Rat :=
  max (state + flux q) 0

theorem projected_fixed_point_need_not_be_original_fixed_point :
    ∃ (state : Rat) (flux : Rat → Rat) (q : Rat),
      projectedStep state flux q = q ∧ flux q ≠ 0 := by
  refine ⟨0, fun _ => -1, 0, ?_, ?_⟩
  · unfold projectedStep
    grind
  · grind

/-! ## F4: zero cross-talk in parallel independent evaluation is tautological -/

def parallelEval (theta0 theta1 x : Rat) : Rat × Rat :=
  (theta0 * x, theta1 * x)

def serialEval (theta0 theta1 x : Rat) : Rat :=
  theta1 * (theta0 * x)

theorem parallel_cross_talk_zero
    (theta0 theta1 theta1' x : Rat) :
    (parallelEval theta0 theta1' x).1 = (parallelEval theta0 theta1 x).1 := by
  rfl

theorem serial_cross_talk_can_be_nonzero :
    ∃ (theta0 theta1 theta1' x : Rat),
      serialEval theta0 theta1' x ≠ serialEval theta0 theta1 x := by
  refine ⟨1, 1, 2, 1, ?_⟩
  unfold serialEval
  grind

end FormalAudit
