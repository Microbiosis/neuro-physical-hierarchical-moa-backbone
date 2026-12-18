import Std

/-!
# V-03、V-04　独立性审计中两个指标的解释范围

V-03 沿被扰动参数的一个固定方向取标量截面。
V-04 用四个观测、两列正交特征的精确最小二乘模型构造反例。
不将小模型的数值当作 14 路四折试验的实测结果。
-/

namespace OperatorGoals.V03

def response (f : Rat → Rat) : Rat := (f 5 - f 0).abs

def centered (f : Rat → Rat) (h : Rat) : Rat :=
  (f h - f (-h)) / (2 * h)

/-- 两种报告携带不同信息，不能把加 5 后的响应数值直接标成局部导数。 -/
inductive Report where
  | perturbation (magnitude : Rat)
  | localSlope (automatic : Rat)

def Acceptance (f : Rat → Rat) (tol : Rat) : Report → Prop
  | .perturbation d => d = response f
  | .localSlope g => 0 ≤ tol ∧
      (centered f (1/100000) - g).abs ≤ tol ∧
      (centered f (1/1000000) - g).abs ≤ tol

def quadratic (a b c t : Rat) : Rat := a * t ^ 2 + b * t + c

/-- 对所有非零步长，二次截面的中心差分恰好返回一次项系数。 -/
theorem quadratic_centered (a b c h : Rat) (hn : h ≠ 0) :
    centered (quadratic a b c) h = b := by
  have step : 2 * h ≠ 0 := by grind
  have numer : quadratic a b c h - quadratic a b c (-h) = b * (2 * h) := by
    unfold quadratic
    grind
  unfold centered
  rw [numer, Rat.mul_div_cancel step]

theorem exact_slope_accepted (a b c : Rat) :
    Acceptance (quadratic a b c) 0 (.localSlope b) := by
  unfold Acceptance
  rw [quadratic_centered a b c _ (by grind), quadratic_centered a b c _ (by grind)]
  simp [Rat.sub_self]

/-- 截面 t² 在原点的斜率为 0，扰动响应为 25，单纯除以 5 也得不到斜率。 -/
theorem response_is_not_slope :
    Acceptance (quadratic 1 0 0) 0 (.perturbation 25) ∧
    Acceptance (quadratic 1 0 0) 0 (.localSlope 0) ∧
    ¬ Acceptance (quadratic 1 0 0) 0 (.localSlope (25 / 5)) := by
  refine ⟨?_, exact_slope_accepted 1 0 0, ?_⟩
  · change (25 : Rat) = (quadratic 1 0 0 5 - quadratic 1 0 0 0).abs
    rw [Rat.abs_of_nonneg (by unfold quadratic; grind)]
    unfold quadratic
    grind
  · intro h
    have h' := h.2.1
    rw [quadratic_centered 1 0 0 _ (by grind)] at h'
    rw [show (0 : Rat) - 25 / 5 = -5 by grind, Rat.abs_neg,
        Rat.abs_of_nonneg (by grind)] at h'
    grind

end OperatorGoals.V03

namespace OperatorGoals.V04

/-!
固定两列 u = (1,1,-1,-1)、v = (1,-1,1,-1)。目标为 a·u + b·v。
完整模型可用原系数精确拟合。删除 v 后只允许拟合 t·u。
-/

def energy (a b : Rat) : Rat :=
  (a + b)^2 + (a - b)^2 + (-a + b)^2 + (-a - b)^2

def residual (a b t : Rat) : Rat := energy (a - t) b

theorem orthogonal_energy (a b : Rat) :
    energy a b = 4 * (a^2 + b^2) := by
  unfold energy
  grind

/-- 删除第二列后重拟合，最小残差平方和为 4 b²，且 t = a 取到下界。 -/
theorem best_without_second (a b : Rat) :
    residual a b a = 4 * b^2 ∧ ∀ t, 4 * b^2 ≤ residual a b t := by
  constructor
  · unfold residual
    rw [orthogonal_energy]
    grind
  · intro t
    unfold residual
    rw [orthogonal_energy]
    have h : 0 ≤ (a - t)^2 := Lean.Grind.OrderedRing.sq_nonneg
    grind

/-- 两列均值均为 0。要求目标能量为正，排除常量目标的未定义 R²。 -/
def dropR2 (a b : Rat) (_ : 0 < energy a b) : Rat :=
  1 - (1 - residual a b a / energy a b)

theorem no_drop_if_unused (a : Rat) (h : 0 < energy a 0) :
    dropR2 a 0 h = 0 := by
  have he : energy a 0 ≠ 0 := by grind
  have hz : residual a 0 a = 0 * energy a 0 := by
    rw [(best_without_second a 0).1]
    grind
  unfold dropR2
  rw [hz, Rat.mul_div_cancel he]
  grind

/-- 同一对特征、同一拟合器，仅改变生成标签的第二个系数。 -/
theorem target_changes_contribution :
    dropR2 1 1 (by unfold energy; grind) = 1 / 2 ∧
    dropR2 1 0 (by unfold energy; grind) = 0 := by
  constructor
  · unfold dropR2 residual energy
    grind
  · apply no_drop_if_unused

/-- 每项需保留基线和删减后的得分，负对照允许出现接近零的负值。 -/
structure Scores where
  full : Rat
  reduced : Rat
  reportedDrop : Rat

def Acceptance (primary control : Scores) (tolerance : Rat) : Prop :=
  primary.reportedDrop = primary.full - primary.reduced ∧
  control.reportedDrop = control.full - control.reduced ∧
  0 ≤ tolerance ∧ control.reportedDrop.abs ≤ tolerance

theorem negative_control_allowed :
    Acceptance ⟨1, 1/2, 1/2⟩ ⟨1/2, 501/1000, -1/1000⟩ (1/1000) := by
  unfold Acceptance
  dsimp only
  rw [show (-1 : Rat) / 1000 = -(1 / 1000) by grind, Rat.abs_neg,
      Rat.abs_of_nonneg (by grind)]
  grind

end OperatorGoals.V04
