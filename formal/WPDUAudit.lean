import Std

/-!
# WPDU 完备性审查的精确反例与修复目标

以下是有理数模型，不执行 PyTorch 或 FFT。数值对照见 tests/check_wpdu_completeness.py。
-/

namespace WPDUAudit

def energy (x : Rat × Rat) : Rat := x.1 ^ 2 + x.2 ^ 2

def blend (γ x y : Rat) : Rat := (1 - γ) * x + γ * y

/-- 两条分支的能量均不超过 1。用了两个不同的合法门值后，输出能量超过 1.96。
    第二条分支含实现中的 1 / (1 + 10⁻⁶) 范数修正。 -/
theorem coordinate_gate_expands :
    let g : Rat := 1 / 100
    let h : Rat := 99 / 100
    let a : Rat := 1000000 / 1000001
    0 < g ∧ g < 1 ∧ 0 < h ∧ h < 1 ∧
    energy (1, 0) = 1 ∧ energy (0, a) ≤ 1 ∧
    196 / 100 < energy (blend g 1 0, blend h 0 a) := by
  decide +kernel

/-- 共享标量门能直接使用同一个凸组合上界。 -/
theorem shared_gate_contracts (γ : Rat) (x y : Rat × Rat)
    (hg : 0 ≤ γ) (hg' : γ ≤ 1) (hx : energy x ≤ 1) (hy : energy y ≤ 1) :
    energy (blend γ x.1 y.1, blend γ x.2 y.2) ≤ 1 := by
  have id : energy (blend γ x.1 y.1, blend γ x.2 y.2) =
      (1 - γ) * energy x + γ * energy y -
        γ * (1 - γ) * energy (x.1 - y.1, x.2 - y.2) := by
    simp only [energy, blend]
    grind
  have hn : 0 ≤ energy (x.1 - y.1, x.2 - y.2) := by
    have ha : 0 ≤ (x.1 - y.1) ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
    have hb : 0 ≤ (x.2 - y.2) ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
    simp only [energy]
    grind
  rw [id]
  have h1 : (1 - γ) * energy x ≤ (1 - γ) * 1 :=
    Rat.mul_le_mul_of_nonneg_left hx (by grind)
  have h2 : γ * energy y ≤ γ * 1 := Rat.mul_le_mul_of_nonneg_left hy hg
  have h3 : 0 ≤ γ * (1 - γ) * energy (x.1 - y.1, x.2 - y.2) :=
    Rat.mul_nonneg (Rat.mul_nonneg hg (by grind)) hn
  grind

/-- 单通道、两个等幅位置的非零纯态。a² 是每个位置的原始概率质量。 -/
def traceAfterShift (mass ε : Rat) : Rat := 2 * mass / (2 * mass + ε)

/-- 只要 ε 严格为正，分母加 ε 就破坏迹为 1 的前提。 -/
theorem shifted_trace_lt_one (mass ε : Rat) (hm : 0 < mass) (he : 0 < ε) :
    traceAfterShift mass ε < 1 := by
  unfold traceAfterShift
  apply (Rat.div_lt_iff (by grind : 0 < 2 * mass + ε)).mpr
  grind

/-- 取 a = 10⁻³、ε = 10⁻⁶。两个对角元与相干项均为 1/3，
    对角区分度截断为零，可见度平方只剩 4/9。 -/
theorem pure_state_shift :
    let mass : Rat := 1 / 1000000
    let p := traceAfterShift mass mass / 2
    p = 1 / 3 ∧ max 0 (4 * p ^ 2 - 1) = 0 ∧ 4 * p ^ 2 = 4 / 9 ∧
    traceAfterShift mass 0 = 1 := by
  decide +kernel

/-- 门控后以输入块范数为上限。只有超限时才除法，此时分母必为正。 -/
def scaleTo (limit actual : Rat) : Rat :=
  if actual > limit then limit / actual else 1

/-- 对任意一对非负范数，投影精确保留未超限的结果，并约束平方范数。
    只在单块上使用此结论，不需要读取其他样本、其他块的范数。 -/
theorem projected_energy_bound (limit actual : Rat)
    (hl : 0 ≤ limit) (ha : 0 ≤ actual) :
    scaleTo limit actual * actual = min limit actual ∧
    (scaleTo limit actual * actual) ^ 2 ≤ limit ^ 2 := by
  unfold scaleTo
  split
  · rename_i over
    rw [Rat.div_mul_cancel (by grind : actual ≠ 0)]
    grind
  · rw [Rat.one_mul]
    have h : 0 ≤ (limit - actual) * (limit + actual) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind

/-- 输入和候选读出的每个元素都是一个时间步的能量，余额初值为零。
    每一步最多使用当前及更早输入的能量，余额留给未来。 -/
def spend (balance : Rat) (steps : List (Rat × Rat)) : Rat :=
  match steps with
  | [] => 0
  | (input, cost) :: rest =>
    let available := balance + input
    min available cost + spend (max 0 (available - cost)) rest

/-- 对任意有限前缀，输出能量不超过初始余额与该前缀的输入能量和。
    递推仅依赖前缀。将此结论逐层应用时取初始余额为零。 -/
theorem prefix_budget (steps : List (Rat × Rat)) (balance : Rat) (hb : 0 ≤ balance) :
    spend balance steps ≤ balance + (steps.map Prod.fst).sum := by
  induction steps generalizing balance with
  | nil => simpa [spend, Rat.add_zero] using hb
  | cons pair rest ih =>
    obtain ⟨input, cost⟩ := pair
    have h := ih (max 0 (balance + input - cost)) (by grind)
    simp only [spend, List.map_cons, List.sum_cons]
    grind

/-- 非零二位置纯态取消分母偏移后，归一化结果与振幅缩放无关。 -/
theorem trace_unshifted (mass : Rat) (hm : 0 < mass) : traceAfterShift mass 0 = 1 := by
  unfold traceAfterShift
  rw [Rat.add_zero]
  simpa only [Rat.one_mul] using (Rat.mul_div_cancel (a := 1) (by grind : 2 * mass ≠ 0))

end WPDUAudit
