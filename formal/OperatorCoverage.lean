import OperatorChecks
import OperatorGeometry
import OperatorMetrics

/-!
# 补充验收条件

对半精度偏振回退，分别证明单位方向和半角相位的局部导数上界。
自检和隔离归档另核对必检清单，第五维另核对两个严格阈值。见 docs/OPERATOR_VERIFICATION_GAPS.md。
-/

namespace OperatorGoals.Coverage

/-- 只讨论数值范围，未对浮点舍入或整块反向传播建模。 -/
theorem transverse_exceeds_half_range :
    (65504 : Rat) < (OP03.tangent (1 / 1000000) 0 (1 / 1000000) 0 1).2 := by
  rw [OP03.near_origin_probe]
  dsimp only
  grind

/-- FP16 的最小正规数为 2⁻¹⁴。这里以偏移后的坐标作为输入。
    第二个分量表示反向采用的方向导数，阈值上采用常规分支，不主张分段函数在边界可微。 -/
def halfStokes (x y ρ dx dy : Rat) : (Rat × Rat) × (Rat × Rat) :=
  if x^2 + y^2 < (1 / 16384)^2 then ((1, 0), (0, 0))
  else (OP03.direction x y ρ, OP03.tangent x y ρ dx dy)

/-- 对非负半径，比较平方和等价于严格比较半径，等号归常规分支。 -/
theorem half_regime (x y ρ : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    x^2 + y^2 < (1 / 16384)^2 ↔ ρ < 1 / 16384 := by
  have scale : 0 < ρ + 1 / 16384 := by grind
  constructor
  · intro small
    apply Classical.byContradiction
    intro h
    have h' := Rat.mul_le_mul_of_nonneg_right (show (1 / 16384 : Rat) ≤ ρ by grind)
        (show 0 ≤ ρ + 1 / 16384 by grind)
    grind
  · intro small
    have h' := Rat.mul_lt_mul_of_pos_right small scale
    grind

theorem half_fallback (x y ρ dx dy : Rat) (small : x^2 + y^2 < (1 / 16384)^2) :
    halfStokes x y ρ dx dy = ((1, 0), (0, 0)) := by
  simp [halfStokes, small]

theorem half_regular (x y ρ dx dy : Rat) (large : (1 / 16384)^2 ≤ x^2 + y^2) :
    halfStokes x y ρ dx dy = (OP03.direction x y ρ, OP03.tangent x y ρ dx dy) := by
  simp [halfStokes, show ¬ x^2 + y^2 < (1 / 16384)^2 by grind]

theorem half_direction_unit (x y ρ dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    let (c, s) := (halfStokes x y ρ dx dy).1
    c^2 + s^2 = 1 := by
  dsimp only
  unfold halfStokes
  split
  · grind
  · exact OP03.direction_unit x y ρ (by grind) (by unfold OP03.safeSquare; split <;> grind)

/-- 两个分支都保留压缩矩阵的行列式。 -/
theorem half_squeeze_determinant (x y ρ dx dy a b : Rat) (hp : 0 ≤ ρ)
    (hr : ρ^2 = x^2 + y^2) (hab : a^2 - b^2 = 1) :
    let (c, s) := (halfStokes x y ρ dx dy).1
    (a - b*c) * (a + b*c) - (-b*s)^2 = 1 := by
  have unit := half_direction_unit x y ρ dx dy hp hr
  dsimp only at unit ⊢
  grind

/-- 纵轴上从内侧逼近阈值时，回退方向与阈值处的方向不同。 -/
theorem half_cutoff_jump (r : Rat) (hr : 0 ≤ r) (small : r < 1 / 16384) :
    (halfStokes 0 r r 1 0).1 = (1, 0) ∧
    (halfStokes 0 (1 / 16384) (1 / 16384) 1 0).1 = (0, 1) := by
  rw [half_fallback 0 r r 1 0 ((half_regime 0 r r hr (by grind)).mpr small)]
  decide +kernel

/-- 通过叉积表达单位方向的有符号转动率，只用半径平方。
    即使 (x,y) 的长度不是有理数，这个表达式也可以直接检查。 -/
def halfAngularRate (x y dx dy : Rat) : Rat :=
  if x^2 + y^2 < (1 / 16384)^2 then 0 else (x*dy - y*dx) / (x^2 + y^2)

/-- 不用给出有理半径也能辨别回退。常规分支取扰动 (-y,x)，转动率恰好为 1。 -/
theorem half_angular_zero_iff (x y : Rat) :
    (∀ dx dy, halfAngularRate x y dx dy = 0) ↔ x^2 + y^2 < (1 / 16384)^2 := by
  by_cases small : x^2 + y^2 < (1 / 16384)^2
  · simp [halfAngularRate, small]
  · have pos : 0 < x^2 + y^2 := by grind
    have probe : halfAngularRate x y (-y) x = 1 := by
      simp only [halfAngularRate, ite_eq_right small]
      grind
    constructor
    · intro all
      have h := all (-y) x
      grind
    · exact fun h => (small h).elim

/-- 两个上界都无需假设半径有有理平方根。 -/
theorem half_angular_bound (x y dx dy : Rat) :
    let a := halfAngularRate x y dx dy
    a^2 ≤ 16384^2 * (dx^2 + dy^2) ∧ (a/2)^2 ≤ 8192^2 * (dx^2 + dy^2) := by
  dsimp only [halfAngularRate]
  split
  · have hx : 0 ≤ dx^2 := Lean.Grind.OrderedRing.sq_nonneg
    have hy : 0 ≤ dy^2 := Lean.Grind.OrderedRing.sq_nonneg
    grind
  · have low : (1 / 16384 : Rat)^2 ≤ x^2 + y^2 := by grind
    have radial : 0 ≤ (x*dx + y*dy)^2 := Lean.Grind.OrderedRing.sq_nonneg
    have identity : (x*dy - y*dx)^2 + (x*dx + y*dy)^2 = (x^2 + y^2)*(dx^2 + dy^2) := by
      grind
    exact scale low (show (x*dy - y*dx)^2 ≤ (x^2 + y^2)*(dx^2 + dy^2) by grind)
where
  scale {q w e : Rat} (low : (1 / 16384)^2 ≤ q) (cross : w^2 ≤ q*e) :
      (w/q)^2 ≤ 16384^2 * e ∧ (w/q/2)^2 ≤ 8192^2 * e := by
    have pos : 0 < q := by grind
    have energy : q * (w/q)^2 ≤ e := by
      apply Classical.byContradiction
      intro bad
      have h := Rat.mul_lt_mul_of_pos_left (show e < q * (w/q)^2 by grind) pos
      have eq : q * (q * (w/q)^2) = w^2 := by grind
      grind
    have bound := Rat.mul_le_mul_of_nonneg_right low
        (show 0 ≤ (w/q)^2 from Lean.Grind.OrderedRing.sq_nonneg)
    grind

/-- 半角相位的局部微分。这里不对 atan2 的分支切线或分段边界作可微性断言。 -/
def halfPhaseTangent (x y ρ dx dy : Rat) : Rat :=
  let ((c, s), (dc, ds)) := halfStokes x y ρ dx dy
  (c * ds - s * dc) / 2

theorem half_phase_fallback (x y ρ dx dy : Rat) (small : x^2 + y^2 < (1 / 16384)^2) :
    halfPhaseTangent x y ρ dx dy = 0 := by
  simp [halfPhaseTangent, half_fallback x y ρ dx dy small]
  decide +kernel

theorem half_phase_regular (x y ρ dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2)
    (large : (1 / 16384)^2 ≤ x^2 + y^2) :
    halfPhaseTangent x y ρ dx dy = (x * dy - y * dx) / (2 * ρ^2) := by
  have ne : ¬(x = 0 ∧ y = 0) := by grind
  have pos : 0 < ρ := by grind
  unfold halfPhaseTangent
  rw [half_regular x y ρ dx dy large]
  simp [OP03.tangent, OP03.direction, ne]
  grind

/-- 连接方向向量的切向导数、半角相位导数和无根号的转动率。 -/
theorem half_rates (x y ρ dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    let (dc, ds) := (halfStokes x y ρ dx dy).2
    dc^2 + ds^2 = (halfAngularRate x y dx dy)^2 ∧
      halfPhaseTangent x y ρ dx dy = halfAngularRate x y dx dy / 2 := by
  dsimp only
  by_cases small : x^2 + y^2 < (1 / 16384)^2
  · simp [halfAngularRate, small, half_fallback x y ρ dx dy small, half_phase_fallback x y ρ dx dy small]
    decide +kernel
  · have large : (1 / 16384)^2 ≤ x^2 + y^2 := by grind
    have phase : halfPhaseTangent x y ρ dx dy = halfAngularRate x y dx dy / 2 := by
      rw [half_phase_regular x y ρ dx dy hp hr large]
      simp only [halfAngularRate, ite_eq_right small, hr]
      grind
    refine ⟨?_, phase⟩
    have pos : 0 < ρ := by grind
    have hρ : ρ^2 = OP03.safeSquare x y := by unfold OP03.safeSquare; split <;> grind
    have unit := OP03.direction_unit x y ρ pos hρ
    have orth := OP03.tangent_orthogonal x y ρ dx dy pos hρ
    dsimp only [halfPhaseTangent] at phase
    rw [half_regular x y ρ dx dy large] at phase ⊢
    exact component _ _ _ _ _ unit orth phase
where
  component (c s dc ds a : Rat) (unit : c^2 + s^2 = 1) (orth : c*dc + s*ds = 0)
      (rate : (c*ds - s*dc)/2 = a/2) : dc^2 + ds^2 = a^2 := by
    have h : (c*ds - s*dc)^2 + (c*dc + s*ds)^2 = (c^2 + s^2)*(dc^2 + ds^2) := by grind
    rw [unit, orth, show c*ds - s*dc = a by grind] at h
    grind

/-- 局部灵敏度至多为 16384，不能由此推出任意损失或批次下整块梯度有界。 -/
theorem half_tangent_bound (x y ρ dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    let (dc, ds) := (halfStokes x y ρ dx dy).2
    dc^2 + ds^2 ≤ 16384^2 * (dx^2 + dy^2) := by
  dsimp only
  rw [(half_rates x y ρ dx dy hp hr).1]
  exact (half_angular_bound x y dx dy).1

theorem half_phase_bound (x y ρ dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    (halfPhaseTangent x y ρ dx dy)^2 ≤ 8192^2 * (dx^2 + dy^2) := by
  rw [(half_rates x y ρ dx dy hp hr).2]
  exact (half_angular_bound x y dx dy).2

/-- 扰动的欧氏长度至多为 1 时，两项局部导数的平方都严格低于 FP16 范围上限的平方。 -/
theorem half_unit_in_range (x y ρ dx dy : Rat) (hp : 0 ≤ ρ)
    (hr : ρ^2 = x^2 + y^2) (step : dx^2 + dy^2 ≤ 1) :
    let (dc, ds) := (halfStokes x y ρ dx dy).2
    dc^2 + ds^2 < 65504^2 ∧ (halfPhaseTangent x y ρ dx dy)^2 < 65504^2 := by
  have h := half_tangent_bound x y ρ dx dy hp hr
  have h' := half_phase_bound x y ρ dx dy hp hr
  dsimp only at h ⊢
  grind

/-- 正横轴阈值处，单位纵向扰动同时达到两个上界。 -/
theorem half_at_cutoff :
    halfStokes (1 / 16384) 0 (1 / 16384) 0 1 = ((1, 0), (0, 16384)) ∧
    halfPhaseTangent (1 / 16384) 0 (1 / 16384) 0 1 = 8192 := by
  decide +kernel

/-- 上游系数可放大局部导数。例如同一点按四倍累计时，已超出 FP16 上限。 -/
theorem half_scaled_exceeds_range :
    (65504 : Rat) < 4 * (halfStokes (1 / 16384) 0 (1 / 16384) 0 1).2.2 := by
  rw [half_at_cutoff.1]
  decide +kernel

/-- projectedFP16 表示送入偏振保护的投影张量实际为 FP16。
    外层是否启用自动混合精度不能决定此标志。 -/
def projectedStokes (projectedFP16 : Bool) (x y ρ dx dy : Rat) : (Rat × Rat) × (Rat × Rat) :=
  if projectedFP16 then halfStokes x y ρ dx dy
  else (OP03.direction x y ρ, OP03.tangent x y ρ dx dy)

/-- 非零向量总有变化方向，取垂直扰动 (-y,x) 即可。 -/
theorem transverse_nonzero (x y ρ : Rat) (hp : 0 < ρ) (ne : ¬ (x = 0 ∧ y = 0)) :
    OP03.tangent x y ρ (-y) x ≠ (0, 0) := by
  have h : OP03.tangent x y ρ (-y) x = (-y/ρ, x/ρ) := by
    simp [OP03.tangent, OP03.direction, ne]
    grind
  rw [h]
  simp
  grind

/-- 精确刻画回退区。单个方向的导数为零不足以辨别回退，需量化所有扰动。 -/
theorem projected_fallback_iff (projectedFP16 : Bool) (x y ρ : Rat)
    (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    (∀ dx dy, projectedStokes projectedFP16 x y ρ dx dy = ((1, 0), (0, 0))) ↔
      (x = 0 ∧ y = 0) ∨ (projectedFP16 = true ∧ ρ < 1 / 16384) := by
  have regime := half_regime x y ρ hp hr
  constructor
  · intro all
    by_cases zero : x = 0 ∧ y = 0
    · exact Or.inl zero
    have pos : 0 < ρ := by
      have h := OP03.safe_square_positive x y
      simp [OP03.safeSquare, zero] at h
      grind
    have active := transverse_nonzero x y ρ pos zero
    have probe := congrArg Prod.snd (all (-y) x)
    cases projectedFP16
    · exact False.elim (active probe)
    · refine Or.inr ⟨rfl, ?_⟩
      apply Classical.byContradiction
      intro large
      have outside : (1 / 16384)^2 ≤ x^2 + y^2 := by grind
      simp only [projectedStokes, ↓reduceIte, half_regular x y ρ (-y) x outside] at probe
      exact active probe
  · rintro (⟨rfl, rfl⟩ | ⟨rfl, small⟩) dx dy
    · have small : (0 : Rat)^2 + 0^2 < (1 / 16384)^2 := by decide +kernel
      cases projectedFP16 <;> simp [projectedStokes, half_fallback 0 0 ρ dx dy small,
        OP03.direction, OP03.tangent]
    · exact half_fallback x y ρ dx dy (regime.mpr small)

/-- 在其他投影精度下，正横轴上任意非零小半径仍给出倒数斜率。 -/
theorem non_half_transverse (r : Rat) (hr : 0 < r) :
    (projectedStokes false r 0 r 0 1).2 = (0, 1 / r) :=
  OP03.transverse_slope r hr

/-- 对写回分量的绝对值 m，用理想分量的平方 p 检验绝对误差预算 e。
    区间两端都非负，避免要求理想分量本身可表示为有理数。 -/
def componentFits (p m e : Rat) : Prop :=
  0 ≤ m ∧ (max 0 (m - e))^2 ≤ p ∧ p ≤ (m + e)^2

/-- 若两个分量各自的总误差不超过 e，长度上界至多放宽 2e。
    误差预算是条件，需对实际读数另外检验。 -/
theorem rounded_pair_bound {p q m n L e : Rat} (hl : 0 ≤ L) (he : 0 ≤ e)
    (bound : p + q ≤ L^2) (a : componentFits p m e) (b : componentFits q n e) :
    m^2 + n^2 ≤ (L + 2*e)^2 := by
  have hp : 0 ≤ p := Rat.le_trans Lean.Grind.OrderedRing.sq_nonneg a.2.1
  have hq : 0 ≤ q := Rat.le_trans Lean.Grind.OrderedRing.sq_nonneg b.2.1
  have h1 := component a hl he (show p ≤ L^2 by grind)
  have h2 := component b hl he (show q ≤ L^2 by grind)
  have h : 0 ≤ e^2 := Lean.Grind.OrderedRing.sq_nonneg
  grind
where
  component {p m L e : Rat} (a : componentFits p m e) (hl : 0 ≤ L) (he : 0 ≤ e)
      (hp : p ≤ L^2) : m^2 ≤ p + 2*L*e + e^2 := by
    obtain ⟨hm, low, _⟩ := a
    rw [Rat.max_def] at low
    split at low
    · have diff : m - e ≤ L := by
        apply Classical.byContradiction
        intro large
        have h : L < m - e := by grind
        have h1 := Rat.mul_lt_mul_of_pos_right h (show 0 < m - e by grind)
        have h2 := Rat.mul_le_mul_of_nonneg_left (show L ≤ m - e by grind) hl
        grind
      have h := Rat.mul_le_mul_of_nonneg_right diff he
      grind
    · have h := Rat.mul_nonneg hl he
      have h1 := Rat.mul_le_mul_of_nonneg_left (show m ≤ e by grind) hm
      have h2 := Rat.mul_le_mul_of_nonneg_right (show m ≤ e by grind) he
      grind

/-- 横向单位扰动的方向导数、半角相位梯度的理想长度平方。
    使用半径平方 q，同样覆盖半径不是有理数的情形。 -/
theorem ideal_probe_bounds (x y : Rat) (large : (1 / 16384)^2 ≤ x^2 + y^2) :
    let q := x^2 + y^2
    y^4/q^3 + x^2*y^2/q^3 ≤ 16384^2 ∧
      y^2/(4*q^2) + x^2/(4*q^2) ≤ 8192^2 := by
  have pos : 0 < x^2 + y^2 := by grind
  have bound := (half_angular_bound x y 1 0).1
  have outside : ¬ x^2 + y^2 < (1 / 16384)^2 := by grind
  simp only [halfAngularRate, ite_eq_right outside] at bound
  dsimp only
  constructor
  · have h : y^4/(x^2+y^2)^3 + x^2*y^2/(x^2+y^2)^3 =
        ((x*0 - y*1)/(x^2+y^2))^2 := by grind
    rw [h]
    grind
  · have h : y^2/(4*(x^2+y^2)^2) + x^2/(4*(x^2+y^2)^2) = 1/(4*(x^2+y^2)) := by grind
    rw [h]
    apply Classical.byContradiction
    intro bad
    have h1 := Rat.mul_lt_mul_of_pos_right (show 8192^2 < 1/(4*(x^2+y^2)) by grind) pos
    have h2 : 1/(4*(x^2+y^2)) * (x^2+y^2) = 1/4 := by grind
    grind

/-- 第一象限的实测探针。按方向导数和相位梯度各自的符号检验分量。
    预算覆盖从理想值到最终写回值的总误差。 -/
def writtenProbe (x y dc ds tx ty directionError phaseError : Rat) : Prop :=
  let q := x^2 + y^2
  0 ≤ x ∧ 0 ≤ y ∧ (1 / 16384)^2 ≤ q ∧
    componentFits (y^4/q^3) dc directionError ∧ componentFits (x^2*y^2/q^3) (-ds) directionError ∧
    componentFits (y^2/(4*q^2)) (-tx) phaseError ∧ componentFits (x^2/(4*q^2)) ty phaseError

/-- 采用实测网格的分量误差上取整。两项结论均以误差条件成立为前提。 -/
theorem written_probe_bounds {x y dc ds tx ty : Rat} (ok : writtenProbe x y dc ds tx ty 5 3) :
    dc^2 + ds^2 ≤ 16394^2 ∧ tx^2 + ty^2 ≤ 8198^2 := by
  obtain ⟨_, _, large, a, b, c, f⟩ := ok
  have h := ideal_probe_bounds x y large
  have hd := rounded_pair_bound (by decide +kernel) (by decide +kernel) h.1 a b
  have ht := rounded_pair_bound (by decide +kernel) (by decide +kernel) h.2 c f
  rw [show (16384 : Rat) + 2*5 = 16394 by decide +kernel, show (-ds)^2 = ds^2 by grind] at hd
  rw [show (8192 : Rat) + 2*3 = 8198 by decide +kernel, show (-tx)^2 = tx^2 by grind] at ht
  exact ⟨hd, ht⟩

/-- 逐分量舍入后，向量长度可能略大于精确算术上界。 -/
theorem rounded_counterexample :
    writtenProbe (13 / 16777216) (1 / 16384) 16384 (-208) (-8192) 104 4 2 ∧
      (16384 : Rat)^2 < 16384^2 + (-208)^2 ∧ (8192 : Rat)^2 < (-8192)^2 + 104^2 := by
  unfold writtenProbe componentFits
  decide +kernel

/-- 两个网格实测值超过只按最后一次舍入估算的 4 和 2。坐标含单精度横向偏移。 -/
theorem intermediate_error_counterexamples :
    (let x : Rat := 1914647 / 137438953472
     let y : Rat := 1011 / 16777216
     ¬ componentFits (y^4 / (x^2+y^2)^3) 15344 4) ∧
    (let x : Rat := 6944535 / 137438953472
     let y : Rat := 983 / 16777216
     ¬ componentFits (y^2 / (4*(x^2+y^2)^2)) 4896 2) := by
  unfold componentFits
  decide +kernel

/-- 传入半角相位的上游梯度为 t，两坐标的反向梯度由偏移后的平方半径确定。 -/
def halfPhaseGradient (x y t : Rat) : Rat × Rat :=
  let q := x^2 + y^2
  if q < (1 / 16384)^2 then (0, 0) else (-y*t/(2*q), x*t/(2*q))

/-- 分别以 (a,b) 和 t 反向传播。单位方向的雅可比矩阵对称，转置作用仍用 halfStokes。
    两个内积恒等式对任意输入扰动成立，故给出的向量确实是对应分支的反向梯度。 -/
theorem half_pullback_pairing (x y ρ a b t dx dy : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2) :
    let (gx, gy) := (halfStokes x y ρ a b).2
    let (tx, ty) := halfPhaseGradient x y t
    let (dc, ds) := (halfStokes x y ρ dx dy).2
    gx*dx + gy*dy = a*dc + b*ds ∧ tx*dx + ty*dy = t * halfPhaseTangent x y ρ dx dy := by
  dsimp only
  rw [(half_rates x y ρ dx dy hp hr).2]
  unfold halfPhaseGradient halfAngularRate halfStokes
  dsimp only
  split
  · dsimp only
    grind
  · simp only [OP03.tangent]
    split <;> dsimp only <;> grind

/-- 半角梯度的长度上界为上游绝对值的 8192 倍，无需假设半径是有理数。 -/
theorem half_phase_gradient_bound (x y t : Rat) :
    let (tx, ty) := halfPhaseGradient x y t
    tx^2 + ty^2 ≤ 8192^2 * t^2 := by
  dsimp only [halfPhaseGradient]
  have ht : 0 ≤ t^2 := Lean.Grind.OrderedRing.sq_nonneg
  split
  · dsimp only
    grind
  · have large : (1 / 16384)^2 ≤ x^2 + y^2 := by grind
    have pos : 0 < x^2 + y^2 := by grind
    have h := Rat.mul_le_mul_of_nonneg_right (ideal_probe_bounds x y large).2 ht
    dsimp only
    grind

/-- 两处偏振投影分别采用各自的上游梯度界。结论为精确算术下局部反向梯度的长度界。 -/
theorem half_pullback_in_range (x y ρ a b t : Rat) (hp : 0 ≤ ρ) (hr : ρ^2 = x^2 + y^2)
    (unitLimit : a^2 + b^2 ≤ (2047 / 512)^2) (phaseLimit : t^2 ≤ (2047 / 256)^2) :
    let (gx, gy) := (halfStokes x y ρ a b).2
    let (tx, ty) := halfPhaseGradient x y t
    gx^2 + gy^2 ≤ 65504^2 ∧ tx^2 + ty^2 ≤ 65504^2 := by
  have hd := half_tangent_bound x y ρ a b hp hr
  have ht := half_phase_gradient_bound x y t
  dsimp only at hd ht ⊢
  grind

/-- 正横轴阈值处达到两项界，沿纵轴继续放大就超出最大有限值。 -/
theorem half_pullback_at_cutoff (b t : Rat) :
    (halfStokes (1 / 16384) 0 (1 / 16384) 0 b).2 = (0, 16384*b) ∧
    halfPhaseGradient (1 / 16384) 0 t = (0, 8192*t) := by
  rw [half_regular _ _ _ _ _ (by decide +kernel)]
  simp [OP03.tangent, OP03.direction, halfPhaseGradient]
  grind

/-- 调用方提供独立的必检清单，名称是规范化后的 P 编号。 -/
def hasResidual (c : V02.Check) : Prop :=
  ∃ m ∈ c.metrics, m.key.endsWith "_magnitude" = false ∧ m.key.startsWith "skipped" = false

def fullAudit (expected : List String) (checks : List V02.Check) : Prop :=
  expected ≠ [] ∧ expected.Nodup ∧ (checks.map V02.Check.name).Perm expected ∧
  V02.exitCode .strict [] checks = 0 ∧ ∀ c ∈ checks, hasResidual c

theorem required_check_has_result {expected : List String} {checks : List V02.Check}
    (ok : fullAudit expected checks) {name : String} (required : name ∈ expected) :
    ∃ c ∈ checks, c.name = name ∧ hasResidual c ∧ V02.passes .strict [] c = true := by
  obtain ⟨_, _, perm, success, results⟩ := ok
  obtain ⟨c, item, id⟩ := List.mem_map.mp (perm.mem_iff.mpr required)
  refine ⟨c, item, id, results c item, ?_⟩
  apply Classical.byContradiction
  intro bad
  exact Nat.zero_ne_one (success.symm.trans (V02.failed_check_forces_exit item bad))

/-- 原退出码只消费收到的检查项，空清单和空结果都能通过。 -/
theorem missing_evidence :
    V02.exitCode .strict [] [] = 0 ∧ ¬ fullAudit ["P42"] [] ∧
    V02.exitCode .strict [] [⟨"P42", [], [], []⟩] = 0 ∧
    ¬ fullAudit ["P42"] [⟨"P42", [], [], []⟩] := by
  refine ⟨rfl, ?_, rfl, ?_⟩
  · intro ok
    have := required_check_has_result ok (name := "P42") (by simp)
    simp at this
  · intro ok
    have := required_check_has_result ok (name := "P42") (by simp)
    simp [hasResidual] at this

/-- 完整评分另要求等权目标下降超过 0.020 且零权重负对照绝对值小于 0.001。 -/
def scoresPass (primary control : V04.Scores) : Prop :=
  V04.Acceptance primary control (1 / 1000) ∧
  1 / 50 < primary.reportedDrop ∧ control.reportedDrop.abs < 1 / 1000

theorem unchanged_primary :
    V04.Acceptance ⟨1, 1, 0⟩ ⟨1, 1, 0⟩ (1 / 1000) ∧
    ¬ scoresPass ⟨1, 1, 0⟩ ⟨1, 1, 0⟩ := by
  unfold scoresPass V04.Acceptance
  dsimp only
  rw [Rat.abs_of_nonneg (by grind)]
  grind

theorem equality_at_cutoff {primary control : V04.Scores}
    (edge : primary.reportedDrop = 1 / 50 ∨ control.reportedDrop.abs = 1 / 1000) :
    ¬ scoresPass primary control := by
  rintro ⟨_, h₁, h₂⟩
  grind

/-- 布尔位只表示是否执行自检。单文件或族导入的区别由原始日志解析器单独核对。 -/
def executed (row : V05.Row) : String × Bool :=
  (row.path, match row.result with
    | .ran .selfTest _ => true
    | _ => false)

def matchesPlan (rev : String) (plan : List (String × Bool)) (log : V05.Archive) : Bool :=
  !plan.isEmpty && V05.allPassed rev (plan.map Prod.fst) log &&
    decide ((log.rows.map executed).Perm plan)

theorem required_self_test {rev path : String} {plan : List (String × Bool)} {log : V05.Archive}
    (ok : matchesPlan rev plan log = true) (required : (path, true) ∈ plan) :
    ∃ row ∈ log.rows, row.path = path ∧ row.result = .ran .selfTest true := by
  simp only [matchesPlan, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨_, passed⟩, perm⟩ := ok
  obtain ⟨row, item, eq⟩ := List.mem_map.mp (perm.mem_iff.mpr required)
  simp only [V05.allPassed, Bool.and_eq_true, List.all_eq_true] at passed
  have success := passed.2 row item
  refine ⟨row, item, ?_⟩
  cases h : row.result with
  | skipped reason => simp [h] at success
  | ran method accepted =>
    cases method <;> simp [executed, h] at eq success ⊢ <;> simp_all

theorem import_only :
    let log : V05.Archive := ⟨"rev", [⟨"a.py", .ran .standaloneImport true⟩]⟩
    V05.allPassed "rev" ["a.py"] log = true ∧
    matchesPlan "rev" [("a.py", true)] log = false := by
  decide

/-! ## 时滞算子的七组参数梯度

对连续形状 [7, B, D] 的缓冲区验证合法坐标的地址。精确求和以有理数为模型，
显卡上浮点求和的重复性由同设备上的独立回归检查。
-/

def gradSlot {B D : Nat} (g : Fin 7) (b : Fin B) (d : Fin D) : Nat :=
  (g.val * B + b.val) * D + d.val

theorem slot_in_bounds {B D : Nat} (g : Fin 7) (b : Fin B) (d : Fin D) :
    gradSlot g b d < 7 * B * D := by
  have bound (i n m j : Nat) (hi : i < n) (hj : j < m) : i * m + j < n * m := by
    have h := Nat.mul_le_mul_right m (Nat.succ_le_of_lt hi)
    rw [Nat.succ_mul] at h
    omega
  exact bound _ _ _ _ (bound _ _ _ _ g.isLt b.isLt) d.isLt

theorem slot_unique {B D : Nat} (g g' : Fin 7) (b b' : Fin B) (d d' : Fin D)
    (eq : gradSlot g b d = gradSlot g' b' d') :
    g = g' ∧ b = b' ∧ d = d' := by
  have unpack {n x y i j : Nat} (hi : i < n) (hj : j < n)
      (h : x * n + i = y * n + j) : x = y ∧ i = j := by
    have hn : n > 0 := by omega
    rw [Nat.mul_comm x n, Nat.mul_comm y n] at h
    constructor
    · simpa only [Nat.mul_add_div hn, Nat.div_eq_of_lt hi, Nat.div_eq_of_lt hj,
        Nat.add_zero] using congrArg (fun t => t / n) h
    · simpa only [Nat.mul_add_mod, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] using
        congrArg (fun t => t % n) h
  obtain ⟨row, col⟩ := unpack d.isLt d'.isLt eq
  obtain ⟨group, sample⟩ := unpack b.isLt b'.isLt row
  exact ⟨Fin.ext group, Fin.ext sample, Fin.ext col⟩

/-- 同一参数与通道的各样本贡献各计一次，精确总和不依赖批次的遍历顺序。 -/
theorem batch_sum_perm {B D : Nat} (v : Fin 7 → Fin B → Fin D → Rat)
    (g : Fin 7) (d : Fin D) {xs ys : List (Fin B)} (h : xs.Perm ys) :
    (xs.map (fun b => v g b d)).sum = (ys.map (fun b => v g b d)).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]
  | swap a b l =>
    simp only [List.map_cons, List.sum_cons]
    grind
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

end OperatorGoals.Coverage
