import Std

/-!
# 零旋转轴与零偏振向量的验收目标

对应 docs/OPERATOR_ISSUES.md 的 OP-02、OP-03。以有理数做精确代数运算。
超越函数仅使用给定的系数或恒等式。整块输入梯度、参数梯度的有限性及
不同执行路径的一致性仍需运行浮点测试，本文件不模拟自动微分引擎。
-/

namespace OperatorGoals.OP02

/-- 一阶双数表示常数项与沿指定方向的一阶系数，乘法舍弃二次及以上项。 -/
structure Dual where
  value : Rat
  slope : Rat

def Dual.add (x y : Dual) : Dual := ⟨x.value + y.value, x.slope + y.slope⟩
def Dual.sub (x y : Dual) : Dual := ⟨x.value - y.value, x.slope - y.slope⟩
def Dual.mul (x y : Dual) : Dual :=
  ⟨x.value * y.value, x.slope * y.value + x.value * y.slope⟩

local infixl:65 " +₁ " => Dual.add
local infixl:65 " -₁ " => Dual.sub
local infixl:70 " *₁ " => Dual.mul

def const (x : Rat) : Dual := ⟨x, 0⟩

/-- 罗德里格斯旋转的第三分量。其余分量可由坐标循环置换得到。 -/
def rotatedZ (x y z α β : Dual) (u v w : Rat) : Dual :=
  let dot := x *₁ const u +₁ y *₁ const v +₁ z *₁ const w
  let sq := x *₁ x +₁ y *₁ y +₁ z *₁ z
  const w +₁ α *₁ (x *₁ const v -₁ y *₁ const u) +₁ β *₁ (dot *₁ z -₁ sq *₁ const w)

/-- 轴为零时前向保持原值。一阶项只取决于 α(0) = 1，系数的斜率可任意。 -/
theorem zero_axis (dx dy dz u v w dα : Rat) (β : Dual) :
    rotatedZ ⟨0, dx⟩ ⟨0, dy⟩ ⟨0, dz⟩ ⟨1, dα⟩ β u v w =
      ⟨w, dx * v - dy * u⟩ := by
  simp only [rotatedZ, const, Dual.add, Dual.sub, Dual.mul, Dual.mk.injEq]
  grind

/-- 对 r = (0,1,0)，任意方向的一阶项是 dx，故梯度为 (1,0,0)。 -/
theorem probe_gradient (dx dy dz : Rat) :
    (rotatedZ ⟨0, dx⟩ ⟨0, dy⟩ ⟨0, dz⟩ (const 1) (const (1 / 2)) 0 1 0).slope =
      dx * 1 + dy * 0 + dz * 0 := by
  rw [show const 1 = ⟨1, 0⟩ from rfl, zero_axis]
  grind

/-- 沿第一轴扰动。两个旋转系数均以轴长平方为自变量。 -/
def probe (α β : Rat → Rat) (h : Rat) : Rat :=
  (rotatedZ (const h) (const 0) (const 0)
    (const (α (h ^ 2))) (const (β (h ^ 2))) 0 1 0).value

/-- 中心差分恰为 α(h²)。有限步长的结果无需等于 1，收敛还需 α 在零点连续。 -/
theorem centered_difference (α β : Rat → Rat) (h : Rat) (hne : h ≠ 0) :
    (probe α β h - probe α β (-h)) / (2 * h) = α (h ^ 2) := by
  have eval (t : Rat) : probe α β t = α (t ^ 2) * t := by
    simp only [probe, rotatedZ, const, Dual.add, Dual.sub, Dual.mul]
    grind
  rw [eval, eval, show (-h) ^ 2 = h ^ 2 by grind]
  have hden : 2 * h ≠ 0 := by grind
  grind

end OperatorGoals.OP02

namespace OperatorGoals.OP03

/-- 先保护根号内的量。原点分支约定前向 (1,0)，反向对任意方向返回零。 -/
def safeSquare (x y : Rat) : Rat :=
  if x = 0 ∧ y = 0 then 1 else x ^ 2 + y ^ 2

theorem safe_square_positive (x y : Rat) : 0 < safeSquare x y := by
  have hx : 0 ≤ x ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
  have hy : 0 ≤ y ^ 2 := Lean.Grind.OrderedRing.sq_nonneg
  unfold safeSquare
  split
  · grind
  · by_cases h : x = 0
    · have h' : 0 < y ^ 2 := Lean.Grind.OrderedRing.sq_pos (by grind)
      grind
    · have h' : 0 < x ^ 2 := Lean.Grind.OrderedRing.sq_pos h
      grind

/-- ρ 由调用方提供。下面的定理要求它满足正平方根的代数条件。 -/
def direction (x y ρ : Rat) : Rat × Rat :=
  if x = 0 ∧ y = 0 then (1, 0) else (x / ρ, y / ρ)

/-- 非零点的方向导数取切向投影除以长度。原点的回退策略不主张可微性。 -/
def tangent (x y ρ dx dy : Rat) : Rat × Rat :=
  if x = 0 ∧ y = 0 then (0, 0) else
    let (c, s) := direction x y ρ
    let dρ := c * dx + s * dy
    ((dx - c * dρ) / ρ, (dy - s * dρ) / ρ)

theorem zero_fallback (dx dy : Rat) :
    safeSquare 0 0 = 1 ∧ direction 0 0 1 = (1, 0) ∧ tangent 0 0 1 dx dy = (0, 0) := by
  simp [safeSquare, direction, tangent]

theorem direction_unit (x y ρ : Rat) (hp : 0 < ρ) (hr : ρ ^ 2 = safeSquare x y) :
    (direction x y ρ).1 ^ 2 + (direction x y ρ).2 ^ 2 = 1 := by
  unfold direction
  unfold safeSquare at hr
  split <;> grind

/-- 二维压缩矩阵的辛条件等价于行列式为 1。 -/
theorem squeeze_determinant (x y ρ a b : Rat) (hp : 0 < ρ)
    (hr : ρ ^ 2 = safeSquare x y) (hab : a ^ 2 - b ^ 2 = 1) :
    let (c, s) := direction x y ρ
    (a - b * c) * (a + b * c) - (-b * s) ^ 2 = 1 := by
  have hu := direction_unit x y ρ hp hr
  dsimp only
  grind

theorem tangent_orthogonal (x y ρ dx dy : Rat) (hp : 0 < ρ)
    (hr : ρ ^ 2 = safeSquare x y) :
    let (c, s) := direction x y ρ
    let (dc, ds) := tangent x y ρ dx dy
    c * dc + s * ds = 0 := by
  have hu := direction_unit x y ρ hp hr
  dsimp only [tangent]
  split <;> grind

/-- 非零点沿任意扰动，径向变化与方向变化可重建输入的一阶增量。 -/
theorem differential_decomposition (x y ρ dx dy : Rat) (hp : 0 < ρ)
    (hne : ¬ (x = 0 ∧ y = 0)) :
    let (c, s) := direction x y ρ
    let (dc, ds) := tangent x y ρ dx dy
    let dρ := c * dx + s * dy
    dρ * c + ρ * dc = dx ∧ dρ * s + ρ * ds = dy := by
  simp only [tangent, ite_eq_right hne]
  grind

/-- 正横轴上的纵向灵敏度按长度倒数增长，有限回退无法给出邻域统一上界。 -/
theorem transverse_slope (h : Rat) (hp : 0 < h) :
    tangent h 0 h 0 1 = (0, 1 / h) := by
  simp [tangent, direction, Rat.ne_of_gt hp]
  grind

theorem near_origin_probe :
    tangent (1 / 1000000) 0 (1 / 1000000) 0 1 = (0, 1000000) := by
  rw [transverse_slope _ (by grind)]
  grind

end OperatorGoals.OP03
