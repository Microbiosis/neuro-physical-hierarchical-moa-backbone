import Std

/-!
# OP-04 至 OP-07 的训练接口目标

本文件给出一组可选的修复规格，参见 docs/OPERATOR_ISSUES.md。
有理数运算精确。这里没有执行 Python、模拟自动微分或实现通信后端。
-/

namespace OperatorGoals
namespace OP04

/-! ## 停止门

训练时给门控线性得分增加平方辅助损失。x 是一个特征，t 是外部给定的目标得分。
推理时单独执行硬停止，保留已停止位置的输出。
-/

def loss (w b x t : Rat) : Rat := (w * x + b - t) ^ 2

def gradient (w b x t : Rat) : Rat × Rat :=
  let e := w * x + b - t
  (2 * e * x, 2 * e)

def update (w b x t rate : Rat) : Rat × Rat :=
  let g := gradient w b x t
  (w - rate * g.1, b - rate * g.2)

/-- 对任意方向和步长，中心差分的分子恰好等于两倍步长乘方向导数。 -/
theorem gradient_check (w b x t u v h : Rat) :
    loss (w + h*u) (b + h*v) x t - loss (w - h*u) (b - h*v) x t =
      2*h * ((gradient w b x t).1 * u + (gradient w b x t).2 * v) := by
  simp only [loss, gradient]
  grind

/-- 非零特征、非零误差和正学习率保证权重与偏置都更新。 -/
theorem both_change (w b x t rate : Rat)
    (hx : x ≠ 0) (he : w*x + b ≠ t) (hr : 0 < rate) :
    (update w b x t rate).1 ≠ w ∧ (update w b x t rate).2 ≠ b := by
  have hn : rate ≠ 0 := by grind
  have hz : w*x + b - t ≠ 0 := by grind
  have hg : 2 * (w*x + b - t) ≠ 0 := by
    rw [Ne, Rat.mul_eq_zero]
    grind
  have h₁ : rate * (2 * (w*x + b - t) * x) ≠ 0 := by
    rw [Ne, Rat.mul_eq_zero, Rat.mul_eq_zero]
    grind
  have h₂ : rate * (2 * (w*x + b - t)) ≠ 0 := by
    rw [Ne, Rat.mul_eq_zero]
    grind
  simp only [update, gradient]
  grind

/-- 单位特征、学习率 1/8 时，更新使辅助损失变成原来的四分之一。 -/
theorem loss_quarter (w b t : Rat) :
    let p := update w b 1 t (1/8)
    4 * loss p.1 p.2 1 t = loss w b 1 t := by
  simp only [loss, update, gradient]
  grind

variable {α : Type} {n : Nat}

/-- 第二个返回值只统计初次提议后的额外整批计算次数。 -/
def refine (step : (Fin n → α) → Fin n → α) (stop : (Fin n → α) → Fin n → Bool) :
    Nat → (Fin n → Bool) → (Fin n → α) → (Fin n → α) × Nat
  | 0, _, x => (x, 0)
  | k+1, past, x =>
    let done := fun i => past i || stop x i
    if ∀ i, done i = true then (x, 0)
    else
      let y := step x
      let rest := refine step stop k done (fun i => if done i then x i else y i)
      (rest.1, rest.2 + 1)

variable (step : (Fin n → α) → Fin n → α) (stop : (Fin n → α) → Fin n → Bool)

theorem all_stop (k : Nat) (past : Fin n → Bool) (x : Fin n → α)
    (h : ∀ i, (past i || stop x i) = true) :
    refine step stop k past x = (x, 0) := by
  cases k with
  | zero => rfl
  | succ k => rw [refine, ite_eq_left h]

/-- 其他位置任意变化，已经停下的位置在全部剩余轮次中保持原值。 -/
theorem stopped_stays (k : Nat) (past : Fin n → Bool) (x : Fin n → α)
    (i : Fin n) (h : (past i || stop x i) = true) :
    (refine step stop k past x).1 i = x i := by
  induction k generalizing past x with
  | zero => rfl
  | succ k ih =>
    simp only [refine]
    split
    · rfl
    · rw [ih _ _ (by simp [h])]
      simp [h]

end OP04

namespace OP05

/-! ## 旧版解离算子的分区

建议按连续的头等分，每区至少一头，屏障表按分区对索引。先校验再构造索引。
输入宽度、头数、分区数均以自然数表示，负数应在解析配置时拒绝。
-/

def Valid (d heads parts : Nat) : Prop :=
  0 < d ∧ 0 < heads ∧ 0 < parts ∧ heads ∣ d ∧ parts ∣ heads

variable {d heads parts : Nat}

theorem width_pos (ok : Valid d heads parts) : 0 < heads / parts :=
  Nat.div_pos (Nat.le_of_dvd ok.2.1 ok.2.2.2.2) ok.2.2.1

theorem exact_cover (ok : Valid d heads parts) : parts * (heads / parts) = heads := by
  rw [Nat.mul_comm, Nat.div_mul_cancel ok.2.2.2.2]

def groupOf (ok : Valid d heads parts) (i : Fin heads) : Fin parts :=
  ⟨i.val / (heads / parts), by
    rw [Nat.div_lt_iff_lt_mul (width_pos ok), exact_cover ok]
    exact i.isLt⟩

/-- 每个分区都能找到对应的首个头。 -/
theorem every_group_used (ok : Valid d heads parts) (g : Fin parts) :
    ∃ i : Fin heads, groupOf ok i = g := by
  have h := Nat.mul_lt_mul_of_pos_right g.isLt (width_pos ok)
  rw [exact_cover ok] at h
  refine ⟨⟨g.val * (heads / parts), h⟩, Fin.ext ?_⟩
  exact Nat.mul_div_cancel _ (width_pos ok)

/-- 任一分区对都能被头对访问，避免屏障表出现不可达的行列。 -/
theorem every_barrier_used (ok : Valid d heads parts) (a b : Fin parts) :
    ∃ i j : Fin heads, (groupOf ok i, groupOf ok j) = (a, b) := by
  obtain ⟨i, hi⟩ := every_group_used ok a
  obtain ⟨j, hj⟩ := every_group_used ok b
  exact ⟨i, j, by rw [hi, hj]⟩

theorem sample_configs :
    Valid 256 8 4 ∧ Valid 8 2 1 ∧ Valid 8 2 2 ∧
    ¬Valid 8 2 0 ∧ ¬Valid 8 2 4 ∧ ¬Valid 8 3 1 ∧ ¬Valid 8 4 3 := by
  unfold Valid
  decide

theorem sample_mapping :
    groupOf (d := 8) (heads := 2) (parts := 1) (by unfold Valid; decide) 0 =
      groupOf (d := 8) (heads := 2) (by unfold Valid; decide) 1 ∧
    groupOf (d := 8) (heads := 2) (parts := 2) (by unfold Valid; decide) 0 ≠
      groupOf (d := 8) (heads := 2) (by unfold Valid; decide) 1 := by
  decide

end OP05

namespace OP06

/-! ## CPU 回退的类型和形状

假设当前 NumPy 入口支持 FP16、FP32 和 FP64。前向的输入、参数和反向的上游
梯度都放在参数列表中。每个输出分别指定应当恢复的形状和类型。
-/

inductive DType where
  | bf16 | fp16 | fp32 | fp64
  deriving DecidableEq

structure Layout where
  shape : List Nat
  dtype : DType

def promote (x : Layout) : Layout :=
  if x.dtype = .bf16 then { x with dtype := .fp32 } else x

def toArray (x : Layout) : Option Layout :=
  if x.dtype = .bf16 then none else some x

def convert : List Layout → Option (List Layout)
  | [] => some []
  | x :: xs => do
    let a ← toArray x
    let rest ← convert xs
    return a :: rest

/-- 直接转换时，任意一个 BF16 参数都能使整批失败。 -/
theorem raw_failure (xs : List Layout) (x : Layout) (hx : x ∈ xs) (hb : x.dtype = .bf16) :
    convert xs = none := by
  induction xs with
  | nil => contradiction
  | cons y ys ih =>
    rcases List.mem_cons.mp hx with rfl | h
    · simp [convert, toArray, hb]
    · rw [convert, ih h]
      cases toArray y <;> rfl

theorem promoted_conversion (xs : List Layout) :
    convert (xs.map promote) = some (xs.map promote) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have he : toArray (promote x) = some (promote x) := by
      cases x with
      | mk s t => cases t <;> rfl
    simp [convert, he, ih]

/-- kernel 只描述单项输出的布局。形状错误拒绝返回，类型按目标张量回转。 -/
def fallback (xs : List Layout) (kernel : List Layout → Layout) (target : Layout) :
    Option Layout := do
  let args ← convert (xs.map promote)
  let y := kernel args
  if y.shape = target.shape then return { y with dtype := target.dtype } else none

theorem restore_iff (xs : List Layout) (kernel : List Layout → Layout) (target : Layout) :
    fallback xs kernel target = some target ↔
      (kernel (xs.map promote)).shape = target.shape := by
  unfold fallback
  rw [promoted_conversion]
  cases target
  simp

/-- 仅检验位布局。BF16 的 16 位放入 FP32 的高 16 位，不引入低位噪声。
    该往返仅限未计算的原始位串，不假设计算后的低精度舍入无损。 -/
def widen (bits : Fin 65536) : Fin 4294967296 :=
  ⟨bits.val * 65536, by omega⟩

theorem exact_embedding (bits : Fin 65536) :
    (widen bits).val / 65536 = bits.val ∧ (widen bits).val % 65536 = 0 := by
  simp only [widen]
  omega

end OP06

namespace OP07

/-! ## 双进程分片更新

两进程对梯度求和，不取平均。假定每轮都能从重组参数计算两份局部梯度。
模拟无动量、无权重衰减的逐元素随机梯度下降，通信按索引精确传输。
-/

abbrev Weights (n : Nat) := Fin n → Rat
def width (n : Nat) : Nat := (n+1) / 2
abbrev Shards (n : Nat) := Fin 2 → Fin (width n) → Rat
abbrev Gradients (n : Nat) := Fin 2 → Weights n → Weights n

variable {n : Nat}

def scatter (w : Weights n) : Shards n :=
  fun rank j =>
    let k := rank.val * width n + j.val
    if h : k < n then w ⟨k,h⟩ else 0

def gather (s : Shards n) : Weights n :=
  fun i =>
    if h : i.val < width n then s 0 ⟨i.val,h⟩
    else s 1 ⟨i.val - width n, by unfold width at *; omega⟩

theorem gather_scatter (w : Weights n) : gather (scatter w) = w := by
  funext i
  unfold gather
  split
  · simp [scatter]
  · rename_i h
    simp [scatter, Nat.add_sub_of_le (Nat.le_of_not_lt h)]

def fullStep (rate : Rat) (grad : Gradients n) (w : Weights n) : Weights n :=
  fun i => w i - rate * (grad 0 w i + grad 1 w i)

/-- 每个进程只把与本地参数同形状的两份梯度切片相加、更新。 -/
def shardStep (rate : Rat) (grad : Gradients n) (s : Shards n) : Shards n :=
  let w := gather s
  let left := scatter (grad 0 w)
  let right := scatter (grad 1 w)
  fun rank j => s rank j - rate * (left rank j + right rank j)

theorem step_commutes (rate : Rat) (grad : Gradients n) (w : Weights n) :
    shardStep rate grad (scatter w) = scatter (fullStep rate grad w) := by
  funext rank j
  simp only [shardStep, gather_scatter, scatter, fullStep]
  split
  · rfl
  · grind

/-- 两轮的学习率、输入批次可变，第二轮梯度依赖第一轮重新聚合后的参数。 -/
theorem two_rounds (a b : Rat) (g h : Gradients n) (w : Weights n) :
    let s₁ := shardStep a g (scatter w)
    let s₂ := shardStep b h s₁
    gather s₁ = fullStep a g w ∧
    gather s₂ = fullStep b h (fullStep a g w) ∧
    s₂ = scatter (fullStep b h (fullStep a g w)) := by
  simp only [step_commutes, gather_scatter, and_self]

/-- 奇数长度 2k+1 时，第二个进程的末尾是补齐槽。两轮更新后其值仍为零。 -/
theorem odd_padding (k : Nat) (a b : Rat) (g h : Gradients (2*k+1))
    (w : Weights (2*k+1)) :
    let j : Fin (width (2*k+1)) := ⟨k, by unfold width; omega⟩
    let s₁ := shardStep a g (scatter w)
    let s₂ := shardStep b h s₁
    s₁ 1 j = 0 ∧ s₂ 1 j = 0 := by
  have hp : ¬ (width (2*k+1) + k < 2*k+1) := by unfold width; omega
  simp [step_commutes, scatter, hp]

end OP07

end OperatorGoals
