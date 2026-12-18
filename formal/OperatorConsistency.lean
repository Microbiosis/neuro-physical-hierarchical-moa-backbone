import Std

/-!
# OP-01　四个门控的参数一致性

对应 HybridPhysicalMoABlock.forward_with_boundary 和 backward_analytical。
固定各分支的值和局部导数，考察一次输出与反传的标量分量。所有量用有理数表示。
权重是 sigmoid 后的有效值。模型采用 sigmoid 的导数公式，不实现指数运算。
-/

namespace OperatorGoals.OP01

inductive Stage where
  | s0 | s1 | s3 | s6
  deriving DecidableEq

abbrev Channels := Stage → Rat

structure Sample where
  x : Rat
  upstream : Rat
  value : Channels
  dx : Channels
  dp : Channels

structure Result where
  y : Rat
  dx : Rat
  dp : Channels
  dGate : Channels

def dot (w v : Channels) : Rat :=
  w .s0 * v .s0 + w .s1 * v .s1 + w .s3 * v .s3 + w .s6 * v .s6

/-- 取残差连接的一条对角分量，参数导数逐分支、逐坐标比较。 -/
def evaluate (w : Channels) (s : Sample) : Result where
  y := s.x + dot w s.value
  dx := s.upstream * (1 + dot w s.dx)
  dp := fun i => s.upstream * w i * s.dp i
  dGate := fun i => s.upstream * s.value i * w i * (1 - w i)

/-- 每次只激活一路。只比较各路恰好抵消的混合输出会漏掉参数错配。 -/
def isolate (i : Stage) : Sample where
  x := 0
  upstream := 1
  value := fun j => if j = i then 1 else 0
  dx := fun _ => 0
  dp := fun _ => 0

theorem isolated_value (w : Channels) (i : Stage) :
    (evaluate w (isolate i)).y = w i := by
  cases i <;> simp [evaluate, isolate, dot] <;> grind

/-- 在分支数据相同的前提下，四个隔离读数足以判定混合层的所有输出和导数。 -/
theorem four_probes_iff (trained reference : Channels) :
    (∀ i, (evaluate trained (isolate i)).y = (evaluate reference (isolate i)).y) ↔
    (∀ s, evaluate trained s = evaluate reference s) := by
  constructor
  · intro h
    have heq : trained = reference := by
      funext i
      simpa only [isolated_value] using h i
    rw [heq]
    exact fun _ => rfl
  · intro h i
    exact congrArg Result.y (h (isolate i))

/-- 训练、单门改写或加载权重后，仍从旧副本求值会被相应的隔离输入检出。 -/
theorem stale_gate_detected (before after : Channels) (i : Stage) (h : before i ≠ after i) :
    (evaluate before (isolate i)).y ≠ (evaluate after (isolate i)).y := by
  simpa only [isolated_value] using h

/-- 实测目标。误差取完整张量的最大绝对差，缺失值和非有限值都映射为 none。 -/
def within (err : Option Rat) : Prop :=
  ∃ e, err = some e ∧ 0 ≤ e ∧ e ≤ 1 / 10000000000

inductive Change where
  | edit (i : Stage) | optimizerStep | reload

structure Errors where
  output : Option Rat
  inputGrad : Option Rat
  paramGrad : Option Rat

def Acceptance (run : Change → Errors) : Prop :=
  ∀ c, within (run c).output ∧ within (run c).inputGrad ∧ within (run c).paramGrad

/-- 只需一次输出超差就能否决验收，无需假定其余未测梯度通过。 -/
theorem reject_output_drift (run : Change → Errors) (c : Change) (e : Rat)
    (observed : (run c).output = some e) (large : 1 / 10000000000 < e) :
    ¬ Acceptance run := by
  intro ok
  obtain ⟨_, h, _, _⟩ := (ok c).1
  grind

end OperatorGoals.OP01
