import Std

/-!
# 算子自检与归档的验收规格

对应 docs/OPERATOR_ISSUES.md 的 V-01、V-02、V-05。有限残差以有理数表示，
非有限值显式分类。输入是已解析的指标、依赖错误及日志记录。这里验证判定规则，
不验证 Python 的浮点转换、异常归类、日志解析或实际运行结果。
-/

namespace OperatorGoals
namespace V01

inductive Nonfinite where
  | nan | posInf | negInf

inductive Value where
  | finite (x : Rat)
  | nonfinite (kind : Nonfinite)

structure Metric where
  key : String
  value : Value

/-- 沿用命令行的严格小于 10⁻⁵ 判据。展示量不参加判定。 -/
def accepts (m : Metric) : Bool :=
  m.key.endsWith "_magnitude" ||
    match m.value with
    | .finite x => decide (x.abs < 1 / 100000)
    | .nonfinite _ => false

def failures (name : String) (ms : List Metric) : List (String × String) :=
  (ms.filter (fun m => !accepts m)).map (fun m => (name, m.key))

theorem rejected_is_reported {m : Metric} {ms : List Metric} (name : String)
    (hm : m ∈ ms) (bad : accepts m = false) :
    ms.all accepts = false ∧ (name, m.key) ∈ failures name ms := by
  constructor
  · exact List.all_eq_false.mpr ⟨m, hm, by simp [bad]⟩
  · exact List.mem_map.mpr ⟨m, List.mem_filter.mpr ⟨hm, by simp [bad]⟩, rfl⟩

theorem reject_nonfinite (k : String) (kind : Nonfinite)
    (residual : k.endsWith "_magnitude" = false) :
    accepts ⟨k, .nonfinite kind⟩ = false := by
  simp [accepts, residual]

theorem reject_outside (k : String) (x : Rat)
    (residual : k.endsWith "_magnitude" = false) (large : 1 / 100000 ≤ x.abs) :
    accepts ⟨k, .finite x⟩ = false := by
  simp [accepts, residual]
  grind

theorem display_ignored (ms : List Metric) (k : String) (x : Value)
    (display : k.endsWith "_magnitude" = true) :
    (⟨k, x⟩ :: ms).all accepts = ms.all accepts := by
  simp [accepts, display]

theorem order_independent {xs ys : List Metric} (h : xs.Perm ys) (name : String) :
    xs.all accepts = ys.all accepts ∧ (failures name xs).Perm (failures name ys) :=
  ⟨h.all_eq, (h.filter _).map _⟩

end V01

namespace V02

inductive Mode where
  | normal | strict
  deriving DecidableEq

/-- 已执行的指标、缺失的依赖及内部错误分列。允许表精确到检查项和依赖名。 -/
structure Check where
  name : String
  metrics : List V01.Metric
  missing : List String
  errors : List String

abbrev Allowed := List (String × String)

def passes (mode : Mode) (allowed : Allowed) (c : Check) : Bool :=
  c.metrics.all V01.accepts && c.errors.isEmpty &&
    c.missing.all (fun dep => decide (mode = .normal ∧ (c.name, dep) ∈ allowed))

def exitCode (mode : Mode) (allowed : Allowed) (checks : List Check) : Nat :=
  if checks.all (passes mode allowed) then 0 else 1

variable {mode : Mode} {allowed : Allowed} {checks : List Check} {c : Check}

theorem passes_iff :
    passes mode allowed c = true ↔
      (∀ m ∈ c.metrics, V01.accepts m = true) ∧ c.errors = [] ∧
      (∀ dep ∈ c.missing, mode = .normal ∧ (c.name, dep) ∈ allowed) := by
  simp [passes, List.all_eq_true, List.isEmpty_iff, and_assoc]

theorem failed_check_forces_exit (hc : c ∈ checks) (bad : passes mode allowed c ≠ true) :
    exitCode mode allowed checks = 1 := by
  have h := List.all_eq_false.mpr ⟨c, hc, bad⟩
  simp [exitCode, h]

/-- 任意位置的一项失败都会传到退出码，包括同项另有可选依赖缺失时。 -/
theorem partial_skip_cannot_mask (mode : Mode) (allowed : Allowed) (hc : c ∈ checks)
    {m : V01.Metric} (hm : m ∈ c.metrics) (bad : V01.accepts m = false) :
    exitCode mode allowed checks = 1 ∧ (c.name, m.key) ∈ V01.failures c.name c.metrics := by
  refine ⟨failed_check_forces_exit hc ?_, (V01.rejected_is_reported c.name hm bad).2⟩
  intro h
  exact Bool.eq_false_iff.mp bad ((passes_iff.mp h).1 m hm)

theorem internal_error_fails (mode : Mode) (allowed : Allowed) (hc : c ∈ checks)
    (h : c.errors ≠ []) : exitCode mode allowed checks = 1 :=
  failed_check_forces_exit hc fun ok => h (passes_iff.mp ok).2.1

theorem unapproved_or_strict_fails (hc : c ∈ checks) {dep : String} (hd : dep ∈ c.missing)
    (blocked : mode = .strict ∨ (c.name, dep) ∉ allowed) : exitCode mode allowed checks = 1 := by
  apply failed_check_forces_exit hc
  intro ok
  obtain ⟨hm, ha⟩ := (passes_iff.mp ok).2.2 dep hd
  rcases blocked with strict | denied
  · simp [strict] at hm
  · exact denied ha

theorem normal_allows_optional
    (good : ∀ item ∈ checks, (∀ m ∈ item.metrics, V01.accepts m = true) ∧
      item.errors = [] ∧ ∀ dep ∈ item.missing, (item.name, dep) ∈ allowed) :
    exitCode .normal allowed checks = 0 := by
  apply ite_eq_left
  apply List.all_eq_true.mpr
  intro item hi
  obtain ⟨metrics, clean, optional⟩ := good item hi
  exact passes_iff.mpr ⟨metrics, clean, fun dep hd => ⟨rfl, optional dep hd⟩⟩

end V02

namespace V05

/-- 每条路径必须记录验证方式及结果，或给出跳过原因。 -/
inductive Method where
  | standaloneImport | familyImport | selfTest

inductive Result where
  | ran (method : Method) (passed : Bool)
  | skipped (reason : String)

structure Row where
  path : String
  result : Result

structure Archive where
  revision : String
  rows : List Row

def documented (row : Row) : Bool :=
  match row.result with
  | .ran _ _ => true
  | .skipped reason => decide (reason ≠ "")

/-- 清单和记录均以规范化的相对路径为键。完整归档也可以如实记录失败和跳过。 -/
def complete (rev : String) (expected : List String) (log : Archive) : Bool :=
  decide (rev ≠ "" ∧ log.revision = rev ∧ expected.Nodup ∧
    (log.rows.map Row.path).Perm expected) && log.rows.all documented

def allPassed (rev : String) (expected : List String) (log : Archive) : Bool :=
  complete rev expected log && log.rows.all (fun row =>
    match row.result with
    | .ran _ passed => passed
    | .skipped _ => false)

variable {rev : String} {expected : List String} {log : Archive}

theorem complete_iff :
    complete rev expected log = true ↔
      rev ≠ "" ∧ log.revision = rev ∧ expected.Nodup ∧ (log.rows.map Row.path).Nodup ∧
      (∀ path, path ∈ log.rows.map Row.path ↔ path ∈ expected) ∧
      (∀ row ∈ log.rows, documented row = true) := by
  simp only [complete, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  constructor
  · rintro ⟨⟨v, ver, uniq, perm⟩, docs⟩
    exact ⟨v, ver, uniq, perm.nodup_iff.mpr uniq, fun _ => perm.mem_iff, docs⟩
  · rintro ⟨v, ver, uniq, rows, paths, docs⟩
    exact ⟨⟨v, ver, uniq, (List.perm_ext_iff_of_nodup rows uniq).mpr paths⟩, docs⟩

theorem wrong_count_rejected (mismatch : log.rows.length ≠ expected.length) :
    complete rev expected log = false := by
  apply Bool.eq_false_iff.mpr
  intro ok
  simp only [complete, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact mismatch (by simpa using ok.1.2.2.2.length_eq)

theorem skipped_not_passed {row : Row} {reason : String} (hr : row ∈ log.rows)
    (hs : row.result = .skipped reason) : allPassed rev expected log = false := by
  apply Bool.eq_false_iff.mpr
  intro h
  simp only [allPassed, Bool.and_eq_true, List.all_eq_true] at h
  have ok := h.2 row hr
  simp [hs] at ok

/-- 即使数量相同、版本一致且每条记录成功，重复路径也不能补足缺失路径。 -/
theorem count_alone_insufficient (rev a b : String) :
    let row : Row := ⟨a, .ran .standaloneImport true⟩
    let archive : Archive := ⟨rev, [row, row]⟩
    archive.rows.length = [a, b].length ∧ complete rev [a, b] archive = false := by
  refine ⟨rfl, Bool.eq_false_iff.mpr ?_⟩
  intro ok
  have unique := (complete_iff.mp ok).2.2.2.1
  simp at unique

end V05
end OperatorGoals
