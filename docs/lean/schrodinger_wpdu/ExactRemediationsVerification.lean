/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.Normed.Algebra.Exponential
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.GroupTheory.Perm.Basic
public import SchrodingerWPDUMathlib
public import NonIdealizedErrorBounds
public import PhysicalAxiomsCalculus

/-!
# Exact Remediations Under Original Physical Axioms and Exact Calculus

This module formally verifies the five exact remediation schemes that resolve
every kernel-proved obstruction from `NonIdealizedErrorBounds.lean` and
`PhysicalAxiomsCalculus.lean`:

1. **Exact Low-Rank Matrix Exponential (Eliminates Cayley Finite-Δt Error)**:
   * `low_rank_hamiltonian_hermitian`: `H = Q * M * Qᴴ` is Hermitian for `Mᴴ = M`.
   * `low_rank_exp_exact_identity`: For orthonormal columns `Qᴴ * Q = 1`,
     `exp(-i t Q M Qᴴ) = 1 + Q * (exp(-i t M) - 1) * Qᴴ` identically.
   * `low_rank_exp_unitary_group_ode`: Exact unitarity, one-parameter group law
     `U(t₁ + t₂) = U(t₁) * U(t₂)`, and exact Schrödinger ODE `HasDerivAt`.
2. **Zero-Iteration Exact Birkhoff Parameterization (Eliminates Sinkhorn Defect)**:
   * `birkhoff_convex_perm_doubly_stochastic`: Convex combinations of permutation
     matrices are strictly doubly stochastic (`ε = 0`).
   * `birkhoff_convex_perm_l2_contraction`: Strict `ℓ²` contraction `‖M x‖₂² ≤ ‖x‖₂²`.
   * `unistochastic_doubly_stochastic_and_contraction`: For any unitary `U`,
     `M_{ij} = ‖U_{ij}‖²` is strictly doubly stochastic and `ℓ²`-contractive.
3. **Exact Calculus Forward-Backward Consistency (Eliminates STE Mismatch)**:
   * `fast_sigmoid_step_exact_hasDerivAt`: Smooth `F_β(u)` has exact classical
     derivative `β / (2 (1 + β |u|)²)` everywhere (including `u = 0`).
   * `born_bernoulli_expected_loss_hasDerivAt`: Stochastic Born Bernoulli expected
     loss `p(u) L₁ + (1 - p(u)) L₀` is strictly classically differentiable.
4. **Block Joint Exponential & Exact Floquet Evolution (Resolves Strang Defect)**:
   * `block_joint_hamiltonian_exact_evolution`: Joint `exp(-i t (T + V))` is
     strictly unitary and satisfies the exact joint Schrödinger ODE (zero BCH error).
   * `floquet_piecewise_exact_unitary`: Symmetric Floquet time-ordered composition
     `exp(-i (Δt/2) T) * exp(-i Δt V) * exp(-i (Δt/2) T)` is strictly unitary.
5. **Stinespring Unitary Dilation & Lindblad Master Equation (Resolves Born Collapse)**:
   * `stinespring_cnot_unitary`: Controlled-copy gate `U_SE` on `Fin n × Fin n`
     is strictly unitary.
   * `stinespring_dilation_pure_and_partial_trace`: `U_SE (|ψ⟩ ⊗ |0⟩)` has unit
     joint purity `Tr(ρ_SE²) = 1`, and its exact partial trace over `E` equals
     `diag(‖ψ_k‖²)` identically.
   * `lindblad_dephasing_exact_ode_and_limit`: Analytical dephasing trajectory
     satisfies the exact GKSL/Lindblad ODE `HasDerivAt`, preserves unit trace,
     and converges to `diag(ρ₀)` as `t → +∞` (`γ > 0`).
-/

public section

namespace ExactRemediationsVerification

open Matrix BigOperators Filter Topology
open scoped Matrix.Norms.Operator

/-! ### Part 1: Exact Low-Rank Matrix Exponential (Eliminating Cayley Error) -/

/-- Exact continuous-time matrix exponential propagator `U(t) = exp(-i t H)`. -/
noncomputable def exactPropagator {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    Matrix (Fin n) (Fin n) ℂ :=
  NormedSpace.exp (t • (-(Complex.I • H)))

/-- Exact unitarity of `exactPropagator H t` for Hermitian `H`. -/
lemma exactPropagator_unitary {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ)
    (hH : Hᴴ = H) (t : ℝ) :
    (exactPropagator H t)ᴴ * exactPropagator H t = 1 ∧
    exactPropagator H t * (exactPropagator H t)ᴴ = 1 := by
  unfold exactPropagator
  rw [PhysicalAxiomsCalculus.exp_conjTranspose]
  have hA : (t • (-(Complex.I • H)))ᴴ = -(t • (-(Complex.I • H))) := by
    rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_neg, Matrix.conjTranspose_smul, hH]
    simp [smul_neg]
  rw [hA]
  constructor
  · have h1 := NormedSpace.exp_add_of_commute
      (Commute.neg_left (Commute.refl (t • (-(Complex.I • H)))))
    rw [neg_add_cancel, NormedSpace.exp_zero] at h1
    exact h1.symm
  · have h2 := NormedSpace.exp_add_of_commute
      (Commute.neg_right (Commute.refl (t • (-(Complex.I • H)))))
    rw [add_neg_cancel, NormedSpace.exp_zero] at h2
    exact h2.symm

/-- Exact Schrödinger ODE for `exactPropagator H`. -/
lemma exactPropagator_ode {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    HasDerivAt (exactPropagator H) (-(Complex.I • H) * exactPropagator H t) t := by
  unfold exactPropagator
  have h := hasDerivAt_exp_smul_const (-(Complex.I • H)) t
  have hcomm : Commute (NormedSpace.exp (t • (-(Complex.I • H)))) (-(Complex.I • H)) :=
    (Commute.smul_left (Commute.refl _) t).exp_left
  rw [← hcomm.eq]
  exact h

/-- Low-rank Hermitian Hamiltonian `H = Q * M * Qᴴ` is Hermitian whenever `Mᴴ = M`. -/
theorem low_rank_hamiltonian_hermitian {d r : ℕ}
    (Q : Matrix (Fin d) (Fin r) ℂ) (M : Matrix (Fin r) (Fin r) ℂ)
    (hM : Mᴴ = M) :
    (Q * M * Qᴴ)ᴴ = Q * M * Qᴴ := by
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
    Matrix.conjTranspose_conjTranspose, hM, Matrix.mul_assoc]

/-- Low-rank exact exponential propagator `U_LR(t) = 1 + Q * (exp(-i t M) - 1) * Qᴴ`. -/
noncomputable def lowRankPropagator {d r : ℕ}
    (Q : Matrix (Fin d) (Fin r) ℂ) (M : Matrix (Fin r) (Fin r) ℂ) (t : ℝ) :
    Matrix (Fin d) (Fin d) ℂ :=
  1 + Q * (exactPropagator M t - 1) * Qᴴ

/-- Auxiliary: powers of `Q * X * Qᴴ` for `k ≥ 1` collapse to `Q * X^k * Qᴴ`
when `Qᴴ * Q = 1`. -/
lemma low_rank_pow_succ {d r : ℕ}
    (Q : Matrix (Fin d) (Fin r) ℂ) (hQ : Qᴴ * Q = 1)
    (X : Matrix (Fin r) (Fin r) ℂ) :
    ∀ k : ℕ, (Q * X * Qᴴ) ^ (k + 1) = Q * (X ^ (k + 1)) * Qᴴ
  | 0 => by simp
  | k + 1 => by
      rw [pow_succ, low_rank_pow_succ Q hQ X k]
      calc Q * X ^ (k + 1) * Qᴴ * (Q * X * Qᴴ)
          = Q * X ^ (k + 1) * (Qᴴ * Q) * X * Qᴴ := by
              simp only [Matrix.mul_assoc]
        _ = Q * (X ^ (k + 1) * X) * Qᴴ := by
              rw [hQ, Matrix.mul_one]
              simp only [Matrix.mul_assoc]
        _ = Q * X ^ (k + 2) * Qᴴ := by
              rw [← pow_succ]

/-- **Exact Low-Rank Matrix Exponential Identity**:
For any orthonormal basis `Qᴴ * Q = 1`, any `r × r` matrix `M`, and any `t : ℝ`,
`exp(-i t (Q M Qᴴ)) = 1 + Q * (exp(-i t M) - 1) * Qᴴ` identically. -/
theorem low_rank_exp_exact_identity {d r : ℕ}
    (Q : Matrix (Fin d) (Fin r) ℂ) (hQ : Qᴴ * Q = 1)
    (M : Matrix (Fin r) (Fin r) ℂ) (t : ℝ) :
    exactPropagator (Q * M * Qᴴ) t = lowRankPropagator Q M t := by
  unfold exactPropagator lowRankPropagator
  let X : Matrix (Fin r) (Fin r) ℂ := t • (-(Complex.I • M))
  have hQXQ : t • (-(Complex.I • (Q * M * Qᴴ))) = Q * X * Qᴴ := by
    simp only [X, Matrix.smul_mul, Matrix.mul_smul, Matrix.neg_mul, Matrix.mul_neg]
  rw [hQXQ]
  have h1 : Tendsto
      (fun m : ℕ => ∑ k ∈ Finset.range (m + 1),
        ((k.factorial : ℂ)⁻¹ • (Q * X * Qᴴ) ^ k))
      atTop (𝓝 (NormedSpace.exp (Q * X * Qᴴ))) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) (Q * X * Qᴴ)).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
  have h2 : Tendsto
      (fun m : ℕ => ∑ k ∈ Finset.range (m + 1),
        ((k.factorial : ℂ)⁻¹ • X ^ k))
      atTop (𝓝 (NormedSpace.exp X)) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) X).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
  have hcont : Continuous
      (fun A : Matrix (Fin r) (Fin r) ℂ => (1 : Matrix (Fin d) (Fin d) ℂ) + Q * (A - 1) * Qᴴ) := by
    let L : Matrix (Fin r) (Fin r) ℂ →ₗ[ℝ] Matrix (Fin d) (Fin d) ℂ :=
      { toFun := fun A => Q * A * Qᴴ
        map_add' := fun A B => by
          rw [Matrix.mul_add, Matrix.add_mul]
        map_smul' := fun c A => by
          simp [Matrix.mul_smul, Matrix.smul_mul] }
    have hL : Continuous (fun A : Matrix (Fin r) (Fin r) ℂ => Q * A * Qᴴ) :=
      L.continuous_of_finiteDimensional
    exact continuous_const.add (hL.comp (continuous_id.sub continuous_const))
  have h2' := (hcont.tendsto (NormedSpace.exp X)).comp h2
  have hsum_eq : ∀ m : ℕ,
      ∑ k ∈ Finset.range (m + 1), ((k.factorial : ℂ)⁻¹ • (Q * X * Qᴴ) ^ k) =
        1 + Q * ((∑ k ∈ Finset.range (m + 1), ((k.factorial : ℂ)⁻¹ • X ^ k)) - 1) * Qᴴ := by
    intro m
    rw [Finset.sum_range_succ', Finset.sum_range_succ']
    simp only [Nat.factorial_zero, Nat.cast_one, inv_one, pow_zero, one_smul,
      add_sub_cancel_right]
    have hterm : ∑ k ∈ Finset.range m, (((k + 1).factorial : ℂ)⁻¹ • (Q * X * Qᴴ) ^ (k + 1)) =
        Q * (∑ k ∈ Finset.range m, (((k + 1).factorial : ℂ)⁻¹ • X ^ (k + 1))) * Qᴴ := by
      rw [Matrix.mul_sum, Matrix.sum_mul]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [low_rank_pow_succ Q hQ X k, Matrix.mul_smul, Matrix.smul_mul]
    rw [hterm, add_comm]
  have hfun :
      (fun m : ℕ => ∑ k ∈ Finset.range (m + 1), ((k.factorial : ℂ)⁻¹ • (Q * X * Qᴴ) ^ k)) =
      (fun m : ℕ =>
        1 + Q * ((∑ k ∈ Finset.range (m + 1), ((k.factorial : ℂ)⁻¹ • X ^ k)) - 1) * Qᴴ) :=
    funext hsum_eq
  rw [hfun] at h1
  exact tendsto_nhds_unique h1 h2'

/-- **Exact Unitarity, One-Parameter Group Law, and Schrödinger ODE for Low-Rank Exp**:
Unlike Cayley approximation, `lowRankPropagator Q M` satisfies exact unitarity,
the exact continuous group law `U(t₁ + t₂) = U(t₁) * U(t₂)`, and the exact
Schrödinger ODE `d/dt U(t) = -i H U(t)`. -/
theorem low_rank_exp_unitary_group_ode {d r : ℕ}
    (Q : Matrix (Fin d) (Fin r) ℂ) (hQ : Qᴴ * Q = 1)
    (M : Matrix (Fin r) (Fin r) ℂ) (hM : Mᴴ = M) (t t₁ t₂ : ℝ) :
    ((lowRankPropagator Q M t)ᴴ * lowRankPropagator Q M t = 1 ∧
      lowRankPropagator Q M t * (lowRankPropagator Q M t)ᴴ = 1) ∧
    lowRankPropagator Q M (t₁ + t₂) =
      lowRankPropagator Q M t₁ * lowRankPropagator Q M t₂ ∧
    HasDerivAt (lowRankPropagator Q M)
      (-(Complex.I • (Q * M * Qᴴ)) * lowRankPropagator Q M t) t := by
  have hfun : lowRankPropagator Q M = exactPropagator (Q * M * Qᴴ) :=
    funext fun s => (low_rank_exp_exact_identity Q hQ M s).symm
  rw [hfun]
  have hH : (Q * M * Qᴴ)ᴴ = Q * M * Qᴴ := low_rank_hamiltonian_hermitian Q M hM
  refine ⟨exactPropagator_unitary (Q * M * Qᴴ) hH t, ?_, exactPropagator_ode (Q * M * Qᴴ) t⟩
  unfold exactPropagator
  rw [add_smul]
  have hcomm : Commute (t₁ • (-(Complex.I • (Q * M * Qᴴ))))
      (t₂ • (-(Complex.I • (Q * M * Qᴴ)))) :=
    (Commute.refl _).smul_left t₁ |>.smul_right t₂
  exact NormedSpace.exp_add_of_commute hcomm

/-! ### Part 2: Zero-Iteration Exact Birkhoff Parameterization (Eliminating Sinkhorn Defect) -/

/-- Real permutation matrix `(P_σ)_{ij} = 1` if `σ i = j` else `0`. -/
def permMatrix {N : ℕ} (σ : Equiv.Perm (Fin N)) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun i j => if σ i = j then 1 else 0

/-- Convex combination of permutation matrices `M = ∑_{k ∈ s} α_k • P_{σ_k}`. -/
def convexPermMatrix {N K : ℕ} (α : Fin K → ℝ) (σ : Fin K → Equiv.Perm (Fin N)) :
    Matrix (Fin N) (Fin N) ℝ :=
  ∑ k : Fin K, α k • permMatrix (σ k)

/-- **Exact Birkhoff Vertex Parameterization (Zero Iteration, `ε = 0`)**:
Any convex combination of permutation matrices (e.g. `K = 6` vertices of `S₃` for `B₃`)
is strictly doubly stochastic with zero truncation defect. -/
theorem birkhoff_convex_perm_doubly_stochastic {N K : ℕ}
    (α : Fin K → ℝ) (hα_nonneg : ∀ k, 0 ≤ α k) (hα_sum : ∑ k : Fin K, α k = 1)
    (σ : Fin K → Equiv.Perm (Fin N)) :
    SchrodingerWPDUMathlib.DoublyStochastic N (convexPermMatrix α σ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    simp only [convexPermMatrix, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
      permMatrix, Matrix.of_apply]
    refine Finset.sum_nonneg fun k _ => ?_
    split_ifs
    · linarith [hα_nonneg k]
    · simp
  · intro i
    simp only [convexPermMatrix, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
      permMatrix, Matrix.of_apply]
    rw [Finset.sum_comm]
    have hinner : ∀ k : Fin K,
        (∑ j : Fin N, α k * (if σ k i = j then (1 : ℝ) else 0)) = α k := fun k => by
      simp [Finset.sum_ite_eq, Finset.mem_univ]
    simp_rw [hinner]
    exact hα_sum
  · intro j
    simp only [convexPermMatrix, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
      permMatrix, Matrix.of_apply]
    rw [Finset.sum_comm]
    have hinner : ∀ k : Fin K,
        (∑ i : Fin N, α k * (if σ k i = j then (1 : ℝ) else 0)) = α k := fun k => by
      have heq : ∀ i : Fin N,
          (if σ k i = j then (1 : ℝ) else 0) = (if i = (σ k).symm j then 1 else 0) := fun i => by
        by_cases h : σ k i = j
        · have h' : i = (σ k).symm j := by rw [← h, Equiv.symm_apply_apply]
          simp [h']
        · have h' : i ≠ (σ k).symm j := fun hi => h (by rw [hi, Equiv.apply_symm_apply])
          simp [h, h']
      simp_rw [heq]
      simp [Finset.sum_ite_eq', Finset.mem_univ]
    simp_rw [hinner]
    exact hα_sum

/-- **Strict `ℓ²` Contraction for Birkhoff Vertex Parameterization**:
Unlike finite-step Sinkhorn (`≤ 1 + ε`), convex permutation mixtures satisfy
strict non-expansiveness `‖M x‖₂² ≤ ‖x‖₂²`. -/
theorem birkhoff_convex_perm_l2_contraction {N K : ℕ}
    (α : Fin K → ℝ) (hα_nonneg : ∀ k, 0 ≤ α k) (hα_sum : ∑ k : Fin K, α k = 1)
    (σ : Fin K → Equiv.Perm (Fin N)) (x : Fin N → ℝ) :
    ∑ i : Fin N, ((convexPermMatrix α σ).mulVec x i) ^ 2 ≤
      ∑ j : Fin N, (x j) ^ 2 := by
  have hDS := birkhoff_convex_perm_doubly_stochastic α hα_nonneg hα_sum σ
  have hRow : HybridInterleavedFeasibility.RowStochastic N (convexPermMatrix α σ) :=
    ⟨hDS.nonneg, hDS.row_sum⟩
  have hCol : ∀ j : Fin N, ∑ i : Fin N, convexPermMatrix α σ i j ≤ 1 + 0 := fun j => by
    rw [add_zero]
    exact le_of_eq (hDS.col_sum j)
  have h := NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound hRow 0 hCol x
  simpa using h

/-- Unistochastic (Born transition) matrix `M_{ij} = ‖U_{ij}‖²` induced by a unitary `U`. -/
noncomputable def unistochasticMatrix {N : ℕ} (U : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun i j => ‖U i j‖ ^ 2

/-- **Exact Unistochastic / Orthostochastic Parameterization**:
For any unitary matrix `U` (`Uᴴ * U = 1` and `U * Uᴴ = 1`), the elementwise
squared-modulus matrix `M_{ij} = ‖U_{ij}‖²` is strictly doubly stochastic (`ε = 0`)
and strictly `ℓ²`-contractive. -/
theorem unistochastic_doubly_stochastic_and_contraction {N : ℕ}
    (U : Matrix (Fin N) (Fin N) ℂ) (hU1 : Uᴴ * U = 1) (hU2 : U * Uᴴ = 1) :
    SchrodingerWPDUMathlib.DoublyStochastic N (unistochasticMatrix U) ∧
    ∀ x : Fin N → ℝ,
      ∑ i : Fin N, ((unistochasticMatrix U).mulVec x i) ^ 2 ≤
        ∑ j : Fin N, (x j) ^ 2 := by
  have hDS : SchrodingerWPDUMathlib.DoublyStochastic N (unistochasticMatrix U) := by
    refine ⟨?_, ?_, ?_⟩
    · intro i j
      exact sq_nonneg _
    · intro i
      have hdiag := congr_fun (congr_fun hU2 i) i
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply_eq] at hdiag
      have hC : ((∑ j : Fin N, ‖U i j‖ ^ 2 : ℝ) : ℂ) = 1 := by
        rw [Complex.ofReal_sum]
        have hterm : ∀ j : Fin N, ((‖U i j‖ ^ 2 : ℝ) : ℂ) = U i j * star (U i j) := fun j => by
          rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
        simp_rw [hterm]
        exact hdiag
      exact Complex.ofReal_injective (by simpa [unistochasticMatrix] using hC)
    · intro j
      have hdiag := congr_fun (congr_fun hU1 j) j
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply_eq] at hdiag
      have hC : ((∑ i : Fin N, ‖U i j‖ ^ 2 : ℝ) : ℂ) = 1 := by
        rw [Complex.ofReal_sum]
        have hterm : ∀ i : Fin N, ((‖U i j‖ ^ 2 : ℝ) : ℂ) = star (U i j) * U i j := fun i => by
          rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
        simp_rw [hterm]
        exact hdiag
      exact Complex.ofReal_injective (by simpa [unistochasticMatrix] using hC)
  refine ⟨hDS, fun x => ?_⟩
  have hRow : HybridInterleavedFeasibility.RowStochastic N (unistochasticMatrix U) :=
    ⟨hDS.nonneg, hDS.row_sum⟩
  have hCol : ∀ j : Fin N, ∑ i : Fin N, unistochasticMatrix U i j ≤ 1 + 0 := fun j => by
    rw [add_zero]
    exact le_of_eq (hDS.col_sum j)
  have h := NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound hRow 0 hCol x
  simpa using h

/-! ### Part 3: Forward-Backward Exact Calculus Consistency (Eliminating STE Mismatch) -/

/-- Smooth annealed FastSigmoid step `F_β(u) = (1 + β σ_β(u)) / 2`. -/
noncomputable def smoothFastSigmoidStep (β u : ℝ) : ℝ :=
  (1 + β * PhysicalAxiomsCalculus.fastSigmoidPrimitive β u) / 2

/-- **Exact Forward-Backward Calculus Match for Smooth Annealed Step**:
Replacing hard `Θ(u)` with `F_β(u) = (1 + β σ_β(u)) / 2` makes forward and
backward 100% consistent in classical calculus at EVERY `u : ℝ` (including `u = 0`). -/
theorem fast_sigmoid_step_exact_hasDerivAt {β : ℝ} (hβ : 0 < β) (u : ℝ) :
    HasDerivAt (smoothFastSigmoidStep β)
      (β / (2 * (1 + β * |u|) ^ 2)) u := by
  unfold smoothFastSigmoidStep
  have hprim := PhysicalAxiomsCalculus.fast_sigmoid_primitive_hasDerivAt hβ u
  have h1 := (hasDerivAt_const u (1 : ℝ)).add (hprim.const_mul β)
  have h2 := h1.div_const (2 : ℝ)
  have hval : (0 + β * (1 / (1 + β * |u|) ^ 2)) / 2 = β / (2 * (1 + β * |u|) ^ 2) := by
    have hden : (1 + β * |u|) ^ 2 ≠ 0 := by
      have : 0 < 1 + β * |u| := by nlinarith [abs_nonneg u]
      positivity
    field_simp [hden]; ring
  rwa [hval] at h2

/-- **Exact Classical Differentiability of Stochastic Born Bernoulli Expected Loss**:
For any differentiable firing probability `p(u)` and binary losses `L₁, L₀`,
the expected loss `E_{s ~ Bern(p(u))}[L(s)] = p(u) L₁ + (1 - p(u)) L₀` has exact
classical derivative `p'(u) * (L₁ - L₀)` without differentiating `Θ(u)`. -/
theorem born_bernoulli_expected_loss_hasDerivAt {p : ℝ → ℝ} {p' u : ℝ}
    (hp : HasDerivAt p p' u) (L₁ L₀ : ℝ) :
    HasDerivAt (fun x => p x * L₁ + (1 - p x) * L₀) (p' * (L₁ - L₀)) u := by
  have h1 := hp.mul_const L₁
  have h2 := ((hasDerivAt_const u (1 : ℝ)).sub hp).mul_const L₀
  have htot := h1.add h2
  have hval : p' * L₁ + (0 - p') * L₀ = p' * (L₁ - L₀) := by ring
  rwa [hval] at htot

/-! ### Part 4: Block Joint Exponential & Exact Floquet Evolution (Resolving Strang Defect) -/

/-- **Block Joint Exact Evolution (Zero BCH Splitting Error)**:
When kinetic `T` and potential `V` are combined inside a block into `H = T + V`,
`exp(-i t (T + V))` is strictly unitary and solves the exact joint Schrödinger ODE. -/
theorem block_joint_hamiltonian_exact_evolution {b : ℕ}
    (T V : Matrix (Fin b) (Fin b) ℂ) (hT : Tᴴ = T) (hV : Vᴴ = V) (t : ℝ) :
    ((exactPropagator (T + V) t)ᴴ * exactPropagator (T + V) t = 1 ∧
      exactPropagator (T + V) t * (exactPropagator (T + V) t)ᴴ = 1) ∧
    HasDerivAt (exactPropagator (T + V))
      (-(Complex.I • (T + V)) * exactPropagator (T + V) t) t := by
  have hH : (T + V)ᴴ = T + V := by rw [Matrix.conjTranspose_add, hT, hV]
  exact ⟨exactPropagator_unitary (T + V) hH t, exactPropagator_ode (T + V) t⟩

/-- **Exact Floquet Piecewise-Constant Unitary Propagator**:
Under a symmetric piecewise-constant Floquet drive (kinetic `T` for `Δt/2`,
potential `V` for `Δt`, kinetic `T` for `Δt/2`), the exact time-ordered
propagator `exp(-i (Δt/2) T) * exp(-i Δt V) * exp(-i (Δt/2) T)` is strictly unitary. -/
theorem floquet_piecewise_exact_unitary {n : ℕ}
    (T V : Matrix (Fin n) (Fin n) ℂ) (hT : Tᴴ = T) (hV : Vᴴ = V) (dt : ℝ) :
    let U_F := exactPropagator T (dt / 2) * exactPropagator V dt * exactPropagator T (dt / 2)
    U_Fᴴ * U_F = 1 ∧ U_F * U_Fᴴ = 1 := by
  intro U_F
  have hU1 := exactPropagator_unitary T hT (dt / 2)
  have hU2 := exactPropagator_unitary V hV dt
  set A := exactPropagator T (dt / 2)
  set B := exactPropagator V dt
  change (A * B * A)ᴴ * (A * B * A) = 1 ∧ (A * B * A) * (A * B * A)ᴴ = 1
  constructor
  · calc (A * B * A)ᴴ * (A * B * A)
        = Aᴴ * Bᴴ * (Aᴴ * A) * B * A := by
            simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = Aᴴ * (Bᴴ * B) * A := by
            rw [hU1.1, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = Aᴴ * A := by rw [hU2.1, Matrix.mul_one]
      _ = 1 := hU1.1
  · calc (A * B * A) * (A * B * A)ᴴ
        = A * B * (A * Aᴴ) * Bᴴ * Aᴴ := by
            simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = A * (B * Bᴴ) * Aᴴ := by
            rw [hU1.2, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = A * Aᴴ := by rw [hU2.2, Matrix.mul_one]
      _ = 1 := hU1.2

/-! ### Part 5: Stinespring Unitary Dilation & Lindblad Master Equation -/

/-- Controlled-copy (CNOT) Stinespring unitary gate on `Fin n × Fin n`:
maps basis state `|j, e⟩ ↦ |j, e + j⟩` (cyclic addition in `Fin n`). -/
def stinespringCNOT {n : ℕ} [NeZero n] :
    Matrix (Fin n × Fin n) (Fin n × Fin n) ℂ :=
  Matrix.of fun p q =>
    if p.1 = q.1 ∧ p.2 = q.2 + q.1 then 1 else 0

/-- **Strict Unitarity of Stinespring Measurement Gate `U_SE`**:
The joint system-environment coupling gate satisfies `U_SEᴴ * U_SE = 1`
and `U_SE * U_SEᴴ = 1`. -/
theorem stinespring_cnot_unitary {n : ℕ} [NeZero n] :
    (stinespringCNOT (n := n))ᴴ * stinespringCNOT (n := n) = 1 ∧
    stinespringCNOT (n := n) * (stinespringCNOT (n := n))ᴴ = 1 := by
  constructor
  · ext p q
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, stinespringCNOT,
      Matrix.of_apply, Matrix.one_apply]
    rw [Fintype.sum_eq_single (p.1, p.2 + p.1)]
    · by_cases h : p = q
      · subst h; simp
      · simp only [h, ↓reduceIte]
        by_cases h1 : p.1 = q.1
        · have h2 : p.2 ≠ q.2 := fun hp2 => h (Prod.ext h1 hp2)
          simp [h1, h2]
        · simp [h1]
    · intro r hr
      by_cases h : r.1 = p.1 ∧ r.2 = p.2 + p.1
      · exact False.elim (hr (Prod.ext h.1 h.2))
      · simp [h]
  · ext p q
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, stinespringCNOT,
      Matrix.of_apply, Matrix.one_apply]
    rw [Fintype.sum_eq_single (p.1, p.2 - p.1)]
    · by_cases h : p = q
      · subst h; simp
      · simp only [h, ↓reduceIte]
        by_cases h1 : q.1 = p.1
        · have h2 : q.2 ≠ p.2 := fun hq2 => h (Prod.ext h1.symm hq2.symm)
          simp [h1, h2]
        · simp [h1]
    · intro r hr
      by_cases h : p.1 = r.1 ∧ p.2 = r.2 + r.1
      · have hr2 : r.2 = p.2 - p.1 := eq_sub_of_add_eq (h.1 ▸ h.2.symm)
        exact False.elim (hr (Prod.ext h.1.symm hr2))
      · simp [h]

/-- Joint pure state `|Ψ_SE⟩ = U_SE (|ψ⟩ ⊗ |0⟩)` with components `ψ_j · δ_{j, e}`. -/
def stinespringJointState {n : ℕ} (ψ : Fin n → ℂ) : Fin n × Fin n → ℂ :=
  fun p => if p.1 = p.2 then ψ p.1 else 0

/-- Joint pure-state density matrix `ρ_SE = |Ψ_SE⟩⟨Ψ_SE|`. -/
def stinespringJointDensity {n : ℕ} (ψ : Fin n → ℂ) :
    Matrix (Fin n × Fin n) (Fin n × Fin n) ℂ :=
  Matrix.of fun p q => stinespringJointState ψ p * star (stinespringJointState ψ q)

/-- Exact partial trace over the environment register `E`:
`(Tr_E ρ_SE)_{i, j} = ∑ e, (ρ_SE)_{(i, e), (j, e)}`. -/
def partialTraceEnv {n : ℕ} (ρ : Matrix (Fin n × Fin n) (Fin n × Fin n) ℂ) :
    Matrix (Fin n) (Fin n) ℂ :=
  Matrix.of fun i j => ∑ e : Fin n, ρ (i, e) (j, e)

/-- **Stinespring Unitary Dilation Theorem**:
1. Applying the unitary gate `U_SE` to `|ψ⟩ ⊗ |0⟩` produces `|Ψ_SE⟩`.
2. The joint density matrix `ρ_SE` remains strictly pure (`Tr(ρ_SE²) = 1`).
3. Tracing out the environment `Tr_E(ρ_SE)` recovers the Born post-collapse
   density matrix `diag(‖ψ_k‖²)` identically! -/
theorem stinespring_dilation_pure_and_partial_trace {n : ℕ} [NeZero n]
    (ψ : Fin n → ℂ) (hnorm : ∑ i : Fin n, ‖ψ i‖ ^ 2 = 1) :
    (stinespringCNOT (n := n)).mulVec (fun q => if q.2 = 0 then ψ q.1 else 0) =
      stinespringJointState ψ ∧
    (stinespringJointDensity ψ * stinespringJointDensity ψ).trace = 1 ∧
    partialTraceEnv (stinespringJointDensity ψ) =
      Matrix.diagonal (fun i => ((‖ψ i‖ ^ 2 : ℝ) : ℂ)) := by
  have hnormC : ∑ i : Fin n, star (ψ i) * ψ i = 1 := by
    have h1 : ∀ i : Fin n, star (ψ i) * ψ i = ((‖ψ i‖ ^ 2 : ℝ) : ℂ) := fun i => by
      rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    simp_rw [h1, ← Complex.ofReal_sum, hnorm, Complex.ofReal_one]
  refine ⟨?_, ?_, ?_⟩
  · ext p
    simp only [Matrix.mulVec, dotProduct, stinespringCNOT, Matrix.of_apply,
      stinespringJointState]
    rw [Fintype.sum_eq_single (p.1, (0 : Fin n))]
    · by_cases h : p.1 = p.2
      · simp [h]
      · have h' : p.2 ≠ p.1 := Ne.symm h
        simp [h, h']
    · intro q hq
      by_cases h0 : q.2 = 0
      · have h1 : p.1 ≠ q.1 := fun hpq => hq (Prod.ext hpq.symm h0)
        simp [h1]
      · simp [h0]
  · have hjoint_norm : ∑ p : Fin n × Fin n,
        star (stinespringJointState ψ p) * stinespringJointState ψ p = 1 := by
      rw [Fintype.sum_prod_type]
      have hrow : ∀ i : Fin n,
          (∑ e : Fin n, star (stinespringJointState ψ (i, e)) *
            stinespringJointState ψ (i, e)) = star (ψ i) * ψ i := fun i => by
        rw [Fintype.sum_eq_single i]
        · simp [stinespringJointState]
        · intro e he
          simp [stinespringJointState, Ne.symm he]
      simp_rw [hrow]
      exact hnormC
    have hidem : stinespringJointDensity ψ * stinespringJointDensity ψ =
        stinespringJointDensity ψ := by
      ext p q
      simp only [Matrix.mul_apply, stinespringJointDensity, Matrix.of_apply]
      have hfac : ∑ r : Fin n × Fin n,
          stinespringJointState ψ p * star (stinespringJointState ψ r) *
            (stinespringJointState ψ r * star (stinespringJointState ψ q)) =
          stinespringJointState ψ p *
            (∑ r : Fin n × Fin n,
              star (stinespringJointState ψ r) * stinespringJointState ψ r) *
            star (stinespringJointState ψ q) := by
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun r _ => ?_
        ring
      rw [hfac, hjoint_norm, mul_one]
    rw [hidem]
    simp only [Matrix.trace, Matrix.diag, stinespringJointDensity, Matrix.of_apply]
    simpa [mul_comm] using hjoint_norm
  · ext i j
    simp only [partialTraceEnv, stinespringJointDensity, stinespringJointState,
      Matrix.of_apply, Matrix.diagonal_apply]
    rw [Fintype.sum_eq_single i]
    · by_cases hij : i = j
      · subst hij
        simp only [↓reduceIte, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
      · simp [hij, Ne.symm hij]
    · intro e he
      simp [Ne.symm he]

/-- GKSL/Lindblad dephasing dissipator `D_γ(ρ)_{ij} = -γ ρ_{ij}` for `i ≠ j`, `0` for `i = j`. -/
noncomputable def lindbladDephasingDissipator {n : ℕ} (γ : ℝ)
    (ρ : Matrix (Fin n) (Fin n) ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  Matrix.of fun i j => if i = j then 0 else -((γ : ℂ) * ρ i j)

/-- Exact analytical solution to the pure-dephasing Lindblad master equation. -/
noncomputable def lindbladDephasingSol {n : ℕ} (γ : ℝ)
    (ρ₀ : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  Matrix.of fun i j => if i = j then ρ₀ i j else (Real.exp (-(γ * t)) : ℂ) * ρ₀ i j

/-- **Exact Lindblad Open-System ODE, Trace Preservation, and Born Decoherence Limit**:
1. For every `i, j` and `t : ℝ`, `d/dt ρ_{ij}(t) = D_γ(ρ(t))_{ij}` in `HasDerivAt`.
2. Trace is strictly conserved: `Tr(ρ(t)) = Tr(ρ₀)` for all `t : ℝ`.
3. For any `γ > 0` and any `i ≠ j`, off-diagonal coherence decays to `0` as `t → +∞`. -/
theorem lindblad_dephasing_exact_ode_and_limit {n : ℕ} (γ : ℝ)
    (ρ₀ : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    (∀ i j : Fin n,
      HasDerivAt (fun s => lindbladDephasingSol γ ρ₀ s i j)
        (lindbladDephasingDissipator γ (lindbladDephasingSol γ ρ₀ t) i j) t) ∧
    (lindbladDephasingSol γ ρ₀ t).trace = ρ₀.trace ∧
    (0 < γ → ∀ i j : Fin n, i ≠ j →
      Tendsto (fun s : ℝ => lindbladDephasingSol γ ρ₀ s i j) atTop (𝓝 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    by_cases hij : i = j
    · subst hij
      simp only [lindbladDephasingSol, lindbladDephasingDissipator, Matrix.of_apply, ↓reduceIte]
      exact hasDerivAt_const t (ρ₀ i i)
    · simp only [lindbladDephasingSol, lindbladDephasingDissipator, Matrix.of_apply, hij,
        ↓reduceIte]
      have harg : HasDerivAt (fun s : ℝ => -(γ * s)) (-γ) t := by
        have h1 := ((hasDerivAt_id t).const_mul γ).neg
        have hval : -(γ * 1) = -γ := by ring
        rwa [hval] at h1
      have hexpR : HasDerivAt (fun s : ℝ => Real.exp (-(γ * s)))
          (Real.exp (-(γ * t)) * (-γ)) t :=
        harg.exp
      have hexpC : HasDerivAt (fun s : ℝ => ((Real.exp (-(γ * s)) : ℝ) : ℂ))
          (((Real.exp (-(γ * t)) * (-γ) : ℝ) : ℂ)) t :=
        hexpR.ofReal_comp
      have hmul := hexpC.mul_const (ρ₀ i j)
      have hval : (((Real.exp (-(γ * t)) * (-γ) : ℝ) : ℂ)) * ρ₀ i j =
          -((γ : ℂ) * ((Real.exp (-(γ * t)) : ℂ) * ρ₀ i j)) := by
        push_cast; ring
      rwa [hval] at hmul
  · simp only [Matrix.trace, Matrix.diag, lindbladDephasingSol, Matrix.of_apply, ↓reduceIte]
  · intro hγ i j hij
    simp only [lindbladDephasingSol, Matrix.of_apply, hij, ↓reduceIte]
    have hmul : Tendsto (fun s : ℝ => γ * s) atTop atTop :=
      Tendsto.const_mul_atTop hγ tendsto_id
    have hneg : Tendsto (fun s : ℝ => -(γ * s)) atTop atBot :=
      tendsto_neg_atTop_atBot.comp hmul
    have hexpR : Tendsto (fun s : ℝ => Real.exp (-(γ * s))) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp hneg
    have hexpC : Tendsto (fun s : ℝ => ((Real.exp (-(γ * s)) : ℝ) : ℂ)) atTop (𝓝 0) := by
      have hc : Tendsto (Complex.ofReal ∘ fun s : ℝ => Real.exp (-(γ * s))) atTop
          (𝓝 (Complex.ofReal 0)) :=
        (Complex.continuous_ofReal.tendsto 0).comp hexpR
      simpa only [Function.comp_def, Complex.ofReal_zero] using hc
    have hfin := hexpC.mul_const (ρ₀ i j)
    simpa only [zero_mul] using hfin

end ExactRemediationsVerification
