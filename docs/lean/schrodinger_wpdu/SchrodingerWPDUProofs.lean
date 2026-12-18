/-!
# Zero-Dependency Formal Proofs for `SchrodingerWPDUBlock`

This module provides zero-`sorry`, Lean 4 core formal proofs (requiring no
external packages) for the algebraic invariants of `SchrodingerWPDUBlock`.

## Main results

* `SchrodingerWPDU.strang_phase_preserves_norm_sq`: Exact `ℓ²` norm-squared
  preservation under unit-modulus complex phase rotations in Strang SSFM.
* `SchrodingerWPDU.cayley_skew_hermitian_identity`: Dimension-independent
  algebraic core `(1 - A)† * (1 - A) = (1 + A)† * (1 + A)` for skew-Hermitian
  `A` (`A† = -A`).
* `SchrodingerWPDU.birkhoff_3x3_row_closed` and
  `SchrodingerWPDU.birkhoff_3x3_col_closed`: Multiplicative closure of `3 × 3`
  doubly stochastic matrices (`B_3`).
* `SchrodingerWPDU.density_matrix_duality_identity` and
  `SchrodingerWPDU.pure_state_duality_eq_one`: Exact `2 × 2` density-matrix
  wave-particle complementarity identity and pure-state equality.
-/

namespace SchrodingerWPDU

/-- Minimal commutative ring with explicit `0` and `1`. -/
class CommRing (R : Type) extends Add R, Sub R, Mul R, Neg R where
  /-- Additive identity. -/
  zero : R
  /-- Multiplicative identity. -/
  one : R
  /-- Associativity of addition. -/
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  /-- Commutativity of addition. -/
  add_comm : ∀ a b : R, a + b = b + a
  /-- Left additive identity law. -/
  zero_add : ∀ a : R, zero + a = a
  /-- Right additive inverse law. -/
  add_neg : ∀ a : R, a + (-a) = zero
  /-- Definition of subtraction via negation. -/
  sub_eq : ∀ a b : R, a - b = a + (-b)
  /-- Associativity of multiplication. -/
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  /-- Commutativity of multiplication. -/
  mul_comm : ∀ a b : R, a * b = b * a
  /-- Left multiplicative identity law. -/
  one_mul : ∀ a : R, one * a = a
  /-- Left distributivity of multiplication over addition. -/
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c

instance {R : Type} [CommRing R] : OfNat R 0 where ofNat := CommRing.zero
instance {R : Type} [CommRing R] : OfNat R 1 where ofNat := CommRing.one

/-! ### Helper lemmas for `CommRing` -/

section RingLemmas

variable {R : Type} [CommRing R]

/-- Left additive identity using `0` numeral notation. -/
theorem zero_add' (a : R) : (0 : R) + a = a := CommRing.zero_add a

/-- Right additive inverse using `0` numeral notation. -/
theorem add_neg' (a : R) : a + (-a) = (0 : R) := CommRing.add_neg a

/-- Left multiplicative identity using `1` numeral notation. -/
theorem one_mul' (a : R) : (1 : R) * a = a := CommRing.one_mul a

/-- Right additive identity. -/
theorem add_zero (a : R) : a + (0 : R) = a := by
  rw [CommRing.add_comm, zero_add']

/-- Left-commutativity of addition. -/
theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← CommRing.add_assoc, CommRing.add_comm a b, CommRing.add_assoc]

/-- Right multiplicative identity. -/
theorem mul_one (a : R) : a * (1 : R) = a := by
  rw [CommRing.mul_comm, one_mul']

/-- Right distributivity of multiplication over addition. -/
theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [CommRing.mul_comm, CommRing.left_distrib,
    CommRing.mul_comm c a, CommRing.mul_comm c b]

/-- Left additive inverse. -/
theorem neg_add (a : R) : (-a) + a = (0 : R) := by
  rw [CommRing.add_comm, add_neg']

/-- Left absorption of zero under multiplication. -/
theorem zero_mul (a : R) : (0 : R) * a = (0 : R) := by
  have h1 : (0 : R) * a + (0 : R) * a = (0 : R) * a := by
    rw [← right_distrib, zero_add']
  have h2 := congrArg (· + -((0 : R) * a)) h1
  rw [CommRing.add_assoc, add_neg', add_zero] at h2
  exact h2

/-- Negation on the left factor of a product. -/
theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  have h : (-a) * b + a * b = (0 : R) := by
    rw [← right_distrib, neg_add, zero_mul]
  have h2 := congrArg (· + -(a * b)) h
  rw [CommRing.add_assoc, add_neg', add_zero, zero_add'] at h2
  exact h2

/-- Negation on the right factor of a product. -/
theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  rw [CommRing.mul_comm, neg_mul, CommRing.mul_comm]

/-- Involution of additive negation. -/
theorem neg_neg (a : R) : -(-a) = a := by
  have h : -(-a) + (-a) = (0 : R) := neg_add (-a)
  have h2 := congrArg (· + a) h
  rw [CommRing.add_assoc, neg_add, add_zero, zero_add'] at h2
  exact h2

/-- Product of two negated elements. -/
theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

end RingLemmas

/-! ### Theorem 1: Strang SSFM Complex Phase Rotation Exact Norm Preservation -/

/-- Formal complex pair `(re, im)` over a commutative ring `R`. -/
structure ComplexR (R : Type) where
  /-- Real component. -/
  re : R
  /-- Imaginary component. -/
  im : R

/-- Complex multiplication on `ComplexR R`. -/
def ComplexR.mul {R : Type} [CommRing R] (u z : ComplexR R) : ComplexR R :=
  ⟨u.re * z.re - u.im * z.im, u.re * z.im + u.im * z.re⟩

/-- Squared modulus `re² + im²` on `ComplexR R`. -/
def ComplexR.normSq {R : Type} [CommRing R] (z : ComplexR R) : R :=
  z.re * z.re + z.im * z.im

/-- Multiplicativity of squared modulus: `|u · z|² = |u|² · |z|²`. -/
theorem complex_normSq_mul {R : Type} [CommRing R] (u z : ComplexR R) :
    (ComplexR.mul u z).normSq = u.normSq * z.normSq := by
  simp only [ComplexR.mul, ComplexR.normSq, CommRing.sub_eq]
  let a := u.re
  let b := u.im
  let x := z.re
  let y := z.im
  have hc1 : (a * x) * (b * y) = (a * y) * (b * x) := by
    rw [CommRing.mul_assoc, CommRing.mul_assoc]
    congr 1
    rw [← CommRing.mul_assoc x b y, CommRing.mul_comm x b,
      CommRing.mul_assoc b x y, CommRing.mul_comm x y,
      ← CommRing.mul_assoc b y x, CommRing.mul_comm b y,
      CommRing.mul_assoc y b x]
  have h1 :
      (a * x + -(b * y)) * (a * x + -(b * y)) =
        (a * x) * (a * x) + -((a * x) * (b * y)) +
          (-((a * x) * (b * y)) + (b * y) * (b * y)) := by
    rw [CommRing.left_distrib, right_distrib, right_distrib,
      mul_neg, neg_mul, neg_mul_neg, CommRing.mul_comm (b * y) (a * x),
      CommRing.add_assoc]
  have h2 :
      (a * y + b * x) * (a * y + b * x) =
        (a * y) * (a * y) + (a * y) * (b * x) +
          ((a * y) * (b * x) + (b * x) * (b * x)) := by
    rw [CommRing.left_distrib, right_distrib, right_distrib,
      CommRing.mul_comm (b * x) (a * y), CommRing.add_assoc]
  have h_sq_ax : (a * x) * (a * x) = (a * a) * (x * x) := by
    rw [CommRing.mul_assoc, ← CommRing.mul_assoc x a x, CommRing.mul_comm x a,
      CommRing.mul_assoc a x x, ← CommRing.mul_assoc]
  have h_sq_by : (b * y) * (b * y) = (b * b) * (y * y) := by
    rw [CommRing.mul_assoc, ← CommRing.mul_assoc y b y, CommRing.mul_comm y b,
      CommRing.mul_assoc b y y, ← CommRing.mul_assoc]
  have h_sq_ay : (a * y) * (a * y) = (a * a) * (y * y) := by
    rw [CommRing.mul_assoc, ← CommRing.mul_assoc y a y, CommRing.mul_comm y a,
      CommRing.mul_assoc a y y, ← CommRing.mul_assoc]
  have h_sq_bx : (b * x) * (b * x) = (b * b) * (x * x) := by
    rw [CommRing.mul_assoc, ← CommRing.mul_assoc x b x, CommRing.mul_comm x b,
      CommRing.mul_assoc b x x, ← CommRing.mul_assoc]
  have h_rhs :
      (a * a + b * b) * (x * x + y * y) =
        ((a * a) * (x * x) + (a * a) * (y * y)) +
          ((b * b) * (x * x) + (b * b) * (y * y)) := by
    rw [right_distrib, CommRing.left_distrib, CommRing.left_distrib]
  change
    (a * x + -(b * y)) * (a * x + -(b * y)) + (a * y + b * x) * (a * y + b * x) =
      (a * a + b * b) * (x * x + y * y)
  rw [h1, h2, hc1, h_sq_ax, h_sq_by, h_sq_ay, h_sq_bx, h_rhs]
  let t := (a * y) * (b * x)
  let p1 := (a * a) * (x * x)
  let p2 := (b * b) * (y * y)
  let p3 := (a * a) * (y * y)
  let p4 := (b * b) * (x * x)
  have h_cancel1 :
      (-t) + (p2 + (p3 + (t + (t + p4)))) = p2 + (p3 + (t + p4)) := by
    rw [add_left_comm (-t) p2, add_left_comm (-t) p3,
      ← CommRing.add_assoc (-t) t, neg_add, zero_add']
  have h_cancel2 :
      (-t) + (p2 + (p3 + (t + p4))) = p2 + (p3 + p4) := by
    rw [add_left_comm (-t) p2, add_left_comm (-t) p3,
      ← CommRing.add_assoc (-t) t, neg_add, zero_add']
  change (p1 + -t + (-t + p2)) + (p3 + t + (t + p4)) = (p1 + p3) + (p4 + p2)
  simp only [CommRing.add_assoc]
  rw [h_cancel1, h_cancel2, add_left_comm p2 p3 p4, CommRing.add_comm p2 p4]

/-- Any unit-modulus complex phase rotation `u` (`u.normSq = 1`) preserves
the squared modulus of `z`. -/
theorem strang_phase_preserves_norm_sq {R : Type} [CommRing R]
    (u z : ComplexR R) (h_unit : u.normSq = 1) :
    (ComplexR.mul u z).normSq = z.normSq := by
  rw [complex_normSq_mul, h_unit, one_mul']

/-! ### Theorem 2: Dimension-Independent Cayley Transform Unitarity Core -/

/-- Minimal non-commutative `*`-algebra covering `N × N` complex matrices. -/
class StarRing (M : Type) extends Add M, Sub M, Mul M, Neg M, OfNat M 1 where
  /-- Hermitian adjoint operation. -/
  adj : M → M
  /-- Associativity of addition. -/
  add_assoc : ∀ a b c : M, (a + b) + c = a + (b + c)
  /-- Commutativity of addition. -/
  add_comm : ∀ a b : M, a + b = b + a
  /-- Definition of subtraction via negation. -/
  sub_eq : ∀ a b : M, a - b = a + (-b)
  /-- Associativity of multiplication. -/
  mul_assoc : ∀ a b c : M, (a * b) * c = a * (b * c)
  /-- Left multiplicative identity. -/
  one_mul : ∀ a : M, 1 * a = a
  /-- Right multiplicative identity. -/
  mul_one : ∀ a : M, a * 1 = a
  /-- Left distributivity. -/
  left_distrib : ∀ a b c : M, a * (b + c) = a * b + a * c
  /-- Right distributivity. -/
  right_distrib : ∀ a b c : M, (a + b) * c = a * c + b * c
  /-- Left negation factor. -/
  neg_mul : ∀ a b : M, (-a) * b = -(a * b)
  /-- Right negation factor. -/
  mul_neg : ∀ a b : M, a * (-b) = -(a * b)
  /-- Involution of negation. -/
  neg_neg : ∀ a : M, -(-a) = a
  /-- Adjoint preserves identity. -/
  adj_one : adj 1 = 1
  /-- Adjoint distributes over addition. -/
  adj_add : ∀ a b : M, adj (a + b) = adj a + adj b
  /-- Adjoint commutes with negation. -/
  adj_neg : ∀ a : M, adj (-a) = -(adj a)

/-- Dimension-independent algebraic core of Cayley transform unitarity: for any
skew-Hermitian `A` (`adj A = -A`), `adj (1 - A) * (1 - A) = adj (1 + A) * (1 + A)`. -/
theorem cayley_skew_hermitian_identity {M : Type} [StarRing M]
    (A : M) (h_skew : StarRing.adj A = -A) :
    StarRing.adj (1 - A) * (1 - A) = StarRing.adj (1 + A) * (1 + A) := by
  rw [StarRing.sub_eq, StarRing.adj_add, StarRing.adj_one,
    StarRing.adj_neg, h_skew, StarRing.neg_neg]
  rw [StarRing.adj_add, StarRing.adj_one, h_skew]
  rw [StarRing.right_distrib, StarRing.left_distrib, StarRing.left_distrib,
    StarRing.right_distrib, StarRing.left_distrib, StarRing.left_distrib]
  rw [StarRing.one_mul, StarRing.one_mul, StarRing.one_mul,
    StarRing.mul_one, StarRing.mul_neg, StarRing.neg_mul, StarRing.mul_one]
  rw [StarRing.add_assoc, StarRing.add_assoc]
  congr 1
  rw [← StarRing.add_assoc (-A) A (-(A * A)), StarRing.add_comm (-A) A,
    StarRing.add_assoc A (-A) (-(A * A)), StarRing.neg_mul]

/-! ### Theorem 3: mHC Birkhoff Polytope `B_3` Multiplicative Closure -/

/-- Row-sum closure for the product of two `3 × 3` doubly stochastic matrices. -/
theorem birkhoff_3x3_row_closed
    (m00 m01 m02 n00 n01 n02 n10 n11 n12 n20 n21 n22 : Int)
    (hm : m00 + m01 + m02 = 1)
    (hn0 : n00 + n01 + n02 = 1)
    (hn1 : n10 + n11 + n12 = 1)
    (hn2 : n20 + n21 + n22 = 1) :
    (m00 * n00 + m01 * n10 + m02 * n20) +
      (m00 * n01 + m01 * n11 + m02 * n21) +
      (m00 * n02 + m01 * n12 + m02 * n22) = 1 := by
  have h :
      (m00 * n00 + m01 * n10 + m02 * n20) +
        (m00 * n01 + m01 * n11 + m02 * n21) +
        (m00 * n02 + m01 * n12 + m02 * n22) =
        m00 * (n00 + n01 + n02) +
          m01 * (n10 + n11 + n12) +
          m02 * (n20 + n21 + n22) := by
    grind
  rw [h, hn0, hn1, hn2]
  grind

/-- Column-sum closure for the product of two `3 × 3` doubly stochastic matrices. -/
theorem birkhoff_3x3_col_closed
    (m00 m01 m02 m10 m11 m12 m20 m21 m22 n00 n10 n20 : Int)
    (hm0 : m00 + m10 + m20 = 1)
    (hm1 : m01 + m11 + m21 = 1)
    (hm2 : m02 + m12 + m22 = 1)
    (hn : n00 + n10 + n20 = 1) :
    (m00 * n00 + m01 * n10 + m02 * n20) +
      (m10 * n00 + m11 * n10 + m12 * n20) +
      (m20 * n00 + m21 * n10 + m22 * n20) = 1 := by
  have h :
      (m00 * n00 + m01 * n10 + m02 * n20) +
        (m10 * n00 + m11 * n10 + m12 * n20) +
        (m20 * n00 + m21 * n10 + m22 * n20) =
        (m00 + m10 + m20) * n00 +
          (m01 + m11 + m21) * n10 +
          (m02 + m12 + m22) * n20 := by
    grind
  rw [h, hm0, hm1, hm2]
  grind

/-! ### Theorem 4: Exact Density-Matrix Wave-Particle Complementarity -/

/-- Exact algebraic complementarity identity `V²(ρ) + D²(ρ) = 2 * Tr(ρ²) - 1`. -/
theorem density_matrix_duality_identity (p1 p2 r_re r_im : Int) :
    let d_sq := 2 * (p1 * p1 + p2 * p2) - 1
    let v_sq := 4 * (r_re * r_re + r_im * r_im)
    let tr_rho2 := p1 * p1 + p2 * p2 + 2 * (r_re * r_re + r_im * r_im)
    v_sq + d_sq = 2 * tr_rho2 - 1 := by
  grind

/-- Pure-state equality `V²(ρ) + D²(ρ) = 1` when `p1 + p2 = 1` and
`|r|² = p1 * p2`. -/
theorem pure_state_duality_eq_one (p1 p2 r_re r_im : Int)
    (h_trace : p1 + p2 = 1)
    (h_pure : r_re * r_re + r_im * r_im = p1 * p2) :
    let d_sq := 2 * (p1 * p1 + p2 * p2) - 1
    let v_sq := 4 * (r_re * r_re + r_im * r_im)
    v_sq + d_sq = 1 := by
  have h_id : (p1 + p2) * (p1 + p2) = p1 * p1 + 2 * (p1 * p2) + p2 * p2 := by
    grind
  rw [h_trace] at h_id
  grind

end SchrodingerWPDU
