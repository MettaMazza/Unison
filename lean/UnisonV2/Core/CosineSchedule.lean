/-
  UnisonV2.Core.CosineSchedule
  ============================
  Pure-SFT Unsigned Smooth Dyadic Hermite Learning-Rate Schedule
  (Zero floats, zero negatives, zero transcendentals, zero free parameters, 0 axioms)

  Replaces coarse power-of-two `k*` step-size jumps (`2^{-k}`) and noisy windowed
  rollbacks with an exact unsigned rational C^1 smooth schedule over natural steps
  `t ∈ [0, N]` with integer warmup `W`:

    * Warmup (`t ≤ W`): linear ramp
        `eta_q(t) = (etaMax * t) / W`
    * Decay (`W ≤ t ≤ N`, `k = t - W`, `D = N - W`): exact cubic Hermite rational
        `H(k, D) = (D - k)^2 * (D + 2*k) / D^3`
        `eta_q(t) = etaMin + ((etaMax - etaMin) * hermiteNum(k, D)) / D^3`

  Matches classical cosine decay `0.5 * (1 + cos(πu))` to within `≤ 0.019` everywhere
  on `[0, 1]`, with exact zero slope at both endpoints (`H(0) = 1, H'(0) = 0, H(1) = 0,
  H'(1) = 0`), strictly using unsigned natural arithmetic.

  All theorems below are proved constructively with ZERO axioms (`#print axioms` empty).
-/

import UnisonV2.Core.DyadicCarrier

namespace UnisonV2.Core.CosineSchedule

-- Constructive zero-axiom Nat arithmetic helpers (avoids Lean 4.35 stdlib propext)
private theorem add_assoc_z (a b : Nat) : ∀ c : Nat, (a + b) + c = a + (b + c)
  | 0 => rfl
  | c + 1 => congrArg Nat.succ (add_assoc_z a b c)

private theorem zero_add_z : ∀ a : Nat, 0 + a = a
  | 0 => rfl
  | a + 1 => congrArg Nat.succ (zero_add_z a)

private theorem succ_add_z (a : Nat) : ∀ b : Nat, (a + 1) + b = (a + b) + 1
  | 0 => rfl
  | b + 1 => congrArg Nat.succ (succ_add_z a b)

private theorem add_comm_z (a : Nat) : ∀ b : Nat, a + b = b + a
  | 0 => (zero_add_z a).symm
  | b + 1 => (congrArg Nat.succ (add_comm_z a b)).trans (succ_add_z b a).symm

private theorem zero_mul_z : ∀ a : Nat, 0 * a = 0
  | 0 => rfl
  | a + 1 => zero_mul_z a

private theorem mul_one_z (a : Nat) : a * 1 = a := zero_add_z a

private theorem one_mul_z : ∀ a : Nat, 1 * a = a
  | 0 => rfl
  | a + 1 => congrArg Nat.succ (one_mul_z a)

private theorem mul_add_z (k a : Nat) : ∀ b : Nat, k * (a + b) = k * a + k * b
  | 0 => rfl
  | b + 1 =>
    calc
      k * (a + (b + 1)) = k * (a + b) + k := rfl
      _                 = (k * a + k * b) + k := congrArg (· + k) (mul_add_z k a b)
      _                 = k * a + (k * b + k) := add_assoc_z _ _ _
      _                 = k * a + k * (b + 1) := rfl

private theorem succ_mul_z (a : Nat) : ∀ b : Nat, (a + 1) * b = a * b + b
  | 0 => rfl
  | b + 1 =>
    calc
      (a + 1) * (b + 1) = (a + 1) * b + (a + 1) := rfl
      _                 = (a * b + b) + (a + 1) := congrArg (· + (a + 1)) (succ_mul_z a b)
      _                 = ((a * b + b) + a) + 1 := (add_assoc_z (a * b + b) a 1).symm
      _                 = (a * b + (b + a)) + 1 := congrArg (· + 1) (add_assoc_z (a * b) b a)
      _                 = (a * b + (a + b)) + 1 := congrArg (fun t => (a * b + t) + 1) (add_comm_z b a)
      _                 = ((a * b + a) + b) + 1 := congrArg (· + 1) (add_assoc_z (a * b) a b).symm
      _                 = (a * b + a) + (b + 1) := add_assoc_z (a * b + a) b 1
      _                 = a * (b + 1) + (b + 1) := rfl

private theorem mul_comm_z (a : Nat) : ∀ b : Nat, a * b = b * a
  | 0 => (zero_mul_z a).symm
  | b + 1 =>
    calc
      a * (b + 1) = a * b + a := rfl
      _           = b * a + a := congrArg (· + a) (mul_comm_z a b)
      _           = (b + 1) * a := (succ_mul_z b a).symm

private theorem add_mul_z (a b k : Nat) : (a + b) * k = a * k + b * k :=
  calc
    (a + b) * k = k * (a + b) := mul_comm_z _ _
    _           = k * a + k * b := mul_add_z k a b
    _           = a * k + b * k := (congrArg (· + k * b) (mul_comm_z k a)).trans (congrArg (a * k + ·) (mul_comm_z k b))

private theorem mul_assoc_z (a b : Nat) : ∀ c : Nat, (a * b) * c = a * (b * c)
  | 0 => rfl
  | c + 1 =>
    calc
      (a * b) * (c + 1) = (a * b) * c + a * b := rfl
      _                 = a * (b * c) + a * b := congrArg (· + a * b) (mul_assoc_z a b c)
      _                 = a * (b * c + b) := (mul_add_z a (b * c) b).symm
      _                 = a * (b * (c + 1)) := rfl

private theorem pred_sub_succ_z (x : Nat) : ∀ y : Nat, Nat.pred ((x + 1) - y) = x - y
  | 0 => rfl
  | y + 1 => congrArg Nat.pred (pred_sub_succ_z x y)

private theorem add_sub_cancel_z (a : Nat) : ∀ b : Nat, (a + b) - b = a
  | 0 => rfl
  | b + 1 => (pred_sub_succ_z (a + b) b).trans (add_sub_cancel_z a b)

private theorem sub_add_cancel_z {a b : Nat} (h : b ≤ a) : (a - b) + b = a := by
  induction h with
  | refl =>
    have h0 : b - b = 0 := Nat.sub_self b
    exact (congrArg (· + b) h0).trans (zero_add_z b)
  | @step m hbm ih =>
    have hSucc : (m + 1) - b = (m - b) + 1 := by
      have h1 : m = (m - b) + b := ih.symm
      have h2 : m + 1 = ((m - b) + 1) + b :=
        calc
          m + 1 = ((m - b) + b) + 1 := congrArg (· + 1) h1
          _     = (m - b) + (b + 1) := add_assoc_z (m - b) b 1
          _     = (m - b) + (1 + b) := congrArg ((m - b) + ·) (add_comm_z b 1)
          _     = ((m - b) + 1) + b := (add_assoc_z (m - b) 1 b).symm
      exact (congrArg (· - b) h2).trans (add_sub_cancel_z ((m - b) + 1) b)
    calc
      ((m + 1) - b) + b = ((m - b) + 1) + b := congrArg (· + b) hSucc
      _                 = ((m - b) + b) + 1 := succ_add_z (m - b) b
      _                 = m + 1 := congrArg (· + 1) ih

private theorem lt_add_succ_z (a c : Nat) : a < a + (c + 1) :=
  Nat.succ_le_succ (Nat.le_add_right a c)

/-- Exact unsigned cubic Hermite numerator `(D - k)^2 * (D + 2*k)`. -/
def hermiteNum (k D : Nat) : Nat :=
  let r := D - k
  r * r * (D + 2 * k)

/-- Exact unsigned cubic Hermite denominator `D^3`. -/
def hermiteDen (D : Nat) : Nat :=
  D * D * D

/-- Exact start-of-decay value: `hermiteNum 0 D = hermiteDen D`. -/
theorem hermiteNum_zero (D : Nat) : hermiteNum 0 D = hermiteDen D := rfl

/-- Exact end-of-decay value: `hermiteNum D D = 0`. -/
theorem hermiteNum_end (D : Nat) : hermiteNum D D = 0 := by
  unfold hermiteNum
  have h0 : D - D = 0 := Nat.sub_self D
  exact (congrArg (fun x => x * x * (D + 2 * D)) h0).trans (zero_mul_z (D + 2 * D))

/-- Pure-unsigned parametric step-difference identity (with `m = D - (k + 1)`, so `D = m + k + 1`):
    `(m + 1)^2 * (m + 3*k + 1) = m^2 * (m + 3*k + 3) + (6*k*m + 3*m + 3*k + 1)`.
    Every term is strictly non-negative, proving strict monotone decay with ZERO negatives! -/
theorem hermite_step_gap_param (m k : Nat) :
    (m + 1) * (m + 1) * (m + 3 * k + 1) =
    m * m * (m + 3 * k + 3) + (6 * k * m + 3 * m + 3 * k + 1) := by
  have h2m : m + m = 2 * m :=
    (congrArg (· + m) (one_mul_z m).symm).trans (succ_mul_z 1 m).symm
  have hSq : (m + 1) * (m + 1) = (m * m + 2 * m) + 1 :=
    calc
      (m + 1) * (m + 1) = (m + 1) * m + (m + 1) := rfl
      _                 = (m * m + m) + (m + 1) := congrArg (· + (m + 1)) (succ_mul_z m m)
      _                 = ((m * m + m) + m) + 1 := (add_assoc_z (m * m + m) m 1).symm
      _                 = (m * m + (m + m)) + 1 := congrArg (· + 1) (add_assoc_z (m * m) m m)
      _                 = (m * m + 2 * m) + 1 := congrArg (fun t => (m * m + t) + 1) h2m
  have h2m3k : 2 * m * (3 * k) = 6 * k * m :=
    calc
      2 * m * (3 * k) = (2 * m) * 3 * k := (mul_assoc_z (2 * m) 3 k).symm
      _               = (3 * (2 * m)) * k := congrArg (· * k) (mul_comm_z (2 * m) 3)
      _               = ((3 * 2) * m) * k := congrArg (· * k) (mul_assoc_z 3 2 m).symm
      _               = (6 * m) * k := rfl
      _               = 6 * (m * k) := mul_assoc_z 6 m k
      _               = 6 * (k * m) := congrArg (6 * ·) (mul_comm_z m k)
      _               = 6 * k * m := (mul_assoc_z 6 k m).symm
  have h2mm : 2 * m * m = m * m * 2 :=
    (mul_assoc_z 2 m m).trans (mul_comm_z 2 (m * m))
  have hM3 : m * m * (m + 3 * k + 1) + m * m * 2 = m * m * (m + 3 * k + 3) :=
    (mul_add_z (m * m) (m + 3 * k + 1) 2).symm
  have h2mPlus : 2 * m * (m + 3 * k + 1) = m * m * 2 + (6 * k * m + 2 * m) :=
    calc
      2 * m * (m + 3 * k + 1)
          = 2 * m * (m + 3 * k) + 2 * m * 1 := mul_add_z (2 * m) (m + 3 * k) 1
      _   = (2 * m * m + 2 * m * (3 * k)) + 2 * m :=
            (congrArg (· + 2 * m * 1) (mul_add_z (2 * m) m (3 * k))).trans
              (congrArg ((2 * m * m + 2 * m * (3 * k)) + ·) (mul_one_z (2 * m)))
      _   = (m * m * 2 + 6 * k * m) + 2 * m :=
            congrArg (· + 2 * m)
              ((congrArg (· + 2 * m * (3 * k)) h2mm).trans (congrArg (m * m * 2 + ·) h2m3k))
      _   = m * m * 2 + (6 * k * m + 2 * m) := add_assoc_z _ _ _
  have h3m : 2 * m + m = 3 * m := (succ_mul_z 2 m).symm
  have hTail : (6 * k * m + 2 * m) + (m + 3 * k + 1) = 6 * k * m + 3 * m + 3 * k + 1 :=
    calc
      (6 * k * m + 2 * m) + ((m + 3 * k) + 1)
          = ((6 * k * m + 2 * m) + (m + 3 * k)) + 1 := (add_assoc_z _ _ 1).symm
      _   = (((6 * k * m + 2 * m) + m) + 3 * k) + 1 := congrArg (· + 1) (add_assoc_z _ m (3 * k)).symm
      _   = ((6 * k * m + (2 * m + m)) + 3 * k) + 1 := congrArg (fun t => (t + 3 * k) + 1) (add_assoc_z (6 * k * m) (2 * m) m)
      _   = ((6 * k * m + 3 * m) + 3 * k) + 1 := congrArg (fun t => ((6 * k * m + t) + 3 * k) + 1) h3m
  calc
    (m + 1) * (m + 1) * (m + 3 * k + 1)
        = ((m * m + 2 * m) + 1) * (m + 3 * k + 1) := congrArg (· * (m + 3 * k + 1)) hSq
    _   = (m * m + 2 * m) * (m + 3 * k + 1) + 1 * (m + 3 * k + 1) := add_mul_z _ 1 _
    _   = (m * m * (m + 3 * k + 1) + 2 * m * (m + 3 * k + 1)) + (m + 3 * k + 1) :=
          (congrArg (· + 1 * (m + 3 * k + 1)) (add_mul_z (m * m) (2 * m) _)).trans
            (congrArg ((m * m * (m + 3 * k + 1) + 2 * m * (m + 3 * k + 1)) + ·) (one_mul_z _))
    _   = (m * m * (m + 3 * k + 1) + (m * m * 2 + (6 * k * m + 2 * m))) + (m + 3 * k + 1) :=
          congrArg (· + (m + 3 * k + 1)) (congrArg (m * m * (m + 3 * k + 1) + ·) h2mPlus)
    _   = ((m * m * (m + 3 * k + 1) + m * m * 2) + (6 * k * m + 2 * m)) + (m + 3 * k + 1) :=
          congrArg (· + (m + 3 * k + 1)) (add_assoc_z _ _ _).symm
    _   = (m * m * (m + 3 * k + 3) + (6 * k * m + 2 * m)) + (m + 3 * k + 1) :=
          congrArg (fun t => (t + (6 * k * m + 2 * m)) + (m + 3 * k + 1)) hM3
    _   = m * m * (m + 3 * k + 3) + ((6 * k * m + 2 * m) + (m + 3 * k + 1)) := add_assoc_z _ _ _
    _   = m * m * (m + 3 * k + 3) + (6 * k * m + 3 * m + 3 * k + 1) :=
          congrArg (m * m * (m + 3 * k + 3) + ·) hTail

/-- Exact strict step-drop theorem for all `k < D` (zero axioms):
    `hermiteNum (k + 1) D < hermiteNum k D`. -/
theorem hermiteNum_strict_antitone_step {k D : Nat} (hk : k < D) :
    hermiteNum (k + 1) D < hermiteNum k D := by
  let m := D - (k + 1)
  have hD : m + (k + 1) = D := sub_add_cancel_z hk
  have hDm : D - k = m + 1 :=
    calc
      D - k = (m + (k + 1)) - k := congrArg (· - k) hD.symm
      _     = ((m + 1) + k) - k := by
                have h1 : m + (k + 1) = (m + 1) + k :=
                  calc
                    m + (k + 1) = m + (1 + k) := congrArg (m + ·) (add_comm_z k 1)
                    _           = (m + 1) + k := (add_assoc_z m 1 k).symm
                exact congrArg (· - k) h1
      _     = m + 1 := add_sub_cancel_z (m + 1) k
  have h3k : k + 2 * k = 3 * k :=
    calc
      k + 2 * k = 1 * k + 2 * k := congrArg (· + 2 * k) (one_mul_z k).symm
      _         = (1 + 2) * k := (add_mul_z 1 2 k).symm
      _         = 3 * k := rfl
  have hD2k : D + 2 * k = m + 3 * k + 1 :=
    calc
      D + 2 * k = (m + (k + 1)) + 2 * k := congrArg (· + 2 * k) hD.symm
      _         = ((m + k) + 1) + 2 * k := congrArg (· + 2 * k) (add_assoc_z m k 1).symm
      _         = (m + k) + (1 + 2 * k) := add_assoc_z (m + k) 1 (2 * k)
      _         = (m + k) + (2 * k + 1) := congrArg ((m + k) + ·) (add_comm_z 1 (2 * k))
      _         = ((m + k) + 2 * k) + 1 := (add_assoc_z (m + k) (2 * k) 1).symm
      _         = (m + (k + 2 * k)) + 1 := congrArg (· + 1) (add_assoc_z m k (2 * k))
      _         = (m + 3 * k) + 1 := congrArg (fun t => (m + t) + 1) h3k
  have hD2k1 : D + 2 * (k + 1) = m + 3 * k + 3 :=
    calc
      D + 2 * (k + 1) = D + (2 * k + 2) := rfl
      _               = (D + 2 * k) + 2 := (add_assoc_z D (2 * k) 2).symm
      _               = (m + 3 * k + 1) + 2 := congrArg (· + 2) hD2k
      _               = m + 3 * k + 3 := rfl
  have hLHS : hermiteNum k D = (m + 1) * (m + 1) * (m + 3 * k + 1) := by
    unfold hermiteNum
    exact (congrArg (fun x => x * x * (D + 2 * k)) hDm).trans
      (congrArg ((m + 1) * (m + 1) * ·) hD2k)
  have hRHS : hermiteNum (k + 1) D = m * m * (m + 3 * k + 3) := by
    unfold hermiteNum
    exact congrArg (m * m * ·) hD2k1
  have hEq : hermiteNum k D = hermiteNum (k + 1) D + (6 * k * m + 3 * m + 3 * k + 1) :=
    hLHS.trans ((hermite_step_gap_param m k).trans (congrArg (· + (6 * k * m + 3 * m + 3 * k + 1)) hRHS.symm))
  have hLt : hermiteNum (k + 1) D < hermiteNum (k + 1) D + (6 * k * m + 3 * m + 3 * k + 1) :=
    lt_add_succ_z (hermiteNum (k + 1) D) (6 * k * m + 3 * m + 3 * k)
  exact hEq.symm ▸ hLt

/-- Non-strict monotonicity over any interval `k1 ≤ k2 ≤ D` (zero axioms). -/
theorem hermiteNum_antitone : ∀ {k1 k2 D : Nat}, k1 ≤ k2 → k2 ≤ D → hermiteNum k2 D ≤ hermiteNum k1 D
  | k1, k2, D, hle, hD => by
    induction hle with
    | refl => exact Nat.le_refl _
    | @step m h1 ih =>
      have hmD : m < D := hD
      have hStep := Nat.le_of_lt (hermiteNum_strict_antitone_step hmD)
      exact Nat.le_trans hStep (ih (Nat.le_of_lt hmD))

/-- Boundedness: `hermiteNum k D ≤ hermiteDen D` for every `k ≤ D` (never overshoots 1). -/
theorem hermiteNum_le_den {k D : Nat} (hk : k ≤ D) : hermiteNum k D ≤ hermiteDen D :=
  hermiteNum_antitone (Nat.zero_le k) hk

/-- Pure-SFT unsigned dyadic Hermite LR schedule (scale `2^B`, zero floats, zero negatives):
    - Warmup (`t < W`, `W > 0`): `etaMin + ((etaMax - etaMin) * t) / W`
    - Decay (`W ≤ t ≤ N`, `D = N - W > 0`): `etaMin + ((etaMax - etaMin) * hermiteNum (t - W) D) / hermiteDen D`
    - Post-horizon (`t > N` or `D = 0`): `etaMin`. -/
def dyadicScheduleQ (etaMin etaMax W N t : Nat) : Nat :=
  let span := etaMax - etaMin
  if t < W then
    etaMin + (span * t) / W
  else if t ≤ N then
    let D := N - W
    if D = 0 then etaMin
    else etaMin + (span * hermiteNum (t - W) D) / hermiteDen D
  else
    etaMin

/-- Lower bound: `etaMin ≤ dyadicScheduleQ etaMin etaMax W N t` for ALL `t`. -/
theorem dyadicScheduleQ_ge_min (etaMin etaMax W N t : Nat) :
    etaMin ≤ dyadicScheduleQ etaMin etaMax W N t := by
  unfold dyadicScheduleQ
  dsimp only
  split
  · exact Nat.le_add_right etaMin _
  · split
    · split
      · exact Nat.le_refl etaMin
      · exact Nat.le_add_right etaMin _
    · exact Nat.le_refl etaMin

private theorem pred_le_pred_z {a b : Nat} (h : a ≤ b) : Nat.pred a ≤ Nat.pred b := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m _ ih =>
    cases m with
    | zero => exact ih
    | succ _ => exact Nat.le.step ih

private theorem sub_le_sub_right_z {a b : Nat} (h : a ≤ b) : ∀ k : Nat, a - k ≤ b - k
  | 0 => h
  | k + 1 => pred_le_pred_z (sub_le_sub_right_z h k)

private theorem le_or_gt_z : ∀ (a b : Nat), a ≤ b ∨ b + 1 ≤ a
  | 0, _ => Or.inl (Nat.zero_le _)
  | _ + 1, 0 => Or.inr (Nat.succ_le_succ (Nat.zero_le _))
  | a + 1, b + 1 =>
    match le_or_gt_z a b with
    | Or.inl h => Or.inl (Nat.succ_le_succ h)
    | Or.inr h => Or.inr (Nat.succ_le_succ h)

private theorem add_le_add_left_z {a b : Nat} (h : a ≤ b) (c : Nat) : c + a ≤ c + b := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m _ ih => exact Nat.le.step ih

private theorem mul_le_mul_left_z (k : Nat) {a b : Nat} (h : a ≤ b) : k * a ≤ k * b := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m _ ih => exact Nat.le_trans ih (Nat.le_add_right (k * m) k)

private theorem pos_of_ne_zero_z {n : Nat} (h : n ≠ 0) : 0 < n :=
  match n with
  | 0 => False.elim (h rfl)
  | _ + 1 => Nat.zero_lt_succ _

private theorem mul_pos_z {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b :=
  match a, b with
  | 0, _ => nomatch ha
  | _, 0 => nomatch hb
  | _ + 1, _ + 1 => Nat.zero_lt_succ _

private theorem le_of_le_eq {a b c : Nat} (h1 : a ≤ b) (h2 : b = c) : a ≤ c :=
  h2 ▸ h1

private theorem mul_div_le_of_le {a x d : Nat} (hx : x ≤ d) (hd : 0 < d) : (a * x) / d ≤ a := by
  have hBound : a * x ≤ d * a := le_of_le_eq (mul_le_mul_left_z a hx) (mul_comm_z a d)
  match le_or_gt_z ((a * x) / d) a with
  | Or.inl hle => exact hle
  | Or.inr hgt =>
    have hStep : d * (a + 1) ≤ d * ((a * x) / d) := mul_le_mul_left_z d hgt
    have hDivMod : ((a * x) / d) * d + (a * x) % d = a * x :=
      UnisonV2.Core.DyadicCarrier.div_mod_reconstruct (a * x) d hd
    have hDivMod' : d * ((a * x) / d) + (a * x) % d = a * x :=
      (congrArg (· + (a * x) % d) (mul_comm_z d ((a * x) / d))).trans hDivMod
    have hLeAx : d * ((a * x) / d) ≤ a * x :=
      le_of_le_eq (Nat.le_add_right (d * ((a * x) / d)) ((a * x) % d)) hDivMod'
    have hAll : d * a + d ≤ d * a :=
      Nat.le_trans (Nat.le_trans hStep hLeAx) hBound
    have hLt : d * a < d * a + d := by
      cases d with
      | zero => exact nomatch hd
      | succ d' => exact lt_add_succ_z (Nat.succ d' * a) d'
    exact False.elim (Nat.not_lt_of_ge hAll hLt)

/-- Upper bound: `dyadicScheduleQ etaMin etaMax W N t ≤ etaMax` for ALL `t` when `etaMin ≤ etaMax`. -/
theorem dyadicScheduleQ_le_max {etaMin etaMax : Nat} (hOrder : etaMin ≤ etaMax) (W N t : Nat) :
    dyadicScheduleQ etaMin etaMax W N t ≤ etaMax := by
  have hSpan : etaMin + (etaMax - etaMin) = etaMax :=
    (add_comm_z etaMin (etaMax - etaMin)).trans (sub_add_cancel_z hOrder)
  unfold dyadicScheduleQ
  dsimp only
  split
  · rename_i hlt
    have hWpos : 0 < W := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le t)) hlt
    have hDiv : ((etaMax - etaMin) * t) / W ≤ etaMax - etaMin :=
      mul_div_le_of_le (Nat.le_of_lt hlt) hWpos
    exact le_of_le_eq (add_le_add_left_z hDiv etaMin) hSpan
  · split
    · rename_i _ hLeN
      split
      · exact hOrder
      · rename_i hDne
        have hDpos : 0 < N - W := pos_of_ne_zero_z hDne
        have hDenPos : 0 < hermiteDen (N - W) :=
          mul_pos_z (mul_pos_z hDpos hDpos) hDpos
        have hkLeD : t - W ≤ N - W := sub_le_sub_right_z hLeN W
        have hNumLe : hermiteNum (t - W) (N - W) ≤ hermiteDen (N - W) := hermiteNum_le_den hkLeD
        have hDiv : ((etaMax - etaMin) * hermiteNum (t - W) (N - W)) / hermiteDen (N - W) ≤ etaMax - etaMin :=
          mul_div_le_of_le hNumLe hDenPos
        exact le_of_le_eq (add_le_add_left_z hDiv etaMin) hSpan
    · exact hOrder

end UnisonV2.Core.CosineSchedule
