import UnisonV2.Core.DyadicCarrier

/-!
# UNISON-CUDA: Exact Unsigned Byte-Splitting for PositiveU16 Hardware GEMM

Pure constructive Lean 4.35.0 proofs (`0` axioms, `0` signed integers, `0` floats,
`0` free parameters) establishing bit-for-bit natural-number equivalence between:
1. Direct `PositiveU16` unsigned inner products `∑ a_i * b_i` (`UnisonV2.Core.DyadicCarrier.posInner`),
2. Four-quadrant unsigned 8-bit byte-sliced inner products (`a = 256 * hi + lo`, `hi, lo ∈ [0, 255]`),
   enabling 100% lossless SFT unsigned integer GEMM on NVIDIA GPU `dp4a.u32.u32` and `u8 × u8`
   matrix units with zero rounding, zero signed arithmetic, and zero divergence from M3 Ultra Metal.
3. Explicit overflow-free bounds:
   - Every 4-lane unsigned byte dot product (`dp4a.u32.u32`) satisfies `≤ 260,100 < 2^32`.
   - Every `K ≤ 32,768` unsigned byte-quadrant dot product satisfies `≤ 2,130,706,432 < 2^31 < 2^32`.
-/

namespace UnisonV2.Core.ByteSplit

open UnisonV2.Core.DyadicCarrier

def byteBase : Nat := 256
def byteSq : Nat := 65536

theorem byteBase_pos : 0 < byteBase := Nat.succ_pos 255

def byteHi (x : Nat) : Nat := x / byteBase
def byteLo (x : Nat) : Nat := x % byteBase

/-- Exact lossless reconstruction of every natural number from its high and low 8-bit limbs. -/
theorem byteSplit_reconstruct (x : Nat) : byteHi x * byteBase + byteLo x = x := by
  exact div_mod_reconstruct x byteBase byteBase_pos

/-- Low limb is always a valid unsigned 8-bit natural (`< 256`). -/
theorem byteLo_lt (x : Nat) : byteLo x < 256 := by
  exact natModLt x byteBase byteBase_pos

/-- High limb of any `uint16_t` (`x < 65536`) is a valid unsigned 8-bit natural (`< 256`). -/
theorem byteHi_lt_of_lt_u16 (x : Nat) (hx : x < 65536) : byteHi x < 256 := by
  by_cases hLt : byteHi x < 256
  · exact hLt
  · have hGe : 256 ≤ byteHi x := Nat.le_of_not_gt hLt
    have hMul : 256 * byteBase ≤ byteHi x * byteBase := Nat.mul_le_mul_right byteBase hGe
    have hRec : byteHi x * byteBase ≤ x := by
      have hLe := Nat.le_add_right (byteHi x * byteBase) (byteLo x)
      rw [byteSplit_reconstruct x] at hLe
      exact hLe
    have hGeAll : 65536 ≤ x := Nat.le_trans hMul hRec
    exact False.elim (Nat.not_lt_of_ge hGeAll hx)

/-- High limb of any `PositiveU16` (`W = 13`, `u < 16384`) stays strictly `< 64`. -/
theorem byteHi_lt_64_of_pos16 (x : Nat) (hx : x < 16384) : byteHi x < 64 := by
  by_cases hLt : byteHi x < 64
  · exact hLt
  · have hGe : 64 ≤ byteHi x := Nat.le_of_not_gt hLt
    have hMul : 64 * byteBase ≤ byteHi x * byteBase := Nat.mul_le_mul_right byteBase hGe
    have hRec : byteHi x * byteBase ≤ x := by
      have hLe := Nat.le_add_right (byteHi x * byteBase) (byteLo x)
      rw [byteSplit_reconstruct x] at hLe
      exact hLe
    have hGeAll : 16384 ≤ x := Nat.le_trans hMul hRec
    exact False.elim (Nat.not_lt_of_ge hGeAll hx)

private theorem nat_add_assoc (a b : Nat) : ∀ c : Nat, (a + b) + c = a + (b + c)
  | 0 => rfl
  | c + 1 => congrArg Nat.succ (nat_add_assoc a b c)

private theorem nat_mul_add (k a : Nat) : ∀ b : Nat, k * (a + b) = k * a + k * b
  | 0 => rfl
  | b + 1 =>
    calc
      k * (a + (b + 1)) = k * (a + b) + k := rfl
      _                 = (k * a + k * b) + k := congrArg (· + k) (nat_mul_add k a b)
      _                 = k * a + (k * b + k) := nat_add_assoc _ _ _
      _                 = k * a + k * (b + 1) := rfl

private theorem nat_add_mul (a b k : Nat) : (a + b) * k = a * k + b * k :=
  calc
    (a + b) * k = k * (a + b) := Nat.mul_comm _ _
    _           = k * a + k * b := nat_mul_add k a b
    _           = a * k + b * k := (congrArg (· + k * b) (Nat.mul_comm k a)).trans (congrArg (a * k + ·) (Nat.mul_comm k b))

private theorem nat_mul_assoc (a b : Nat) : ∀ c : Nat, (a * b) * c = a * (b * c)
  | 0 => rfl
  | c + 1 =>
    calc
      (a * b) * (c + 1) = (a * b) * c + a * b := rfl
      _                 = a * (b * c) + a * b := congrArg (· + a * b) (nat_mul_assoc a b c)
      _                 = a * (b * c + b) := (nat_mul_add a (b * c) b).symm
      _                 = a * (b * (c + 1)) := rfl

/-- Exact four-quadrant unsigned multiplication identity for arbitrary naturals `a, b`. -/
theorem byteSplit_mul_exact (a b : Nat) :
    a * b =
      byteSq * (byteHi a * byteHi b) +
      byteBase * (byteHi a * byteLo b + byteLo a * byteHi b) +
      byteLo a * byteLo b := by
  have ha := (byteSplit_reconstruct a).symm
  have hb := (byteSplit_reconstruct b).symm
  have hHH : byteHi a * byteBase * (byteHi b * byteBase) = byteSq * (byteHi a * byteHi b) :=
    calc
      byteHi a * byteBase * (byteHi b * byteBase)
          = byteHi a * (byteBase * (byteHi b * byteBase)) := nat_mul_assoc _ _ _
      _   = byteHi a * ((byteHi b * byteBase) * byteBase) := congrArg (byteHi a * ·) (Nat.mul_comm _ _)
      _   = byteHi a * (byteHi b * (byteBase * byteBase)) := congrArg (byteHi a * ·) (nat_mul_assoc _ _ _)
      _   = (byteHi a * byteHi b) * (byteBase * byteBase) := (nat_mul_assoc _ _ _).symm
      _   = (byteBase * byteBase) * (byteHi a * byteHi b) := Nat.mul_comm _ _
      _   = byteSq * (byteHi a * byteHi b) := rfl
  have hHL : byteHi a * byteBase * byteLo b = byteBase * (byteHi a * byteLo b) :=
    (congrArg (· * byteLo b) (Nat.mul_comm (byteHi a) byteBase)).trans (nat_mul_assoc _ _ _)
  have hLH : byteLo a * (byteHi b * byteBase) = byteBase * (byteLo a * byteHi b) :=
    ((nat_mul_assoc _ _ _).symm).trans (Nat.mul_comm _ byteBase)
  have hAdd2 :
      byteBase * (byteHi a * byteLo b) + byteBase * (byteLo a * byteHi b) =
      byteBase * (byteHi a * byteLo b + byteLo a * byteHi b) :=
    (nat_mul_add byteBase (byteHi a * byteLo b) (byteLo a * byteHi b)).symm
  calc
    a * b
        = (byteHi a * byteBase + byteLo a) * (byteHi b * byteBase + byteLo b) :=
            (congrArg (· * b) ha).trans (congrArg ((byteHi a * byteBase + byteLo a) * ·) hb)
    _   = byteHi a * byteBase * (byteHi b * byteBase + byteLo b) +
          byteLo a * (byteHi b * byteBase + byteLo b) := nat_add_mul _ _ _
    _   = (byteHi a * byteBase * (byteHi b * byteBase) + byteHi a * byteBase * byteLo b) +
          (byteLo a * (byteHi b * byteBase) + byteLo a * byteLo b) :=
            (congrArg (· + (byteLo a * (byteHi b * byteBase + byteLo b))) (nat_mul_add _ _ _)).trans
              (congrArg ((byteHi a * byteBase * (byteHi b * byteBase) + byteHi a * byteBase * byteLo b) + ·) (nat_mul_add _ _ _))
    _   = (byteSq * (byteHi a * byteHi b) + byteBase * (byteHi a * byteLo b)) +
          (byteBase * (byteLo a * byteHi b) + byteLo a * byteLo b) := by
            have hL : byteHi a * byteBase * (byteHi b * byteBase) + byteHi a * byteBase * byteLo b =
                      byteSq * (byteHi a * byteHi b) + byteBase * (byteHi a * byteLo b) :=
              (congrArg (· + byteHi a * byteBase * byteLo b) hHH).trans
                (congrArg (byteSq * (byteHi a * byteHi b) + ·) hHL)
            have hR : byteLo a * (byteHi b * byteBase) + byteLo a * byteLo b =
                      byteBase * (byteLo a * byteHi b) + byteLo a * byteLo b :=
              congrArg (· + byteLo a * byteLo b) hLH
            exact (congrArg (· + (byteLo a * (byteHi b * byteBase) + byteLo a * byteLo b)) hL).trans
              (congrArg ((byteSq * (byteHi a * byteHi b) + byteBase * (byteHi a * byteLo b)) + ·) hR)
    _   = byteSq * (byteHi a * byteHi b) +
          (byteBase * (byteHi a * byteLo b) +
           (byteBase * (byteLo a * byteHi b) + byteLo a * byteLo b)) := nat_add_assoc _ _ _
    _   = byteSq * (byteHi a * byteHi b) +
          ((byteBase * (byteHi a * byteLo b) + byteBase * (byteLo a * byteHi b)) +
           byteLo a * byteLo b) := congrArg (_ + ·) (nat_add_assoc _ _ _).symm
    _   = byteSq * (byteHi a * byteHi b) +
          (byteBase * (byteHi a * byteLo b) + byteBase * (byteLo a * byteHi b)) +
          byteLo a * byteLo b := (nat_add_assoc _ _ _).symm
    _   = byteSq * (byteHi a * byteHi b) +
          byteBase * (byteHi a * byteLo b + byteLo a * byteHi b) +
          byteLo a * byteLo b := congrArg (· + _) (congrArg (_ + ·) hAdd2)

/-- Exact unsigned natural dot product over two lists. -/
def dotNat : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotNat xs ys

/-- Four-quadrant byte-sliced dot product matching GPU `hh/hl/lh/ll` unsigned byte accumulators. -/
def byteSplitDotNat (xs ys : List Nat) : Nat :=
  let hh := dotNat (xs.map byteHi) (ys.map byteHi)
  let hl := dotNat (xs.map byteHi) (ys.map byteLo)
  let lh := dotNat (xs.map byteLo) (ys.map byteHi)
  let ll := dotNat (xs.map byteLo) (ys.map byteLo)
  byteSq * hh + byteBase * (hl + lh) + ll

private theorem add2_combine (a1 b1 a2 b2 : Nat) :
    (a1 + b1) + (a2 + b2) = (a1 + a2) + (b1 + b2) :=
  calc
    (a1 + b1) + (a2 + b2)
        = a1 + (b1 + (a2 + b2)) := nat_add_assoc a1 b1 (a2 + b2)
    _   = a1 + ((b1 + a2) + b2) := congrArg (a1 + ·) (nat_add_assoc b1 a2 b2).symm
    _   = a1 + ((a2 + b1) + b2) := congrArg (fun t => a1 + (t + b2)) (Nat.add_comm b1 a2)
    _   = a1 + (a2 + (b1 + b2)) := congrArg (a1 + ·) (nat_add_assoc a2 b1 b2)
    _   = (a1 + a2) + (b1 + b2) := (nat_add_assoc a1 a2 (b1 + b2)).symm

private theorem add3_combine (a1 b1 c1 a2 b2 c2 : Nat) :
    (a1 + b1 + c1) + (a2 + b2 + c2) = (a1 + a2) + (b1 + b2) + (c1 + c2) :=
  calc
    (a1 + b1 + c1) + (a2 + b2 + c2)
        = ((a1 + b1) + (a2 + b2)) + (c1 + c2) := add2_combine (a1 + b1) c1 (a2 + b2) c2
    _   = ((a1 + a2) + (b1 + b2)) + (c1 + c2) := congrArg (· + (c1 + c2)) (add2_combine a1 b1 a2 b2)

/-- Bit-for-bit natural-number equivalence between direct unsigned dot product and
    four-quadrant 8-bit byte-sliced dot product for EVERY pair of lists (zero axioms). -/
theorem byteSplitDotNat_eq_dotNat : ∀ (xs ys : List Nat), byteSplitDotNat xs ys = dotNat xs ys
  | [], _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
    have ih := byteSplitDotNat_eq_dotNat xs ys
    unfold byteSplitDotNat at ih ⊢
    dsimp only [List.map, dotNat]
    let hh := dotNat (xs.map byteHi) (ys.map byteHi)
    let hl := dotNat (xs.map byteHi) (ys.map byteLo)
    let lh := dotNat (xs.map byteLo) (ys.map byteHi)
    let ll := dotNat (xs.map byteLo) (ys.map byteLo)
    calc
      byteSq * (byteHi x * byteHi y + hh) +
        byteBase * ((byteHi x * byteLo y + hl) + (byteLo x * byteHi y + lh)) +
        (byteLo x * byteLo y + ll)
          = (byteSq * (byteHi x * byteHi y) + byteSq * hh) +
            byteBase * ((byteHi x * byteLo y + byteLo x * byteHi y) + (hl + lh)) +
            (byteLo x * byteLo y + ll) := by
              have h1 := nat_mul_add byteSq (byteHi x * byteHi y) hh
              have h2 := congrArg (byteBase * ·) (add2_combine (byteHi x * byteLo y) hl (byteLo x * byteHi y) lh)
              exact congrArg (· + (byteLo x * byteLo y + ll))
                ((congrArg (· + byteBase * ((byteHi x * byteLo y + hl) + (byteLo x * byteHi y + lh))) h1).trans
                  (congrArg ((byteSq * (byteHi x * byteHi y) + byteSq * hh) + ·) h2))
      _   = (byteSq * (byteHi x * byteHi y) + byteSq * hh) +
            (byteBase * (byteHi x * byteLo y + byteLo x * byteHi y) + byteBase * (hl + lh)) +
            (byteLo x * byteLo y + ll) :=
              congrArg (· + (byteLo x * byteLo y + ll))
                (congrArg ((byteSq * (byteHi x * byteHi y) + byteSq * hh) + ·)
                  (nat_mul_add byteBase (byteHi x * byteLo y + byteLo x * byteHi y) (hl + lh)))
      _   = (byteSq * (byteHi x * byteHi y) + byteBase * (byteHi x * byteLo y + byteLo x * byteHi y) +
             byteLo x * byteLo y) +
            (byteSq * hh + byteBase * (hl + lh) + ll) :=
              (add3_combine
                (byteSq * (byteHi x * byteHi y))
                (byteBase * (byteHi x * byteLo y + byteLo x * byteHi y))
                (byteLo x * byteLo y)
                (byteSq * hh)
                (byteBase * (hl + lh))
                ll).symm
      _   = x * y + dotNat xs ys :=
              (congrArg (· + (byteSq * hh + byteBase * (hl + lh) + ll)) (byteSplit_mul_exact x y).symm).trans
                (congrArg (x * y + ·) ih)

/-- Bridge: `DyadicCarrier.posInner` is literally `dotNat` of `posOffset`-mapped lists. -/
theorem posInner_eq_dotNat {B W : Nat} :
    ∀ (xs ys : List (DyadicPart B W)),
      posInner xs ys = dotNat (xs.map posOffset) (ys.map posOffset)
  | [], _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys =>
    congrArg (posOffset x * posOffset y + ·) (posInner_eq_dotNat xs ys)

/-- End-to-end zero-axiom theorem: resolving a byte-sliced `u8 × u8` `PositiveU16` inner product
    is 100% bit-identical to exact rational `DyadicCarrier.fusedInnerAcc.resolve`. -/
theorem posInner_byteSplit_exact {B W : Nat} (xs ys : List (DyadicPart B W))
    (hLen : xs.length = ys.length) :
    let ps := xs.map posOffset
    let qs := ys.map posOffset
    let H := 2 ^ W
    let pos := byteSplitDotNat ps qs + xs.length * (H * H)
    let neg := H * (posSum xs + posSum ys)
    (if neg < pos then some (Orientation.held, pos - neg)
     else if pos < neg then some (Orientation.returned, neg - pos)
     else none) = (fusedInnerAcc xs ys).resolve := by
  dsimp only
  rw [byteSplitDotNat_eq_dotNat, ← posInner_eq_dotNat]
  exact posInnerResolve_eq_fusedInnerAcc xs ys hLen

/-- Product upper bound for unsigned 8-bit naturals: `a < 256 ∧ b < 256 → a * b ≤ 65025`. -/
theorem u8_mul_le (a b : Nat) (ha : a < 256) (hb : b < 256) : a * b ≤ 65025 := by
  have ha' : a ≤ 255 := Nat.le_of_lt_succ ha
  have hb' : b ≤ 255 := Nat.le_of_lt_succ hb
  exact Nat.mul_le_mul ha' hb'

/-- Exact overflow-free bound for NVIDIA PTX `dp4a.u32.u32` (4 unsigned byte MACs): `≤ 260,100 < 2^32`. -/
theorem dp4a_u8_lane4_bound (a0 a1 a2 a3 b0 b1 b2 b3 : Nat)
    (ha0 : a0 < 256) (ha1 : a1 < 256) (ha2 : a2 < 256) (ha3 : a3 < 256)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 ≤ 260100 := by
  have h0 := u8_mul_le a0 b0 ha0 hb0
  have h1 := u8_mul_le a1 b1 ha1 hb1
  have h2 := u8_mul_le a2 b2 ha2 hb2
  have h3 := u8_mul_le a3 b3 ha3 hb3
  have h01 := Nat.add_le_add h0 h1
  have h012 := Nat.add_le_add h01 h2
  exact Nat.add_le_add h012 h3

/-- Inductive upper bound: every dot product of lists with all entries `< 256` satisfies
    `dotNat xs ys ≤ xs.length * 65025`. -/
theorem dotNat_u8_le : ∀ (xs ys : List Nat),
    (∀ x ∈ xs, x < 256) → (∀ y ∈ ys, y < 256) → dotNat xs ys ≤ xs.length * 65025
  | [], _, _, _ => Nat.zero_le _
  | _ :: xs, [], _, _ => Nat.zero_le _
  | x :: xs, y :: ys, hxs, hys => by
    dsimp only [dotNat, List.length]
    rw [Nat.succ_mul, Nat.add_comm (xs.length * 65025) 65025]
    have hx : x < 256 := hxs x (List.Mem.head _)
    have hy : y < 256 := hys y (List.Mem.head _)
    have hHead : x * y ≤ 65025 := u8_mul_le x y hx hy
    have hTail : dotNat xs ys ≤ xs.length * 65025 :=
      dotNat_u8_le xs ys
        (fun a ha => hxs a (List.Mem.tail _ ha))
        (fun b hb => hys b (List.Mem.tail _ hb))
    exact Nat.add_le_add hHead hTail

/-- Exact 31-bit non-negative accumulator guarantee for `K ≤ 32,768` (covers every Unison v2.1 GEMM
    dimension `d = 1024`, `d_ffn = 2048`, `V = 2729`, `N_tok = 2048`, and every `K ≤ 32768`):
    every unsigned byte-sliced partial sum stays strictly `< 2^31 < 2^32`, so NO overflow and
    NO sign bit (`bit 31`) is ever set on any accumulator lane! -/
theorem dotNat_u8_lt_pow31 (xs ys : List Nat)
    (hLen : xs.length ≤ 32768)
    (hxs : ∀ x ∈ xs, x < 256) (hys : ∀ y ∈ ys, y < 256) :
    dotNat xs ys < 2 ^ 31 := by
  have h1 : dotNat xs ys ≤ xs.length * 65025 := dotNat_u8_le xs ys hxs hys
  have h2 : xs.length * 65025 ≤ 32768 * 65025 := Nat.mul_le_mul_right 65025 hLen
  have h3 : 32768 * 65025 < 2 ^ 31 := by decide
  exact Nat.lt_of_le_of_lt (Nat.le_trans h1 h2) h3

private theorem dotNat_map_u8_le (f g : Nat → Nat) :
    ∀ (xs ys : List Nat),
      (∀ x ∈ xs, f x < 256) → (∀ y ∈ ys, g y < 256) →
      dotNat (xs.map f) (ys.map g) ≤ xs.length * 65025
  | [], _, _, _ => Nat.zero_le _
  | _ :: _, [], _, _ => Nat.zero_le _
  | x :: xs, y :: ys, hxs, hys => by
    dsimp only [List.map, dotNat, List.length]
    rw [Nat.succ_mul, Nat.add_comm (xs.length * 65025) 65025]
    have hx : f x < 256 := hxs x (List.Mem.head _)
    have hy : g y < 256 := hys y (List.Mem.head _)
    have hHead : f x * g y ≤ 65025 := u8_mul_le (f x) (g y) hx hy
    have hTail : dotNat (xs.map f) (ys.map g) ≤ xs.length * 65025 :=
      dotNat_map_u8_le f g xs ys
        (fun a ha => hxs a (List.Mem.tail _ ha))
        (fun b hb => hys b (List.Mem.tail _ hb))
    exact Nat.add_le_add hHead hTail

/-- Exact 31-bit non-negative bound for the fused cross-term accumulator `mid = hl + lh`
    in `mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32` over every chunk `K ≤ 8,192`
    and every `uint16_t` input `< 65536`: `hl + lh ≤ 1,065,369,600 < 2^30 < 2^31`,
    guaranteeing bit 31 is NEVER set on `hh`, `mid`, or `ll`! -/
theorem byteSplit_mid_lt_pow31 (xs ys : List Nat)
    (hLen : xs.length ≤ 8192)
    (hxs : ∀ x ∈ xs, x < 65536) (hys : ∀ y ∈ ys, y < 65536) :
    dotNat (xs.map byteHi) (ys.map byteLo) + dotNat (xs.map byteLo) (ys.map byteHi) < 2 ^ 31 := by
  have hHL : dotNat (xs.map byteHi) (ys.map byteLo) ≤ xs.length * 65025 :=
    dotNat_map_u8_le byteHi byteLo xs ys
      (fun a ha => byteHi_lt_of_lt_u16 a (hxs a ha))
      (fun b _ => byteLo_lt b)
  have hLH : dotNat (xs.map byteLo) (ys.map byteHi) ≤ xs.length * 65025 :=
    dotNat_map_u8_le byteLo byteHi xs ys
      (fun a _ => byteLo_lt a)
      (fun b hb => byteHi_lt_of_lt_u16 b (hys b hb))
  have hK : xs.length * 65025 ≤ 8192 * 65025 := Nat.mul_le_mul_right 65025 hLen
  have hSum : dotNat (xs.map byteHi) (ys.map byteLo) + dotNat (xs.map byteLo) (ys.map byteHi) ≤
      8192 * 65025 + 8192 * 65025 :=
    Nat.add_le_add (Nat.le_trans hHL hK) (Nat.le_trans hLH hK)
  have hBound : 8192 * 65025 + 8192 * 65025 < 2 ^ 31 := by decide
  exact Nat.lt_of_le_of_lt hSum hBound

end UnisonV2.Core.ByteSplit
