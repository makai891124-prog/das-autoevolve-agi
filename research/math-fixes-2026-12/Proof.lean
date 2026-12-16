/- Zero imports. The direction, projector, and all trainable parameters
   are fixed before a query. We do not assume independence of the scores. -/
namespace Heldout
variable {H V L : Type} [Add V]

def cumulative (p : H → V) (init : V) (x : Nat → H) : Nat → V
  | 0 => init
  | n+1 => cumulative p init x n + p (x n)

-- The readout may divide by the prefix length, normalize the vector,
-- apply the directional gate, and combine with a token-local biased head.
def adapter (p : H → V) (init : V) (read : Nat → V → H → L) (x : Nat → H) (t : Nat) :=
  read (t+1) (cumulative p init x (t+1)) (x t)

theorem cumulativeOnPrefix (p : H → V) (init : V) (x y : Nat → H)
    (n : Nat) (h : ∀ i, i < n → x i = y i) :
    cumulative p init x n = cumulative p init y n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have prior : ∀ i, i < n → x i = y i := fun i hi => h i (Nat.lt_succ_of_lt hi)
    rw [cumulative, cumulative, ih prior, h n (Nat.lt_succ_self n)]

theorem adapterOnPrefix (p : H → V) (init : V) (read : Nat → V → H → L)
    (x y : Nat → H) (t : Nat) (h : ∀ i, i < t+1 → x i = y i) :
    adapter p init read x t = adapter p init read y t := by
  unfold adapter
  rw [cumulativeOnPrefix p init x y (t+1) h, h t (Nat.lt_succ_self t)]

-- Exact fixed-point model of the calibrated dead zone. Use an integer
-- scale with positive floor 1. Gate argument in hundredths of that unit.
def envelope : List Int → Int
  | [] => 1
  | x :: rest => max x (envelope rest)

theorem envelopeBounds (values : List Int) :
    1 ≤ envelope values ∧ ∀ s ∈ values, s ≤ envelope values := by
  induction values with
  | nil => simp [envelope]
  | cons x xs ih =>
    simp only [envelope, List.mem_cons]
    constructor
    · omega
    · intro s hs
      rcases hs with h | h
      · omega
      · have := ih.2 s h
        omega

theorem calibratedSilence (scores : List Int) (s : Int) (h : s ∈ scores)
    (gate : Int → Int) (zero : gate 0 = 0) (head bias : Int) :
    gate (max 0 (100 * s - 101 * envelope scores)) * (head + bias) = 0 := by
  have henv := envelopeBounds scores
  have := henv.2 s h
  have off : max 0 (100 * s - 101 * envelope scores) = 0 := by omega
  rw [off, zero, Int.zero_mul]

-- Inclusive last token in the calibration windows is also counted, as
-- each input window has a next-token target.
theorem separatedAnchors (length calibration i j : Nat)
    (hc : i ≤ calibration * length) (he : calibration * length + 1 ≤ j) : i ≠ j := by
  omega

-- Aggregating per-episode regressions first cannot hide a regression through
-- cancellation. Arbitrary signed integer units allow fixed-point NLLs.
def raw : List Int → Int
  | [] => 0
  | d :: ds => d + raw ds

def debt : List Int → Int
  | [] => 0
  | d :: ds => max 0 d + debt ds

theorem noCancellation (changes : List Int) : max 0 (raw changes) ≤ debt changes := by
  induction changes with
  | nil => simp [raw, debt]
  | cons d ds ih =>
    rw [raw, debt]
    omega

example : debt [9,-3,-3,-3] = 9 ∧ raw [9,-3,-3,-3] = 0 := ⟨rfl, rfl⟩

#print axioms cumulativeOnPrefix
#print axioms adapterOnPrefix
#print axioms envelopeBounds
#print axioms calibratedSilence
#print axioms separatedAnchors
#print axioms noCancellation
end Heldout
