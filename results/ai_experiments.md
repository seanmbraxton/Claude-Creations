# Experiments: ideas from the torus/lineage exploration applied to AI model components

Run on CPU, small scale. Scripts in `experiments/ai/`, raw numbers in `results/ai_*.json`.

## A. Rotary position embeddings as returns at finite resolution

**A1, exact collisions** (`rope_returns.py`): standard rotary frequencies, head dim 64, positions
0 to 65,535, position and angle stored at the given precision.

| precision | distinct positions | first collision |
|---|---|---|
| fp32 | 65,536 | none |
| fp16 | 7,184 | 2,048 |
| bf16 | 1,281 | 256 |

At low precision, distinct positions literally become the same ("sameness" forced by finite
resolution). Known in practice; it is why rotary angles are usually computed in fp32.

**A2, echoes among the slowest pairs** (`rope_ratios.py`): long-range position is carried by the
few slowest pairs. Slowest period fixed at ~47,117 (standard). m pairs with neighbour ratio r.
First genuine echo (pattern departs, then every angle returns within delta of a whole turn),
searched to 3,000,000.

| ratio r | m=2 | m=3 | m=4 | m=5 | (delta = 0.2) |
|---|---|---|---|---|---|
| 1/2 (rational) | 46,368 | 46,743 | 46,930 | 47,024 | echo at the slowest period, always |
| 3/4 (rational) | 140,227 | 423,212 | 1,271,533 | none | x3 per added pair |
| 10^(-1/8) (standard, = 0.74989) | 140,208 | 423,093 | 1,270,995 | none | tracks 3/4 at coarse delta |
| 1/phi (golden) | 377,634 | 377,634 | 377,824 | 377,869 | stuck at 8 x period (34 x at delta 0.05) |
| 1/sqrt2 | 234,087 | 565,328 | 565,858 | 1,366,026 | every other pair doubles an earlier one |

Findings:
- Rational ratios echo at multiples of the slowest period (the lineage closes).
- The standard ratio is within 0.0001 of 3/4, so at coarse tolerance it echoes like 3/4; it
  separates only at finer tolerance (delta 0.05, m = 4: 3/4 echoes, standard does not).
- The golden ratio is the worst irrational here: phi^2 = phi + 1, so its powers are integer
  combinations of two frequencies. Adding pairs adds no independent rhythm; echoes stay at
  Fibonacci multiples (8, 34) of the period. Quadratic irrationals "turn inward".
- What protects against echoes is the number of rationally independent frequencies (and how far
  they are from small-denominator ratios at the working tolerance), not "how irrational" one ratio is.
- Analytic note: standard rotary with base 10000 and head dim 64 has w_i = 10^(-i/8), so
  w_(i+8) = w_i / 10 exactly: its 32 frequencies span only 8 rationally independent ones.
  Whether choosing frequencies with full independence improves trained models is untested here.

## B. Numbers as clocks (`number_clocks.py`, `digits_baseline.py`)

Same network (2 x 256 MLP), same training (4,000 steps), train on a, b < 2000.
Test: new pairs < 2000, and larger numbers a, b in [2000, 17017).

| task | representation | new pairs | larger numbers |
|---|---|---|---|
| add | digits in, digits of the sum out (place value) | 0.970 | **0.000** |
| add | additive prime clocks (angle 2 pi (n mod p)/p) | **1.000** | **1.000** |
| add | multiplicative prime clocks (angle by prime-root steps) | 0.516 | 0.519 |
| mul | additive prime clocks | 0.889 | 0.893 |
| mul | multiplicative prime clocks | **1.000** | **1.000** |
| add / mul | digits in, remainders out | ~0 | ~0 |

Findings:
- Place-value digits learn addition within the trained range but fail completely on larger
  numbers (the carry does not extrapolate).
- Prime clocks matched to the operation are exact and extrapolate perfectly: addition is angle
  addition on additive clocks; multiplication is angle addition on multiplicative clocks (a prime's
  nonzero remainders form one rotation around 0).
- No single clock makes both operations linear: the mismatched clock falls back to memorising
  small per-prime tables (52%, 89%).
- Caveat: clock inputs build in the primes and the prime roots (structure supplied, not
  discovered), and converting results back to ordinary numbers (Chinese remainder theorem) is
  not measured. The result is about representation: carry-free parallel clocks make arithmetic
  geometric.

## C. Chords as tokens, including the known weak spots (`chord_tokens.py`)

Primes 7, 11, 13, 17, 19 (exact below 323,323). Chord = additive + multiplicative clocks per
prime; hybrid = chord + one slow magnitude clock (log size).

| task | digits | chord | hybrid |
|---|---|---|---|
| is a < b (MLP) | 0.996 | 0.498 (chance) | 0.984 |
| chord -> digits of n, unseen n (MLP) | n/a | 0.000 | 0.001 |

Arithmetic chains read step by step by a generic recurrent net (GRU), trained on 1-3 operations:

| chain | model | 1-3 ops | 4-6 ops |
|---|---|---|---|
| mixed + and x | digits | 0.946 | 0.265 |
| mixed + and x | chord | 0.815 | 0.039 |
| + only | digits | 1.000 | 0.449 |
| + only | chord | 1.000 | 0.418 |
| x only | digits | 1.000 | 0.243 |
| x only | chord | 1.000 | 0.258 |

Findings: chord inputs alone do not help a generic recurrent net extrapolate (it memorises).
Residue chords cannot compare sizes (chance) until one magnitude clock is added (98%), and a
network cannot learn to convert a chord back to digits (0%). These are the classical weaknesses
of residue number systems, reproduced.

## D. Memory that rotates (`clock_state.py`)

State = one unit phase per prime; each number turns it (complex multiplication by a learned
turn). Trained on 1-3 operations.

| chain | 1-3 ops | 4-6 ops | 10-12 ops |
|---|---|---|---|
| + only | 1.000 | 1.000 | 0.965 |
| x only | 0.207 | 0.132 | 0.108 |
| x only, turn may also collapse to 0 | 0.087 | 0.048 | 0.026 |

Per prime (x only, short diagnostic run): 11 and 13 exact; 7 fails (factor 7 sends the remainder
to 0, which no rotation can do: the hole at 0); 17 and 19 partial (training not converged / stuck
at a wrong multiple of the angle). The collapse gate did not fix it in this run.

Conclusion: the representation matters only when the model's memory is also a rotation. With
rotating memory, addition extrapolates to 4x the trained length almost perfectly, where digits
and chord-fed generic nets reach ~42-45% at 2x. Multiplication needs proper handling of the hole
at 0 and better training; unresolved here.

## E. The hole as a new dimension (`hole_level.py`)

User's correction: falling into a prime's hole should not erase (0); it should open a new level.
Memory per prime = (phase, level): n = p^k * u; factors turn the phase and add to the level.
Multiplication-only chains, trained on 1-3 factors.

| model | 1-3 factors | 4-6 factors | 10-12 factors |
|---|---|---|---|
| digits, generic net | 1.000 | 0.243 | - |
| chord, generic net | 1.000 | 0.258 | - |
| rotation only | 0.207 | 0.132 | 0.108 |
| rotation, may collapse to 0 | 0.087 | 0.048 | 0.026 |
| **phase + level** | **0.907** | **0.557** | **0.208** |

Per prime, phase + level: 11 and 19 exact at every length; 7 rises from 0.436 (rotation only)
to 0.925 trained, 0.726 at 4-6, 0.624 at 10-12; 13 and 17 degrade with length.
Reading: opening a level instead of collapsing fixes the prime-7 failure in kind; the remaining
loss with length looks like small errors in the learned turns accumulating (a learned angle that is
slightly off drifts further each step), not a failure of the representation. Not yet tested:
longer training or constraining turns to exact 1/(p-1) steps.

## F. Snapping, returns and fuzzy locking (`snap_level.py`, `hole_level.py`)

All on multiplication chains, phase + level memory. "All" = every prime right.

| variant | trained on | 1-3 | 4-6 | 10-12 | 20-24 | 30-36 |
|---|---|---|---|---|---|---|
| exact steps, soft in training / hard at test | 1-3 | 0.002 | 0.000 | 0.000 | 0.000 | - |
| exact steps, straight-through | 1-3 | 0.191 | 0.016 | 0.004 | 0.002 | - |
| continuous, snapped only at test | 1-3 | 0.012 | 0.002 | 0.000 | 0.004 | - |
| continuous, no lock | 1-3 + 8-12 (sees returns) | 0.578 | 0.155 | 0.112 | 0.063 | 0.006 |
| fuzzy lock eps 0.15 | 1-3 + 8-12 | 0.463 | 0.117 | 0.100 | 0.045 | 0.007 |
| **fuzzy lock eps 0.30** | 1-3 + 8-12 | 0.431 | **0.243** | **0.246** | **0.264** | **0.263** |
| fuzzy lock eps 0.50 (whole step: like hard snapping) | 1-3 + 8-12 | 0.246 | 0.088 | 0.052 | 0.041 | 0.022 |

Per prime (sees returns): 11, 13, 19 exact at every length up to 36 factors without locking;
7 high (level catches multiples of 7); 17 never learns its ring (the all-primes ceiling).
With eps 0.3, prime 17 holds at ~0.28-0.29 at every length instead of decaying to 0.006, and
all-primes accuracy stops falling with length (flat ~0.26 from 4 to 36 factors).

Findings:
- Hard exactness fails (training cannot learn through it; snapping after training scrambles
  the model's own local angles).
- Seeing the ring return in training is what teaches its true period: 11, 13, 19 become exact
  to 12x the short training length.
- Moderate fuzzy locking (eps 0.3 of a step) stops error from growing with length; a tight basin
  does little, and a whole-step basin (effectively discrete) hurts. Fuzzy beats discrete.
- Unresolved: prime 17 gets stuck on a wrong ring in training (an optimisation problem; more
  seeds or steps untested).

## G. What winding did each ring learn? (`winding_diag.py`)

Primes 13 and 17 only, trained with returns, three random starts. For factors 2-9, the learned
turn in ring steps, compared with the true step count (discrete log). m = best multiplier with
learned = m x true (mod p-1).

| start | prime | accuracy at 20-24 | learned winding | reading |
|---|---|---|---|---|
| 2 | 13 | 1.000 | m = 1, exact whole steps (2->1, 3->4, 4->2, ...) | true ring |
| 0 | 13 | 0.000 | m = 11 (= -1, reversed) but every turn +0.62 of a step | fractional winding: a seam that accumulates |
| 1 | 13 | 0.209 | m = 4, all turns near multiples of 4 | sub-ring of 3 positions (wrong winding) |
| 0 | 17 | 0.106 | m = 10 (shares 2 with 16), off by 0.8 step | wrong + fractional |
| 1 | 17 | 0.400 | no clean fit (2 steps off) | no ring |
| 2 | 17 | 0.128 | m = 2 (shares 2 with 16), 3.5 steps off | wrong + fractional |

Findings (support the user's hypothesis that winding angle is the issue):
- Success = whole-step turns with a multiplier coprime to p-1 (a true generator of the ring).
- Two failure kinds: (a) a multiplier sharing a factor with p-1 -> the model lives on a smaller
  loop (sub-ring); (b) a fractional offset on every turn -> a residual winding that accumulates
  with length (a seam that never closes).
- Which ring is learned depends on the random start; 17 (ring of 16 = 2^4, many nested sub-rings)
  never found a clean ring in three starts.
