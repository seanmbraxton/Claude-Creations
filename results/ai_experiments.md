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
