# Rules at their boundaries, holes at their resolution (second session)

Both computations are Claude's, run once each; illustrations of known behaviour in the owner's terms.

## 1. Capacity to change sits at a rule's boundary

One rhythm driven at frequency Ω, coupled with strength K = 0.9 (the circle map of the original
brief); 2000 values of Ω, 60000 steps each. A *rule* is a locking region: the rhythm's rate stays at
a ratio p/q over a range of Ω. For each Ω:

- **moving by itself** = how far the rate sits from the nearest simple ratio (q ≤ 12);
- **movable by a touch** = how much the rate changes per unit push of Ω (push ±0.001).

| Where | Movable by a touch (median) | Moving by itself (median) |
|---|---|---|
| deep inside a rule | below 0.05 (hardened: rests, cannot be moved) | below resolution |
| within 0.001 outside a rule | 1.18 | below resolution |
| 0.001–0.003 outside | 1.93 | 0.0034 |
| 0.003–0.01 outside | 1.48 | 0.0076 |

Inside a rule a small touch does nothing. Within a push of its boundary (either side), a touch
moves the rhythm while it barely moves by itself: resting yet ready. The smooth Leaning Field
rule has no boundaries, so it could not show this. At K = 0.9 rules cover much of the line, so most
unlocked points lie near some boundary.

## 2. Holes bounded by holes, seen through resolution

A random complex wave on a 256 × 256 square, keeping ripples up to a cutoff (the resolution); a
hole is a point where the phase winds around and cannot be told.

| Finest ripple kept | Holes seen | Net charge of the whole field |
|---|---|---|
| 5 | 42 | balanced |
| 10 | 154 | balanced |
| 20 | 624 | balanced |
| 40 | 2548 | balanced |

Doubling the resolution shows about four times as many holes. At the finest resolution, a loop
drawn around a region winds by the net charge of the holes inside it:

| Region | Fine holes inside | Winding of the loop around them |
|---|---|---|
| 64 × 64 | 162 | +2 |
| 128 × 128 | 639 | +3 |
| 224 × 224 | 1967 | +3 |

A region of nearly two thousand holes looks, from its boundary, like one hole of charge 3: the rest
pair off and balance. What looks like a single hole at coarse resolution is a region of holes at
fine resolution, and which holes can be seen is set by the resolution.
