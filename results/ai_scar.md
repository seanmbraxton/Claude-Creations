# v3: forget but keep a scar; resemblance instead of new/return (branch `claude/passage-alive`)

Code: `experiments/ai/scar.py`. Data: `results/ai_scar.json`. Hidden XOR rules in 16 dimensions;
each rule a random blend of an earlier rule and fresh directions; half the time inputs shuffled
(another form). For each task: resemblance to all earlier rules (seen from outside, never told to
the learner) and accuracy on unseen examples. Fit per method over the second half of 120 tasks:
accuracy = base + lean × resemblance. 5 seeds; ± is the spread across seeds. All choices Claude's.

| Forgetting | 300 steps: mean | base | lean | 10 steps: mean | lean |
|---|---|---|---|---|---|
| keep | 0.561 | 0.534 | +0.038 ± 0.023 | 0.517 | +0.045 ± 0.030 |
| fresh network | 0.724 | 0.719 | +0.008 ± 0.017 | 0.576 | +0.026 ± 0.041 |
| reset (no scar) | 0.621 | 0.604 | +0.024 ± 0.013 | 0.552 | +0.015 ± 0.013 |
| scar on reset units, 0.3 | 0.614 | 0.602 | +0.019 ± 0.024 | 0.553 | +0.014 ± 0.024 |
| scar on reset units, 0.6 | 0.609 | 0.595 | +0.021 ± 0.026 | 0.550 | +0.011 ± 0.024 |
| whole network forgotten, scar 0.2 | 0.725 | 0.721 | +0.005 ± 0.017 | 0.576 | +0.021 ± 0.045 |
| whole network forgotten, scar 0.4 | 0.726 | 0.723 | +0.004 ± 0.021 | 0.576 | +0.020 ± 0.046 |
| whole network forgotten, scar 0.6 | 0.723 | 0.712 | +0.015 ± 0.022 | 0.571 | +0.038 ± 0.050 |

**Ran aground in this toy.**
- Every lean is small and inside the spread across seeds. The fresh network, which remembers
  nothing, shows a lean of the same size, so the lean measures something other than memory (likely
  that blended rules differ in difficulty). Shuffled and unshuffled forms show similar leans, which
  points the same way.
- Scars cost nothing: whole-network forgetting with a scar keeps the fresh network's capacity
  (0.72–0.73), and unit scars match plain resets. But they gave no measurable familiarity.
- A likely reason (Claude's): the network only half-learns these rules (about 72% on unseen
  examples at best), so there is little solid to leave a scar of. A fair next try would use rules the
  network learns well, and measure lean relative to the fresh network.
