# v5: primitive relations kept as grooves, surfaces forgotten (branch `claude/passage-alive`)

Code: `experiments/ai/forms.py`. Data: `results/ai_forms.json`. 150 tasks; every task a new surface
(random rotation of 16 inputs hiding two that matter); 70% built from one of 4 primitive relations
(threshold, interference, ring, band), 30% from a relation never seen. Accuracy on unseen examples,
second half of the run, 6 seeds, ± is the uncertainty of the mean. All choices are Claude's.

| Learner | Familiar primitive, 20 steps | Familiar, 300 steps | Never-seen relation, 20 steps | Never-seen, 300 steps |
|---|---|---|---|---|
| fresh ordinary network | **0.663** | **0.783** | **0.843** | 0.864 |
| two-level, all redrawn each task | 0.590 | 0.778 | 0.705 | **0.878** |
| two-level, forms kept | 0.560 | 0.604 | 0.666 | 0.760 |
| two-level, forms kept, learning 3× slower | 0.562 | 0.610 | 0.678 | 0.784 |
| two-level, nothing forgotten | 0.532 | 0.543 | 0.576 | 0.607 |

**Ran aground, clearly.** Keeping the forms made familiar primitives *harder* to learn (0.60 against
0.78 for the same learner with no memory), and never-seen relations too (0.76 against 0.88).

Likely reasons (Claude's):
- The kept forms hardened. Trained across many tasks and never forgotten, they lost the capacity to
  learn, as in the first plasticity test. The owner's own finding applies: familiarity needs
  forgetting to stay movable (Leaning Field). This design kept the forms with no forgetting at all.
- Recognition is the hard part. Each new surface had to be mapped from scratch onto the private
  inner coordinates of a kept form; that mapping (the metaphor) is harder to find than learning the
  relation afresh. Nothing in the design helps find the mapping.
