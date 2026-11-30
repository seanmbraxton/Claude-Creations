# Passage of live units, with tasks that come back (branch `claude/passage-alive`)

Code: `experiments/ai/passage_recurring.py` (network and methods from `plasticity.py`). Data:
`results/ai_passage_recurring.json`. 120 tasks on the same 256 inputs; half brand-new random labels,
half returns of a pool of 8 recurring label sets. 300 Adam steps per task; 5 seeds. Numbers from the
second half of the run. ± is the spread across seeds (standard deviation); the uncertainty of each
mean is about that divided by 2.2. All rules are Claude's.

| Forgetting between tasks | New tasks, late | Returning task, before training | Returning task, after 10 steps |
|---|---|---|---|
| keep (none) | 0.529 | 0.501 | 0.524 ± 0.004 |
| erase (wipe all) | 1.000 | 0.491 | 0.680 ± 0.005 |
| reset hardened units | 1.000 | 0.533 | 0.700 ± 0.008 |
| reset hardened + 4 least-used live units | 1.000 | 0.533 | 0.710 ± 0.009 |
| **passage** of hardened + 4 least-used live units | 1.000 | 0.533 | **0.721 ± 0.005** |
| **passage** of hardened + 8 least-used live units | 1.000 | 0.532 | **0.726 ± 0.014** |

Chance is 0.5.

- All forgetting methods keep the full capacity to learn new tasks; keeping everything loses it.
- Nothing is remembered *as it stands* (before training, all near chance): the readout is overwritten.
- Returning tasks come back faster in a consistent order: erase < reset < reset live too < passage.
  Passage of live units beats erasing the same units by about 0.011 (roughly two and a half times
  its uncertainty) and beats resetting only hardened units by about 0.021.
- The effect is small (2 to 4 points) and comes from a toy: a small network, random labels, my
  choices of thresholds and budgets. A real test needs standard continual-learning benchmarks.
