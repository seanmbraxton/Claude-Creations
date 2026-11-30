# Keeping the capacity to learn (second session)

Code: `experiments/ai/plasticity.py`. Data: `results/ai_plasticity.json`. Plain numpy, a two-layer
ReLU network (64 + 64 units), 256 fixed inputs, 120 tasks in a row, each a fresh set of random
binary labels, 300 Adam steps per task, 3 seeds. Every rule below is Claude's choice;
"passage" is Claude's reading of the owner's image (forgetting as passage, not erasure).

| Forgetting | New-task accuracy, first 10 / last 20 tasks | Hardened units at end | Relearn task 1 (10 steps) | Relearn task 8 back (10 steps) |
|---|---|---|---|---|
| keep (none) | 0.999 / **0.528** | 0.50 | 0.530 | 0.534 |
| erase (wipe all) | 1.000 / 1.000 | 0.00 | 0.691 | 0.684 |
| reset hardened units | 1.000 / 1.000 | 0.03 | 0.668 | 0.658 |
| passage of hardened units | 1.000 / 1.000 | 0.13 | 0.664 | 0.684 |
| reset, also 4 least-used live units | 1.000 / 1.000 | 0.02 | 0.669 | 0.684 |
| passage, also 4 least-used live units | 1.000 / 1.000 | 0.12 | **0.712** | 0.693 |
| shrink and perturb | 1.000 / 0.923 | 0.71 | 0.591 | 0.572 |

A fresh network given the same 10 steps reaches 0.684. Chance is 0.5.

What it shows:
- **Without forgetting the capacity to learn is lost**: by the last tasks the network is at chance,
  half its units hardened. It also cannot relearn anything (0.53).
- **Forgetting what has hardened restores it fully**, whether by erasure or by passage. This part
  is known ground (selective reinitialization of dead units restores plasticity).
- **Passage did not beat erasure at re-remembering, except perhaps slightly.** Passing hardened
  units carries nothing, because a hardened unit no longer responds to anything: by the time
  something has hardened, there is no memory left in it to pass on. Passing units while still alive
  gave the best relearning numbers (0.712 and 0.693 against 0.684 fresh), but the gap is about the
  size of the noise with 3 seeds (roughly ±0.02). Not evidence.
- Random labels share no structure between tasks, so memory has little to offer here. A fair test of
  "the forgotten can be remembered" needs tasks that recur or relate.
