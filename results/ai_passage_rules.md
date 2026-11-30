# v2: returning rules, in the same or another form (branch `claude/passage-alive`)

Code: `experiments/ai/passage_rules.py`. Data: `results/ai_passage_rules.json`. Each task is a hidden
rule (XOR of two hidden directions in 16 dimensions) met through 256 fresh examples and scored on 512
unseen ones. Half the tasks are new rules; half are returns from a pool of 6, either in the same
form or in another form (input features shuffled). 5 seeds; second half of the run; ± is the spread
across seeds. All choices are Claude's. Chance is 0.5.

| Forgetting | New rule, 30 steps | New rule, 300 steps | Return, same form, 10 steps | Return, other form, 10 steps |
|---|---|---|---|---|
| keep | 0.552 | 0.560 | 0.522 | 0.524 |
| **erase (fresh network each task)** | **0.637** | **0.718** | **0.571** | **0.584** |
| reset hardened | 0.590 | 0.613 | 0.555 | 0.548 |
| reset + 4 live | 0.594 | 0.617 | 0.555 | 0.553 |
| passage + 4 live | 0.589 | 0.615 | 0.553 | 0.554 |

Before any training, returning rules score at chance under every method: nothing is recognised.

**Ran aground in this form.**
- With the ceiling removed, a network that keeps learning generalizes worse than a fresh one, even
  with resets (0.61 against 0.72). This is known ground: carrying weights from earlier tasks can hurt
  how well a network finds a new rule.
- Memory did not help returning rules, in either form: the fresh network, which remembers nothing,
  relearned them best.
- Passage did no better than erasure. A likely reason, Claude's: passage sends down the *least used*
  units, the ones least likely to hold an old rule, and the shared readout is overwritten by every
  task in between. The small gain in the random-label test did not carry over.
- What a fair next version would need is not decided here: some way for a returning rule to be
  recognised (a reason to reach back down a level), which would be a new rule to ask the owner about.
