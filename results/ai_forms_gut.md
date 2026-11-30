# v6: forms that forget slowly, a gut (fit and unease), lessons that return (branch `claude/passage-alive`)

Code: `experiments/ai/forms_gut.py`. Data: `results/ai_forms_gut.json`. As v5, plus: hardened parts of
forms let go before each task; a gut that tries each form for 15 steps (fit) and sets how much the
forms may change by how poorly the best one fits (unease); form usage fades; the world returns
primitives more often the less they were integrated. 120 tasks, 6 seeds, second half of the run,
± is the uncertainty of the mean. "Quick" is after 110 steps for every learner (90 of them are the
gut's probes). All mechanism details are Claude's.

| Learner | Familiar, quick | Familiar, full | Never-seen, quick | Never-seen, full |
|---|---|---|---|---|
| fresh ordinary network | **0.753** | **0.759** | 0.863 | 0.863 |
| two-level, all redrawn | 0.744 | 0.747 | **0.882** | **0.879** |
| forms kept, slow forgetting, no gut | 0.553 | 0.582 | 0.708 | 0.788 |
| **forms kept, slow forgetting, gut** | 0.693 | 0.749 | 0.864 | **0.879** |

Felt unease (gut), second half: familiar primitives 0.93, never-seen relations 0.72.
Returns in the second half (built in by the world's rule): the hardest primitives, interference and
ring, came back most (about 14 each), threshold least (about 5).

What it shows:
- **The gut undid the hardening.** Kept forms with slow forgetting alone were still poor (0.58); with
  the gut they matched the learners with no memory (0.75 familiar, 0.88 never-seen). Keeping forms
  no longer costs capacity.
- **But nothing was gained over no memory.** Familiar primitives were not learned faster or better.
- **The gut did not recognise.** Unease was *higher* for familiar primitives than for never-seen ones:
  it tracked how hard a relation is (interference and ring are hard; the random teachers are mostly
  easy), not how familiar it is. Fifteen steps were not enough for a new surface to find a kept form.
- Recognition remains the unsolved step, as in v5.
