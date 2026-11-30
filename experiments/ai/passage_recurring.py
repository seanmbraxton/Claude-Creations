"""Branch experiment: does passing little-used units down while still alive help the forgotten be
remembered, when tasks come back?

Same network and forgetting methods as plasticity.py. The task sequence now mixes brand-new tasks
with returns of a pool of 8 recurring tasks (half and half, random order), so memory has something
to offer. Measured:
  new        accuracy reached on brand-new tasks after the full budget (capacity to learn)
  recall0    accuracy on a returning task before any training on it (remembered as it stands)
  recall10   accuracy on a returning task after 10 steps (how fast the forgotten is remembered)
Rules and numbers are Claude's choices; 'passage_alive' is Claude's reading of the owner's image.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "experiments/ai")
import plasticity as pl

TASKS, POOL, QUICK = 120, 8, 10
METHODS = {
    "keep": lambda net, X: None,
    "erase": None,
    "reset": lambda net, X: net.reset(X),
    "reset_alive4": lambda net, X: net.reset(X, alive=4),
    "passage_alive4": lambda net, X: net.reset(X, keep=True, alive=4),
    "passage_alive8": lambda net, X: net.reset(X, keep=True, alive=8),
}


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (pl.N, pl.D))
    pool = [rng.integers(0, pl.OUT, pl.N) for _ in range(POOL)]
    seen = set()
    net = pl.Net(np.random.default_rng(seed + 1000))
    new_acc, r0, r10 = [], [], []
    for t in range(TASKS):
        if rng.random() < 0.5:
            k = int(rng.integers(POOL)); Y = pool[k]; returning = k in seen; seen.add(k)
        else:
            Y = rng.integers(0, pl.OUT, pl.N); returning = False
        if t:
            if method == "erase": net = pl.Net(np.random.default_rng(seed * 7 + t))
            else: METHODS[method](net, X)
        if returning: r0.append(net.accuracy(X, Y))
        for s in range(pl.STEPS):
            net.step(X, Y)
            if returning and s == QUICK - 1: r10.append(net.accuracy(X, Y))
        if not returning: new_acc.append(net.accuracy(X, Y))
    return method, seed, new_acc, r0, r10


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
    jobs = [(m, s) for m in METHODS for s in seeds]
    with Pool(4) as p:
        out = p.map(run, jobs)
    res = {}
    for m in METHODS:
        rows = [o for o in out if o[0] == m]
        late_new = [np.mean(o[2][-15:]) for o in rows]
        r0 = [np.mean(o[3][len(o[3]) // 2:]) for o in rows]       # second half of the run
        r10 = [np.mean(o[4][len(o[4]) // 2:]) for o in rows]
        res[m] = {"new_late": float(np.mean(late_new)), "new_late_sd": float(np.std(late_new)),
                  "recall0": float(np.mean(r0)), "recall10": float(np.mean(r10)), "recall10_sd": float(np.std(r10))}
        r = res[m]
        print(f"{m:15s} new tasks (late) {r['new_late']:.3f}±{r['new_late_sd']:.3f} | returning: before training "
              f"{r['recall0']:.3f}, after {QUICK} steps {r['recall10']:.3f}±{r['recall10_sd']:.3f}", flush=True)
    json.dump(res, open("results/ai_passage_recurring.json", "w"))
