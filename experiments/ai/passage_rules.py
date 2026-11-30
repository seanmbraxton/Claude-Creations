"""Branch experiment v2: rules that return, sometimes in another form (owner's correction).

v1 used random labels: nothing to rediscover, and every forgetting method hit the ceiling (100%),
so the capacity measure could not tell methods apart. Here:

- A task is a hidden RULE: label = (x·w1 > 0) XOR (x·w2 > 0). There is something to find.
- Every task brings fresh instances (new inputs from the same steady distribution), and is scored
  on held-out inputs: the rule must be found, not memorized.
- Half the tasks are brand-new rules; half are returns from a pool of 6 rules. A return comes
  either in the same form, or in another form: the input features are shuffled, so the same rule
  arrives through a different set of relations (a metaphor of itself).
- Capacity is measured as held-out accuracy on new rules after a SHORT budget (30 steps) as well as
  after the full budget, to avoid the ceiling.

Methods as in plasticity.py. All rules and numbers are Claude's choices.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "experiments/ai")
import plasticity as pl

TASKS, POOL, QUICK, SHORT, NTEST = 120, 6, 10, 30, 512
METHODS = {
    "keep": lambda net, X: None,
    "erase": None,
    "reset": lambda net, X: net.reset(X),
    "reset_alive4": lambda net, X: net.reset(X, alive=4),
    "passage_alive4": lambda net, X: net.reset(X, keep=True, alive=4),
}


def rule(rng):
    return rng.normal(0, 1, pl.D), rng.normal(0, 1, pl.D)


def label(X, r):
    return ((X @ r[0] > 0) ^ (X @ r[1] > 0)).astype(int)


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed)
    pool = [rule(rng) for _ in range(POOL)]
    seen = set()
    net = pl.Net(np.random.default_rng(seed + 1000))
    out = {"new_short": [], "new_full": [], "same_q": [], "other_q": [], "same_0": [], "other_0": []}
    for t in range(TASKS):
        Xtr = rng.normal(0, 1, (pl.N, pl.D)); Xte = rng.normal(0, 1, (NTEST, pl.D))
        kind = "new"
        if rng.random() < 0.5:
            k = int(rng.integers(POOL)); r = pool[k]
            if k in seen:
                kind = "same" if rng.random() < 0.5 else "other"
            seen.add(k)
        else:
            r = rule(rng)
        ytr, yte = label(Xtr, r), label(Xte, r)
        if kind == "other":                      # the same rule, through other relations
            perm = rng.permutation(pl.D); Xtr = Xtr[:, perm]; Xte = Xte[:, perm]
        if t:
            if method == "erase": net = pl.Net(np.random.default_rng(seed * 7 + t))
            else: METHODS[method](net, Xtr)
        if kind != "new": out[kind + "_0"].append(net.accuracy(Xte, yte))
        for s in range(pl.STEPS):
            net.step(Xtr, ytr)
            if kind != "new" and s == QUICK - 1: out[kind + "_q"].append(net.accuracy(Xte, yte))
            if kind == "new" and s == SHORT - 1: out["new_short"].append(net.accuracy(Xte, yte))
        if kind == "new": out["new_full"].append(net.accuracy(Xte, yte))
    return method, seed, out


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
    with Pool(4) as p:
        res_raw = p.map(run, [(m, s) for m in METHODS for s in seeds])
    res = {}
    for m in METHODS:
        rows = [o[2] for o in res_raw if o[0] == m]
        r = {}
        for key in ["new_short", "new_full", "same_0", "same_q", "other_0", "other_q"]:
            vals = [np.mean(x[key][len(x[key]) // 2:]) for x in rows]   # second half of the run
            r[key] = float(np.mean(vals)); r[key + "_sd"] = float(np.std(vals))
        res[m] = r
        print(f"{m:15s} new rule: 30 steps {r['new_short']:.3f}±{r['new_short_sd']:.3f}, full {r['new_full']:.3f} | "
              f"returns same form: before {r['same_0']:.3f}, 10 steps {r['same_q']:.3f}±{r['same_q_sd']:.3f} | "
              f"other form: before {r['other_0']:.3f}, 10 steps {r['other_q']:.3f}±{r['other_q_sd']:.3f}", flush=True)
    json.dump(res, open("results/ai_passage_rules.json", "w"))
