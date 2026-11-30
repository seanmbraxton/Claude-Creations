"""Branch experiment v3: forget, but keep a scar (owner's image), and no new/return labels.

Owner: forgetting should keep a scar or imprint of weighting or pattern seeking, not a stored copy;
and who is to say what is a new rule versus a returned one, once you forget and then remember?

So:
- Rules are hidden XOR rules in 16 dimensions. Each new rule is a blend of an earlier rule and fresh
  directions, with a blend drawn at random, so rules resemble the past by every degree from none to
  nearly the same. Half the time the inputs are also shuffled (the same rule through other relations).
- No category of "new" or "returning". For every task we record its resemblance to all earlier
  rules (best match of directions, seen from outside; the learner is never told) and how well the
  network finds it on unseen examples after 10 and 300 steps.
- For each forgetting method we fit: accuracy = base + lean * resemblance.
  base  = how well an unfamiliar rule is found (capacity)
  lean  = how much resemblance helps (familiarity)
- Forgetting methods:
  keep          nothing forgotten
  fresh         a fresh network every task (forget everything, no scar)
  reset         hardened and 4 least-used units wiped and redrawn (no scar)
  scar_unit_a   the same units redrawn as (1-a) fresh + a old direction, magnitude fresh, outgoing
                weight wiped: they forget what they knew but lean back toward what they sought
  scar_all_a    every unit of a fresh network leans back by a toward its old direction
All rules and numbers are Claude's choices.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "experiments/ai")
import plasticity as pl

TASKS, NTEST, QUICK = 120, 512, 10


def unit(v):
    return v / (np.linalg.norm(v, axis=0, keepdims=True) + 1e-12)


def scar_cols(net, k, cols, a, rng):
    """Redraw columns of weight k with an imprint a of their old direction."""
    W = net.p[k]; i = W.shape[0]
    fresh = rng.normal(0, np.sqrt(2 / i), (i, len(cols)))
    mix = unit((1 - a) * unit(fresh) + a * unit(W[:, cols])) * np.linalg.norm(fresh, axis=0, keepdims=True)
    W[:, cols] = mix


def forget(net, X, method, rng, t, seed):
    if method == "keep":
        return net
    if method == "fresh":
        return pl.Net(np.random.default_rng(seed * 7 + t))
    if method.startswith("scar_all"):
        a = float(method.split("_")[-1]); new = pl.Net(np.random.default_rng(seed * 7 + t))
        for k in ("W1", "W2"):
            W_old = net.p[k]; W = new.p[k]
            W[:] = unit((1 - a) * unit(W) + a * unit(W_old)) * np.linalg.norm(W, axis=0, keepdims=True)
        return new
    # unit-level: hardened + 4 least used
    c1, c2 = net.dormant_cols(X)
    c2 = np.union1d(c2, net.least_used(X, 4)).astype(int)
    a = float(method.split("_")[-1]) if method.startswith("scar_unit") else 0.0
    for k, b, cols in (("W1", "b1", c1), ("W2", "b2", c2)):
        if len(cols):
            scar_cols(net, k, cols, a, rng)
            net.p[b][cols] = 0; net.reset_opt(k, cols, 1); net.reset_opt(b, cols, 0)
    if len(c1): net.p["W2"][c1] = 0; net.reset_opt("W2", c1, 0)
    if len(c2): net.p["Wo"][c2] = 0; net.reset_opt("Wo", c2, 0)
    return net


def resemblance(r, past):
    """Best match of r's two directions to any earlier rule (XOR is unchanged by sign and order)."""
    best = 0.0
    for s in past:
        c = np.abs(np.array([[a @ b / np.linalg.norm(a) / np.linalg.norm(b) for b in s] for a in r]))
        best = max(best, (max(c[0, 0] + c[1, 1], c[0, 1] + c[1, 0])) / 2)
    return best


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed)
    frng = np.random.default_rng(seed + 555)
    net = pl.Net(np.random.default_rng(seed + 1000))
    past, rows = [], []
    for t in range(TASKS):
        if past and rng.random() < 0.8:
            base = past[int(rng.integers(len(past)))]; blend = rng.random()
            r = tuple(blend * unit(w) + (1 - blend) * unit(rng.normal(0, 1, pl.D)) for w in base)
        else:
            r = (rng.normal(0, 1, pl.D), rng.normal(0, 1, pl.D))
        res = resemblance(r, past) if past else 0.0
        Xtr = rng.normal(0, 1, (pl.N, pl.D)); Xte = rng.normal(0, 1, (NTEST, pl.D))
        lab = lambda X: ((X @ r[0] > 0) ^ (X @ r[1] > 0)).astype(int)
        ytr, yte = lab(Xtr), lab(Xte)
        other = rng.random() < 0.5
        if other:
            perm = rng.permutation(pl.D); Xtr, Xte = Xtr[:, perm], Xte[:, perm]
        if t:
            net = forget(net, Xtr, method, frng, t, seed)
        q = None
        for s in range(pl.STEPS):
            net.step(Xtr, ytr)
            if s == QUICK - 1: q = net.accuracy(Xte, yte)
        rows.append((t, res, other, q, net.accuracy(Xte, yte)))
        past.append(r)
    return method, seed, rows


def fit(rows):
    x = np.array([r[1] for r in rows]); out = {}
    for name, j in (("q", 3), ("full", 4)):
        y = np.array([r[j] for r in rows]); A = np.vstack([np.ones_like(x), x]).T
        (b0, b1), *_ = np.linalg.lstsq(A, y, rcond=None)
        out[name] = (float(b0), float(b1), float(y.mean()))
    return out


if __name__ == "__main__":
    methods = ["keep", "fresh", "reset", "scar_unit_0.3", "scar_unit_0.6", "scar_all_0.2", "scar_all_0.4", "scar_all_0.6"]
    seeds = [0, 1, 2, 3, 4]
    with Pool(4) as p:
        raw = p.map(run, [(m, s) for m in methods for s in seeds])
    res = {}
    for m in methods:
        per = [fit([r for r in o[2] if r[0] >= TASKS // 2]) for o in raw if o[0] == m]
        same = [fit([r for r in o[2] if r[0] >= TASKS // 2 and not r[2]]) for o in raw if o[0] == m]
        oth = [fit([r for r in o[2] if r[0] >= TASKS // 2 and r[2]]) for o in raw if o[0] == m]
        g = lambda L, n, i: (float(np.mean([x[n][i] for x in L])), float(np.std([x[n][i] for x in L])))
        res[m] = {"full_mean": g(per, "full", 2), "q_mean": g(per, "q", 2),
                  "full_base": g(per, "full", 0), "full_lean": g(per, "full", 1),
                  "q_base": g(per, "q", 0), "q_lean": g(per, "q", 1),
                  "q_lean_same": g(same, "q", 1), "q_lean_other": g(oth, "q", 1)}
        r = res[m]
        print(f"{m:14s} after 300 steps: mean {r['full_mean'][0]:.3f}, base {r['full_base'][0]:.3f}, lean {r['full_lean'][0]:+.3f}±{r['full_lean'][1]:.3f} | "
              f"after 10: mean {r['q_mean'][0]:.3f}, lean {r['q_lean'][0]:+.3f}±{r['q_lean'][1]:.3f} "
              f"(same form {r['q_lean_same'][0]:+.3f}, other form {r['q_lean_other'][0]:+.3f})", flush=True)
    json.dump(res, open("results/ai_scar.json", "w"))
