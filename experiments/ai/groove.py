"""Branch experiment v4: the scar as a groove that drives association along a path (owner's correction).

Owner: a scar or weight should drive the association of relations toward a particular path.
v3 only set where a unit started; training soon overrode it. Here the scar lives in the learning
itself, not in the weights:

- Every task the network is forgotten completely (a fresh network: full capacity).
- What survives is a GROOVE: a record P of the input directions earlier learning travelled
  (from the change learning made to the first layer, dW dW^T, fading by a factor each task).
- groove_b: while learning, the part of each update that runs along the groove is amplified by
  (1 + b): association is driven down familiar paths, but nothing is stored or pulled.
- Rules are simple enough to be learned well: label = sign(x·w); each new rule is a random blend of
  an earlier rule and a fresh direction (resemblance from none to nearly the same); half the time
  the inputs are shuffled (the same rule through other relations).
- Measured as in v3, but relative to a fresh network on the same task sequence:
  base = accuracy on unfamiliar rules, lean = gain per unit of resemblance, after 10 and 300 steps.
Plain numpy, SGD with momentum (Adam would partly undo the groove). All choices are Claude's.
"""
import json, sys
from multiprocessing import Pool
import numpy as np

N, D, H, NTEST, TASKS, STEPS, QUICK = 256, 16, 64, 512, 100, 300, 10
LR, MOM, FADE = 0.05, 0.9, 0.9


class Net:
    def __init__(self, rng):
        self.W1 = rng.normal(0, np.sqrt(2 / D), (D, H)); self.b1 = np.zeros(H)
        self.W2 = rng.normal(0, np.sqrt(2 / H), (H, H)); self.b2 = np.zeros(H)
        self.Wo = np.zeros((H, 2)); self.bo = np.zeros(2)
        self.v = {k: 0 for k in ("W1", "b1", "W2", "b2", "Wo", "bo")}

    def fwd(self, X):
        a1 = X @ self.W1 + self.b1; h1 = np.maximum(a1, 0)
        a2 = h1 @ self.W2 + self.b2; h2 = np.maximum(a2, 0)
        return a1, h1, a2, h2, h2 @ self.Wo + self.bo

    def step(self, X, Y, G=None, b=0.0):
        a1, h1, a2, h2, out = self.fwd(X)
        z = out - out.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p; g[np.arange(len(Y)), Y] -= 1; g /= len(Y)
        gr = {"Wo": h2.T @ g, "bo": g.sum(0)}
        d2 = (g @ self.Wo.T) * (a2 > 0); gr["W2"] = h1.T @ d2; gr["b2"] = d2.sum(0)
        d1 = (d2 @ self.W2.T) * (a1 > 0); gr["W1"] = X.T @ d1; gr["b1"] = d1.sum(0)
        if G is not None and b:
            gr["W1"] = gr["W1"] + b * (G @ gr["W1"])        # updates along the groove run (1+b) times easier
        for k, gk in gr.items():
            self.v[k] = MOM * self.v[k] + gk
            setattr(self, k, getattr(self, k) - LR * self.v[k])

    def acc(self, X, Y):
        return float((self.fwd(X)[4].argmax(1) == Y).mean())


def unit(v): return v / np.linalg.norm(v)


def run(args):
    method, seed = args
    b = float(method.split("_")[1]) if method.startswith("groove") else 0.0
    rng = np.random.default_rng(seed); nrng = np.random.default_rng(seed + 9)
    G = np.zeros((D, D)); past, rows = [], []
    for t in range(TASKS):
        if past and rng.random() < 0.8:
            blend = rng.random(); w = blend * unit(past[int(rng.integers(len(past)))]) + (1 - blend) * unit(rng.normal(0, 1, D))
        else:
            w = rng.normal(0, 1, D)
        res = max([abs(unit(w) @ unit(u)) for u in past], default=0.0)
        Xtr = rng.normal(0, 1, (N, D)); Xte = rng.normal(0, 1, (NTEST, D))
        ytr = (Xtr @ w > 0).astype(int); yte = (Xte @ w > 0).astype(int)
        other = rng.random() < 0.5
        if other:
            perm = rng.permutation(D); Xtr, Xte = Xtr[:, perm], Xte[:, perm]
        net = Net(nrng); W1_start = net.W1.copy()          # forget everything, every task
        Gn = G / (np.linalg.eigvalsh(G).max() + 1e-12) if t else None
        q = None
        for s in range(STEPS):
            net.step(Xtr, ytr, Gn, b)
            if s == QUICK - 1: q = net.acc(Xte, yte)
        rows.append((t, res, other, q, net.acc(Xte, yte)))
        dW = net.W1 - W1_start; M = dW @ dW.T; G = FADE * G + M / np.trace(M)   # the path learning travelled leaves a groove
        past.append(w)
    return method, seed, rows


def fit(rows, j):
    x = np.array([r[1] for r in rows]); y = np.array([r[j] for r in rows])
    (b0, b1), *_ = np.linalg.lstsq(np.vstack([np.ones_like(x), x]).T, y, rcond=None)
    return float(b0), float(b1), float(y.mean())


if __name__ == "__main__":
    methods = ["fresh", "groove_1", "groove_3", "groove_9"]
    seeds = list(range(8))
    with Pool(4) as p:
        raw = p.map(run, [(m, s) for m in methods for s in seeds])
    by = {(o[0], o[1]): o[2] for o in raw}
    res = {}
    for m in methods:
        r = {}
        for form, keep in (("all", lambda x: True), ("same", lambda x: not x[2]), ("other", lambda x: x[2])):
            for name, j in (("q", 3), ("full", 4)):
                diffs = []
                for s in seeds:
                    rows = [x for x in by[(m, s)] if x[0] >= 20 and keep(x)]
                    base, lean, mean = fit(rows, j)
                    f0, f1, fm = fit([x for x in by[("fresh", s)] if x[0] >= 20 and keep(x)], j)
                    diffs.append((mean, base, lean, mean - fm, lean - f1))
                d = np.array(diffs)
                r[f"{form}_{name}"] = {"mean": float(d[:, 0].mean()), "base": float(d[:, 1].mean()), "lean": float(d[:, 2].mean()),
                                       "vs_fresh_mean": float(d[:, 3].mean()), "vs_fresh_mean_se": float(d[:, 3].std() / np.sqrt(len(seeds))),
                                       "vs_fresh_lean": float(d[:, 4].mean()), "vs_fresh_lean_se": float(d[:, 4].std() / np.sqrt(len(seeds)))}
        res[m] = r
        for form in ("same", "other"):
            a, c = r[f"{form}_q"], r[f"{form}_full"]
            print(f"{m:9s} {form:5s} | 10 steps: mean {a['mean']:.3f} ({a['vs_fresh_mean']:+.3f}±{a['vs_fresh_mean_se']:.3f} vs fresh), "
                  f"lean {a['lean']:+.3f} ({a['vs_fresh_lean']:+.3f}±{a['vs_fresh_lean_se']:.3f}) | 300 steps: mean {c['mean']:.3f} "
                  f"({c['vs_fresh_mean']:+.3f}±{c['vs_fresh_mean_se']:.3f})", flush=True)
    json.dump(res, open("results/ai_groove.json", "w"))
