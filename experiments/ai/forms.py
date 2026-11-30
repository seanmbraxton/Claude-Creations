"""Branch experiment v5: primitive relations kept as grooves, surfaces forgotten (owner's method).

Owner: every field has extreme depth; instead of holding it, find a field (optics) whose relations
act as primitive relations / platonic forms / systems-level understanding, and learn new fields
through them. The groove is in relations, not in surface detail.

World (Claude's choices):
- Inputs x are 16 numbers from the same steady distribution every task.
- Every task arrives in a NEW SURFACE FORM: a fresh random rotation of the 16 inputs hides two latent
  coordinates (u, v). No two tasks share a surface.
- A task's label is a relation on (u, v). Familiar tasks (70%) use one of 4 primitive relations:
    threshold  u > 0
    interfere  sign(u) * sign(v) > 0
    ring       u^2 + v^2 > 1.386 (the median)
    band       |u| < 0.674 (the middle half)
  Novel tasks (30%) use a relation never seen: a random small teacher network on (u, v).

Learner with two levels:
- surface: a linear map from the 16 inputs to 4 numbers, plus a choice among the forms (softmax
  weights). FORGOTTEN (redrawn) before every task.
- forms: 6 small networks on those 4 numbers (4 -> 32 -> 32 -> 2), each a possible primitive.
  KEPT across tasks: used forms wear deeper; nothing marks which is which.

Methods:
  fresh_mlp     a fresh ordinary network every task (16 -> 64 -> 64 -> 2), remembers nothing
  fresh_forms   the two-level learner, but everything redrawn every task (same shape, no memory)
  forms         surface forgotten, forms kept (forms learn at the same rate as the surface)
  forms_slow    as forms, but the forms learn 3 times slower than the surface (deeper, steadier grooves)
  keep_all      two-level learner, nothing forgotten
Measured on unseen examples, second half of the run: familiar and novel tasks, after 20 and 300 steps.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "experiments/ai")
import plasticity as pl

D, K, M, HM, N, NTEST = 16, 4, 6, 32, 256, 512
TASKS, STEPS, QUICK, LR = 150, 300, 20, 3e-3
PRIMS = ["threshold", "interfere", "ring", "band"]


def prim(name, u, v):
    if name == "threshold": return u > 0
    if name == "interfere": return np.sign(u) * np.sign(v) > 0
    if name == "ring": return u * u + v * v > 1.386
    if name == "band": return np.abs(u) < 0.674


def teacher(rng):
    W = rng.normal(0, 1.5, (2, 8)); b = rng.normal(0, 0.5, 8); c = rng.normal(0, 1, 8)
    def f(u, v):
        s = np.tanh(np.stack([u, v], 1) @ W + b) @ c
        return s > np.median(s)
    return f


class Forms:
    def __init__(self, rng):
        self.rng = rng
        self.p = {"A": rng.normal(0, np.sqrt(2 / K), (M, K, HM)), "a": np.zeros((M, HM)),
                  "B": rng.normal(0, np.sqrt(2 / HM), (M, HM, HM)), "b": np.zeros((M, HM)),
                  "C": np.zeros((M, HM, 2)), "c": np.zeros((M, 2))}
        self.new_surface()
        self.opt = {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in self.p.items()}; self.t = 0

    def new_surface(self):
        self.p["S"] = self.rng.normal(0, np.sqrt(1 / D), (D, K)); self.p["s"] = np.zeros(K)
        self.p["beta"] = np.zeros(M)
        if hasattr(self, "opt"):
            for k in ("S", "s", "beta"): self.opt[k] = [np.zeros_like(self.p[k]), np.zeros_like(self.p[k])]

    def fwd(self, X):
        p = self.p
        s = X @ p["S"] + p["s"]
        a1 = np.einsum("nk,mkh->mnh", s, p["A"]) + p["a"][:, None]; h1 = np.maximum(a1, 0)
        a2 = np.einsum("mnh,mhj->mnj", h1, p["B"]) + p["b"][:, None]; h2 = np.maximum(a2, 0)
        o = np.einsum("mnh,mhc->mnc", h2, p["C"]) + p["c"][:, None]
        al = np.exp(p["beta"] - p["beta"].max()); al /= al.sum()
        return s, h1, h2, o, al, np.einsum("m,mnc->nc", al, o)

    def step(self, X, Y, form_scale=1.0, beta_scale=1.0):
        p = self.p
        s, h1, h2, o, al, out = self.fwd(X)
        z = out - out.max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        g = pr; g[np.arange(len(Y)), Y] -= 1; g /= len(Y)
        dal = np.einsum("nc,mnc->m", g, o); gr = {"beta": al * (dal - (al * dal).sum())}
        do = al[:, None, None] * g[None]
        gr["C"] = np.einsum("mnh,mnc->mhc", h2, do); gr["c"] = do.sum(1)
        dh2 = np.einsum("mnc,mhc->mnh", do, p["C"]) * (h2 > 0)
        gr["B"] = np.einsum("mnh,mnj->mhj", h1, dh2); gr["b"] = dh2.sum(1)
        dh1 = np.einsum("mnj,mhj->mnh", dh2, p["B"]) * (h1 > 0)
        gr["A"] = np.einsum("nk,mnh->mkh", s, dh1); gr["a"] = dh1.sum(1)
        ds = np.einsum("mnh,mkh->nk", dh1, p["A"])
        gr["S"] = X.T @ ds; gr["s"] = ds.sum(0)
        self.t += 1
        for k, gk in gr.items():
            m, v = self.opt[k]
            m[:] = 0.9 * m + 0.1 * gk; v[:] = 0.999 * v + 0.001 * gk * gk
            lr = LR * (form_scale if k in "AaBbCc" else beta_scale if k == "beta" else 1.0)
            p[k] -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)

    def acc(self, X, Y):
        return float((self.fwd(X)[5].argmax(1) == Y).mean())


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed); nrng = np.random.default_rng(seed + 77)
    learner = Forms(nrng)
    rows = []
    for t in range(TASKS):
        familiar = rng.random() < 0.7
        if familiar:
            name = PRIMS[int(rng.integers(4))]; rel = lambda u, v, n=name: prim(n, u, v)
        else:
            name = "novel"; rel = teacher(rng)
        Q, _ = np.linalg.qr(rng.normal(0, 1, (D, D)))      # a new surface form, every task
        Xtr = rng.normal(0, 1, (N, D)); Xte = rng.normal(0, 1, (NTEST, D))
        Ztr, Zte = Xtr @ Q, Xte @ Q
        ytr = rel(Ztr[:, 0], Ztr[:, 1]).astype(int); yte = rel(Zte[:, 0], Zte[:, 1]).astype(int)
        if method == "fresh_mlp":
            net = pl.Net(np.random.default_rng(seed * 31 + t)); step = lambda: net.step(Xtr, ytr); acc = lambda: net.accuracy(Xte, yte)
        else:
            if method == "fresh_forms": learner = Forms(np.random.default_rng(seed * 31 + t))
            elif method in ("forms", "forms_slow"): learner.new_surface()
            scale = 1 / 3 if method == "forms_slow" else 1.0
            step = lambda: learner.step(Xtr, ytr, scale); acc = lambda: learner.acc(Xte, yte)
        q = None
        for s in range(STEPS):
            step()
            if s == QUICK - 1: q = acc()
        rows.append((t, name, q, acc()))
    return method, seed, rows


if __name__ == "__main__":
    methods = ["fresh_mlp", "fresh_forms", "forms", "forms_slow", "keep_all"]
    seeds = list(range(6))
    with Pool(4) as p:
        raw = p.map(run, [(m, s) for m in methods for s in seeds])
    res = {}
    for m in methods:
        r = {}
        for kind in ("familiar", "novel"):
            for name, j in (("q", 2), ("full", 3)):
                per = [np.mean([x[j] for x in o[2] if x[0] >= TASKS // 2 and ((x[1] == "novel") == (kind == "novel"))])
                       for o in raw if o[0] == m]
                r[f"{kind}_{name}"] = (float(np.mean(per)), float(np.std(per) / np.sqrt(len(per))))
        res[m] = r
        print(f"{m:12s} familiar: {QUICK} steps {r['familiar_q'][0]:.3f}±{r['familiar_q'][1]:.3f}, 300 steps {r['familiar_full'][0]:.3f}±{r['familiar_full'][1]:.3f} | "
              f"novel: {QUICK} steps {r['novel_q'][0]:.3f}±{r['novel_q'][1]:.3f}, 300 steps {r['novel_full'][0]:.3f}±{r['novel_full'][1]:.3f}", flush=True)
    json.dump(res, open("results/ai_forms.json", "w"))
