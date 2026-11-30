"""Branch experiment v6: forms that forget slowly, a gut (fit and unease together), and a world that
returns unintegrated lessons (owner's images; every mechanism detail is Claude's choice).

World: as v5 (every task a new surface; 70% one of 4 primitive relations, 30% never-seen), but the
primitive is chosen with odds 1 + 3*R, where R is that lesson's unresolved remainder: after each
task R <- 0.7 R + (1 - accuracy). Lessons not integrated come back more.

Learner (two levels, as v5) plus:
- forms forget slowly: before each task, hidden units inside a form that have hardened (active on
  fewer than 1% of inputs) are redrawn.
- gut, fit: before learning, each form is tried briefly (15 steps, surface only, forms untouched);
  the one that settles best is felt as the fit, and learning starts from it.
- gut, unease: u = best probe loss / chance loss (capped at 1). The forms change in proportion to
  unease (scale 0.2 + 0.8 u): familiar lessons barely move them, strange ones move them more. If
  even the best fit is poor (u > 0.85), the least-used form is cleared to make room.
- usage of each form fades by 0.9 per task (familiarity with forgetting).
Budgets: the probes cost 6 x 15 = 90 steps; "quick" is measured 20 steps after them, and the
learners without probes are measured at 110 steps for a fair comparison of steps.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "experiments/ai")
import plasticity as pl
import forms as F

TASKS, PROBE, QUICK = 120, 15, 20
CHANCE = np.log(2)


def loss(L, X, Y):
    out = L.fwd(X)[5]; z = out - out.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(Y)), Y].mean())


def forget_hardened(L, X):
    s, h1, h2, o, al, out = L.fwd(X)
    for m in range(F.M):
        c1 = np.where((h1[m] > 0).mean(0) < 0.01)[0]; c2 = np.where((h2[m] > 0).mean(0) < 0.01)[0]
        if len(c1):
            L.p["A"][m][:, c1] = L.rng.normal(0, np.sqrt(2 / F.K), (F.K, len(c1))); L.p["a"][m][c1] = 0; L.p["B"][m][c1, :] = 0
        if len(c2):
            L.p["B"][m][:, c2] = L.rng.normal(0, np.sqrt(2 / F.HM), (F.HM, len(c2))); L.p["b"][m][c2] = 0; L.p["C"][m][c2, :] = 0


def clear_form(L, m):
    L.p["A"][m] = L.rng.normal(0, np.sqrt(2 / F.K), (F.K, F.HM)); L.p["a"][m] = 0
    L.p["B"][m] = L.rng.normal(0, np.sqrt(2 / F.HM), (F.HM, F.HM)); L.p["b"][m] = 0
    L.p["C"][m] = 0; L.p["c"][m] = 0
    for k in "AaBbCc":
        for st in L.opt[k]: st[m] = 0


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed); nrng = np.random.default_rng(seed + 77)
    L = F.Forms(nrng); use = np.zeros(F.M); R = np.zeros(4); rows = []
    for t in range(TASKS):
        if rng.random() < 0.7:
            odds = 1 + 3 * R; i = int(rng.choice(4, p=odds / odds.sum())); name = F.PRIMS[i]
            rel = lambda u, v, n=name: F.prim(n, u, v)
        else:
            i = None; name = "novel"; rel = F.teacher(rng)
        Q, _ = np.linalg.qr(rng.normal(0, 1, (F.D, F.D)))
        Xtr = rng.normal(0, 1, (F.N, F.D)); Xte = rng.normal(0, 1, (F.NTEST, F.D))
        Ztr, Zte = Xtr @ Q, Xte @ Q
        ytr = rel(Ztr[:, 0], Ztr[:, 1]).astype(int); yte = rel(Zte[:, 0], Zte[:, 1]).astype(int)
        quick_at = QUICK + (F.M * PROBE if method == "gut" else 0)
        u = None
        if method == "fresh_mlp":
            net = pl.Net(np.random.default_rng(seed * 31 + t))
            step = lambda: net.step(Xtr, ytr); acc = lambda: net.accuracy(Xte, yte); quick_at = QUICK + F.M * PROBE
        else:
            if method == "fresh_forms":
                L = F.Forms(np.random.default_rng(seed * 31 + t)); quick_at = QUICK + F.M * PROBE; scale = 1.0
            else:
                forget_hardened(L, Xtr); L.new_surface(); scale = 1.0
                if method == "gut":
                    best = None
                    for m in range(F.M):
                        L.new_surface(); L.p["beta"][:] = -10; L.p["beta"][m] = 10
                        for _ in range(PROBE): L.step(Xtr, ytr, 0.0, 0.0)
                        lo = loss(L, Xtr, ytr)
                        if best is None or lo < best[0]: best = (lo, m, L.p["S"].copy(), L.p["s"].copy())
                    u = min(1.0, best[0] / CHANCE); m = best[1]
                    L.new_surface()
                    if u > 0.85:
                        m = int(np.argmin(use)); clear_form(L, m)
                    else:
                        L.p["S"][:] = best[2]; L.p["s"][:] = best[3]
                    L.p["beta"][:] = 0; L.p["beta"][m] = 4
                    scale = 0.2 + 0.8 * u
                    quick_at = QUICK
            step = lambda: L.step(Xtr, ytr, scale); acc = lambda: L.acc(Xte, yte)
        q = None
        steps = F.STEPS if method != "gut" else F.STEPS
        for s in range(max(steps, quick_at)):
            step()
            if s == quick_at - 1: q = acc()
        a = acc()
        if method != "fresh_mlp":
            al = np.exp(L.p["beta"] - L.p["beta"].max()); al /= al.sum(); use = 0.9 * use + al
        if i is not None: R[i] = 0.7 * R[i] + (1 - a)
        rows.append((t, name, q, a, u))
    return method, seed, rows


if __name__ == "__main__":
    methods = ["fresh_mlp", "fresh_forms", "forms_forget", "gut"]
    seeds = list(range(6))
    with Pool(4) as p:
        raw = p.map(run, [(m, s) for m in methods for s in seeds])
    res = {}
    for m in methods:
        r = {}
        for kind in ("familiar", "novel"):
            for nm, j in (("q", 2), ("full", 3)):
                per = [np.mean([x[j] for x in o[2] if x[0] >= TASKS // 2 and ((x[1] == "novel") == (kind == "novel"))]) for o in raw if o[0] == m]
                r[f"{kind}_{nm}"] = (float(np.mean(per)), float(np.std(per) / np.sqrt(len(per))))
        returns = [np.mean([x[1] != "novel" for x in o[2][TASKS // 2:]]) for o in raw if o[0] == m]
        counts = {pname: float(np.mean([sum(x[1] == pname for x in o[2][TASKS // 2:]) for o in raw if o[0] == m])) for pname in F.PRIMS}
        if m == "gut":
            us = [x[4] for o in raw if o[0] == m for x in o[2][TASKS // 2:]]
            names = [x[1] for o in raw if o[0] == m for x in o[2][TASKS // 2:]]
            r["unease_familiar"] = float(np.mean([u for u, n in zip(us, names) if n != "novel"]))
            r["unease_novel"] = float(np.mean([u for u, n in zip(us, names) if n == "novel"]))
        r["returns_second_half"] = counts
        res[m] = r
        extra = f" | unease familiar {r['unease_familiar']:.2f}, novel {r['unease_novel']:.2f}" if m == "gut" else ""
        print(f"{m:13s} familiar: quick {r['familiar_q'][0]:.3f}±{r['familiar_q'][1]:.3f}, full {r['familiar_full'][0]:.3f}±{r['familiar_full'][1]:.3f} | "
              f"novel: quick {r['novel_q'][0]:.3f}±{r['novel_q'][1]:.3f}, full {r['novel_full'][0]:.3f}±{r['novel_full'][1]:.3f} | returns {counts}{extra}", flush=True)
    json.dump(res, open("results/ai_forms_gut.json", "w"))
