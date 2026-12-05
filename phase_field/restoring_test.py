"""Is there a restoring force against opening a new branch? (owner: something like surface tension)

If opening costs something (an edge that pulls back), then:
 1. many newborn pairs close again quickly (failed carries);
 2. survival depends sharply on how far apart the pair gets early on (a critical size);
 3. lifetimes split into short flickers and long survivors.

Turbulence, N = 128. Every defect is tracked with an identity (nearest same-sign within 1.5 cells
per step). A newborn + and a newborn - appearing within 4 cells of each other in the same step are
one pair. The pair's separation is read 0.5 time units after birth; its lifetime runs until either
member disappears.

python restoring_test.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import N, B, C, DT

BURN, STEPS = 1000, 6000
EARLY = 10                                      # 0.5 time units, in steps


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    nid = 0
    live = {}                                   # id -> (sign, y, x, born_step)
    death = {}                                  # id -> step
    pos_hist = {}                               # id -> {step: (y, x)} for the first EARLY+1 steps
    pairs = []                                  # (id_plus, id_minus, step)
    for n in range(STEPS):
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        new_live = {}
        born_now = {+1: [], -1: []}
        for s in (+1, -1):
            ids = [i for i, v in live.items() if v[0] == s]
            old = np.array([[live[i][1], live[i][2]] for i in ids]).reshape(-1, 2)
            cur = pos[q == s]
            D = cgl._pdist(cur, old, N) if len(cur) and len(old) else np.zeros((len(cur), len(old)))
            used_c, used_o = set(), set()
            if D.size:
                for flat in np.argsort(D, axis=None):
                    a, b = np.unravel_index(flat, D.shape)
                    if D[a, b] > 1.5:
                        break
                    if a in used_c or b in used_o:
                        continue
                    used_c.add(a); used_o.add(b)
                    i = ids[b]; new_live[i] = (s, *cur[a], live[i][3])
            for a in range(len(cur)):
                if a not in used_c:
                    new_live[nid] = (s, *cur[a], n); born_now[s].append(nid); pos_hist[nid] = {}; nid += 1
            for b, i in enumerate(ids):
                if b not in used_o:
                    death[i] = n
        live = new_live
        for i, v in live.items():
            if i in pos_hist and n - v[3] <= EARLY:
                pos_hist[i][n] = (v[1], v[2])
        # pair newborns: nearest +/- within 4 cells
        P, M = born_now[+1], born_now[-1]
        if P and M:
            pp = np.array([[live[i][1], live[i][2]] for i in P]); mm = np.array([[live[i][1], live[i][2]] for i in M])
            D = cgl._pdist(pp, mm, N); used_p, used_m = set(), set()
            for flat in np.argsort(D, axis=None):
                a, b = np.unravel_index(flat, D.shape)
                if D[a, b] > 4:
                    break
                if a in used_p or b in used_m:
                    continue
                used_p.add(a); used_m.add(b); pairs.append((P[a], M[b], n))
    rows = []
    for ip, im, n0 in pairs:
        end = min(death.get(ip, STEPS), death.get(im, STEPS))
        life = (end - n0) * DT
        cens = end >= STEPS
        hp, hm = pos_hist.get(ip, {}), pos_hist.get(im, {})
        sep = np.nan
        if n0 + EARLY in hp and n0 + EARLY in hm:
            sep = float(cgl._pdist(np.array([hp[n0 + EARLY]]), np.array([hm[n0 + EARLY]]), N)[0, 0])
        rows.append((life, sep, cens))
    life = np.array([r[0] for r in rows]); sep = np.array([r[1] for r in rows]); cens = np.array([r[2] for r in rows])
    ok = np.isfinite(sep)
    bins = [0, 1.5, 2.5, 3.5, 5, 7, 1e9]
    surv = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (sep >= lo) & (sep < hi)
        if m.sum() >= 10:
            surv.append(dict(sep_range=[lo, hi if hi < 1e8 else None], n=int(m.sum()),
                             survive_5=round(float(((life >= 5) | cens)[m].mean()), 3),
                             median_life=round(float(np.median(life[m])), 2)))
    res = dict(seed=seed, pairs=int(len(rows)), with_early_separation=int(ok.sum()),
               closed_within_0p5=round(float((life < 0.5).mean()), 3),
               closed_within_1=round(float((life < 1).mean()), 3),
               survive_5=round(float(((life >= 5) | cens).mean()), 3),
               life_quantiles=[round(float(v), 2) for v in np.quantile(life, [.1, .25, .5, .75, .9])],
               life_hist_log=np.histogram(np.log10(np.maximum(life, DT)), bins=10)[0].tolist(),
               survival_by_early_separation=surv)
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/restoring_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
