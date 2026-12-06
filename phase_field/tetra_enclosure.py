"""Does the smallest closed simplex (a tetrahedral unit) host new branches?

Owner: the smallest closed simplex that allows new relations to form in a void is the tetrahedral
branching structure, the axes of the horn tori around an epsilon centre.

Seen in the plane, a tetrahedral unit is a core enclosed by the triangle of its three nearest
neighbours (the centre is the epsilon centre; the three legs are the axes). Tests (turbulence,
N = 128, four seeds, no time used in the classification):
 1. enclosure: is a birth's parent (nearest existing core, 1.5-6 cells away) enclosed by its three
    nearest neighbours more often than cores in general, at equal crowding (nearest-neighbour
    distance bins)?
 2. location: for enclosed parents, is the birth inside the neighbours' triangle more often than a
    random point at the same distance from the parent would be?

python tetra_enclosure.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import N, B, C, DT

BURN, STEPS, SAMPLE = 1000, 6000, 20
rng_ctrl = np.random.default_rng(0)


def rel(v):
    return (v + N / 2) % N - N / 2


def inside(p, a, b, c):
    def side(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    s1, s2, s3 = side(a, b, p), side(b, c, p), side(c, a, p)
    return (s1 > 0 and s2 > 0 and s3 > 0) or (s1 < 0 and s2 < 0 and s3 < 0)


def unit(pos, j):
    """Neighbours relative to core j; enclosed? nearest-neighbour distance."""
    d = rel(pos - pos[j]); r = np.hypot(d[:, 0], d[:, 1]); r[j] = np.inf
    o = np.argsort(r)[:3]
    tri = d[o]
    return inside(np.zeros(2), *tri), float(r[o[0]]), tri


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
    births, ctrl, loc, loc_ctrl = [], [], [], []
    for n in range(STEPS):
        ppos, pq = pos, q
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}; old = {+1: ppos[pq > 0], -1: ppos[pq < 0]}
        born = []
        for s in (+1, -1):
            nb, _ = cgl._unmatched(old[s], cur[s], N, 1.5)
            born += [cur[s][i] for i in nb]
        if born and len(ppos) > 4:
            D = cgl._pdist(np.array(born), ppos, N)
            for b in range(len(born)):
                j = int(np.argmin(D[b]))
                if not (1.5 <= D[b, j] <= 6.0):
                    continue
                enc, nn, tri = unit(ppos, j)
                births.append((enc, nn))
                if enc:
                    bp = rel(born[b] - ppos[j])
                    loc.append(inside(bp, *tri))
                    rr = np.hypot(*bp)
                    for _ in range(20):            # random points at the same distance from the parent
                        a = rng_ctrl.uniform(0, 2 * np.pi)
                        loc_ctrl.append(inside(rr * np.array([np.cos(a), np.sin(a)]), *tri))
        if n % SAMPLE == 0 and len(pos) > 4:
            for j in range(len(pos)):
                enc, nn, _ = unit(pos, j)
                ctrl.append((enc, nn))
    bins = [0, 4, 6, 8, 11, 1e9]
    strat = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = [e for e, nn in births if lo <= nn < hi]; c = [e for e, nn in ctrl if lo <= nn < hi]
        if len(b) >= 20:
            strat.append(dict(nn=[lo, hi if hi < 1e8 else None], births=len(b), enclosed_births=round(float(np.mean(b)), 3),
                              enclosed_all=round(float(np.mean(c)), 3), ratio=round(float(np.mean(b) / max(np.mean(c), 1e-9)), 2)))
    res = dict(seed=seed, births=len(births), enclosed_births=round(float(np.mean([e for e, _ in births])), 3),
               enclosed_all=round(float(np.mean([e for e, _ in ctrl])), 3), by_crowding=strat,
               birth_inside_enclosure=round(float(np.mean(loc)), 3) if loc else None,
               random_point_inside=round(float(np.mean(loc_ctrl)), 3) if loc_ctrl else None, n_enclosed_births=len(loc))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/tetra_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
