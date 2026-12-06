"""Third-order relations: does the loop of relations around three cores shape where branches open?

Owner: the core of a rotation is a relation; correlations between relations form further rotations
with higher-order terms, coupled by how strongly they are correlated.

Order 1: each core's own offset (its relation to its centre), read toward a partner (relational_births).
Order 2: the relation between two cores, D(a,b) = offset(a toward b) - offset(b toward a).
Order 3: around a triangle (parent p and its two nearest other cores o1, o2):
         T = D(p,o1) + D(o1,o2) + D(o2,p)   (cyclic, -180..180 deg; no time, no common shift).
At each birth, T for the parent's triangle, read just before the birth; control: T for every core's
triangle, sampled throughout. To see whether T adds anything beyond the pairwise relation, compare
births and control only among triangles whose parent pair is already near the half-cycle
(|D(p,o1)| > 120 deg). Also: how strongly the three pairwise relations are correlated, as
|mean of exp(i D)| over each triangle's three edges.

python relational_triads.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import N, B, C, DT
from relational_births import offset

BURN, STEPS, SAMPLE = 1000, 6000, 20


def rel(A, p, sp, o, so):
    return np.angle(np.exp(1j * (offset(A, p, sp, o) - offset(A, o, so, p))))


def triad(A, pos, q, j, exclude=()):
    D = cgl._pdist(pos[j:j + 1], pos, N)[0]; D[j] = np.inf
    for e in exclude:
        D[e] = np.inf
    o1, o2 = (int(i) for i in np.argsort(D)[:2])
    d1 = rel(A, pos[j], q[j], pos[o1], q[o1]); d2 = rel(A, pos[o1], q[o1], pos[o2], q[o2]); d3 = rel(A, pos[o2], q[o2], pos[j], q[j])
    T = float(np.degrees(np.angle(np.exp(1j * (d1 + d2 + d3)))))
    corr = float(abs(np.mean(np.exp(1j * np.array([d1, d2, d3])))))
    signs = int(q[j] + q[o1] + q[o2])
    return T, float(np.degrees(d1)), corr, abs(signs) == 3


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
    births, ctrl = [], []
    for n in range(STEPS):
        prevA, ppos, pq = sim.A.copy(), pos, q
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}; old = {+1: ppos[pq > 0], -1: ppos[pq < 0]}
        born = []
        for s in (+1, -1):
            nb, _ = cgl._unmatched(old[s], cur[s], N, 1.5)
            born += [cur[s][i] for i in nb]
        if born and len(ppos) > 3:
            D = cgl._pdist(np.array(born), ppos, N)
            for b in range(len(born)):
                j = int(np.argmin(D[b]))
                if 1.5 <= D[b, j] <= 6.0:
                    births.append(triad(prevA, ppos, pq, j))
        if n % SAMPLE == 0 and len(pos) > 3:
            for j in range(len(pos)):
                ctrl.append(triad(sim.A, pos, q, j))
    edges = np.linspace(-180, 180, 13)

    def compare(bsel, csel, label):
        hb = np.histogram([x[0] for x in bsel], edges)[0]; hc = np.histogram([x[0] for x in csel], edges)[0]
        exp_ = hc / max(hc.sum(), 1) * hb.sum()
        chi2 = float(((hb - exp_) ** 2 / np.maximum(exp_, 1e-9)).sum())
        return dict(label=label, births=int(hb.sum()), control=int(hc.sum()), chi2_11dof=round(chi2, 1),
                    ratio=[round(float(a / e), 2) if e > 0 else None for a, e in zip(hb, exp_)])
    half_b = [x for x in births if abs(x[1]) > 120]; half_c = [x for x in ctrl if abs(x[1]) > 120]
    res = dict(seed=seed,
               all=compare(births, ctrl, "all triangles"),
               given_half_cycle=compare(half_b, half_c, "parent pair already near half-cycle (|D| > 120)"),
               same_turning_triangles=compare([x for x in births if x[3]], [x for x in ctrl if x[3]], "all three cores turn the same way"),
               correlation_births=round(float(np.median([x[2] for x in births])), 3),
               correlation_control=round(float(np.median([x[2] for x in ctrl])), 3))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/triads_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
