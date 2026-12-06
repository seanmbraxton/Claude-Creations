"""Dual tetrahedra: is a counter-rotating pair with opposite escapes a closed, resolved unit?

Owner: a dual tetrahedron is the pair counter-rotating. The dual of a tetrahedral unit is the same
unit turned inside out through the centre; in the lifted field that reverses both the rotation
(winding sign) and the escape (sign of the lift h). Together the two units' eight directions can
surround the void on all sides, which a single unit cannot.

Lifted turbulence (as tetra_lifted.py). For every core whose nearest neighbour is also lifted
(|h| > 0.3 at both cores), class the pair by rotation (same / counter) x escape (same / opposite):
  dual = counter-rotating AND opposite escape.
For each class:
  - how often the eight field directions (each core's own + 2 cells toward each of its three
    nearest neighbours) close around the void: the origin strictly inside their convex hull;
  - births per class relative to the class's share of cores (as tetra_pairs.py).

python tetra_dual.py [seed]
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

import cgl
from lift import LiftedCGL
from tetra_lifted import N, DT, BURN, STEPS, SAMPLE, MU, BETA, D_H, bil, nvec, R_LOOK

CLASSES = ("dual: counter-rotating, opposite escape", "counter-rotating, same escape",
           "co-rotating, opposite escape", "co-rotating, same escape")


def four(A, H, pos, j):
    d = (pos - pos[j] + N / 2) % N - N / 2; r = np.hypot(d[:, 0], d[:, 1]); r[j] = np.inf
    o = np.argsort(r)[:3]
    cy, cx = pos[j] - .5
    out = [nvec(A, H, cy, cx)]
    for i in o:
        a = np.arctan2(d[i, 0], d[i, 1])
        out.append(nvec(A, H, cy + R_LOOK * np.sin(a), cx + R_LOOK * np.cos(a)))
    return out, int(np.argmin(r))


def encloses(vs, eps=1e-4):
    V = np.array(vs).T                       # 3 x m
    m = V.shape[1]
    A_eq = np.vstack([V, np.ones(m)]); b_eq = np.r_[np.zeros(3), 1.0]
    r = linprog(np.zeros(m), A_eq=A_eq, b_eq=b_eq, bounds=[(eps, None)] * m, method="highs")
    return bool(r.status == 0)


def classify(A, H, pos, q, j):
    vj, o = four(A, H, pos, j)
    hj, ho = bil(H, *(pos[j] - .5)), bil(H, *(pos[o] - .5))
    if abs(hj) <= 0.3 or abs(ho) <= 0.3:
        return None
    vo, _ = four(A, H, pos, o)
    counter = q[j] != q[o]; opposite = np.sign(hj) != np.sign(ho)
    cls = CLASSES[0] if (counter and opposite) else CLASSES[1] if counter else CLASSES[2] if opposite else CLASSES[3]
    return cls, encloses(vj + vo)


def main(seed=3):
    sim = LiftedCGL(N, b=2.0, c=-1.0, mu=MU, beta=BETA, D=D_H, dt=DT)
    rng = np.random.default_rng(seed)
    sim.set_fields(cgl.init_noise(N, 1e-2, seed), 1e-2 * rng.standard_normal((N, N)))
    for _ in range(BURN):
        sim.step()
    pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
    births, ctrl = [], []
    for n in range(STEPS):
        pA, pH, ppos, pq = sim.A.copy(), sim.h.copy(), pos, q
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
                if 1.5 <= D[b, j] <= 6.0:
                    c = classify(pA, pH, ppos, pq, j)
                    if c:
                        births.append(c)
        if n % SAMPLE == 0 and len(pos) > 4:
            for j in range(len(pos)):
                c = classify(sim.A, sim.h, pos, q, j)
                if c:
                    ctrl.append(c)
    res = dict(seed=seed, births=len(births), control=len(ctrl), classes={})
    for c in CLASSES:
        bc = [x for x in births if x[0] == c]; cc = [x for x in ctrl if x[0] == c]
        sb, sc = len(bc) / max(len(births), 1), len(cc) / max(len(ctrl), 1)
        res["classes"][c] = dict(share_of_cores=round(sc, 3), birth_ratio=round(sb / sc, 2) if sc else None,
                                 closed_all=round(float(np.mean([x[1] for x in cc])), 3) if cc else None,
                                 n_births=len(bc), n_control=len(cc))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/tetra_dual_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
