"""Opposite escapes: the only local arrangement in the lifted field that reaches both sides of the
void. Do closed tetrahedral units form there, and does branching follow?

Lifted turbulence as in tetra_lifted.py. Every core is classed by itself and its nearest
neighbouring core:
  same      both lifted (|h| > 0.3), escaped to the same side
  opposite  both lifted, escaped to opposite sides
  one       exactly one of the two lifted
  neither   neither lifted
For each class: how often the four-direction tetrahedron closes around the void (all cores), and
births per class relative to the class's share of all cores (births' parents vs control).

python tetra_pairs.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from lift import LiftedCGL
from tetra_lifted import N, DT, BURN, STEPS, SAMPLE, MU, BETA, D_H, unit_measure, bil

CLASSES = ("same", "opposite", "one", "neither")


def pair_class(H, pos, j):
    d = (pos - pos[j] + N / 2) % N - N / 2; r = np.hypot(d[:, 0], d[:, 1]); r[j] = np.inf
    o = int(np.argmin(r))
    hj, ho = bil(H, *(pos[j] - .5)), bil(H, *(pos[o] - .5))
    lj, lo = abs(hj) > 0.3, abs(ho) > 0.3
    if lj and lo:
        return "same" if np.sign(hj) == np.sign(ho) else "opposite"
    return "one" if (lj or lo) else "neither"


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
                    births.append((pair_class(pH, ppos, j), unit_measure(pA, pH, ppos, j)[0]))
        if n % SAMPLE == 0 and len(pos) > 4:
            for j in range(len(pos)):
                ctrl.append((pair_class(sim.h, pos, j), unit_measure(sim.A, sim.h, pos, j)[0]))
    res = dict(seed=seed, births=len(births), control=len(ctrl), classes={})
    for c in CLASSES:
        bc = [x for x in births if x[0] == c]; cc = [x for x in ctrl if x[0] == c]
        share_b = len(bc) / max(len(births), 1); share_c = len(cc) / max(len(ctrl), 1)
        res["classes"][c] = dict(share_of_cores=round(share_c, 3), share_of_births=round(share_b, 3),
                                 birth_ratio=round(share_b / share_c, 2) if share_c > 0 else None,
                                 closed_all=round(float(np.mean([x[1] for x in cc])), 4) if cc else None,
                                 closed_births=round(float(np.mean([x[1] for x in bc])), 4) if bc else None,
                                 n_births=len(bc), n_control=len(cc))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/tetra_pairs_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
