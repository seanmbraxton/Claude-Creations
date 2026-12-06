"""Births measured against a cyclic relation instead of time (owner: phase relations that cycle,
not necessarily linearly, can be the domain of measure).

A single phase means nothing in this medium (shifting every phase by the same amount changes
nothing), so the 'clock' must be a relation between parts. For a core and its nearest neighbour:
  - read each core's own phase offset c = mean over a loop of radius 2 of A * exp(-i s theta),
    with s its winding and theta measured from the direction toward the other core (so the
    reading does not depend on how the picture is turned either);
  - the relation is the difference of the two offsets, a cyclic number in (-180, 180] degrees.
When a pair is born, its parent (nearest existing core, 1.5-6 cells away) and the parent's nearest
other core give one value of the relation, read on the field just before the birth.
Control: the same relation for every core and its nearest neighbour, sampled throughout.
Do births prefer a part of the cycle? Same-turning and opposite-turning neighbour pairs separately.

python relational_births.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import N, B, C, DT

BURN, STEPS, SAMPLE, R_LOOP, M = 1000, 6000, 20, 2.0, 64


def bilinear(A, yy, xx):
    yy, xx = yy % N, xx % N
    y0, x0 = np.floor(yy).astype(int) % N, np.floor(xx).astype(int) % N
    fy, fx = yy - np.floor(yy), xx - np.floor(xx)
    y1, x1 = (y0 + 1) % N, (x0 + 1) % N
    return A[y0, x0] * (1 - fy) * (1 - fx) + A[y0, x1] * (1 - fy) * fx + A[y1, x0] * fy * (1 - fx) + A[y1, x1] * fy * fx


def offset(A, p, s, toward):
    """Core's own phase offset, angles measured from the direction toward `toward`."""
    d = (toward - p + N / 2) % N - N / 2
    a0 = np.arctan2(d[0], d[1])
    t = np.linspace(0, 2 * np.pi, M, endpoint=False)
    yy = p[0] - .5 + R_LOOP * np.sin(t + a0); xx = p[1] - .5 + R_LOOP * np.cos(t + a0)
    return np.angle(np.mean(bilinear(A, yy, xx) * np.exp(-1j * s * t)))


def relation(A, p, sp, o, so):
    return float(np.degrees(np.angle(np.exp(1j * (offset(A, p, sp, o) - offset(A, o, so, p))))))


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    prevA = sim.A.copy()
    pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
    births = {"same": [], "opposite": []}; ctrl = {"same": [], "opposite": []}
    for n in range(STEPS):
        prevA, ppos, pq = sim.A.copy(), pos, q
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}; old = {+1: ppos[pq > 0], -1: ppos[pq < 0]}
        born = []
        for s in (+1, -1):
            nb, _ = cgl._unmatched(old[s], cur[s], N, 1.5)
            born += [cur[s][i] for i in nb]
        if born and len(ppos) > 2:
            D = cgl._pdist(np.array(born), ppos, N)
            for b in range(len(born)):
                j = int(np.argmin(D[b]))
                if not (1.5 <= D[b, j] <= 6.0):
                    continue
                Dj = cgl._pdist(ppos[j:j + 1], ppos, N)[0]; Dj[j] = np.inf
                o = int(np.argmin(Dj))
                kind = "same" if pq[j] == pq[o] else "opposite"
                births[kind].append(relation(prevA, ppos[j], pq[j], ppos[o], pq[o]))
        if n % SAMPLE == 0 and len(pos) > 2:
            D = cgl._pdist(pos, pos, N); np.fill_diagonal(D, np.inf)
            for j in range(len(pos)):
                o = int(np.argmin(D[j]))
                kind = "same" if q[j] == q[o] else "opposite"
                ctrl[kind].append(relation(sim.A, pos[j], q[j], pos[o], q[o]))
    edges = np.linspace(-180, 180, 13)
    res = dict(seed=seed)
    for kind in ("same", "opposite"):
        hb = np.histogram(births[kind], edges)[0]; hc = np.histogram(ctrl[kind], edges)[0]
        expect = hc / max(hc.sum(), 1) * hb.sum()
        chi2 = float(((hb - expect) ** 2 / np.maximum(expect, 1e-9)).sum())
        res[kind] = dict(births=int(hb.sum()), control=int(hc.sum()), births_hist=hb.tolist(),
                         control_hist=hc.tolist(), ratio=[round(float(a / e), 2) if e > 0 else None for a, e in zip(hb, expect)],
                         chi2_11dof=round(chi2, 1))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/relational_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
