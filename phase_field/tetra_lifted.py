"""The tetrahedral unit in the lifted field, where the fourth (out-of-plane) direction exists.

Owner: the smallest closed simplex that lets new relations form in a void is the tetrahedral
branching unit around an epsilon centre.

Lifted field Psi = (Re A, Im A, h) (lift.py), turbulent regime. At a core, four directions in field
space (unit vectors of Psi): the core's own (at the core), and the field read 2 cells from the core
toward each of its three nearest neighbouring cores. These four points CLOSE a tetrahedron around
the void (the centre of field space) exactly when the origin lies strictly inside their convex hull.
Also recorded: |Omega|/4pi, the fraction of the sphere covered by the fan of three spherical
triangles (core, n_k, n_k+1).

Tests: at each birth, the parent's closure and coverage (field just before the birth), against all
cores sampled throughout. Also how often the parent's core is lifted (|h| > 0.3).

python tetra_lifted.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from lift import LiftedCGL

N, DT, BURN, STEPS, SAMPLE, R_LOOK = 128, 0.05, 1000, 6000, 20, 2.0
MU, BETA, D_H = 0.75, 1.25, 0.05


def bil(F, y, x):
    y, x = y % N, x % N
    y0, x0 = int(np.floor(y)) % N, int(np.floor(x)) % N
    fy, fx = y - np.floor(y), x - np.floor(x)
    y1, x1 = (y0 + 1) % N, (x0 + 1) % N
    return F[y0, x0] * (1 - fy) * (1 - fx) + F[y0, x1] * (1 - fy) * fx + F[y1, x0] * fy * (1 - fx) + F[y1, x1] * fy * fx


def nvec(A, H, y, x):
    a = bil(A, y, x); h = bil(H, y, x)
    v = np.array([a.real, a.imag, h])
    return v / max(np.linalg.norm(v), 1e-12)


def tri_angle(a, b, c):
    num = a @ np.cross(b, c); den = 1 + a @ b + b @ c + c @ a
    return 2 * np.arctan2(num, den)


def unit_measure(A, H, pos, j):
    d = (pos - pos[j] + N / 2) % N - N / 2; r = np.hypot(d[:, 0], d[:, 1]); r[j] = np.inf
    o = np.argsort(r)[:3]
    ang = np.arctan2(d[o, 0], d[o, 1]); o = o[np.argsort(ang)]; ang = np.sort(ang)
    cy, cx = pos[j] - .5
    v0 = nvec(A, H, cy, cx)
    vs = [nvec(A, H, cy + R_LOOK * np.sin(a), cx + R_LOOK * np.cos(a)) for a in ang]
    M = np.vstack([np.column_stack([v0] + vs), np.ones(4)])
    try:
        lam = np.linalg.solve(M, np.array([0, 0, 0, 1.0]))
        closed = bool((lam > 0).all())
    except np.linalg.LinAlgError:
        closed = False
    cover = abs(sum(tri_angle(v0, vs[k], vs[(k + 1) % 3]) for k in range(3))) / (4 * np.pi)
    lifted = abs(bil(H, cy, cx)) > 0.3
    return closed, float(cover), bool(lifted)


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
                    births.append(unit_measure(pA, pH, ppos, j))
        if n % SAMPLE == 0 and len(pos) > 4:
            for j in range(len(pos)):
                ctrl.append(unit_measure(sim.A, sim.h, pos, j))
    B_, C_ = np.array(births, float), np.array(ctrl, float)
    q_ = lambda x: [round(float(v), 3) for v in np.quantile(x, [.25, .5, .75, .9])]
    res = dict(seed=seed, births=len(births), control=len(ctrl),
               closed_births=round(float(B_[:, 0].mean()), 3), closed_control=round(float(C_[:, 0].mean()), 3),
               lifted_births=round(float(B_[:, 2].mean()), 3), lifted_control=round(float(C_[:, 2].mean()), 3),
               closed_given_lifted_births=round(float(B_[B_[:, 2] > 0, 0].mean()), 3) if (B_[:, 2] > 0).any() else None,
               closed_given_lifted_control=round(float(C_[C_[:, 2] > 0, 0].mean()), 3) if (C_[:, 2] > 0).any() else None,
               cover_births=q_(B_[:, 1]), cover_control=q_(C_[:, 1]))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/tetra_lifted_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
