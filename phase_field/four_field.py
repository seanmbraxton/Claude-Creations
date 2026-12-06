"""The four-component field: Psi = (A, B), A and B complex (four real components).

  dA/dt = A + (1+ib) lap A - (1+ic)(|A|^2 + beta |B|^2) A
  dB/dt = mu B + D lap B - (beta |A|^2 + |B|^2) B
B is suppressed where A is strong (beta |A|^2 > mu) and grows where A is weak, as the one-component
lift h did, but now with two components. Turbulent regime (b = 2, c = -1), mu = 0.75, beta = 1.25,
D = 0.05, N = 128, dx = 1. Compared, on the same seeds, with the three-component lifted field
(lift.py with the same parameters).

Measured:
 1. continuity: min |Psi| over the box at every step (after the burn-in); fraction of steps with
    min |Psi| below 0.1 and 0.05; A-void births per unit time;
 2. closure, now with the smallest simplex that can enclose the centre of a 4-component field
    space (five corners): a core's own direction plus the field 2 cells toward each of its four
    nearest neighbours; and a pair's ten directions (core + nearest neighbour);
 3. branching: births' parents against all cores, for closed vs open units and pairs.

python four_field.py [seed]
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

import cgl
from lift import LiftedCGL

N, DT, BURN, STEPS, SAMPLE, R_LOOK = 128, 0.05, 1000, 6000, 40, 2.0
MU, BETA, D_B = 0.75, 1.25, 0.05


class FourField:
    def __init__(self, seed):
        k = 2 * np.pi * np.fft.fftfreq(N)
        KX, KY = np.meshgrid(k, k); k2 = KX ** 2 + KY ** 2
        self.ops = {}
        for name, L in (("A", 1.0 - (1 + 2j) * k2), ("B", MU - D_B * k2 + 0j)):
            p1, p2 = cgl._phi12(L * DT)
            self.ops[name] = (np.exp(L * DT), DT * p1, DT * p2)
        rng = np.random.default_rng(seed)
        self.A = cgl.init_noise(N, 1e-2, seed)
        self.B = 1e-2 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        self.prev = None; self.t = 0.0

    def step(self):
        a2, b2 = np.abs(self.A) ** 2, np.abs(self.B) ** 2
        NA = np.fft.fft2(-(1 - 1j) * (a2 + BETA * b2) * self.A)          # c = -1
        NB = np.fft.fft2(-(BETA * a2 + b2) * self.B)
        out = []
        for name, F, Nn, k in (("A", self.A, NA, 0), ("B", self.B, NB, 1)):
            E, f1, f2 = self.ops[name]
            Fh = E * np.fft.fft2(F) + f1 * Nn
            if self.prev is not None:
                Fh += f2 * (Nn - self.prev[k])
            out.append(np.fft.ifft2(Fh))
        self.prev = (NA, NB); self.A, self.B = out; self.t += DT


def bil(F, y, x):
    y, x = y % N, x % N
    y0, x0 = int(np.floor(y)) % N, int(np.floor(x)) % N
    fy, fx = y - np.floor(y), x - np.floor(x)
    y1, x1 = (y0 + 1) % N, (x0 + 1) % N
    return F[y0, x0] * (1 - fy) * (1 - fx) + F[y0, x1] * (1 - fy) * fx + F[y1, x0] * fy * (1 - fx) + F[y1, x1] * fy * fx


def direction(A, B, y, x):
    a, b = bil(A, y, x), bil(B, y, x)
    v = np.array([a.real, a.imag, b.real, b.imag])
    return v / max(np.linalg.norm(v), 1e-12)


def unit(A, B, pos, j, m=4):
    d = (pos - pos[j] + N / 2) % N - N / 2; r = np.hypot(d[:, 0], d[:, 1]); r[j] = np.inf
    o = np.argsort(r)[:m]
    cy, cx = pos[j] - .5
    vs = [direction(A, B, cy, cx)]
    for i in o:
        a = np.arctan2(d[i, 0], d[i, 1])
        vs.append(direction(A, B, cy + R_LOOK * np.sin(a), cx + R_LOOK * np.cos(a)))
    return vs, int(o[0])


def encloses(vs, eps=1e-4):
    V = np.array(vs).T; m = V.shape[1]
    r = linprog(np.zeros(m), A_eq=np.vstack([V, np.ones(m)]), b_eq=np.r_[np.zeros(V.shape[0]), 1.0],
                bounds=[(eps, None)] * m, method="highs")
    return bool(r.status == 0)


def measure(A, B, pos, j):
    vj, o = unit(A, B, pos, j)
    vo, _ = unit(A, B, pos, o)
    return encloses(vj), encloses(vj + vo)


def run_field(sim_step, get_psi2, get_A, seed, measure_closure, getB=None):
    pos, q = cgl.defect_positions(cgl.plaquette_winding(get_A()))
    minpsi, births, n_births, ctrl = [], [], 0, []
    for n in range(STEPS):
        pA = get_A().copy(); pB = getB().copy() if getB else None; ppos, pq = pos, q
        sim_step()
        minpsi.append(float(np.sqrt(get_psi2().min())))
        pos, q = cgl.defect_positions(cgl.plaquette_winding(get_A()))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}; old = {+1: ppos[pq > 0], -1: ppos[pq < 0]}
        born = []
        for s in (+1, -1):
            nb, _ = cgl._unmatched(old[s], cur[s], N, 1.5)
            born += [cur[s][i] for i in nb]
        n_births += len(born)
        if measure_closure and born and len(ppos) > 5:
            D = cgl._pdist(np.array(born), ppos, N)
            for b in range(len(born)):
                j = int(np.argmin(D[b]))
                if 1.5 <= D[b, j] <= 6.0:
                    births.append(measure(pA, pB, ppos, j))
        if measure_closure and n % SAMPLE == 0 and len(pos) > 5:
            for j in range(len(pos)):
                ctrl.append(measure(get_A(), getB(), pos, j))
    mp = np.array(minpsi)
    out = dict(min_psi_quantiles=[round(float(v), 4) for v in np.quantile(mp, [0, .01, .1, .5])],
               frac_steps_below_0p1=round(float((mp < 0.1).mean()), 4), frac_steps_below_0p05=round(float((mp < 0.05).mean()), 4),
               births_per_time=round(n_births / (STEPS * DT), 2))
    if measure_closure:
        Bc, Cc = np.array(births, float), np.array(ctrl, float)
        for k, name in ((0, "unit_5"), (1, "pair_10")):
            cl_all = Cc[:, k].mean()
            out[name] = dict(closed_all=round(float(cl_all), 3), closed_births=round(float(Bc[:, k].mean()), 3),
                             birth_ratio_closed=round(float(Bc[:, k].mean() / cl_all), 2) if cl_all > 0 else None,
                             birth_ratio_open=round(float((1 - Bc[:, k].mean()) / (1 - cl_all)), 2) if cl_all < 1 else None)
        out["births_measured"] = len(births)
    return out


def main(seed=3):
    f4 = FourField(seed)
    for _ in range(BURN):
        f4.step()
    r4 = run_field(f4.step, lambda: np.abs(f4.A) ** 2 + np.abs(f4.B) ** 2, lambda: f4.A, seed, True, lambda: f4.B)
    l3 = LiftedCGL(N, b=2.0, c=-1.0, mu=MU, beta=BETA, D=D_B, dt=DT)
    rng = np.random.default_rng(seed)
    l3.set_fields(cgl.init_noise(N, 1e-2, seed), 1e-2 * rng.standard_normal((N, N)))
    for _ in range(BURN):
        l3.step()
    r3 = run_field(l3.step, lambda: np.abs(l3.A) ** 2 + l3.h ** 2, lambda: l3.A, seed, False)
    res = dict(seed=seed, four_component=r4, three_component=r3)
    os.makedirs("out/four", exist_ok=True)
    json.dump(res, open(f"out/four/seed{seed}.json", "w"), indent=1)
    np.savez_compressed(f"out/four/field_seed{seed}.npz", A=f4.A, B=f4.B)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
