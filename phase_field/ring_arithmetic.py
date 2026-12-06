"""Arithmetic relative to what the medium can distinguish.

Rings of landmarks made by the medium: the counting place (counting_lab.py setup, calm field, rotation
drive in a disk of radius R) leaves a ring of evenly spaced opposite voids around its edge. Disks of
radius 8..32 give rings of different sizes (some prime, some composite).

A walker steps around the ring k landmarks at a time, carrying the memory of the start: the field
around the starting landmark (a patch of half-width `a`, sampled every `f` cells = resolution), in a
fixed orientation. At each landmark it compares, by normalised |inner product| (no common-phase
dependence), what it carried with what it finds. A recognised return: similarity >= tau.
Bookkeeping alone predicts the first return at n / gcd(n, k). The question: does recognition in the
field reproduce that, and how does it change as the walker's distinctions (patch size, resolution,
threshold) coarsen?

python ring_arithmetic.py   -> out/ring/ring_arithmetic.json
"""
import json
import os
from math import gcd
from multiprocessing import Pool

import numpy as np

import cgl

N, DT, EDGE, NOISE = 128, 0.05, 3.0, 0.02


def make_ring(R_D, seed=7):
    sim = cgl.CGL(N=N, b=0.0, c=0.0, dt=DT)
    sim.set_field(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, seed))
    k = 2 * np.pi * np.fft.fftfreq(N); KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float); X, Y = x - N / 2, y - N / 2
    prof = 0.5 * (1 - np.tanh((np.hypot(X, Y) - R_D) / EDGE))
    base = sim.nonlinear_hat; st = {"Om": 0.0}

    def nl(A):
        Ah = np.fft.fft2(A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        return base(A) + np.fft.fft2(-1j * st["Om"] * prof * (X * Ay - Y * Ax))
    sim.nonlinear_hat = nl
    rng = np.random.default_rng(seed + 100)
    om_max, T = 0.2 * 24 / R_D, 1200.0
    for n in range(int(T / DT)):
        st["Om"] = om_max * min(1.0, sim.t / (0.8 * T))
        sim.step()
        sim.A = sim.A + NOISE * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    st["Om"] = om_max
    for _ in range(int(100 / DT)):            # settle at the final drive, no noise
        sim.step()
    return R_D, sim.A


def ring_landmarks(A, R_D):
    pos, q = cgl.defect_positions(cgl.plaquette_winding(A))
    P = np.c_[pos[:, 1] - N / 2, pos[:, 0] - N / 2]
    r = np.hypot(P[:, 0], P[:, 1])
    m = (q < 0) & (r > R_D - 2) & (r < R_D + 10)
    L = pos[m]
    ang = np.arctan2(L[:, 0] - N / 2, L[:, 1] - N / 2)
    return L[np.argsort(ang)]


def patch(A, p, a, f):
    yy = (np.arange(int(p[0]) - a, int(p[0]) + a + 1, f)) % N
    xx = (np.arange(int(p[1]) - a, int(p[1]) + a + 1, f)) % N
    return A[np.ix_(yy, xx)].ravel()


def similarity(u, v):
    return float(np.abs(np.vdot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def analyse(A, R_D, a, f, tau):
    L = ring_landmarks(A, R_D); n = len(L)
    if n < 3:
        return None
    P = [patch(A, p, a, f) for p in L]
    S = np.array([[similarity(P[i], P[j]) for j in range(n)] for i in range(n)])
    rows = []
    for k in range(1, n):
        first = []
        for start in range(n):
            m, j = 0, start
            while True:
                m += 1; j = (j + k) % n
                if S[start, j] >= tau or m >= n:
                    break
            first.append(m)
        rows.append(dict(k=k, predicted=n // gcd(n, k), recognised_mean=round(float(np.mean(first)), 2),
                         agree=float(np.mean(np.array(first) == n // gcd(n, k)))))
    early = [r for r in rows if r["predicted"] < n]
    return dict(n=n, a=a, f=f, tau=tau,
                agreement=round(float(np.mean([r["agree"] for r in rows])), 3),
                bookkeeping_early_returns=len(early),
                recognised_early=round(float(np.mean([r["recognised_mean"] < n for r in rows])), 3),
                neighbour_similarity=round(float(np.mean([S[i, (i + 1) % n] for i in range(n)])), 3),
                rows=rows)


def main():
    os.makedirs("out/ring", exist_ok=True)
    with Pool(4) as pool:
        rings = pool.map(make_ring, [8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0])
    np.savez_compressed("out/ring/rings.npz", **{f"R{int(R)}": A for R, A in rings})
    res = []
    for R_D, A in rings:
        for a, f in ((10, 1), (10, 3), (5, 1), (5, 3)):
            for tau in (0.99, 0.95, 0.8):
                r = analyse(A, R_D, a, f, tau)
                if r:
                    r["R_D"] = R_D; res.append(r)
    json.dump(res, open("out/ring/ring_arithmetic.json", "w"), indent=1)
    for R_D, A in rings:
        n = len(ring_landmarks(A, R_D))
        print(f"R={R_D:4.0f}: ring of {n} landmarks")
        for r in [x for x in res if x["R_D"] == R_D]:
            print(f"   patch {2 * r['a'] + 1} cells, every {r['f']}, familiarity {r['tau']}: neighbour similarity {r['neighbour_similarity']}, "
                  f"agrees with n/gcd {r['agreement']:.0%}; early recognitions {r['recognised_early']:.0%} of step sizes "
                  f"(bookkeeping: {r['bookkeeping_early_returns']} of {r['n'] - 1})")


if __name__ == "__main__":
    main()
