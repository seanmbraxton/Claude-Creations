"""Partial landmarks: rings whose landmarks are alike in the plane but come in two kinds out of it.

Owner: explore partial landmarks, like 50/50 landmarks.

The counting place in the LIFTED calm field (lift.py; mu = 0.75, beta = 1.4, D = 0.1; noise 0.02 in A
and h; no handedness coupling) leaves a ring of voids around its edge; each escapes into the extra
dimension up or down (sign of h), chosen by the medium. Place radii 12..32.

A walker steps k landmarks at a time, carrying the start. Recognition at partial distinction: the
in-plane view is coarse (patch 11 cells, familiarity 0.8, where neighbours look alike) and the walker
also compares the escape side: recognised = in-plane similar AND same escape side.
Reported per ring:
  - the up/down pattern around the ring and its lag-1 correlation (-1 alternating, +1 runs, 0 random);
  - mean first recognised return per step size, against the full arithmetic n/gcd(n, k) and against
    the pattern alone (first step landing on the same side);
  - partial arithmetic: step sizes whose recognised return is a proper divisor of n.

python partial_landmarks.py   -> out/ring/partial.json
"""
import json
import os
from math import gcd
from multiprocessing import Pool

import numpy as np

import cgl
from lift import LiftedCGL
from ring_arithmetic import ring_landmarks, patch, similarity

N, DT, EDGE, NOISE = 128, 0.05, 3.0, 0.02


def make_lifted_ring(R_D, seed=7):
    sim = LiftedCGL(N, b=0.0, c=0.0, mu=0.75, beta=1.4, D=0.1, dt=DT)
    rng = np.random.default_rng(seed)
    sim.set_fields(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, seed), 1e-2 * rng.standard_normal((N, N)))
    k = 2 * np.pi * np.fft.fftfreq(N); KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float); X, Y = x - N / 2, y - N / 2
    prof = 0.5 * (1 - np.tanh((np.hypot(X, Y) - R_D) / EDGE))
    base = sim._nl; st = {"Om": 0.0}

    def nl():
        NA, Nh = base()
        Ah = np.fft.fft2(sim.A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        return NA + np.fft.fft2(-1j * st["Om"] * prof * (X * Ay - Y * Ax)), Nh
    sim._nl = nl
    om_max, T = 0.2 * 24 / R_D, 1200.0
    for n in range(int(T / DT)):
        st["Om"] = om_max * min(1.0, sim.t / (0.8 * T))
        sim.step()
        sim.A = sim.A + NOISE * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        sim.h = sim.h + NOISE * np.sqrt(DT) * rng.standard_normal((N, N))
    for _ in range(int(100 / DT)):
        sim.step()
    return R_D, sim.A, sim.h


def analyse(R_D, A, H, a=5, f=1, tau=0.8):
    L = ring_landmarks(A, R_D); n = len(L)
    if n < 3:
        return None
    sides = np.array([np.sign(H[int(p[0]) % N, int(p[1]) % N]) or 1.0 for p in L])
    P = [patch(A, p, a, f) for p in L]
    S = np.array([[similarity(P[i], P[j]) for j in range(n)] for i in range(n)])
    lag1 = float(np.mean(sides * np.roll(sides, -1)))
    rows = []
    for k in range(1, n):
        got, pat = [], []
        for start in range(n):
            m, j = 0, start
            while True:
                m += 1; j = (j + k) % n
                if (S[start, j] >= tau and sides[j] == sides[start]) or m >= n:
                    break
            got.append(m)
            m2, j2 = 0, start
            while True:
                m2 += 1; j2 = (j2 + k) % n
                if sides[j2] == sides[start] or m2 >= n:
                    break
            pat.append(m2)
        full = n // gcd(n, k)
        rows.append(dict(k=k, full=full, recognised=round(float(np.mean(got)), 2), pattern_only=round(float(np.mean(pat)), 2),
                         recognised_values=sorted(set(got))))
    divisors = [d for d in range(2, n) if n % d == 0]
    partial = [r["k"] for r in rows if len(r["recognised_values"]) == 1 and r["recognised_values"][0] in divisors and r["recognised_values"][0] != r["full"]]
    return dict(R_D=R_D, n=n, sides="".join("+" if s > 0 else "-" for s in sides), up_fraction=round(float((sides > 0).mean()), 2),
                lag1_side_correlation=round(lag1, 2),
                match_full=round(float(np.mean([r["recognised"] == r["full"] for r in rows])), 2),
                match_pattern=round(float(np.mean([abs(r["recognised"] - r["pattern_only"]) < 1e-9 for r in rows])), 2),
                mean_recognised=round(float(np.mean([r["recognised"] for r in rows])), 2),
                partial_arithmetic_steps=partial, rows=rows)


def main():
    os.makedirs("out/ring", exist_ok=True)
    with Pool(4) as pool:
        rings = pool.map(make_lifted_ring, [12.0, 16.0, 20.0, 24.0, 28.0, 32.0])
    res = [r for r in (analyse(R, A, H) for R, A, H in rings) if r]
    json.dump(res, open("out/ring/partial.json", "w"), indent=1)
    np.savez_compressed("out/ring/partial_rings.npz", **{f"R{int(R)}_A": A for R, A, H in rings}, **{f"R{int(R)}_h": H for R, A, H in rings})
    for r in res:
        print(f"R={r['R_D']:.0f}: ring of {r['n']}  sides {r['sides']}  up {r['up_fraction']}  lag-1 correlation {r['lag1_side_correlation']}")
        print(f"     recognised returns match full arithmetic for {r['match_full']:.0%} of step sizes, match the up/down pattern for {r['match_pattern']:.0%}; "
              f"mean return {r['mean_recognised']}; partial arithmetic (return at a proper divisor of n, not the full one) for k = {r['partial_arithmetic_steps']}")
        print("     per k (full -> recognised):", [(x['k'], x['full'], x['recognised_values']) for x in r['rows']])


if __name__ == "__main__":
    main()
