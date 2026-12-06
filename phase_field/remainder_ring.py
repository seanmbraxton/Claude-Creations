"""Division in the medium: share n same-turning voids among k places on a ring. Where does the
remainder go?

Field: calm Ginzburg-Landau (b = c = 0) on a periodic box, with pinning wells: a term -V(x) A in
the growth rate makes the amplitude low inside each well, so a void prefers to sit there.
  inner ring: k wells at radius R_IN (the places);
  outer ring: n strong wells at radius R_OUT holding the n opposite voids (the box forces total
              winding 0, so the opposite turning must sit somewhere; it is kept far away).
Start: n same-turning voids at RANDOM positions in the annulus between 12 and 32 cells (nothing is
placed on a well by us), the n opposite voids on the outer wells. Let it settle (T = 400).

Then each inner void is assigned to its nearest well (or counted as 'between' if more than
DIST_BETWEEN from every well). Quotient q = n // k, remainder r = n - q k. Places holding more than
q are the remainder places. Questions:
  - do the places fill as q or q+1 (division with remainder)?
  - are the remainder places spread as evenly as possible: gaps between them only floor(k/r) and
    ceil(k/r)? (the pattern Euclid's algorithm on k and r produces)
  - compare: how often a RANDOM choice of r places out of k would be that even.

python remainder_ring.py [well_width wall_strength]   -> out/remainder/results_w*_u*.json

First run (well width 3, no wall): only 3-7 of 7-13 voids stayed; same-turning voids pushed the
extras out to the far ring where pairs cancelled. With no wall, this medium ejects its remainder.
"""
import json
import os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

import cgl

N, DT, T_END = 128, 0.05, 400.0
R_IN, R_OUT, W_IN, W_OUT, V_IN, V_OUT, DIST_BETWEEN = 22.0, 54.0, 3.0, 3.0, 2.0, 4.0, 6.0
U_WALL, WALL = 0.0, (34.0, 42.0)      # confining band: extra growth rate there pushes voids back


def gaps(sites, k):
    s = sorted(sites)
    return sorted(((s[(i + 1) % len(s)] - s[i]) % k) or k for i in range(len(s)))


def maximally_even(sites, k):
    r = len(sites)
    if r in (0, k):
        return True
    g = set(gaps(sites, k))
    return g <= {k // r, -(-k // r)}


def run(args):
    k, n, seed = args[:3]
    global W_IN, U_WALL
    if len(args) > 3:
        W_IN, U_WALL = args[3], args[4]
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    X, Y = x - N / 2, y - N / 2
    a_in = 2 * np.pi * np.arange(k) / k
    a_out = 2 * np.pi * (np.arange(n) + .5) / n
    sites_in = np.c_[R_IN * np.cos(a_in), R_IN * np.sin(a_in)]
    sites_out = np.c_[R_OUT * np.cos(a_out), R_OUT * np.sin(a_out)]
    V = np.zeros((N, N))
    for sx, sy in sites_in:
        V += V_IN * np.exp(-((X - sx) ** 2 + (Y - sy) ** 2) / W_IN ** 2)
    for sx, sy in sites_out:
        V += V_OUT * np.exp(-((X - sx) ** 2 + (Y - sy) ** 2) / W_OUT ** 2)
    rr0 = np.hypot(X, Y)
    V -= U_WALL * 0.25 * (1 + np.tanh(rr0 - WALL[0])) * (1 - np.tanh(rr0 - WALL[1]))   # negative V = stiffer medium
    # n same-turning voids at random in the annulus 12..32, opposite voids on the outer wells
    rr = rng.uniform(12, 32, n); aa = rng.uniform(0, 2 * np.pi, n)
    vin = np.c_[rr * np.cos(aa), rr * np.sin(aa)]
    th = np.zeros((N, N))
    for vx, vy in vin:
        th += np.arctan2(Y - vy, X - vx)
    for vx, vy in sites_out:
        th -= np.arctan2(Y - vy, X - vx)
    A = np.exp(1j * th) * (1 + 0j)
    sim = cgl.CGL(N=N, b=0.0, c=0.0, dt=DT)
    sim.set_field(A + 1e-3 * cgl.init_noise(N, 1.0, seed))
    base = sim.nonlinear_hat
    sim.nonlinear_hat = lambda F: base(F) + np.fft.fft2(-V * F)
    for _ in range(int(T_END / DT)):
        sim.step()
    pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
    P = np.c_[pos[:, 1] - N / 2, pos[:, 0] - N / 2]
    rad = np.hypot(P[:, 0], P[:, 1])
    inner = P[(rad < (R_IN + R_OUT) / 2)]
    qi = q[(rad < (R_IN + R_OUT) / 2)]
    occ = np.zeros(k, int); between = 0
    for p, s in zip(inner, qi):
        d = np.hypot(sites_in[:, 0] - p[0], sites_in[:, 1] - p[1])
        j = int(np.argmin(d))
        if d[j] > DIST_BETWEEN:
            between += int(s)
        else:
            occ[j] += int(s)
    qq, r = divmod(n, k)
    rem_sites = [i for i in range(k) if occ[i] > qq]
    clean = (between == 0) and set(occ.tolist()) <= {qq, qq + 1} and len(rem_sites) == r
    even = maximally_even(rem_sites, k) if clean else None
    # how often a random choice of r places out of k is maximally even
    combos = list(combinations(range(k), r)) if r else [()]
    p_even = float(np.mean([maximally_even(list(c), k) for c in combos]))
    between_pos = [p.tolist() for p in inner if np.hypot(sites_in[:, 0] - p[0], sites_in[:, 1] - p[1]).min() > DIST_BETWEEN]
    return dict(k=k, n=n, seed=seed, q=qq, r=r, occupancy=occ.tolist(), between=between,
                inner_positions=inner.tolist(), between_positions=between_pos, sites=sites_in.tolist(),
                between_radii=[round(float(np.hypot(*b)), 1) for b in between_pos],
                inner_net=int(qi.sum()), clean_division=bool(clean), remainder_sites=rem_sites,
                gaps=gaps(rem_sites, k) if rem_sites else [], maximally_even=even,
                chance_random_is_even=round(p_even, 3))


CASES = [(5, 7), (5, 8), (7, 9), (7, 10), (7, 11), (7, 12), (8, 11), (8, 13), (9, 13), (9, 11)]


def main():
    os.makedirs("out/remainder", exist_ok=True)
    import sys
    w_in, u_wall = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (W_IN, U_WALL)
    jobs = [(k, n, s, w_in, u_wall) for k, n in CASES for s in (1, 2)]
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    json.dump(res, open(f"out/remainder/results_w{w_in}_u{u_wall}.json", "w"), indent=1)
    for d in res:
        print(f"n={d['n']:2d} / k={d['k']}: q={d['q']} r={d['r']}  occupancy {d['occupancy']}  between {d['between']}  "
              f"net inside {d['inner_net']}  clean {d['clean_division']}  remainder at {d['remainder_sites']} gaps {d['gaps']}  "
              f"even {d['maximally_even']} (random would be even {d['chance_random_is_even']:.0%})")


if __name__ == "__main__":
    main()
