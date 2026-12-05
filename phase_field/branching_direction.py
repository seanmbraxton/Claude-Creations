"""Do new branches appear on the side of a core where its phase rate stalls or reverses?

For each core, every 1 time unit (turbulence, N = 128): on a loop of radius 2 cells, find the angle
where the local rate d(phase)/d(angle), taken relative to the net turn, is lowest (the stall or
reversal point), and the angle where it is highest (control). Births within 1.5..6 cells over the
next 3 time units are located by their angle around the core.

If branches come out of the stall, the angle between birth and stall clusters near 0. Reported:
- fraction of births within +/-45 deg of the stall angle (uniform would be 25%);
- the same for the fastest point (control) and for the direction of the nearest other core;
- the stall test again, using only cores whose stall points more than 90 deg away from their
  nearest neighbour (so the result is not just "births happen between cores").

python branching_direction.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import loop_rates, N, B, C, DT

BURN, STEPS, CHECK, HORIZON, R_MIN, R_MAX, R_LOOP = 1000, 6000, 20, 3.0, 1.5, 6.0, 2.0
M = 96


def ang(dy, dx):
    return np.arctan2(dy, dx)


def wrapd(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    prev, births, snaps = None, [], []
    tl = np.linspace(0, 2 * np.pi, M, endpoint=False)
    for n in range(STEPS):
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}
        if prev is not None:
            for s in (+1, -1):
                nb, _ = cgl._unmatched(prev[s], cur[s], N, 1.5)
                births += [(sim.t, *cur[s][i]) for i in nb]
        prev = cur
        if n % CHECK == 0 and len(pos) > 1:
            D = cgl._pdist(pos, pos, N); np.fill_diagonal(D, np.inf)
            rows = []
            for k, p in enumerate(pos):
                w = loop_rates(sim.A, p[0] - .5, p[1] - .5, R_LOOP, M)
                net = w.mean()
                if abs(net) < 0.5:
                    continue
                rel = w * np.sign(net) / abs(net)
                # loop_rates samples at angle t with dy = r sin t, dx = r cos t; rate i sits between i and i+1
                th = tl + np.pi / M
                j = int(np.argmin(D[k])); o = pos[j]
                dy, dx = o[0] - p[0], o[1] - p[1]
                dy, dx = (dy + N / 2) % N - N / 2, (dx + N / 2) % N - N / 2
                rows.append((p[0], p[1], th[np.argmin(rel)], th[np.argmax(rel)], ang(dy, dx), rel.min()))
            snaps.append((sim.t, rows))
    births = np.array(births)
    T_end = sim.t
    d_stall, d_fast, d_nb, d_stall_away = [], [], [], []
    for t, rows in snaps:
        if t + HORIZON > T_end:
            break
        sel = births[(births[:, 0] > t) & (births[:, 0] <= t + HORIZON)]
        if not len(sel):
            continue
        for y, x, a_s, a_f, a_n, mn in rows:
            dy = (sel[:, 1] - y + N / 2) % N - N / 2; dx = (sel[:, 2] - x + N / 2) % N - N / 2
            r = np.hypot(dy, dx); m = (r >= R_MIN) & (r <= R_MAX)
            for a_b in ang(dy[m], dx[m]):
                d_stall.append(wrapd(a_b - a_s)); d_fast.append(wrapd(a_b - a_f)); d_nb.append(wrapd(a_b - a_n))
                if abs(wrapd(a_s - a_n)) > np.pi / 2:
                    d_stall_away.append(wrapd(a_b - a_s))

    def stats(d):
        d = np.array(d)
        if not len(d):
            return None
        R = abs(np.exp(1j * d).mean())
        return dict(n=int(len(d)), within_45deg=round(float((np.abs(d) <= np.pi / 4).mean()), 4),
                    mean_angle_deg=round(float(np.degrees(np.angle(np.exp(1j * d).mean()))), 1),
                    concentration=round(float(R), 4), p_uniform=float(np.exp(-len(d) * R * R)))
    res = dict(seed=seed, horizon=HORIZON, birth_radius=[R_MIN, R_MAX], loop_radius=R_LOOP,
               toward_stall=stats(d_stall), toward_fastest=stats(d_fast), toward_nearest_core=stats(d_nb),
               toward_stall_when_stall_points_away_from_neighbour=stats(d_stall_away),
               hist_stall=np.histogram(d_stall, bins=12, range=(-np.pi, np.pi))[0].tolist())
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/direction_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    print(json.dumps({k: v for k, v in r.items() if k != "hist_stall"}, indent=1))
