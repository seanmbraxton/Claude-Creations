"""Do turbulent cores whose surrounding phase rate leaves the window go on to branch?

Owner's claim: where the local rate d(phase)/d(angle about the axis) stalls or reverses on a
loop around a core (the condition 0 < |rate| < infinity fails), secondary branches follow.

Test (single turbulent run, N = 128, b = 2, c = -1):
- every `check` steps, for each core, read the phase on loops of radius 1 and 2 cells (bilinear
  sampling) and score it: the smallest local rate relative to the net turn (1 = even, 0 = stalls,
  < 0 = runs backward); a strict pass/fail split was tried first and >99% of turbulent cores failed;
- track every step; record pair births (new +/- defects) and where they appear;
- for each classified core, count births within `R_near` cells during the next `horizon` time units;
- within each nearest-neighbour range (crowding control), compare births near the most-stalled
  quarter of cores with births near the steadiest quarter;
- second generation: do cores born near stalled parents stall more themselves?

python branching_test.py   -> out/branching/summary.json
"""
import json
import os

import numpy as np

import cgl

N, B, C, DT = 128, 2.0, -1.0, 0.05
BURN, STEPS, CHECK = 1000, 6000, 20          # t = 50 .. 350, classify every 1.0 time unit
HORIZON, R_NEAR, RATIO_BAD = 5.0, 6.0, 5.0


def loop_rates(A, y, x, r, M=96):
    t = np.linspace(0, 2 * np.pi, M, endpoint=False)
    yy, xx = (y + r * np.sin(t)) % N, (x + r * np.cos(t)) % N
    y0, x0 = np.floor(yy).astype(int) % N, np.floor(xx).astype(int) % N
    fy, fx = yy - np.floor(yy), xx - np.floor(xx)
    y1, x1 = (y0 + 1) % N, (x0 + 1) % N
    a = (A[y0, x0] * (1 - fy) * (1 - fx) + A[y0, x1] * (1 - fy) * fx + A[y1, x0] * fy * (1 - fx) + A[y1, x1] * fy * fx)
    w = cgl.wrap(np.diff(np.r_[np.angle(a), np.angle(a[0])])) * M / (2 * np.pi)
    return w


def classify(A, y, x):
    """Graded score: the smallest local rate on the loop, relative to the loop's net turn, worst of
    radii 1 and 2 cells. 1 = perfectly even; near 0 = about to stall; below 0 = phase runs backward."""
    worst = np.inf
    for r in (1.0, 2.0):
        w = loop_rates(A, y, x, r)
        net = w.mean()
        if abs(net) < 0.5:                 # the loop no longer reads the core's own turn
            return -1.0
        worst = min(worst, (w * np.sign(net)).min() / abs(net))
    return float(np.clip(worst, -1.0, 1.0))


def main():
    os.makedirs("out/branching", exist_ok=True)
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, 3))
    for _ in range(BURN):
        sim.step()
    prev = None
    births = []                              # (t, y, x)
    snaps = []                               # (t, [(y, x, cls, nn_dist)])
    for n in range(STEPS):
        sim.step()
        W = cgl.plaquette_winding(sim.A)
        pos, q = cgl.defect_positions(W)
        cur = {+1: pos[q > 0], -1: pos[q < 0]}
        if prev is not None:
            for s in (+1, -1):
                nb, _ = cgl._unmatched(prev[s], cur[s], N, 1.5)
                for i in nb:
                    births.append((sim.t, *cur[s][i]))
        prev = cur
        if n % CHECK == 0 and len(pos) > 1:
            D = cgl._pdist(pos, pos, N); np.fill_diagonal(D, np.inf)
            snaps.append((sim.t, [(p[0], p[1], classify(sim.A, p[0] - .5, p[1] - .5), D[k].min())
                                  for k, p in enumerate(pos)]))
    births = np.array(births)
    T_end = sim.t

    # births near each classified core in the next HORIZON time units
    rec = []                                 # (cls, nn, n_births)
    for t, cores in snaps:
        if t + HORIZON > T_end:
            break
        sel = births[(births[:, 0] > t) & (births[:, 0] <= t + HORIZON)]
        for y, x, cls, nn in cores:
            if len(sel):
                dy = np.abs(sel[:, 1] - y); dx = np.abs(sel[:, 2] - x)
                d = np.hypot(np.minimum(dy, N - dy), np.minimum(dx, N - dx))
                k = int((d < R_NEAR).sum())
            else:
                k = 0
            rec.append((cls, nn, k))
    sc = np.array([r[0] for r in rec]); nn = np.array([r[1] for r in rec]); kb = np.array([r[2] for r in rec])
    bins = [0, 4, 6, 8, 11, 1e9]
    strat = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (nn >= lo) & (nn < hi)
        if m.sum() < 40:
            continue
        q1, q3 = np.quantile(sc[m], [.25, .75])
        lo_m, hi_m = m & (sc <= q1), m & (sc >= q3)
        strat.append(dict(nn_range=[lo, hi if hi < 1e8 else None], n=int(m.sum()),
                          score_quartiles=[round(float(q1), 3), round(float(q3), 3)],
                          births_near_most_stalled_quarter=round(float(kb[lo_m].mean()), 4),
                          births_near_steadiest_quarter=round(float(kb[hi_m].mean()), 4),
                          ratio=round(float(kb[lo_m].mean() / max(kb[hi_m].mean(), 1e-9)), 2)))
    # second generation: cores found where births happened near a parent; compare parents' scores
    gen2 = {"stalled": [], "steady": []}
    snap_t = np.array([s_[0] for s_ in snaps]); allsc = sc
    q1g, q3g = np.quantile(allsc, [.25, .75])
    for t, cores in snaps:
        if t + HORIZON + 2 > T_end:
            break
        sel = births[(births[:, 0] > t) & (births[:, 0] <= t + HORIZON)]
        j = int(np.searchsorted(snap_t, t + HORIZON + 2))
        if j >= len(snaps) or not len(sel):
            continue
        later = snaps[j][1]
        for y, x, c, _ in cores:
            grp = "stalled" if c <= q1g else ("steady" if c >= q3g else None)
            if grp is None:
                continue
            dy = np.abs(sel[:, 1] - y); dx = np.abs(sel[:, 2] - x)
            near = sel[np.hypot(np.minimum(dy, N - dy), np.minimum(dx, N - dx)) < R_NEAR]
            for _, by, bx in near:
                for ly, lx, lc, _ in later:
                    ddy = abs(ly - by); ddx = abs(lx - bx)
                    if np.hypot(min(ddy, N - ddy), min(ddx, N - ddx)) < 2.0:
                        gen2[grp].append(lc); break
    res = dict(N=N, b=B, c=C, t_range=[BURN * DT, T_end], horizon=HORIZON, R_near=R_NEAR,
               n_births=int(len(births)), n_classified=int(len(rec)),
               score_median=float(np.median(sc)), frac_reversing=float((sc < 0).mean()),
               stratified_by_nearest_neighbour=strat,
               second_generation={k: dict(children=len(v), children_median_score=float(np.median(v)) if v else None,
                                          children_in_most_stalled_quarter=float(np.mean(np.array(v) <= q1g)) if v else None)
                                  for k, v in gen2.items()})
    json.dump(res, open("out/branching/summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
