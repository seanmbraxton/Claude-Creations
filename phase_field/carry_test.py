"""Is branching a carry? (owner + Claude reading: overflow of turning at one level is handed to a
newborn pair, as a digit overflowing carries to a new place.)

Predictions tested (turbulence, N = 128):
 1. relief: the parent core's peak relative rate (crowding) on a loop of radius 2 is high just
    before a nearby birth and lower just after; cores without a nearby birth over the same gap
    change less;
 2. threshold (a 'base'): the parent's crowding just before birth clusters at a characteristic
    level, compared with the crowding of all cores.

Parent = the existing core nearest the birth (1.5..6 cells) at the check 0.5 time units before it;
'after' = the same core (same sign, within 2.5 cells of where it was) 1.0 time unit after the birth.

python carry_test.py [seed]
"""
import json
import os
import sys

import numpy as np

import cgl
from branching_test import loop_rates, N, B, C, DT

BURN, STEPS, CHECK = 1000, 6000, 10            # check every 0.5 time units
R_LOOP, R_MIN, R_MAX, BEFORE, AFTER = 2.0, 1.5, 6.0, 0.5, 1.0


def crowding(A, y, x):
    w = loop_rates(A, y - .5, x - .5, R_LOOP)
    net = w.mean()
    if abs(net) < 0.5:
        return np.nan
    return float((w * np.sign(net) / abs(net)).max())


def main(seed=3):
    sim = cgl.CGL(N=N, b=B, c=C, dt=DT)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(BURN):
        sim.step()
    prev, births, snaps = None, [], []
    for n in range(STEPS):
        sim.step()
        pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
        cur = {+1: pos[q > 0], -1: pos[q < 0]}
        if prev is not None:
            for s in (+1, -1):
                nb, _ = cgl._unmatched(prev[s], cur[s], N, 1.5)
                births += [(sim.t, *cur[s][i]) for i in nb]
        prev = cur
        if n % CHECK == 0:
            snaps.append((sim.t, pos.copy(), q.copy(), np.array([crowding(sim.A, *p) for p in pos])))
    st = np.array([s[0] for s in snaps])

    def snap_at(t):
        j = int(np.searchsorted(st, t)); return snaps[j] if j < len(snaps) else None

    def follow(p0, s0, t):
        S = snap_at(t)
        if S is None:
            return np.nan
        _, pos, q, cr = S
        m = q == s0
        if not m.any():
            return np.nan
        d = cgl._pdist(p0[None], pos[m], N)[0]
        k = int(np.argmin(d))
        return cr[m][k] if d[k] < 2.5 else np.nan

    par_b, par_a = [], []
    seen = set()
    for tb, by, bx in births:
        S = snap_at(tb - BEFORE)
        if S is None or S[0] > tb:
            continue
        t0, pos, q, cr = S
        if not len(pos):
            continue
        d = cgl._pdist(np.array([[by, bx]]), pos, N)[0]
        k = int(np.argmin(d))
        if not (R_MIN <= d[k] <= R_MAX) or (round(t0, 2), k) in seen:
            continue
        seen.add((round(t0, 2), k))
        par_b.append(cr[k]); par_a.append(follow(pos[k], q[k], tb + AFTER))
    # control: cores with no birth within R_MAX in (t0, t0 + BEFORE + AFTER + 0.5), same time gap
    ctl_b, ctl_a, allc = [], [], []
    bt = np.array(births)
    for t0, pos, q, cr in snaps[::4]:
        allc += [c for c in cr if np.isfinite(c)]
        sel = bt[(bt[:, 0] > t0) & (bt[:, 0] <= t0 + BEFORE + AFTER + .5)] if len(bt) else bt
        for k, p in enumerate(pos):
            if len(sel):
                d = cgl._pdist(p[None], sel[:, 1:], N)[0]
                if (d <= R_MAX).any():
                    continue
            ctl_b.append(cr[k]); ctl_a.append(follow(p, q[k], t0 + BEFORE + AFTER))
    par_b, par_a, ctl_b, ctl_a = map(np.array, (par_b, par_a, ctl_b, ctl_a))
    mp, mc = np.isfinite(par_b) & np.isfinite(par_a), np.isfinite(ctl_b) & np.isfinite(ctl_a)
    q_ = lambda x: [round(float(v), 3) for v in np.quantile(x, [.1, .25, .5, .75, .9])]
    allc = np.array(allc)
    res = dict(seed=seed, loop_radius=R_LOOP,
               parents=int(mp.sum()), controls=int(mc.sum()),
               parent_crowding_before_quantiles=q_(par_b[mp]), parent_crowding_after_quantiles=q_(par_a[mp]),
               parent_median_change=round(float(np.median(par_a[mp] - par_b[mp])), 3),
               parent_frac_dropped=round(float((par_a[mp] < par_b[mp]).mean()), 3),
               control_crowding_before_quantiles=q_(ctl_b[mc]), control_crowding_after_quantiles=q_(ctl_a[mc]),
               control_median_change=round(float(np.median(ctl_a[mc] - ctl_b[mc])), 3),
               control_frac_dropped=round(float((ctl_a[mc] < ctl_b[mc]).mean()), 3),
               all_cores_crowding_quantiles=q_(allc),
               parent_before_iqr_over_all_iqr=round(float(np.subtract(*np.quantile(par_b[mp], [.75, .25])) /
                                                          np.subtract(*np.quantile(allc, [.75, .25]))), 3))
    os.makedirs("out/branching", exist_ok=True)
    json.dump(res, open(f"out/branching/carry_seed{seed}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=1))
