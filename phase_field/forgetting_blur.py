"""Forgetting as the blur: the carried memory of the start loses detail as the walker travels.

Rings made by the medium (out/ring/rings.npz from ring_arithmetic.py). A walker steps k landmarks at
a time carrying an image of the start (field patch, 21 cells). After m steps the memory has been
smoothed by a Gaussian of width sigma = rate * m cells (fine detail fades first). The walker can only
compare at the resolution its memory still has, so at step m it smooths the landmark it reaches by the
same amount and recognises a return when the normalised |inner product| >= 0.95. Nothing else.

Per ring and forgetting rate: are first recognised returns record-closeness steps (Euclid's steps),
which rung of that ladder is reached (1 = coarsest), and how far from the true start (ring distance)?

python forgetting_blur.py   -> out/ring/forgetting.json, forgetting.png
"""
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

from ring_arithmetic import ring_landmarks
from blur_euclid import record_steps

N, HALF, TAU = 128, 10, 0.95
RATES = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0]


def patch2d(A, p):
    yy = (np.arange(int(p[0]) - HALF, int(p[0]) + HALF + 1)) % N
    xx = (np.arange(int(p[1]) - HALF, int(p[1]) + HALF + 1)) % N
    return A[np.ix_(yy, xx)]


def smooth(P, s):
    if s <= 0:
        return P
    return gaussian_filter(P.real, s, mode="nearest") + 1j * gaussian_filter(P.imag, s, mode="nearest")


def sim(u, v):
    return float(np.abs(np.vdot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def main():
    rings = np.load("out/ring/rings.npz")
    out = []
    for key in sorted(rings.files, key=lambda s: float(s[1:])):
        A = rings[key]; R_D = float(key[1:])
        L = ring_landmarks(A, R_D); n = len(L)
        if n < 5:
            continue
        P = [patch2d(A, p) for p in L]
        cache = {}

        def S(i, j, s):
            key2 = (min(i, j), max(i, j), round(s, 4))
            if key2 not in cache:
                cache[key2] = sim(smooth(P[i], s), smooth(P[j], s))
            return cache[key2]
        for rate in RATES:
            ranks, dists, is_rec, steps = [], [], [], []
            for k in range(1, n):
                rec = record_steps(n, k)
                for start in range(n):
                    m, j = 0, start
                    while True:
                        m += 1; j = (j + k) % n
                        if S(start, j, rate * m) >= TAU or m >= n:
                            break
                    r = (m * k) % n; d = min(r, n - r)
                    steps.append(m); dists.append(d); is_rec.append(m in rec)
                    ranks.append(rec.index(m) + 1 if m in rec else np.nan)
            out.append(dict(ring=n, rate=rate, mean_step=round(float(np.mean(steps)), 2),
                            mean_distance=round(float(np.mean(dists)), 3), true_return=round(float(np.mean(np.array(dists) == 0)), 3),
                            record_steps=round(float(np.mean(is_rec)), 3), mean_rung=round(float(np.nanmean(ranks)), 2)))
            o = out[-1]
            print(f"ring {n:2d}  forgetting rate {rate:<4}: recognised at step {o['mean_step']:5.2f}, {o['mean_distance']:.2f} landmarks from the start "
                  f"(true return {o['true_return']:.0%}); record steps {o['record_steps']:.0%}, mean rung {o['mean_rung']}")
    os.makedirs("out/ring", exist_ok=True)
    json.dump(out, open("out/ring/forgetting.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for n in sorted(set(o["ring"] for o in out)):
        rows = [o for o in out if o["ring"] == n]
        x = [o["rate"] for o in rows]
        axs[0].plot(x, [o["mean_rung"] for o in rows], "o-", label=f"ring of {n}")
        axs[1].plot(x, [o["mean_distance"] for o in rows], "o-")
        axs[2].plot(x, [o["record_steps"] for o in rows], "o-")
    axs[0].set_ylabel("rung of the record ladder reached"); axs[1].set_ylabel("landmarks from the true start when 'home' is recognised")
    axs[2].set_ylabel("share of recognitions at record-closeness steps")
    for a in axs:
        a.set_xlabel("forgetting rate (memory blur per step, cells)"); a.grid(alpha=.25)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Forgetting as the blur: how fast memory fades decides which return it recognises")
    fig.tight_layout(); fig.savefig("out/ring/forgetting.png", dpi=120)


if __name__ == "__main__":
    main()
