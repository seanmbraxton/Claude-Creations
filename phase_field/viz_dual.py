"""Figure for the dual-counting regime (counting_dual.py, kappa = 0.2, mu = 0.75, beta = 1.4, D = 0.1).

python viz_dual.py   -> out/counting/dual_regime.png
Needs out/counting/dual_kappa.json and out/counting/residual_kappa0.2.npz (made by the runs);
re-runs the up-ramp to its peak (t = 1000) to get the peak snapshot.
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cgl
import viz
import counting_dual as c
import lift
from lift import unit_vector, solid_angle_density


def peak_field():
    keep = {}
    real = lift.LiftedCGL.step

    def step(self):
        real(self); keep["A"], keep["h"] = self.A, self.h
    lift.LiftedCGL.step = step
    c.SCHED = [(0, 0.0), (1000, 0.2)]
    c.run((0.75, 1.4, 0.1, 7, 0.2))
    lift.LiftedCGL.step = real
    return keep["A"], keep["h"]


def main():
    R = {d["kappa"]: d for d in json.load(open("out/counting/dual_kappa.json"))}
    Ap, hp = peak_field()
    F = np.load("out/counting/residual_kappa0.2.npz"); Ar, hr = F["A"], F["h"]
    N = Ap.shape[0]
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15])

    # 1. remembering and forgetting
    for col, k, title in ((0, 0.0, "plain lift (κ = 0)"), (3, 0.2, "rotation steers escape (κ = 0.2)")):
        ax = fig.add_subplot(gs[0, col:col + 3])
        S = R[k]["series"]; t = np.array(S["t"]); W = np.array(S["Omega"]); n = np.array(S["count"]); q = np.array(S["Q2"])
        up = t <= 1000
        ax.plot(W[up], n[up], color="#1c7ed6", lw=2, label="count in the plane, drive rising")
        ax.plot(W[~up], n[~up], color="#d9480f", lw=2, label="count in the plane, drive falling")
        ax.plot(W[up], np.abs(q[up]), color="#1c7ed6", lw=1, ls=":", label="count one level up (|Q₂|), rising")
        ax.plot(W[~up], np.abs(q[~up]), color="#d9480f", lw=1, ls=":", label="count one level up (|Q₂|), falling")
        ax.set_xlabel("rotation drive Ω"); ax.set_ylabel("count"); ax.grid(alpha=.25)
        ax.set_title(f"{title}: enters at 0.108, held down to ≈0.04, all released", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    # 2. peak snapshot: phase and lift
    ax = fig.add_subplot(gs[1, 0:2])
    viz.draw_field(ax, Ap, cgl.plaquette_winding(Ap), "at the peak: phase (hue), |A| (brightness)")
    t_ = np.linspace(0, 2 * np.pi, 200); ax.plot(N / 2 + 24 * np.cos(t_), N / 2 + 24 * np.sin(t_), "w:", lw=.8)
    ax = fig.add_subplot(gs[1, 2:4])
    hm = np.abs(hp).max()
    im = ax.imshow(hp, origin="lower", cmap="RdBu_r", vmin=-hm, vmax=hm)
    ax.plot(N / 2 + 24 * np.cos(t_), N / 2 + 24 * np.sin(t_), "k:", lw=.8)
    ax.set_title("at the peak: the lift h — inside escaped one way, partners outside the other", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, fraction=.046)
    # 3. the leftover dual pair
    nv, _ = unit_vector(Ar, hr); Om = solid_angle_density(nv)
    W_ = cgl.plaquette_winding(Ar); pos, q = cgl.defect_positions(W_)
    cy, cx = pos.mean(0) if len(pos) else (N / 2, N / 2)
    s = 14
    ys, xs = slice(int(cy) - s, int(cy) + s), slice(int(cx) - s, int(cx) + s)
    ax = fig.add_subplot(gs[1, 4])
    hm = np.abs(hr[ys, xs]).max()
    ax.imshow(hr[ys, xs], origin="lower", cmap="RdBu_r", vmin=-hm, vmax=hm)
    for (py, px), qq in zip(pos, q):
        ax.scatter(px - (cx - s) - .5, py - (cy - s) - .5, s=60, marker="o",
                   facecolors="white" if qq > 0 else "black", edgecolors="k" if qq > 0 else "w")
    ax.set_title("after forgetting: the pair left\n(lift h; ○ turns one way, ● the other)", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[1, 5])
    om = np.abs(Om[ys, xs]).max()
    ax.imshow(Om[ys, xs], origin="lower", cmap="PuOr", vmin=-om, vmax=om)
    ax.set_title(f"its next-level count\nQ₂ = {Om.sum() / (4 * np.pi):+.2f} (plane reads 0)", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("A place that remembers, forgets, and counts in dual pairs — and keeps a protected trace one level up", fontsize=12)
    fig.tight_layout(); fig.savefig("out/counting/dual_regime.png", dpi=125)


if __name__ == "__main__":
    main()
