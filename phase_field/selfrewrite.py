"""Tier 2 (exploratory): the rule coefficient c becomes a slow field rewritten by the
field's own history.

    dA/dt   = A + (1+ib) lap A - (1 + i c(x,y,t)) |A|^2 A
    tau dc/dt = -( c - g(I) ),   I = local, time-averaged |A|^2

I: exponential moving average of |A|^2 (time constant tau_I), Gaussian-smoothed in
space (width sigma cells). g maps I to [c_lo, c_hi] by a sigmoid:
    feedback=pos : bright/ordered regions -> calm c (c_hi), dark/defect regions -> turbulent c
                   (a turbulent patch stays turbulent; an ordered one stays ordered)
    feedback=neg : the reverse (order begets turbulence and vice versa)

Measured each `every` steps
  N(t), mean/std of c, mean |dc/dt| (the rewrite rate), mean |c-g| (equilibration),
  turning angle  1 - Re<A',A>/(|A'||A|)   (as in the brief; includes the trivial
                                           global phase rotation of CGL)
  gauge-free turning  1 - |<A',A>|/(|A'||A|) (global phase removed).
At the end: defect density vs c and vs |c-g| on 16x16 blocks.

python selfrewrite.py --feedback pos --steps 10000 --out out/t2_pos
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cgl
import viz


def gauss_smoother(N, sigma):
    k = 2 * np.pi * np.fft.fftfreq(N)
    KX, KY = np.meshgrid(k, k)
    G = np.exp(-0.5 * sigma**2 * (KX**2 + KY**2))
    return lambda F: np.fft.ifft2(np.fft.fft2(F) * G).real


def make_g(c_lo, c_hi, I0, w, feedback):
    s = 1.0 if feedback == "pos" else -1.0
    return lambda I: c_lo + (c_hi - c_lo) / (1.0 + np.exp(-s * (I - I0) / w))


def turning(A1, A0):
    ip = np.vdot(A0, A1)       # <A1, A0> up to conjugation
    nrm = np.linalg.norm(A0) * np.linalg.norm(A1)
    return 1.0 - ip.real / nrm, 1.0 - abs(ip) / nrm


def block_stats(W, c, gI, B=16):
    N = W.shape[0]; n = N // B
    dens = (np.abs(W).reshape(n, B, n, B).sum((1, 3)) / B**2).ravel()
    cb = c.reshape(n, B, n, B).mean((1, 3)).ravel()
    resid = np.abs(c - gI).reshape(n, B, n, B).mean((1, 3)).ravel()
    return dens, cb, resid


def run(a):
    os.makedirs(a.out, exist_ok=True)
    N = a.N
    sim = cgl.CGL(N=N, b=a.b, c=a.c0, dt=a.dt)
    sim.set_field(cgl.init_noise(N, 1e-2, a.seed))
    c = np.full((N, N), a.c0) + a.c_noise * np.random.default_rng(a.seed + 1).standard_normal((N, N))
    sim.c = c
    smooth = gauss_smoother(N, a.sigma)
    g = make_g(a.c_lo, a.c_hi, a.I0, a.w, a.feedback)
    I = np.abs(sim.A) ** 2
    ts = {k: [] for k in ("t", "N", "c_mean", "c_std", "rate", "resid", "turn", "turn_gf")}
    snaps = []
    for n in range(1, a.steps + 1):
        A0 = sim.A
        sim.step()
        I += (a.dt / a.tau_I) * (np.abs(sim.A) ** 2 - I)
        if sim.t < a.couple_from:       # let the amplitude saturate before rewriting the rule
            continue
        gI = g(smooth(I))
        dc = (a.dt / a.tau) * (gI - sim.c)
        sim.c = sim.c + dc
        if n % a.every == 0:
            W = cgl.plaquette_winding(sim.A)
            tr, trg = turning(sim.A, A0)
            ts["t"].append(sim.t); ts["N"].append(int(np.count_nonzero(W)))
            ts["c_mean"].append(float(sim.c.mean())); ts["c_std"].append(float(sim.c.std()))
            ts["rate"].append(float(np.abs(dc).mean() / a.dt))
            ts["resid"].append(float(np.abs(sim.c - gI).mean()))
            ts["turn"].append(float(tr)); ts["turn_gf"].append(float(trg))
        if n % (a.steps // 4) == 0:
            snaps.append((sim.t, sim.A.copy(), sim.c.copy()))
            print(f"  t={sim.t:7.1f}  N={ts['N'][-1]:5d}  <c>={ts['c_mean'][-1]:+.3f}  "
                  f"std c={ts['c_std'][-1]:.3f}  |c-g|={ts['resid'][-1]:.4f}", flush=True)

    W = cgl.plaquette_winding(sim.A)
    gI = g(smooth(I))
    dens, cb, resid = block_stats(W, sim.c, gI)
    T = {k: np.array(v) for k, v in ts.items()}
    late = T["t"] > T["t"][-1] / 2
    res = dict(
        params=vars(a),
        final_N=int(np.count_nonzero(W)), total_charge=int(W.sum()),
        c_range=[float(sim.c.min()), float(sim.c.max())],
        corr_defect_density_vs_c=float(np.corrcoef(dens, cb)[0, 1]) if cb.std() > 1e-9 else None,
        corr_defect_density_vs_resid=float(np.corrcoef(dens, resid)[0, 1]) if resid.std() > 1e-12 else None,
        corr_turn_vs_rate_late=float(np.corrcoef(T["turn"][late], T["rate"][late])[0, 1]),
        corr_turn_gf_vs_rate_late=float(np.corrcoef(T["turn_gf"][late], T["rate"][late])[0, 1]),
        corr_turn_gf_vs_N_late=float(np.corrcoef(T["turn_gf"][late], T["N"][late])[0, 1]),
        mean_turn_late=float(T["turn"][late].mean()), mean_turn_gf_late=float(T["turn_gf"][late].mean()),
    )
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=float)
    np.savez_compressed(os.path.join(a.out, "timeseries.npz"), **T)

    # figure: snapshots of field and c, then time series
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, len(snaps))
    for j, (t, A, cc) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, j]); viz.draw_field(ax, A, cgl.plaquette_winding(A), f"A, t={t:.0f}")
        ax = fig.add_subplot(gs[1, j])
        im = ax.imshow(cc, origin="lower", cmap="coolwarm_r", vmin=a.c_lo, vmax=a.c_hi)
        ax.set_title(f"c(x,y), t={t:.0f}  (1+bc<0 below c={-1/a.b:+.2f})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        if a.b != 0:
            ax.contour(cc, levels=[-1 / a.b], colors="k", linewidths=0.6)
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046)
    ax = fig.add_subplot(gs[2, : max(len(snaps) // 2, 1)])
    ax.plot(T["t"], T["N"], color="#2b6cb0"); ax.set_ylabel("N(t)", color="#2b6cb0"); ax.set_xlabel("t")
    ax2 = ax.twinx(); ax2.plot(T["t"], T["c_mean"], color="#c05621"); ax2.set_ylabel("<c>", color="#c05621")
    ax = fig.add_subplot(gs[2, max(len(snaps) // 2, 1):])
    ax.semilogy(T["t"], T["turn"], lw=0.7, label="1-Re<A',A>/|A'||A|")
    ax.semilogy(T["t"], T["turn_gf"], lw=0.7, label="gauge-free 1-|<A',A>|/..")
    ax.semilogy(T["t"], T["rate"], lw=0.9, label="rewrite rate <|dc/dt|>")
    ax.legend(fontsize=8, frameon=False); ax.set_xlabel("t")
    fig.suptitle(f"Tier 2: self-rewriting c  (feedback={a.feedback}, tau={a.tau}, b={a.b})")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "tier2.png"), dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "params"}, indent=1, default=float))
    return res


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--b", type=float, default=2.0)
    p.add_argument("--c0", type=float, default=-1.0)
    p.add_argument("--c-noise", type=float, default=0.0)
    p.add_argument("--c-lo", type=float, default=-1.5)
    p.add_argument("--c-hi", type=float, default=0.0)
    p.add_argument("--I0", type=float, default=0.75, help="sigmoid centre for local intensity")
    p.add_argument("--w", type=float, default=0.05, help="sigmoid width")
    p.add_argument("--feedback", choices=["pos", "neg"], default="pos")
    p.add_argument("--tau", type=float, default=50.0)
    p.add_argument("--tau-I", type=float, default=10.0)
    p.add_argument("--sigma", type=float, default=6.0)
    p.add_argument("--couple-from", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/t2")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
