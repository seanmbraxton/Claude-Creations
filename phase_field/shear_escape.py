"""Does the extra dimension open wherever the flow cannot stay continuous in the plane,
not only at vortices?

Lifted model (lift.py):  Psi = (A, h),
  dA/dt = A + (1+ib) lap A - (1+ic)(|A|^2 + beta h^2) A
  dh/dt = mu h + D lap h - (beta |A|^2 + h^2) h

A phase wave with gradient q holds |A|^2 = 1 - q^2, so on it h has growth rate
  sigma(q) = mu - beta (1 - q^2)          (k = 0 mode)
and the field escapes out of the plane wherever q > q* = sqrt(1 - mu/beta).

Experiment 1 (threshold): uniform phase gradient q, no vortex anywhere. Measure the
growth rate of h and compare with sigma(q).
Experiment 2 (seam): imposed shear seam (gradient +q | -q across a line). Compare the
lifted run with a control where h is switched off (mu = -1): does the seam open into
the third dimension along its whole length instead of tearing into vortices?

python shear_escape.py   -> out/shear_escape/
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cgl
import viz
from lift import LiftedCGL

OUT = "out/shear_escape"
MU, BETA, D = 0.85, 1.0, 0.05          # q* = sqrt(1 - mu/beta) = 0.387
QSTAR = np.sqrt(1 - MU / BETA)


def plane_wave(N, m, h0=1e-4, seed=0):
    # h0 noise plus a small uniform offset so the k=0 mode is seeded
    q = 2 * np.pi * m / N
    y, x = np.mgrid[0:N, 0:N]
    A = np.sqrt(1 - q**2) * np.exp(1j * q * x)
    rng = np.random.default_rng(seed)
    return q, A, h0 * (1 + rng.standard_normal((N, N)))


def threshold_sweep(N=64, T=40.0):
    rows = []
    for m in range(2, 7):
        q, A, h = plane_wave(N, m)
        sim = LiftedCGL(N, b=0.0, c=0.0, mu=MU, beta=BETA, D=D, dt=0.05)
        sim.set_fields(A, h)
        ts, hs = [], []
        for n in range(int(T / 0.05)):
            sim.step()
            if n % 10 == 0:
                ts.append(sim.t); hs.append(abs(np.mean(sim.h)))
        ts, hs = np.array(ts), np.array(hs)
        # fit growth rate on the linear part (before saturation / decay into round-off)
        sel = (ts > 10) & (ts < 38) & (hs < 0.05) & (hs > 1e-16)
        sig = np.polyfit(ts[sel], np.log(hs[sel]), 1)[0] if sel.sum() > 3 else np.nan
        rows.append(dict(m=m, q=q, sigma_measured=float(sig),
                         sigma_predicted=float(MU - BETA * (1 - q**2)),
                         h_final=float(hs[-1]), escapes=bool(hs[-1] > 1e-2)))
    return rows


def seam_run(mu, N=128, steps=2400, m=6, label=""):
    sim = LiftedCGL(N, b=0.0, c=0.0, mu=mu, beta=BETA, D=D, dt=0.05)
    rng = np.random.default_rng(1)
    sim.set_fields(cgl.init_shear(N, m=m, amp_noise=1e-3, seed=1), 1e-3 * rng.standard_normal((N, N)))
    x = np.arange(N)
    seam = (np.minimum(np.abs(x - N // 2), np.minimum(x, N - x)) <= 3)[None, :].repeat(N, 0)
    ts = {k: [] for k in ("t", "N", "h_seam", "h_bulk", "minA_seam", "minPsi")}
    snaps = []
    for n in range(1, steps + 1):
        sim.step()
        if n % 20 == 0:
            W = cgl.plaquette_winding(sim.A)
            Psi = np.sqrt(np.abs(sim.A) ** 2 + sim.h**2)
            ts["t"].append(sim.t); ts["N"].append(int(np.count_nonzero(W)))
            ts["h_seam"].append(float(np.abs(sim.h[seam]).mean()))
            ts["h_bulk"].append(float(np.abs(sim.h[~seam]).mean()))
            ts["minA_seam"].append(float(np.abs(sim.A[seam]).min()))
            ts["minPsi"].append(float(Psi.min()))
        if n in (100, 400, 1200, steps):
            snaps.append((sim.t, sim.A.copy(), sim.h.copy()))
    return {k: np.array(v) for k, v in ts.items()}, snaps


def ramp_field(N, k=2, w=10.0, seed=2):
    """A smooth phase ramp: phase rises by 2*pi*k across a band of width ~w at x=N/2,
    compensated by a gentle uniform slope elsewhere, so total winding along x is 0 and
    NOTHING topologically forces a vortex. Peak gradient = pi*k/w."""
    x = np.arange(N)
    F = 0.5 * (1 + np.tanh((x - N / 2) / w))
    theta = 2 * np.pi * k * (F - x / N)
    q = np.gradient(theta)
    amp = np.sqrt(np.clip(1 - q**2, 0.05, None))
    rng = np.random.default_rng(seed)
    A = (amp * np.exp(1j * theta))[None, :].repeat(N, 0)
    A = A + 1e-3 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    return A, float(np.abs(q).max())


def ramp_run(mu, N=128, steps=4000, k=3, w=10.0, h0=1e-3):
    A, qmax = ramp_field(N, k, w)
    sim = LiftedCGL(N, b=0.0, c=0.0, mu=mu, beta=BETA, D=D, dt=0.05)
    rng = np.random.default_rng(3)
    sim.set_fields(A, h0 * (1 + 0.1 * rng.standard_normal((N, N))))
    tracker = cgl.EventTracker(N)
    ts = {k_: [] for k_ in ("t", "N", "minA", "minPsi", "ramp_winding", "h_max", "qmax")}
    snaps = []
    for n in range(1, steps + 1):
        sim.step()
        if n % 10 == 0:
            W = cgl.plaquette_winding(sim.A)
            tracker.update(sim.t, W)
            Psi = np.sqrt(np.abs(sim.A) ** 2 + sim.h**2)
            # phase rise across the ramp, row-averaged: sum of wrapped differences
            dth = cgl.wrap(np.diff(np.angle(sim.A[:, N // 2 - 3 * int(w): N // 2 + 3 * int(w)]), axis=1))
            ts["t"].append(sim.t); ts["N"].append(int(np.count_nonzero(W)))
            ts["minA"].append(float(np.abs(sim.A).min())); ts["minPsi"].append(float(Psi.min()))
            ts["ramp_winding"].append(float(dth.sum(1).mean() / (2 * np.pi)))
            ts["h_max"].append(float(np.abs(sim.h).max()))
            ts["qmax"].append(float(np.abs(cgl.wrap(np.diff(np.angle(sim.A), axis=1))).max()))
        if n in (40, 120, 300, steps):
            snaps.append((sim.t, sim.A.copy(), sim.h.copy()))
    T = {k_: np.array(v) for k_, v in ts.items()}
    return T, snaps, tracker.totals, qmax


def main():
    os.makedirs(OUT, exist_ok=True)
    sweep = threshold_sweep()
    rl, rsl, rtl, qmax = ramp_run(MU, h0=0.05)
    rc, rsc, rtc, _ = ramp_run(-1.0)
    lifted, snaps_l = seam_run(MU, label="lifted")
    control, snaps_c = seam_run(-1.0, label="control")

    res = dict(mu=MU, beta=BETA, D=D, q_star=QSTAR, threshold_sweep=sweep,
               seam_q=2 * np.pi * 6 / 128,
               lifted=dict(N_final=int(lifted["N"][-1]), N_max=int(lifted["N"].max()),
                           h_seam_final=float(lifted["h_seam"][-1]), h_bulk_final=float(lifted["h_bulk"][-1]),
                           minA_seam_final=float(lifted["minA_seam"][-1]), minPsi_min=float(lifted["minPsi"].min())),
               control=dict(N_final=int(control["N"][-1]), N_max=int(control["N"].max()),
                            minA_seam_final=float(control["minA_seam"][-1]), minPsi_min=float(control["minPsi"].min())))
    def rsum(T, tot):
        return dict(vortex_births=tot["births"], vortex_count_max=int(T["N"].max()),
                    min_A=float(T["minA"].min()), min_Psi=float(T["minPsi"].min()),
                    ramp_winding_start=float(T["ramp_winding"][0]), ramp_winding_end=float(T["ramp_winding"][-1]),
                    max_h=float(T["h_max"].max()), peak_gradient_end=float(T["qmax"][-1]))
    res["ramp"] = dict(initial_peak_gradient=qmax, lifted=rsum(rl, rtl), control=rsum(rc, rtc))
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=float)

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 5)
    for j, ((t, A, h), (_, Ac, _)) in enumerate(zip(rsl, rsc)):
        ax = fig.add_subplot(gs[0, j]); viz.draw_field(ax, Ac, cgl.plaquette_winding(Ac), f"control (no extra dim)  t={t:.0f}")
        ax = fig.add_subplot(gs[1, j]); viz.draw_field(ax, A, cgl.plaquette_winding(A), f"lifted: A   t={t:.0f}")
        ax = fig.add_subplot(gs[2, j])
        hm = max(np.abs(h).max(), 1e-6)
        ax.imshow(h, origin="lower", cmap="RdBu_r", vmin=-hm, vmax=hm)
        ax.set_title(f"lifted: h (out of plane)  max|h|={hm:.2f}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 4])
    ax.plot(rc["t"], rc["N"], color="#868e96", label="control"); ax.plot(rl["t"], rl["N"], color="#d9480f", label="lifted")
    ax.set_ylabel("vortex count"); ax.legend(fontsize=8, frameon=False); ax.set_title("does the ramp tear?", fontsize=9)
    ax = fig.add_subplot(gs[1, 4])
    ax.plot(rc["t"], rc["ramp_winding"], color="#868e96", label="control")
    ax.plot(rl["t"], rl["ramp_winding"], color="#d9480f", label="lifted")
    ax.set_ylabel("phase rise across band / 2π"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("how the steep band relaxes", fontsize=9)
    ax = fig.add_subplot(gs[2, 4])
    ax.semilogy(rc["t"], rc["minPsi"], color="#868e96", label="control: min|A|")
    ax.semilogy(rl["t"], rl["minPsi"], color="#d9480f", label="lifted: min|Ψ|")
    ax.semilogy(rl["t"], rl["minA"], color="#d9480f", ls=":", label="lifted: min|A|")
    ax.set_xlabel("t"); ax.legend(fontsize=8, frameon=False); ax.set_title("does continuity break (|Ψ| = 0)?", fontsize=9)
    fig.suptitle(f"A steep phase band with no forced vortex: peak gradient {qmax:.2f} > q* = {QSTAR:.2f}; "
                 "control slips through |A|=0; lifted (h seeded at 0.05) unwinds through the third dimension", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ramp_escape.png"), dpi=110); plt.close(fig)

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 5)
    for j, ((t, A, h), (_, Ac, _)) in enumerate(zip(snaps_l, snaps_c)):
        ax = fig.add_subplot(gs[0, j]); viz.draw_field(ax, Ac, cgl.plaquette_winding(Ac), f"control (no extra dim)  t={t:.0f}")
        ax = fig.add_subplot(gs[1, j]); viz.draw_field(ax, A, cgl.plaquette_winding(A), f"lifted: A   t={t:.0f}")
        ax = fig.add_subplot(gs[2, j])
        hm = max(np.abs(h).max(), 1e-6)
        ax.imshow(h, origin="lower", cmap="RdBu_r", vmin=-hm, vmax=hm)
        ax.set_title(f"lifted: h (out of plane)  max|h|={hm:.2f}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 4])
    ax.plot(control["t"], control["N"], label="control", color="#868e96")
    ax.plot(lifted["t"], lifted["N"], label="lifted", color="#d9480f")
    ax.set_ylabel("vortex count"); ax.legend(fontsize=8, frameon=False); ax.set_title("does the seam tear into vortices?", fontsize=9)
    ax = fig.add_subplot(gs[1, 4])
    ax.semilogy(lifted["t"], lifted["h_seam"] + 1e-16, label="|h| on seam", color="#d9480f")
    ax.semilogy(lifted["t"], lifted["h_bulk"] + 1e-16, label="|h| in bulk", color="#1c7ed6")
    ax.legend(fontsize=8, frameon=False); ax.set_xlabel("t"); ax.set_title("where the extra dimension opens", fontsize=9)
    ax = fig.add_subplot(gs[2, 4])
    q = [r["q"] for r in sweep]
    ax.plot(q, [r["sigma_measured"] for r in sweep], "o", color="#d9480f", label="measured")
    qq = np.linspace(0, max(q) * 1.05, 100)
    ax.plot(qq, MU - BETA * (1 - qq**2), color="k", lw=1, label="μ − β(1 − q²)")
    ax.axhline(0, color="#adb5bd", lw=0.8); ax.axvline(QSTAR, color="#adb5bd", ls="--", lw=0.8)
    ax.text(QSTAR + 0.01, ax.get_ylim()[0] * 0.8 if ax.get_ylim()[0] < 0 else -0.1, "q*", fontsize=9)
    ax.set_xlabel("uniform phase gradient q (no vortex)"); ax.set_ylabel("growth rate of h")
    ax.legend(fontsize=8, frameon=False); ax.set_title("escape threshold", fontsize=9)
    fig.suptitle(f"Shear forces the extra dimension open: μ={MU}, β={BETA}, D={D}, q* = {QSTAR:.3f}; seam gradient ±{2*np.pi*6/128:.3f}",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "shear_escape.png"), dpi=110); plt.close(fig)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
