"""A place that counts: a disk of the calm field driven by slowly increasing rotation.

Field: calm Ginzburg-Landau (b = c = 0, gradient flow) on a periodic box, so total winding is fixed
at 0. Inside a disk of radius R_D (smooth edge) a rotation drive of strength Omega is added: the
field is pushed to carry turning about the disk centre,
    dA/dt = A + lap A - |A|^2 A + Omega(r) * (-i) (x d_y - y d_x) A .
Omega ramps slowly from 0. A small noise (NOISE * sqrt(dt) per step) stands for the fluctuations
of a real medium: without it the field never counts at all (first run: nothing entered up to
Omega = 0.06, because entering needs a void inside and an opposite void outside at once).
Nothing else is imposed: whether turning enters one void at a time,
where the compensating opposite turning goes (the box forces it to exist somewhere), and how the
phase outside responds, are left to the field.

Recorded every RECORD time units: voids inside the disk (+ and -), voids outside (+ and -),
the mean phase rate (|grad phase| weighted by |A|^2) in a ring just outside the disk, and Omega.

python counting_disk.py   -> out/counting/disk.json, disk.png
"""
import json
import os

import numpy as np

import cgl

N, DT, R_D, EDGE = 128, 0.05, 24.0, 3.0
T_END, OMEGA_MAX, RECORD, NOISE = 1500.0, 0.2, 5.0, 0.02


def main():
    os.makedirs("out/counting", exist_ok=True)
    sim = cgl.CGL(N=N, b=0.0, c=0.0, dt=DT)
    sim.set_field(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, 7))
    k = 2 * np.pi * np.fft.fftfreq(N)
    KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    X, Y = x - N / 2, y - N / 2
    r = np.hypot(X, Y)
    prof = 0.5 * (1 - np.tanh((r - R_D) / EDGE))             # 1 inside the disk, 0 outside
    ring = (r > R_D + 4) & (r < R_D + 14)
    inside = r < R_D - 2
    base_nl = sim.nonlinear_hat
    state = {"Om": 0.0}

    def nl(A):
        Ah = np.fft.fft2(A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        drive = -1j * state["Om"] * prof * (X * Ay - Y * Ax)
        return base_nl(A) + np.fft.fft2(drive)
    sim.nonlinear_hat = nl

    rec = {k_: [] for k_ in ("t", "Omega", "in_plus", "in_minus", "out_plus", "out_minus", "ring_rate", "in_amp")}
    steps = int(T_END / DT)
    rng = np.random.default_rng(11)
    for n in range(steps):
        state["Om"] = OMEGA_MAX * min(1.0, sim.t / T_END)
        sim.step()
        sim.A = sim.A + NOISE * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        if n % int(RECORD / DT) == 0:
            A = sim.A
            W = cgl.plaquette_winding(A)
            pos, q = cgl.defect_positions(W)
            rr = np.hypot(pos[:, 1] - N / 2, pos[:, 0] - N / 2) if len(pos) else np.array([])
            ins = rr < R_D
            gy, gx = np.gradient(A)
            rate = np.abs(np.imag(np.conj(A) * gx) + 1j * np.imag(np.conj(A) * gy))   # |A|^2 |grad phase|
            rec["t"].append(sim.t); rec["Omega"].append(state["Om"])
            rec["in_plus"].append(int(((q > 0) & ins).sum())); rec["in_minus"].append(int(((q < 0) & ins).sum()))
            rec["out_plus"].append(int(((q > 0) & ~ins).sum())); rec["out_minus"].append(int(((q < 0) & ~ins).sum()))
            rec["ring_rate"].append(float(rate[ring].mean())); rec["in_amp"].append(float(np.abs(A[inside]).mean()))
            if n % int(100 / DT) == 0:
                print(f"t={sim.t:6.0f} Omega={state['Om']:.4f} inside +{rec['in_plus'][-1]} -{rec['in_minus'][-1]}  "
                      f"outside +{rec['out_plus'][-1]} -{rec['out_minus'][-1]}  ring rate {rec['ring_rate'][-1]:.4f}", flush=True)
    np.savez_compressed("out/counting/disk_final.npz", A=sim.A)
    R = {k_: np.array(v) for k_, v in rec.items()}
    net_in = R["in_plus"] - R["in_minus"]
    # steps in the inside count: times where the net inside count changes
    ch = np.nonzero(np.diff(net_in))[0]
    steps_list = [dict(t=float(R["t"][i + 1]), Omega=round(float(R["Omega"][i + 1]), 5),
                       net_inside=int(net_in[i + 1]), change=int(net_in[i + 1] - net_in[i]),
                       outside_minus=int(R["out_minus"][i + 1]), ring_rate=round(float(R["ring_rate"][i + 1]), 4))
                  for i in ch]
    res = dict(N=N, R_D=R_D, Omega_max=OMEGA_MAX, T=T_END, final_net_inside=int(net_in[-1]),
               final_outside_minus=int(R["out_minus"][-1]), final_outside_plus=int(R["out_plus"][-1]),
               steps=steps_list)
    json.dump(res, open("out/counting/disk.json", "w"), indent=1)
    json.dump({k_: v.tolist() for k_, v in R.items()}, open("out/counting/disk_series.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import viz
    fig = plt.figure(figsize=(15, 5.2))
    ax = fig.add_subplot(1, 3, 1)
    ax.step(R["Omega"], net_in, where="post", color="#1c7ed6", label="net turning inside the disk")
    ax.step(R["Omega"], -(R["out_plus"] - R["out_minus"]), where="post", color="#d9480f", ls="--", label="opposite turning outside")
    ax.set_xlabel("rotation drive Ω"); ax.set_ylabel("voids (net)"); ax.legend(frameon=False); ax.grid(alpha=.25)
    ax = fig.add_subplot(1, 3, 2)
    ax.plot(R["Omega"], R["ring_rate"], color="#2b8a3e")
    for s in steps_list:
        ax.axvline(s["Omega"], color="#adb5bd", lw=.6)
    ax.set_xlabel("rotation drive Ω"); ax.set_ylabel("phase rate in the ring outside"); ax.grid(alpha=.25)
    ax.set_title("grey lines: each change of the inside count", fontsize=9)
    ax = fig.add_subplot(1, 3, 3)
    viz.draw_field(ax, sim.A, cgl.plaquette_winding(sim.A), f"field at Ω = {OMEGA_MAX} (disk radius {R_D:.0f})")
    t = np.linspace(0, 2 * np.pi, 200); ax.plot(N / 2 + R_D * np.cos(t), N / 2 + R_D * np.sin(t), color="w", lw=.8, ls=":")
    fig.tight_layout(); fig.savefig("out/counting/disk.png", dpi=120)
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "steps"}, indent=1))
    print("steps:", [(s["Omega"], s["net_inside"], s["outside_minus"]) for s in steps_list])


if __name__ == "__main__":
    main()
