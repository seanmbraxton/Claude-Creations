"""Playing with a place that counts (see counting_disk.py for the single first run).

Same field and drive: calm Ginzburg-Landau on a periodic box (total winding fixed at 0), a rotation
drive Omega(t) inside a disk of radius R_D, small noise for the fluctuations of a real medium.
Omega(t) follows a piecewise-linear schedule so the drive can go up and come back down.

Experiments (run in parallel):
  memory    R_D = 24, Omega 0 -> 0.2 -> 0 (up 1000, down 1000): does the count survive the way down?
  size      R_D = 8, 12, 16, 20, 28, 32, drive up to 0.2 * 24 / R_D: capacity and entry point vs size
  push      R_D = 24, Omega up to 0.6: a second break? does the ring outside open a new place?
  noise     R_D = 24, noise 0.05 and 0.08: does entry become one at a time?

python counting_lab.py   -> out/counting/lab.json, lab.png
"""
import json
import os
from multiprocessing import Pool

import numpy as np

import cgl

N, DT, EDGE, RECORD = 128, 0.05, 3.0, 2.0


def omega_at(t, sched):
    ts, ws = zip(*sched)
    return float(np.interp(t, ts, ws))


def run(args):
    name, R_D, sched, noise, seed = args
    T_END = sched[-1][0]
    sim = cgl.CGL(N=N, b=0.0, c=0.0, dt=DT)
    sim.set_field(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, seed))
    k = 2 * np.pi * np.fft.fftfreq(N)
    KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    X, Y = x - N / 2, y - N / 2
    r = np.hypot(X, Y)
    prof = 0.5 * (1 - np.tanh((r - R_D) / EDGE))
    ring = (r > R_D + 4) & (r < R_D + 4 + max(6.0, 0.4 * R_D))
    base_nl = sim.nonlinear_hat
    st = {"Om": 0.0}

    def nl(A):
        Ah = np.fft.fft2(A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        return base_nl(A) + np.fft.fft2(-1j * st["Om"] * prof * (X * Ay - Y * Ax))
    sim.nonlinear_hat = nl
    rng = np.random.default_rng(seed + 100)
    rec = {k_: [] for k_ in ("t", "Omega", "net_in", "in_plus", "in_minus", "out_plus", "out_minus",
                             "ring_rate", "ring_net", "far_count")}
    for n in range(int(T_END / DT)):
        st["Om"] = omega_at(sim.t, sched)
        sim.step()
        sim.A = sim.A + noise * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        if n % int(RECORD / DT) == 0:
            A = sim.A
            pos, q = cgl.defect_positions(cgl.plaquette_winding(A))
            rr = np.hypot(pos[:, 1] - N / 2, pos[:, 0] - N / 2) if len(pos) else np.zeros(0)
            ins, rng_m = rr < R_D, (rr >= R_D) & (rr < R_D + 4 + max(6.0, 0.4 * R_D))
            far = rr >= R_D + 4 + max(6.0, 0.4 * R_D)
            gy, gx = np.gradient(A)
            rate = np.abs(np.imag(np.conj(A) * gx) + 1j * np.imag(np.conj(A) * gy))
            rec["t"].append(sim.t); rec["Omega"].append(st["Om"])
            rec["in_plus"].append(int(((q > 0) & ins).sum())); rec["in_minus"].append(int(((q < 0) & ins).sum()))
            rec["net_in"].append(rec["in_plus"][-1] - rec["in_minus"][-1])
            rec["out_plus"].append(int(((q > 0) & ~ins).sum())); rec["out_minus"].append(int(((q < 0) & ~ins).sum()))
            rec["ring_rate"].append(float(rate[ring].mean()))
            rec["ring_net"].append(int(q[rng_m].sum()) if len(q) else 0)
            rec["far_count"].append(int(far.sum()))
    R = {k_: np.array(v) for k_, v in rec.items()}
    ch = np.nonzero(np.diff(R["net_in"]))[0]
    events = [(round(float(R["t"][i + 1]), 1), round(float(R["Omega"][i + 1]), 4), int(R["net_in"][i]), int(R["net_in"][i + 1])) for i in ch]
    return name, dict(R_D=R_D, sched=sched, noise=noise, events=events,
                      series={k_: v.tolist() for k_, v in R.items()}, final_A=None)


EXPS = [("memory", 24.0, [(0, 0), (1000, 0.2), (2000, 0.0)], 0.02, 7)]
EXPS += [(f"size{int(R)}", R, [(0, 0), (1200, 0.2 * 24 / R)], 0.02, 7) for R in (8, 12, 16, 20, 28, 32)]
EXPS += [("push", 24.0, [(0, 0), (1500, 0.6)], 0.02, 7)]
EXPS += [(f"noise{nz}", 24.0, [(0, 0), (1200, 0.2)], nz, 7) for nz in (0.05, 0.08)]


def main():
    os.makedirs("out/counting", exist_ok=True)
    with Pool(4) as pool:
        out = dict(pool.map(run, EXPS))
    json.dump(out, open("out/counting/lab.json", "w"))
    for name, d in out.items():
        S = d["series"]
        print(f"{name:10s} R={d['R_D']:4.0f} noise={d['noise']}: final count {S['net_in'][-1]:3d}, max {max(S['net_in']):3d}; "
              f"{len(d['events'])} count changes; first at Omega {d['events'][0][1] if d['events'] else None}")
        for e in d["events"][:40]:
            print(f"      t={e[0]:7.1f} Omega={e[1]:.4f}  {e[2]:3d} -> {e[3]:3d}")
    return out


if __name__ == "__main__":
    main()
