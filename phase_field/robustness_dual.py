"""Is the dual-counting regime an artefact of a clean, uniform, quiet medium? (owner: will this apply
to a noisy, variable field? are you susceptible to construction?)

Same experiment as counting_dual.py (lifted calm field, rotation drive 0 -> 0.2 -> 0 in a disk of
radius 24, mu = 0.75, beta = 1.4, D = 0.1), under conditions it was not tuned for:
  noise      fluctuation amplitude in A and h (0.02 was the tuned value)
  disorder   the local growth rate of A varies in space: 1 + delta(x), delta a smooth random field
             (correlation ~6 cells) scaled to +/- amplitude
  kappa      the handedness coupling (lift nudged along the local rotation); 0 = none
Measured as before: memory width, fraction forgotten, duality |Q2|/count at the peak, and the
next-level count left at the end (|Q2| final). Two seeds per case.

Built in by construction (said plainly): with kappa > 0 the lift follows rotation, so counter-
rotating partners escape opposite ways; duality near 1 is what the term does in a quiet medium.
The question here is whether it survives noise and disorder, and what disorder alone does.

python robustness_dual.py   -> out/counting/robustness.json
"""
import json
import os
from multiprocessing import Pool

import numpy as np

import cgl
from lift import LiftedCGL, unit_vector, solid_angle_density

N, DT, R_D, EDGE, RECORD = 128, 0.05, 24.0, 3.0, 2.0
SCHED = [(0, 0.0), (1000, 0.2), (2000, 0.0)]
MU, BETA, D_H = 0.75, 1.4, 0.1


def smooth_random(rng, scale=6.0):
    k = 2 * np.pi * np.fft.fftfreq(N); KX, KY = np.meshgrid(k, k)
    F = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.exp(-0.5 * scale ** 2 * (KX ** 2 + KY ** 2))).real
    return F / np.abs(F).max()


def run(args):
    name, noise, disorder, kappa, seed = args
    rng = np.random.default_rng(seed)
    sim = LiftedCGL(N, b=0.0, c=0.0, mu=MU, beta=BETA, D=D_H, dt=DT)
    sim.set_fields(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, seed), 1e-2 * rng.standard_normal((N, N)))
    delta = disorder * smooth_random(np.random.default_rng(seed + 500))
    k = 2 * np.pi * np.fft.fftfreq(N); KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float); X, Y = x - N / 2, y - N / 2
    prof = 0.5 * (1 - np.tanh((np.hypot(X, Y) - R_D) / EDGE))
    base = sim._nl; st = {"Om": 0.0}

    def nl():
        NA, Nh = base()
        Ah = np.fft.fft2(sim.A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        if kappa:
            jx = np.imag(np.conj(sim.A) * Ax); jy = np.imag(np.conj(sim.A) * Ay)
            om = np.real(np.fft.ifft2(1j * KX * np.fft.fft2(jy) - 1j * KY * np.fft.fft2(jx)))
            Nh = Nh + kappa * np.fft.fft2(om)
        extra = -1j * st["Om"] * prof * (X * Ay - Y * Ax) + delta * sim.A
        return NA + np.fft.fft2(extra), Nh
    sim._nl = nl
    ts, Om, cnt, Q2 = [], [], [], []
    for n in range(int(SCHED[-1][0] / DT)):
        st["Om"] = float(np.interp(sim.t, *zip(*SCHED)))
        sim.step()
        sim.A = sim.A + noise * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        sim.h = sim.h + noise * np.sqrt(DT) * rng.standard_normal((N, N))
        if n % int(RECORD / DT) == 0:
            pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
            rr = np.hypot(pos[:, 1] - N / 2, pos[:, 0] - N / 2) if len(pos) else np.zeros(0)
            nv, _ = unit_vector(sim.A, sim.h)
            ts.append(sim.t); Om.append(st["Om"]); cnt.append(int(q[rr < R_D].sum()) if len(q) else 0)
            Q2.append(float(solid_angle_density(nv).sum() / (4 * np.pi)))
    ts, Om, cnt, Q2 = map(np.array, (ts, Om, cnt, Q2))
    peak = int(cnt.max())
    res = dict(case=name, noise=noise, disorder=disorder, kappa=kappa, seed=seed, peak=peak, final=int(cnt[-1]),
               Q2_final=round(float(Q2[-1]), 2))
    if peak > 0:
        i_in = int(np.argmax(cnt > 0)); om_in = float(Om[i_in])
        half = np.nonzero((ts > 1000) & (cnt <= peak / 2))[0]
        om_out = float(Om[half[0]]) if len(half) else 0.0
        ip = int(np.argmax(cnt))
        res.update(omega_in=round(om_in, 4), omega_out=round(om_out, 4), memory_width=round((om_in - om_out) / om_in, 3),
                   forgotten=round(1 - cnt[-1] / peak, 3), duality=round(abs(Q2[ip]) / peak, 3),
                   duality_median=round(float(np.median(np.abs(Q2[cnt > 0]) / cnt[cnt > 0])), 3))
    return res


CASES = [("tuned (reference)", 0.02, 0.0, 0.2), ("noise x2.5", 0.05, 0.0, 0.2), ("noise x5", 0.10, 0.0, 0.2),
         ("disorder 30%", 0.02, 0.3, 0.2), ("disorder + noise x2.5", 0.05, 0.3, 0.2),
         ("weak coupling vs noise", 0.05, 0.0, 0.02), ("no coupling, disorder + noise", 0.05, 0.3, 0.0)]


def main():
    os.makedirs("out/counting", exist_ok=True)
    jobs = [(n, a, d, k, s) for n, a, d, k in CASES for s in (7, 8)]
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    json.dump(res, open("out/counting/robustness.json", "w"), indent=1)
    for r in res:
        print(f"{r['case']:30s} seed {r['seed']}: peak {r['peak']:3d} final {r['final']:3d}  " +
              (f"enter {r['omega_in']}  half-gone {r['omega_out']}  memory {r['memory_width']}  forgotten {r['forgotten']}  "
               f"duality {r['duality']} (median {r['duality_median']})  next-level left {r['Q2_final']}" if r['peak'] > 0 else "no count"))


if __name__ == "__main__":
    main()
