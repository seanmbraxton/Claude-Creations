"""Looking for a stable regime that both remembers and forgets, and counts in a dual way.

Owner: we want a stable condition that allows remembering and forgetting, where the count rises
in a dual way once the phase has picked up enough vorticity or shear.

Setup: the counting place (counting_disk.py) in the LIFTED field (lift.py, calm b = c = 0): a
rotation drive Omega inside a disk of radius 24, ramped 0 -> 0.2 (t = 0..1000) and back to 0
(t = 1000..2000), small noise 0.02 in A AND in h (first sweep: noise in A only; the lift had decayed
to ~1e-145 before any void entered and never took part, so every setting matched the baseline). Periodic box, so each unit entering the disk is matched by an
opposite one outside.

Per setting (mu, beta, D), measured:
  remembering  hysteresis width w = (Omega_in - Omega_out) / Omega_in, where Omega_in is the drive
               at the first entry and Omega_out the drive when the count falls to half its peak
               on the way down;
  forgetting   fraction of the peak count released by the end (drive back at 0);
  duality      |Q2| / count at the peak, Q2 = total covering of the sphere / 4 pi (lift.py). A
               dual pair (counter-rotating, opposite escape) adds a whole unit to Q2, a neutral
               pair adds nothing, so this is the fraction of units that entered as dual pairs.
Baseline: no lift (mu = -1).

python counting_dual.py   -> out/counting/dual_regime.json
"""
import json
import os
from multiprocessing import Pool

import numpy as np

import cgl
from lift import LiftedCGL, unit_vector, solid_angle_density

N, DT, R_D, EDGE, NOISE, RECORD = 128, 0.05, 24.0, 3.0, 0.02, 2.0
SCHED = [(0, 0.0), (1000, 0.2), (2000, 0.0)]


def run(args):
    mu, beta, D, seed = args[:4]
    kappa = args[4] if len(args) > 4 else 0.0
    sim = LiftedCGL(N, b=0.0, c=0.0, mu=mu, beta=beta, D=D, dt=DT)
    rng = np.random.default_rng(seed)
    sim.set_fields(np.ones((N, N), complex) + 1e-3 * cgl.init_noise(N, 1.0, seed), 1e-2 * rng.standard_normal((N, N)))
    k = 2 * np.pi * np.fft.fftfreq(N); KX, KY = np.meshgrid(k, k)
    y, x = np.mgrid[0:N, 0:N].astype(float); X, Y = x - N / 2, y - N / 2
    r = np.hypot(X, Y); prof = 0.5 * (1 - np.tanh((r - R_D) / EDGE))
    base = sim._nl; st = {"Om": 0.0}

    def nl():
        NA, Nh = base()
        Ah = np.fft.fft2(sim.A)
        Ax, Ay = np.fft.ifft2(1j * KX * Ah), np.fft.ifft2(1j * KY * Ah)
        if kappa:
            jx = np.imag(np.conj(sim.A) * Ax); jy = np.imag(np.conj(sim.A) * Ay)
            om = np.real(np.fft.ifft2(1j * KX * np.fft.fft2(jy) - 1j * KY * np.fft.fft2(jx)))   # local rotation of the flow
            Nh = Nh + kappa * np.fft.fft2(om)          # handedness: the lift follows the sense of rotation
        return NA + np.fft.fft2(-1j * st["Om"] * prof * (X * Ay - Y * Ax)), Nh
    sim._nl = nl
    ts, Om, cnt, Q2 = [], [], [], []
    T_END = SCHED[-1][0]
    for n in range(int(T_END / DT)):
        st["Om"] = float(np.interp(sim.t, *zip(*SCHED)))
        sim.step()
        sim.A = sim.A + NOISE * np.sqrt(DT) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        sim.h = sim.h + NOISE * np.sqrt(DT) * rng.standard_normal((N, N))      # the lift fluctuates too
        if n % int(RECORD / DT) == 0:
            pos, q = cgl.defect_positions(cgl.plaquette_winding(sim.A))
            rr = np.hypot(pos[:, 1] - N / 2, pos[:, 0] - N / 2) if len(pos) else np.zeros(0)
            nv, _ = unit_vector(sim.A, sim.h)
            ts.append(sim.t); Om.append(st["Om"]); cnt.append(int(q[rr < R_D].sum()) if len(q) else 0)
            Q2.append(float(solid_angle_density(nv).sum() / (4 * np.pi)))
    ts, Om, cnt, Q2 = map(np.array, (ts, Om, cnt, Q2))
    peak = int(cnt.max()) if len(cnt) else 0
    res = dict(mu=mu, beta=beta, D=D, seed=seed, kappa=kappa, peak=peak, final=int(cnt[-1]))
    if peak > 0:
        i_in = int(np.argmax(cnt > 0)); om_in = float(Om[i_in])
        down = ts > 1000
        half = np.nonzero(down & (cnt <= peak / 2))[0]
        om_out = float(Om[half[0]]) if len(half) else 0.0
        ip = int(np.argmax(cnt))
        res.update(omega_in=round(om_in, 4), omega_out=round(om_out, 4),
                   memory_width=round((om_in - om_out) / om_in, 3),
                   forgotten=round(1 - cnt[-1] / peak, 3),
                   duality=round(abs(Q2[ip]) / peak, 3), Q2_at_peak=round(float(Q2[ip]), 2))
    res["series"] = dict(t=ts.tolist(), Omega=Om.tolist(), count=cnt.tolist(), Q2=Q2.tolist())
    return res


GRID = [(mu, b, D) for mu in (0.6, 0.75, 0.9) for b in (1.2, 1.4) for D in (0.05, 0.1)] + [(-1.0, 1.2, 0.05)]


def main_kappa():
    """Handedness coupling: the lift is nudged along the local rotation (my choice, motivated by the
    owner's helicity coupling). kappa = 0 is the plain lift."""
    os.makedirs("out/counting", exist_ok=True)
    with Pool(4) as pool:
        res = pool.map(run, [(0.75, 1.4, 0.1, 7, k) for k in (0.0, 0.05, 0.2, 0.5)])
    json.dump(res, open("out/counting/dual_kappa.json", "w"))
    for d in res:
        print(f"kappa={d['kappa']:<5} peak {d['peak']:3d} final {d['final']:3d}  " +
              (f"enter at {d['omega_in']}  half-gone at {d['omega_out']}  memory {d['memory_width']}  forgotten {d['forgotten']}  "
               f"duality {d['duality']} (Q2 {d['Q2_at_peak']})" if d['peak'] else "no count"))


def main():
    os.makedirs("out/counting", exist_ok=True)
    with Pool(4) as pool:
        res = pool.map(run, [(mu, b, D, 7) for mu, b, D in GRID])
    json.dump(res, open("out/counting/dual_regime.json", "w"))
    for d in res:
        tag = "baseline (no lift)" if d["mu"] < 0 else f"mu={d['mu']} beta={d['beta']} D={d['D']}"
        print(f"{tag:28s} peak {d['peak']:3d} final {d['final']:3d}  " +
              (f"enter at {d['omega_in']}  half-gone at {d['omega_out']}  memory {d['memory_width']}  forgotten {d['forgotten']}  "
               f"duality {d['duality']} (Q2 {d['Q2_at_peak']})" if d['peak'] else "no count"))


if __name__ == "__main__":
    import sys
    main_kappa() if "kappa" in sys.argv else main()
