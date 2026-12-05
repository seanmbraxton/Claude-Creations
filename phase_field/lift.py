"""Tier 1b: resolve the void by lifting the field into one more dimension.

Plain CGL: A in C = R^2. Where |A| -> 0 the phase theta is undefined; d(d theta) is
a delta at the core (2 pi W delta) -- the history carried by theta is lost there.

Lifted field: Psi = (Re A, Im A, h) in R^3. h is a real field that is suppressed
(anisotropy kappa) wherever |A| is large and grows where |A| -> 0, so
    n = Psi / |Psi|  in S^2
is defined everywhere ('escape into the third dimension'). The singular 1-form
d theta is replaced by the smooth connection 1-form a = (1 - n_z) d theta, and its
exterior derivative is the smooth solid-angle 2-form
    Omega = da = n . (d_x n x d_y n) dx ^ dy .
Stokes:  winding around a core  =  (1/2pi) * integral of Omega over the cap the core
covers, with a sign set by which hemisphere it escaped to (sign h_core). That sign
is a new bit each void carries; it can flip only by driving |Psi| through 0.

Equations (periodic N x N):
  dA/dt = A + (1+ib) lap A - (1+ic)(|A|^2 + beta h^2) A
  dh/dt = mu h + D lap h - (beta |A|^2 + h^2) h
The cross coupling beta is symmetric, so for b=c=0 this is a gradient flow.
h=0 is stable where beta|A|^2 > mu (bulk) and unstable where |A| -> 0 (voids);
D < 1 lets h form a bound state on a core of width ~ one healing length.
Far from cores h = 0 and the A equation is exactly Tier-1 CGL.

python lift.py --steps 8000 --out out/lift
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


class LiftedCGL:
    def __init__(self, N=256, b=2.0, c=-1.0, mu=1.0, beta=2.0, D=0.2, dt=0.05):
        self.N, self.b, self.c, self.dt = N, b, c, dt
        self.mu, self.beta, self.D = mu, beta, D
        k = 2 * np.pi * np.fft.fftfreq(N)
        KX, KY = np.meshgrid(k, k)
        k2 = KX**2 + KY**2
        self.ops = {}
        for name, L in (("A", 1.0 - (1 + 1j * b) * k2), ("h", mu - D * k2 + 0j)):
            p1, p2 = cgl._phi12(L * dt)
            self.ops[name] = (np.exp(L * dt), dt * p1, dt * p2)
        self.prev = None
        self.t = 0.0

    def set_fields(self, A, h):
        self.A, self.h = A.astype(complex), h.astype(float)
        self.prev = None; self.t = 0.0

    def _nl(self):
        a2, h2 = np.abs(self.A) ** 2, self.h**2
        return (np.fft.fft2(-(1 + 1j * self.c) * (a2 + self.beta * h2) * self.A),
                np.fft.fft2(-(self.beta * a2 + h2) * self.h))

    def step(self):
        NA, Nh = self._nl()
        out = []
        for name, F, Nn, k in (("A", self.A, NA, 0), ("h", self.h, Nh, 1)):
            E, f1, f2 = self.ops[name]
            Fh = E * np.fft.fft2(F) + f1 * Nn
            if self.prev is not None:
                Fh += f2 * (Nn - self.prev[k])
            out.append(np.fft.ifft2(Fh))
        self.prev = (NA, Nh)
        self.A, self.h = out[0], out[1].real
        self.t += self.dt


def unit_vector(A, h):
    v = np.stack([A.real, A.imag, h], axis=-1)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / norm, norm[..., 0]


def _tri_angle(n1, n2, n3):
    """Signed solid angle of a geodesic triangle on S^2 (Berg-Luescher)."""
    num = np.einsum("...i,...i", n1, np.cross(n2, n3))
    den = 1 + np.einsum("...i,...i", n1, n2) + np.einsum("...i,...i", n2, n3) + np.einsum("...i,...i", n3, n1)
    return 2 * np.arctan2(num, den)


def solid_angle_density(n):
    """Omega per plaquette (same plaquette indexing as cgl.plaquette_winding):
    the lattice version of the 2-form da. Sum over the torus / 4pi is an integer."""
    n00 = n
    n10 = np.roll(n, -1, axis=1)
    n11 = np.roll(n10, -1, axis=0)
    n01 = np.roll(n, -1, axis=0)
    return _tri_angle(n00, n10, n11) + _tri_angle(n00, n11, n01)


def core_stokes(W, Om, h, R=4):
    """For each core: winding W, sign of h at the core, and the 2-form integrated
    over a (2R+1)^2 box around it, divided by 2 pi. Expect ~ +/-1 (one hemisphere)."""
    N = W.shape[0]
    iy, ix = np.nonzero(W)
    rows = []
    for y, x in zip(iy, ix):
        yy = np.arange(y - R, y + R + 1) % N; xx = np.arange(x - R, x + R + 1) % N
        flux = Om[np.ix_(yy, xx)].sum() / (2 * np.pi)
        hc = h[np.ix_([y, (y + 1) % N], [x, (x + 1) % N])].mean()
        rows.append((W[y, x], np.sign(hc), flux))
    return np.array(rows) if rows else np.zeros((0, 3))


def core_peak_fraction(W, Om, R=4):
    """Fraction of each core's 2-form flux carried by its single central plaquette.
    1.0 = all flux in one cell (a delta: the singular d(d theta) of the unlifted field);
    well below 1 = the flux is spread smoothly over the core (da smooth)."""
    N = W.shape[0]
    iy, ix = np.nonzero(W)
    out = []
    for y, x in zip(iy, ix):
        yy = np.arange(y - R, y + R + 1) % N; xx = np.arange(x - R, x + R + 1) % N
        tot = np.abs(Om[np.ix_(yy, xx)]).sum()
        out.append(abs(Om[y, x]) / tot if tot > 0 else np.nan)
    return np.array(out)


def track_bits(prev, cur, N, R=1.5):
    """Count h-sign flips for cores continued between two checks (same winding sign).
    prev/cur: (pos, W, sgn_h). Returns (#continued, #flips)."""
    if prev is None or len(prev[0]) == 0 or len(cur[0]) == 0:
        return 0, 0
    D = cgl._pdist(cur[0], prev[0], N)
    D[cur[1][:, None] != prev[1][None, :]] = np.inf
    cont = flips = 0
    used = set()
    for flat in np.argsort(D, axis=None):
        i, j = np.unravel_index(flat, D.shape)
        if D[i, j] > R:
            break
        if i in used or ("o", j) in used:
            continue
        used.add(i); used.add(("o", j))
        cont += 1; flips += int(cur[2][i] != prev[2][j])
    return cont, flips


def run(a):
    os.makedirs(a.out, exist_ok=True)
    sim = LiftedCGL(a.N, a.b, a.c, a.mu, a.beta, a.D, a.dt)
    rng = np.random.default_rng(a.seed)
    sim.set_fields(cgl.init_noise(a.N, 1e-2, a.seed), 1e-2 * rng.standard_normal((a.N, a.N)))
    ts = {k: [] for k in ("t", "N", "Q2", "Q2_err", "min_Psi", "min_A")}
    cont_tot = flips_tot = 0
    prev = None
    for n in range(1, a.steps + 1):
        sim.step()
        if n % a.every:
            continue
        W = cgl.plaquette_winding(sim.A)
        nvec, nPsi = unit_vector(sim.A, sim.h)
        Om = solid_angle_density(nvec)
        Q2 = Om.sum() / (4 * np.pi)
        pos, q = cgl.defect_positions(W)
        iy, ix = np.nonzero(W)
        sg = np.sign(sim.h[iy, ix])
        if sim.t > a.track_from:
            c_, f_ = track_bits(prev, (pos, q, sg), a.N)
            cont_tot += c_; flips_tot += f_
        prev = (pos, q, sg)
        ts["t"].append(sim.t); ts["N"].append(len(q))
        ts["Q2"].append(float(np.rint(Q2))); ts["Q2_err"].append(float(abs(Q2 - np.rint(Q2))))
        ts["min_Psi"].append(float(nPsi.min())); ts["min_A"].append(float(np.abs(sim.A).min()))
        if n % (a.steps // 8) == 0:
            print(f"  t={sim.t:6.1f} N={len(q):4d}  skyrmion Q2={Q2:+.6f}  min|Psi|={nPsi.min():.3f}  "
                  f"min|A|={np.abs(sim.A).min():.3f}  max|h|={np.abs(sim.h).max():.3f}", flush=True)

    W = cgl.plaquette_winding(sim.A)
    nvec, nPsi = unit_vector(sim.A, sim.h)
    Om = solid_angle_density(nvec)
    cs = core_stokes(W, Om, sim.h, a.R)
    T = {k: np.array(v) for k, v in ts.items()}
    late = T["t"] > a.track_from
    r = np.abs(sim.A)
    core_mask = np.zeros_like(r, bool); core_mask[np.nonzero(W)] = True
    res = dict(
        params=vars(a), final_N=int(len(cs)), total_winding=int(W.sum()),
        skyrmion_charge_Q2_final=float(Om.sum() / (4 * np.pi)),
        Q2_max_deviation_from_integer=float(T["Q2_err"].max()),
        min_Psi_over_run_late=float(T["min_Psi"][late].min()),
        min_A_over_run_late=float(T["min_A"][late].min()),
        h_rms_bulk=float(np.sqrt((sim.h[r > 0.6] ** 2).mean())),
        h_abs_at_cores_mean=float(np.abs(sim.h[core_mask]).mean()) if core_mask.any() else None,
        stokes_flux_per_core_mean_abs=float(np.abs(cs[:, 2]).mean()) if len(cs) else None,
        stokes_flux_per_core_std_abs=float(np.abs(cs[:, 2]).std()) if len(cs) else None,
        stokes_sign_rule_W_times_sgnh_matches=float(np.mean(np.sign(cs[:, 2]) == cs[:, 0] * cs[:, 1])) if len(cs) else None,
        escape_up_fraction=float(np.mean(cs[:, 1] > 0)) if len(cs) else None,
        core_central_plaquette_flux_fraction_median=float(np.nanmedian(core_peak_fraction(W, Om, a.R))) if len(cs) else None,
        Q2_changes_late=int(np.count_nonzero(np.diff(T["Q2"][late]))),
        core_bit_checks=cont_tot, core_bit_flips=flips_tot,
        core_bit_flip_rate=flips_tot / max(cont_tot, 1),
    )
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=float)
    np.savez_compressed(os.path.join(a.out, "final_field.npz"), A=sim.A, h=sim.h, t=sim.t)

    fig, axs = plt.subplots(1, 3, figsize=(18, 6.2))
    viz.draw_field(axs[0], sim.A, W, f"A: hue=phase, brightness=|A|   t={sim.t:.0f}")
    hm = np.abs(sim.h).max()
    im = axs[1].imshow(sim.h, origin="lower", cmap="RdBu_r", vmin=-hm, vmax=hm)
    axs[1].set_title("h: the extra dimension (lives only at the voids)"); fig.colorbar(im, ax=axs[1], fraction=0.046)
    om = np.percentile(np.abs(Om), 99.5)
    im = axs[2].imshow(Om, origin="lower", cmap="PuOr", vmin=-om, vmax=om)
    axs[2].set_title(f"Ω = da (smooth 2-form);  ΣΩ/4π = {Om.sum()/(4*np.pi):+.4f}")
    fig.colorbar(im, ax=axs[2], fraction=0.046)
    for ax in axs[1:]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "lift.png"), dpi=110); plt.close(fig)

    # core zoom: |A|, h, |Psi|, n_z  (spectral upsampling for smoothness)
    if len(cs):
        cy, cx = viz.most_isolated(cgl.defect_positions(W)[0], a.N)
        sh = (a.N // 2 - int(cy), a.N // 2 - int(cx))
        f, half = 8, 6
        UA = viz.spectral_upsample(np.roll(sim.A, sh, (0, 1)), f)
        Uh = viz.spectral_upsample(np.roll(sim.h, sh, (0, 1)) + 0j, f).real
        c0 = (a.N // 2) * f
        sl = slice(c0 - half * f, c0 + (half + 1) * f)
        sA, sh_ = UA[sl, sl], Uh[sl, sl]
        nP = np.sqrt(np.abs(sA) ** 2 + sh_**2)
        ext = [-half, half + 1, -half, half + 1]
        fig, axs = plt.subplots(1, 4, figsize=(17, 4))
        for ax, arr, name, cm in ((axs[0], np.abs(sA), "|A|  (→0 at core)", "viridis"),
                                  (axs[1], sh_, "h  (rises exactly where |A| falls)", "RdBu_r"),
                                  (axs[2], nP, "|Ψ| = sqrt(|A|²+h²)  (never 0)", "viridis"),
                                  (axs[3], sh_ / nP, "n_z  (core sits at a pole of S²)", "RdBu_r")):
            kw = dict(vmin=0) if cm == "viridis" else dict(vmin=-np.abs(arr).max(), vmax=np.abs(arr).max())
            im = ax.imshow(arr, origin="lower", extent=ext, cmap=cm, **kw)
            ax.contour(sA.real, levels=[0], colors="k", linewidths=0.7, extent=ext)
            ax.contour(sA.imag, levels=[0], colors="w", linewidths=0.7, linestyles="--", extent=ext)
            ax.set_title(name, fontsize=9); fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "lift_core_zoom.png"), dpi=120); plt.close(fig)

    print(json.dumps({k: v for k, v in res.items() if k != "params"}, indent=1, default=float))
    return res


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--b", type=float, default=2.0)
    p.add_argument("--c", type=float, default=-1.0)
    p.add_argument("--mu", type=float, default=0.6, help="growth rate of the extra component h")
    p.add_argument("--beta", type=float, default=1.2, help="cross coupling: h suppressed where beta|A|^2 > mu")
    p.add_argument("--D", type=float, default=0.05, help="diffusivity of h")
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--R", type=int, default=4, help="box half-width for per-core Stokes flux")
    p.add_argument("--track-from", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/lift")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
