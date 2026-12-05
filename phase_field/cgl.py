"""Tier 1 core: 2-D complex Ginzburg-Landau field, ETD2 pseudo-spectral integrator,
defect (void) detection by plaquette winding, and the measurements of the brief.

    dA/dt = A + (1 + i b) lap A - (1 + i c) |A|^2 A      (periodic N x N grid)

Only numpy is required.
"""
import numpy as np

TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------
# Integrator
# ----------------------------------------------------------------------------
def _phi12(z, M=64):
    """phi1(z)=(e^z-1)/z, phi2(z)=(e^z-1-z)/z^2 for complex arrays z, evaluated
    stably via the Kassam-Trefethen contour average (no 0/0 near z=0)."""
    r = np.exp(1j * TWO_PI * (np.arange(M) + 0.5) / M)
    zz = z[..., None] + r
    ez = np.exp(zz)
    phi1 = np.mean((ez - 1.0) / zz, axis=-1)
    phi2 = np.mean((ez - 1.0 - zz) / zz**2, axis=-1)
    return phi1, phi2


class CGL:
    """Pseudo-spectral ETD2 (Cox-Matthews) integrator for the 2-D CGL equation.

    Linear part  L = 1 - (1+ib) k^2  is integrated exactly in Fourier space;
    nonlinear part  -(1+ic)|A|^2 A  is treated explicitly with 2nd-order ETD.
    `c` may be a scalar or an N x N array (used by Tier 2)."""

    def __init__(self, N=256, b=2.0, c=-1.0, dt=0.05, dx=1.0):
        self.N, self.b, self.dt, self.dx = N, b, dt, dx
        self.c = c
        k = TWO_PI * np.fft.fftfreq(N, d=dx)
        KX, KY = np.meshgrid(k, k, indexing="xy")
        self.k2 = KX**2 + KY**2
        L = 1.0 - (1.0 + 1j * b) * self.k2
        z = L * dt
        self.E = np.exp(z)
        p1, p2 = _phi12(z)
        self.f1 = dt * p1          # (e^{Lh}-1)/L
        self.f2 = dt * p2          # (e^{Lh}-1-Lh)/(h L^2)
        self.A = None
        self.t = 0.0
        self._Nprev = None

    def nonlinear_hat(self, A):
        return np.fft.fft2(-(1.0 + 1j * self.c) * (np.abs(A) ** 2) * A)

    def set_field(self, A):
        self.A = np.asarray(A, dtype=complex).copy()
        self._Nprev = None
        self.t = 0.0

    def step(self):
        Ah = np.fft.fft2(self.A)
        Nn = self.nonlinear_hat(self.A)
        if self._Nprev is None:     # first step: ETD1
            Ah = self.E * Ah + self.f1 * Nn
        else:                        # ETD2
            Ah = self.E * Ah + self.f1 * Nn + self.f2 * (Nn - self._Nprev)
        self._Nprev = Nn
        self.A = np.fft.ifft2(Ah)
        self.t += self.dt
        return self.A


# ----------------------------------------------------------------------------
# Initial conditions
# ----------------------------------------------------------------------------
def init_noise(N, amp=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    return amp * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))


def init_shear(N, m=8, amp_noise=1e-3, seed=0):
    """Imposed shear seam: phase gradient +q in y for the left half, -q for the
    right half (q = 2 pi m / N so it is periodic). The gradient jumps across the
    lines x = N/2 and x = 0 (periodic image). Amplitude is set to the plane-wave
    value sqrt(1 - q^2) and a little noise is added to break symmetry."""
    q = TWO_PI * m / N
    y, x = np.mgrid[0:N, 0:N]
    sgn = np.where(x < N // 2, 1.0, -1.0)
    A = np.sqrt(max(1.0 - q**2, 1e-3)) * np.exp(1j * sgn * q * y)
    return A + init_noise(N, amp_noise, seed)


# ----------------------------------------------------------------------------
# Defects (voids) and winding
# ----------------------------------------------------------------------------
def wrap(d):
    """Wrap phase differences into (-pi, pi]."""
    return -((-d + np.pi) % TWO_PI - np.pi)


def plaquette_winding(A, return_raw=False):
    """Winding number of each unit plaquette (i,j)->(i,j+1)->(i+1,j+1)->(i+1,j),
    periodic. Array index [i, j] = [y, x]. Returns integer array W and, if asked,
    the raw (unrounded) loop sum / 2pi so integrality can be checked."""
    th = np.angle(A)
    thx = np.roll(th, -1, axis=1)               # (i, j+1)
    thxy = np.roll(thx, -1, axis=0)             # (i+1, j+1)
    thy = np.roll(th, -1, axis=0)               # (i+1, j)
    s = wrap(thx - th) + wrap(thxy - thx) + wrap(thy - thxy) + wrap(th - thy)
    raw = s / TWO_PI
    W = np.rint(raw).astype(int)
    return (W, raw) if return_raw else W


def defect_positions(W):
    """(y, x) plaquette centres and charges of nonzero-winding plaquettes."""
    iy, ix = np.nonzero(W)
    pos = np.stack([iy + 0.5, ix + 0.5], axis=1)
    return pos, W[iy, ix]


def block_average(A, eps):
    N = A.shape[0]
    assert N % eps == 0, "eps must divide N"
    n = N // eps
    return A.reshape(n, eps, n, eps).mean(axis=(1, 3))


def count_vs_resolution(A, eps_list):
    """N(eps): number of defects after block-averaging A at scale eps."""
    out = []
    for e in eps_list:
        W = plaquette_winding(block_average(A, e))
        out.append(int(np.count_nonzero(W)))
    return out


def core_diagnostics(A, W):
    """Criterion 4: at each core r -> 0 while A stays smooth.
    Returns (median over cores of min corner |A|) / (median |A| over grid), and
    (max |dA| across any edge touching a core) / (max |dA| over the whole grid),
    plus the max |dA| itself. Smooth field <=> no edge jump at cores bigger than
    the field's ordinary variation."""
    r = np.abs(A)
    iy, ix = np.nonzero(W)
    if len(iy) == 0:
        return dict(core_r_ratio=np.nan, core_jump_ratio=np.nan, max_edge_jump=np.nan)
    N = A.shape[0]
    corners = [(iy, ix), (iy, (ix + 1) % N), ((iy + 1) % N, (ix + 1) % N), ((iy + 1) % N, ix)]
    rc = np.min([r[c] for c in corners], axis=0)
    dAx = np.abs(np.roll(A, -1, 1) - A)
    dAy = np.abs(np.roll(A, -1, 0) - A)
    gmax = max(dAx.max(), dAy.max())
    core_jump = max(dAx[iy, ix].max(), dAy[iy, ix].max(),
                    dAx[(iy + 1) % N, ix].max(), dAy[iy, (ix + 1) % N].max())
    return dict(core_r_ratio=float(np.median(rc) / np.median(r)),
                core_jump_ratio=float(core_jump / gmax),
                max_edge_jump=float(gmax),
                median_r=float(np.median(r)))


def subcell_zero_check(A, W):
    """Bilinear interpolation of Re A and Im A inside each defect plaquette:
    count how many plaquettes contain a point where both vanish (a true zero of
    the smooth field). Returns fraction of cores with an interior zero."""
    iy, ix = np.nonzero(W)
    if len(iy) == 0:
        return np.nan
    N = A.shape[0]
    a00 = A[iy, ix]; a10 = A[iy, (ix + 1) % N]
    a11 = A[(iy + 1) % N, (ix + 1) % N]; a01 = A[(iy + 1) % N, ix]
    # solve bilinear f(u,v)=0 on a coarse sample grid + Newton polish
    found = 0
    for k in range(len(iy)):
        f = lambda u, v: ((1 - u) * (1 - v) * a00[k] + u * (1 - v) * a10[k]
                          + u * v * a11[k] + (1 - u) * v * a01[k])
        u, v = 0.5, 0.5
        for _ in range(30):
            F = f(u, v)
            Fu = (1 - v) * (a10[k] - a00[k]) + v * (a11[k] - a01[k])
            Fv = (1 - u) * (a01[k] - a00[k]) + u * (a11[k] - a10[k])
            J = np.array([[Fu.real, Fv.real], [Fu.imag, Fv.imag]])
            try:
                du, dv = np.linalg.solve(J, [-F.real, -F.imag])
            except np.linalg.LinAlgError:
                break
            u, v = u + du, v + dv
        if -1e-6 <= u <= 1 + 1e-6 and -1e-6 <= v <= 1 + 1e-6 and abs(f(u, v)) < 1e-8:
            found += 1
    return found / len(iy)


# ----------------------------------------------------------------------------
# Birth / death tracking (pair events)
# ----------------------------------------------------------------------------
def _pdist(P, Q, N):
    """Periodic distance matrix between point sets P (n,2) and Q (m,2)."""
    if len(P) == 0 or len(Q) == 0:
        return np.zeros((len(P), len(Q)))
    d = np.abs(P[:, None, :] - Q[None, :, :])
    d = np.minimum(d, N - d)
    return np.sqrt((d**2).sum(-1))


def _unmatched(Pold, Pnew, N, R):
    """One-to-one greedy nearest matching within R between old and new points.
    Returns indices of unmatched new points (births) and unmatched old (deaths)."""
    D = _pdist(Pnew, Pold, N)
    used_n, used_o = set(), set()
    if D.size:
        order = np.argsort(D, axis=None)
        for flat in order:
            i, j = np.unravel_index(flat, D.shape)
            if D[i, j] > R:
                break
            if i in used_n or j in used_o:
                continue
            used_n.add(i); used_o.add(j)
    new_un = [i for i in range(len(Pnew)) if i not in used_n]
    old_un = [j for j in range(len(Pold)) if j not in used_o]
    return np.array(new_un, int), np.array(old_un, int)


def _pair_up(Pp, Pm, N, R):
    """Greedily pair + and - points; return (#pairs within R, #unpaired)."""
    if len(Pp) == 0 or len(Pm) == 0:
        return 0, len(Pp) + len(Pm)
    D = _pdist(Pp, Pm, N)
    pairs = 0
    used_p, used_m = set(), set()
    for flat in np.argsort(D, axis=None):
        i, j = np.unravel_index(flat, D.shape)
        if D[i, j] > R:
            break
        if i in used_p or j in used_m:
            continue
        used_p.add(i); used_m.add(j); pairs += 1
    return pairs, len(Pp) + len(Pm) - 2 * pairs


class EventTracker:
    """Compares consecutive defect sets. A defect is 'continued' if a same-sign
    defect sat within R_track cells on the previous check. Unmatched new defects
    are births, unmatched old ones are deaths. Births/deaths are then paired
    +/- within R_pair to test that they occur strictly as pairs."""

    def __init__(self, N, R_track=1.5, R_pair=4.0, R_hop=6.0):
        self.N, self.Rt, self.Rp, self.Rh = N, R_track, R_pair, R_hop
        self.prev = None
        self.log = []          # (t, kind, n_pairs, n_unpaired, positions)
        self.totals = dict(births=0, deaths=0, birth_pairs=0, death_pairs=0,
                           birth_unpaired=0, death_unpaired=0, hops=0)

    def update(self, t, W):
        pos, q = defect_positions(W)
        cur = {+1: pos[q > 0], -1: pos[q < 0]}
        if self.prev is not None:
            born, died = {}, {}
            for s in (+1, -1):
                nb, od = _unmatched(self.prev[s], cur[s], self.N, self.Rt)
                b, d = cur[s][nb], self.prev[s][od]
                # second pass: a same-sign birth+death a few cells apart in one
                # step is a fast-moving defect (a 'hop'), not a creation event
                hb, hd = _unmatched(d, b, self.N, self.Rh)
                self.totals["hops"] += len(b) - len(hb)
                born[s], died[s] = b[hb], d[hd]
            for kind, d in (("birth", born), ("death", died)):
                n = len(d[1]) + len(d[-1])
                if n == 0:
                    continue
                pr, un = _pair_up(d[1], d[-1], self.N, self.Rp)
                self.log.append((t, kind, pr, un))
                self.totals[kind + "s"] += n
                self.totals[kind + "_pairs"] += pr
                self.totals[kind + "_unpaired"] += un
        self.prev = cur
