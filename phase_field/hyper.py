"""Tier 3 (research sketch): nonlinear hypergraph Laplacian, its eigenvectors, and a
nonlinear 'antieigen' (most-turned state) found by descent.

Operator (Chan-Louis-Tang-Zhang style, unnormalised). For each hyperedge e with
weight w_e, at state x let S_e = argmax_{v in e} x_v, I_e = argmin. Then
    L(x) = sum_e w_e (max_e x - min_e x) (u_{S_e} - u_{I_e}),   u_S = 1_S/|S|.
Ties are split evenly (CLTZ resolve ties with a flow LP; this simplification is
exact away from ties, which is where the descent lives). Inside a region where the
active sets sigma = {(S_e, I_e)} are fixed, L(x) = M_sigma x with
    M_sigma = sum_e w_e (u_S - u_I)(u_S - u_I)^T    (symmetric PSD, a graph Laplacian)
so L is piecewise linear. L(x) is always orthogonal to 1; we work on 1-perp.

Metric (pinned, the brief's caveat 1): 'euclid' uses <x,y> = x.y; 'degree' uses
<x,y>_D = x^T D y with the operator D^{-1} L (self-adjoint in that metric). Both are
handled by whitening y = D^{1/2} x, T(y) = D^{-1/2} L(D^{-1/2} y).

Eigen:      nonlinear inverse-power  y <- M_sigma(y)^+ y  (and power y <- T(y)),
            residual |T(y) - R(y) y| / |T(y)|, R = Rayleigh quotient.
Antieigen:  minimise mu(y) = <T y, y> / (|T y| |y|) over y in 1-perp by projected
            gradient descent with exact in-piece gradient; log every active-set switch.
            Compare with Gustafson's linear antieigenvalue of the final piece,
            mu_lin = 2 sqrt(l_1 l_n)/(l_1 + l_n) on 1-perp, to see whether the
            nonlinear minimum is interior to a piece or sits on a switching surface.

python hyper.py --n 12 --m 10 --metric euclid --out out/hyper
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def random_hypergraph(n, m, kmin=2, kmax=4, seed=0):
    rng = np.random.default_rng(seed)
    while True:
        E = [tuple(sorted(rng.choice(n, rng.integers(kmin, kmax + 1), replace=False))) for _ in range(m)]
        # connectivity check via union-find
        par = list(range(n))
        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for e in E:
            for v in e[1:]:
                par[f(v)] = f(e[0])
        if len({f(v) for v in range(n)}) == 1:
            return E, np.ones(m)


class HyperLaplacian:
    def __init__(self, n, E, w, metric="euclid", tol=1e-10):
        self.n, self.E, self.w, self.tol = n, E, w, tol
        deg = np.zeros(n)
        for e, we in zip(E, w):
            deg[list(e)] += we
        d = deg if metric == "degree" else np.ones(n)
        self.s, self.si = np.sqrt(d), 1 / np.sqrt(d)      # D^{1/2}, D^{-1/2}
        u = self.s / np.linalg.norm(self.s)                # null direction in y-space
        self.P = np.eye(n) - np.outer(u, u)                # projector onto 1-perp (whitened)

    def active(self, x):
        sig = []
        for e in self.E:
            xe = x[list(e)]
            S = tuple(v for v in e if x[v] >= xe.max() - self.tol)
            I = tuple(v for v in e if x[v] <= xe.min() + self.tol)
            sig.append((S, I))
        return tuple(sig)

    def M_x(self, sig):
        """Matrix of the piece in x-space."""
        M = np.zeros((self.n, self.n))
        for (S, I), we in zip(sig, self.w):
            if set(S) == set(I):
                continue
            u = np.zeros(self.n); u[list(S)] += 1 / len(S); u[list(I)] -= 1 / len(I)
            M += we * np.outer(u, u)
        return M

    def piece(self, y):
        """Whitened piece matrix T_sigma and the active set at y."""
        x = self.si * y
        sig = self.active(x)
        return (self.si[:, None] * self.M_x(sig) * self.si[None, :]), sig

    def T(self, y):
        return self.piece(y)[0] @ y


def rayleigh(H, y):
    return float(y @ H.T(y) / (y @ y))


def mu(H, y):
    Ty = H.T(y)
    return float(Ty @ y / (np.linalg.norm(Ty) * np.linalg.norm(y)))


def eigen_search(H, rng, restarts=40, iters=300, mode="inverse"):
    found = []
    for _ in range(restarts):
        y = H.P @ rng.standard_normal(H.n); y /= np.linalg.norm(y)
        for _ in range(iters):
            M, _ = H.piece(y)
            z = (np.linalg.pinv(H.P @ M @ H.P) @ y) if mode == "inverse" else M @ y
            z = H.P @ z
            nz = np.linalg.norm(z)
            if nz < 1e-14:
                break
            z /= nz
            if np.linalg.norm(z - y) < 1e-12:
                y = z; break
            y = z
        Ty = H.T(y); lam = rayleigh(H, y)
        res = np.linalg.norm(Ty - lam * y) / max(np.linalg.norm(Ty), 1e-14)
        found.append((lam, res, y))
    # keep converged, distinct eigenvalues
    good = sorted([f for f in found if f[1] < 1e-6], key=lambda f: f[0])
    uniq = []
    for f in good:
        if not uniq or abs(f[0] - uniq[-1][0]) > 1e-6:
            uniq.append(f)
    return uniq, found


def rayleigh_descent(H, y0, iters=3000, lr=0.1):
    """Minimise R(y) = <T y, y>/|y|^2 on 1-perp (CLTZ: min R = lambda_2 of L_H).
    Exact in-piece gradient 2(My - R y), projected, with backtracking."""
    y = H.P @ y0; y /= np.linalg.norm(y)
    for _ in range(iters):
        M, _ = H.piece(y)
        R = y @ M @ y
        g = H.P @ (2 * (M @ y - R * y))
        if np.linalg.norm(g) < 1e-10:
            break
        step = lr
        while True:
            z = H.P @ (y - step * g); z /= np.linalg.norm(z)
            if rayleigh(H, z) < R - 1e-4 * step * (g @ g) or step < 1e-10:
                break
            step /= 2
        y = z
    Ty = H.T(y); lam = rayleigh(H, y)
    return lam, float(np.linalg.norm(Ty - lam * y) / max(np.linalg.norm(Ty), 1e-14)), y


def linear_antieig(M, P):
    """Gustafson antieigenvalue of PSD M restricted to range(P) (1-perp)."""
    Q = np.linalg.svd(P)[0][:, : P.shape[0] - 1]          # orthonormal basis of 1-perp
    lam, V = np.linalg.eigh(Q.T @ M @ Q)
    l1, ln = lam[0], lam[-1]
    if l1 <= 1e-12:
        return 0.0, lam
    return float(2 * np.sqrt(l1 * ln) / (l1 + ln)), lam


def antieigen_descent(H, y0, iters=4000, lr=0.05):
    y = H.P @ y0; y /= np.linalg.norm(y)
    hist, switches = [], []
    M, sig = H.piece(y)
    for k in range(iters):
        My = M @ y; p = np.linalg.norm(My); a = y @ My
        m = a / p                                           # |y| = 1
        g = 2 * My / p - a * (M @ My) / p**3 - a * y / p
        g = H.P @ g
        g -= (g @ y) * y                                    # tangent to the sphere
        step = lr
        while True:                                         # backtracking on the true mu
            z = y - step * g; z = H.P @ z; z /= np.linalg.norm(z)
            if mu(H, z) < m - 1e-4 * step * (g @ g) or step < 1e-8:
                break
            step /= 2
        y = z
        M2, sig2 = H.piece(y)
        if sig2 != sig:
            changed = sum(s1 != s2 for s1, s2 in zip(sig, sig2))
            switches.append((k, changed, mu(H, y)))
        M, sig = M2, sig2
        hist.append(mu(H, y))
        if np.linalg.norm(g) < 1e-9:
            break
    return y, np.array(hist), switches, M


def clique_M(H):
    """Linear reference: clique-expansion graph Laplacian (each hyperedge -> clique,
    weight w_e/(|e|-1)). Its Gustafson antieigenvalue is the linear benchmark."""
    M = np.zeros((H.n, H.n))
    for e, we in zip(H.E, H.w):
        k = len(e)
        for i in e:
            for j in e:
                if i < j:
                    u = np.zeros(H.n); u[i], u[j] = 1, -1
                    M += we / (k - 1) * np.outer(u, u)
    return M


def run(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    E, w = random_hypergraph(a.n, a.m, seed=a.seed)
    H = HyperLaplacian(a.n, E, w, metric=a.metric)

    low = sorted((rayleigh_descent(H, rng.standard_normal(a.n)) for _ in range(20)), key=lambda e: e[0])
    lam2 = low[0]
    eig_pow, _ = eigen_search(H, rng, mode="power")
    eigs = sorted({round(e[0], 6): e for e in eig_pow}.values(), key=lambda e: e[0])

    runs = []
    for r in range(a.restarts):
        y, hist, sw, M = antieigen_descent(H, rng.standard_normal(a.n), iters=a.iters)
        mu_lin, lam = linear_antieig(M, H.P)
        # is the final point strictly inside its piece? (margin to the nearest tie)
        x = H.si * y
        margin = min(min(np.sort(x[list(e)])[-1] - np.sort(x[list(e)])[-2],
                         np.sort(x[list(e)])[1] - np.sort(x[list(e)])[0]) for e in E)
        runs.append(dict(mu=float(hist[-1]), mu_lin_piece=mu_lin, n_switches=len(sw),
                         tie_margin=float(margin), y=y, hist=hist, sw=sw,
                         piece_rank=int(np.sum(lam > 1e-10))))
    runs.sort(key=lambda r: r["mu"])
    best = runs[0]

    res = dict(
        params=vars(a), hyperedges=[list(map(int, e)) for e in E], metric=a.metric,
        lambda2_min_rayleigh=lam2[0], lambda2_residual=lam2[1],
        lambda2_over_restarts=sorted(round(e[0], 5) for e in low),
        power_iteration_eigenvalues=[round(e[0], 6) for e in eigs],
        power_iteration_max_residual=max([float(e[1]) for e in eigs], default=None),
        linear_antieig_of_clique_expansion=linear_antieig(H.si[:, None] * clique_M(H) * H.si[None, :], H.P)[0],
        antieigen_best_mu=best["mu"],
        antieigen_best_linear_mu_of_its_piece=best["mu_lin_piece"],
        antieigen_best_on_switching_surface=bool(best["tie_margin"] < 1e-6),
        antieigen_best_tie_margin=best["tie_margin"],
        antieigen_mu_over_restarts=sorted(round(r["mu"], 5) for r in runs),
        switches_per_descent=[r["n_switches"] for r in runs],
        frac_restarts_ending_on_switching_surface=float(np.mean([r["tie_margin"] < 1e-6 for r in runs])),
        antieigen_state=(H.si * best["y"]).round(4).tolist(),
        rayleigh_at_antieigen=rayleigh(H, best["y"]),
    )
    json.dump(res, open(os.path.join(a.out, f"summary_{a.metric}.json"), "w"), indent=2, default=float)

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for r in runs[: min(8, len(runs))]:
        axs[0].plot(r["hist"], lw=0.9)
        for k, ch, m in r["sw"]:
            axs[0].plot(k, m, "k|", ms=6)
    axs[0].set_xscale("log"); axs[0].set_xlabel("descent step"); axs[0].set_ylabel("μ(x) = cos∠(x, L_H x)")
    axs[0].set_title("antieigen descent (ticks = active-set switches)", fontsize=9)
    axs[1].bar(range(a.n), H.si * best["y"], color="#c05621")
    axs[1].set_title(f"most-turned state  μ={best['mu']:.4f}  (linear μ of its piece={best['mu_lin_piece']:.4f})", fontsize=9)
    axs[1].set_xlabel("vertex")
    axs[2].bar(range(a.n), H.si * lam2[2], color="#2b6cb0")
    axs[2].set_title(f"λ₂ state (min Rayleigh)  λ={lam2[0]:.4f}  (residual {lam2[1]:.1e})", fontsize=9)
    axs[2].set_xlabel("vertex")
    fig.suptitle(f"Tier 3: hypergraph n={a.n}, m={a.m}, metric={a.metric}; λ₂={lam2[0]:.3f}; "
                 f"{len(eigs)} power-iteration eigenpairs in [{eigs[0][0]:.2f}, {eigs[-1][0]:.2f}]", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"hyper_{a.metric}.png"), dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k not in ("params", "antieigen_state", "hyperedges")}, indent=1))
    return res


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--m", type=int, default=10)
    p.add_argument("--metric", choices=["euclid", "degree"], default="euclid")
    p.add_argument("--restarts", type=int, default=30)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/hyper")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
