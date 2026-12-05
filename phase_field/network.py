"""A working model of the branching rules (not a schematic): every number here is computed.

STATE. A tree of nodes. Each node lives in its own 3-sphere: a unit vector z = (z1, z2) in C^2.
arg z1 is its toroidal phase, arg z2 its poloidal phase. A node has flux phi, two rates
(w_t, w_p), and an opening weight a in (0, 1] (how far the branch has opened).

RULES (owner's):
  1. each node turns freely in its own 3-sphere at its two rates;
  2. a child k is joined to its parent by a 120-degree transition U_k about leg k of the
     tetrahedron (U_k^3 = -1); states are compared only after transport by U_k;
  3. where shear exceeds the threshold, three branches open, with unequal flux;
  4. a branch opens only while shear is there and closes when it relaxes;
  5. the measuring loop reads phase as the product of each step with the step before
     (Bargmann product): B = <z_r|w_1><w_1|w_2><w_2|w_3><w_3|z_r>,  w_k = U_k z_k.

CHOICES (mine, flagged):
  - shear source: the root is pulled toward the surface flow, which slips at rate dw;
  - coupling: dz_i = K * sum_j a_j phi_j (T z_j - <z_i, T z_j> z_i)   (flux-weighted pull);
  - shear at a node: s = flux-weighted mean over neighbours of sqrt(1 - |<z_i, T z_j>|^2)
    (open branches share the strain in proportion to the flux they carry);
  - opening: children start at a = a0 and grow  da/dt = sigma a (1 - a),
    sigma = mu - beta (1 - s^2) of the PARENT (the measured escape rate; q* = sqrt(1 - mu/beta));
    a child whose a falls below 0.01 closes and its subtree is removed;
  - flux split: shares 1 + c*cos(arg z1_parent + 2 pi k / 3) (normalised), c = imbalance;
    children carry half the parent's flux between them;
  - rates: a child spins faster when it carries less flux, w ~ (phi_parent / phi_child)^0.5,
    with its poloidal rate scaled by a branch-specific factor (1 + 0.15 (k - 1)).

python network.py               -> phase diagram + example runs in out/network/
"""
import json
import os

import numpy as np

TAU = 2 * np.pi
UP, RHO = 1 / 3, np.sqrt(8) / 3
LEGS = np.array([[RHO * np.cos(k * TAU / 3), RHO * np.sin(k * TAU / 3), UP] for k in range(3)])
PAULI = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


def U_leg(k):
    """120-degree SU(2) rotation about tetrahedral leg k: cos60 I - i sin60 (n.sigma)."""
    n = LEGS[k]
    return np.cos(np.pi / 3) * np.eye(2) - 1j * np.sin(np.pi / 3) * sum(n[i] * PAULI[i] for i in range(3))


U = [U_leg(k) for k in range(3)]
UH = [u.conj().T for u in U]


class Network:
    def __init__(self, dw=0.6, K=0.8, Ks=1.0, imbalance=0.5, a0=0.05, mu=0.85, beta=1.0,
                 max_depth=4, phi_min=0.002, w_t=1.0, w_p=np.sqrt(3) / 2, seed=0):
        self.p = dict(dw=dw, K=K, Ks=Ks, imbalance=imbalance, a0=a0, mu=mu, beta=beta,
                      max_depth=max_depth, phi_min=phi_min)
        z = np.array([0.6 + 0.2j, -0.5 + 0.4j])          # same start state as the browser model
        self.nodes = [dict(z=z / np.linalg.norm(z), wt=w_t, wp=w_p, phi=1.0, a=1.0, parent=None,
                           k=None, depth=0, kids=[], alive=True, s=0.0, born=0.0)]
        self.t = 0.0
        self.events = []
        self.w_surf = w_t + dw          # surface flow slips against the vortex at rate dw

    # --- helpers -------------------------------------------------------------------------
    def alive(self):
        return [i for i, n in enumerate(self.nodes) if n["alive"]]

    def surface_state(self):
        return np.array([np.exp(-1j * self.w_surf * self.t), 0.3 * np.exp(-1j * 0.5 * self.w_surf * self.t)]) / np.sqrt(1.09)

    def neighbours(self, i):
        """(state transported into i's frame, weight) for each live neighbour of i."""
        n, out = self.nodes[i], []
        if n["parent"] is not None:
            par = self.nodes[n["parent"]]
            out.append((UH[n["k"]] @ par["z"], par["phi"] * par["a"]))
        for c in n["kids"]:
            ch = self.nodes[c]
            if ch["alive"]:
                out.append((U[ch["k"]] @ ch["z"], ch["phi"] * ch["a"]))
        return out

    def spawn(self, i):
        n = self.nodes[i]
        n["opened"] = True
        c = self.p["imbalance"]
        sh = np.array([1 + c * np.cos(np.angle(n["z"][0]) + TAU * k / 3) for k in range(3)])
        sh = sh / sh.sum()
        for k in range(3):
            phi = 0.5 * n["phi"] * sh[k]
            if phi < self.p["phi_min"]:
                continue
            r = np.sqrt(n["phi"] / phi)
            self.nodes.append(dict(z=UH[k] @ n["z"], wt=n["wt"] * r ** 0.5,
                                   wp=n["wp"] * r ** 0.5 * (1 + 0.15 * (k - 1)), phi=phi, a=self.p["a0"],
                                   parent=i, k=k, depth=n["depth"] + 1, kids=[], alive=True, s=0.0, born=self.t))
            n["kids"].append(len(self.nodes) - 1)
        if n["kids"]:
            self.events.append((round(self.t, 2), "open", i))

    def close(self, i):
        stack = [i]
        while stack:
            j = stack.pop()
            self.nodes[j]["alive"] = False
            stack += [c for c in self.nodes[j]["kids"] if self.nodes[c]["alive"]]
        par = self.nodes[self.nodes[i]["parent"]]
        par["kids"] = [c for c in par["kids"] if self.nodes[c]["alive"]]
        if not par["kids"]:
            par["opened"] = False            # it may open again later
        self.events.append((round(self.t, 2), "close", i))

    # --- dynamics ------------------------------------------------------------------------
    def step(self, dt=0.01):
        P = self.p
        live = self.alive()
        dz = {}
        for i in live:
            n = self.nodes[i]
            z = n["z"]
            d = -1j * np.array([n["wt"] * z[0], n["wp"] * z[1]])
            nb = self.neighbours(i)
            if i == 0:
                nb = nb + [(self.surface_state(), P["Ks"] / P["K"])]
            sh, ws = 0.0, 0.0
            for w, wt in nb:
                ip = np.vdot(z, w)
                d += P["K"] * wt * (w - ip * z)
                sh += wt * np.sqrt(max(0.0, 1 - abs(ip) ** 2)); ws += wt
            n["s"] = float(sh / ws) if ws > 0 else 0.0      # strain shared by flux carried
            dz[i] = d
        for i in live:
            z = self.nodes[i]["z"] + dt * dz[i]
            self.nodes[i]["z"] = z / np.linalg.norm(z)
        # opening / closing
        for i in live:
            n = self.nodes[i]
            if not n["alive"]:
                continue
            sigma = P["mu"] - P["beta"] * (1 - n["s"] ** 2)
            live_kids = [c for c in n["kids"] if self.nodes[c]["alive"]]
            if not n.get("opened") and sigma > 0 and n["depth"] < P["max_depth"] and n["a"] > 0.5:
                self.spawn(i)
            for c in live_kids:
                ch = self.nodes[c]
                ch["a"] += dt * sigma * ch["a"] * (1 - ch["a"])
                if ch["a"] < 0.01:
                    self.close(c)
        self.t += dt

    def bargmann(self):
        """Phase the measuring loop reads around the root's three children (None if not all open)."""
        r = self.nodes[0]
        kids = [c for c in r["kids"] if self.nodes[c]["alive"]]
        if len(kids) < 3:
            return None
        w = [U[self.nodes[c]["k"]] @ self.nodes[c]["z"] for c in kids]
        B = np.vdot(r["z"], w[0]) * np.vdot(w[0], w[1]) * np.vdot(w[1], w[2]) * np.vdot(w[2], r["z"])
        return float(np.angle(B))


def classify(sig, dt):
    """Spectrum of the root signal: number of sharp lines and spectral entropy."""
    x = sig - sig.mean()
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    P = P[1:] / P[1:].sum()
    H = float(-(P * np.log(P + 1e-30)).sum() / np.log(len(P)))
    peaks = int(((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:]) & (P[1:-1] > 0.02)).sum())
    kind = "locked/periodic" if peaks <= 2 and H < 0.25 else ("quasi-periodic" if H < 0.45 else "aperiodic")
    return kind, peaks, H


def run(T=200.0, dt=0.01, record_every=10, **kw):
    net = Network(**kw)
    rec = {k: [] for k in ("t", "open", "depth", "s_root", "B", "sig")}
    for n in range(int(T / dt)):
        net.step(dt)
        if n % record_every == 0:
            live = net.alive()
            rec["t"].append(net.t)
            rec["open"].append(sum(1 for i in live if net.nodes[i]["a"] > 0.5))
            rec["depth"].append(max(net.nodes[i]["depth"] for i in live))
            rec["s_root"].append(net.nodes[0]["s"])
            B = net.bargmann(); rec["B"].append(np.nan if B is None else B)
            rec["sig"].append(net.nodes[0]["z"][0].real)
    R = {k: np.array(v) for k, v in rec.items()}
    late = R["t"] > T / 2
    kind, peaks, H = classify(R["sig"][late], dt * record_every)
    return net, R, dict(kind=kind, peaks=peaks, entropy=H,
                        open_mean_late=float(R["open"][late].mean()),
                        depth_max=int(R["depth"].max()),
                        s_root_late=float(R["s_root"][late].mean()),
                        n_open_events=sum(1 for e in net.events if e[1] == "open"),
                        n_close_events=sum(1 for e in net.events if e[1] == "close"))


def check_algebra():
    out = {}
    for k in range(3):
        out[f"U{k}^3 = -1"] = bool(np.allclose(np.linalg.matrix_power(U[k], 3), -np.eye(2)))
        out[f"U{k}^6 = +1"] = bool(np.allclose(np.linalg.matrix_power(U[k], 6), np.eye(2)))
    out["U0 U1 != U1 U0"] = bool(not np.allclose(U[0] @ U[1], U[1] @ U[0]))
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("out/network", exist_ok=True)
    alg = check_algebra()
    print("algebra:", alg)

    dws = [0.0, 0.1, 0.2, 0.3, 0.6, 1.0, 1.5]
    Ks = [0.3, 0.8, 1.6]
    grid = {}
    for K in Ks:
        for dw in dws:
            _, R, m = run(T=200, dt=0.02, dw=dw, K=K)
            grid[(K, dw)] = m
            print(f"K={K} dw={dw}: {m}")
    json.dump({"algebra": alg, "grid": {f"K={k[0]},dw={k[1]}": v for k, v in grid.items()}},
              open("out/network/phase_diagram.json", "w"), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for K, c in zip(Ks, ["#1c7ed6", "#2b8a3e", "#d9480f"]):
        axs[0].plot(dws, [grid[(K, d)]["open_mean_late"] for d in dws], "o-", color=c, label=f"K = {K}")
        axs[1].plot(dws, [grid[(K, d)]["entropy"] for d in dws], "o-", color=c, label=f"K = {K}")
    axs[0].set_xlabel("surface slip Δω (shear drive)"); axs[0].set_ylabel("open branches (late mean)")
    axs[1].set_xlabel("surface slip Δω"); axs[1].set_ylabel("spectral entropy of root signal")
    for a in axs:
        a.legend(frameon=False); a.grid(alpha=.25)
    fig.suptitle("Network model: how much branching the shear drive opens, and how regular the root's motion is")
    fig.tight_layout(); fig.savefig("out/network/phase_diagram.png", dpi=120)
