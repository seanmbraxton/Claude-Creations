"""A printable snapshot of a state the network model reaches (network.py).

The model is run to time T; its live tree is frozen and turned into one solid:
- base plate: the phase surface as relief (ridges where cos(phase) is high), spiralling into the
  vortex, with the shear seam;
- vortex axis, base torus (with spokes to the axis);
- one tetrahedral unit per node that has open branches; each branch torus sized by its flux
  (and how far it has opened), turned to its computed phase, and held to its leg by spokes;
- for a branch that has opened further: a throat into its tube and a smaller unit (scale 0.4).

Print rules: every rod >= 1.2 mm radius, every torus tube >= 1.1 mm, all parts touch, so the
union is one connected solid. Units: millimetres, z up.

python print_model.py   -> out/print/vortex_snapshot.stl and a preview PNG
"""
import json
import os

import numpy as np
import trimesh

import network as N

S = 14.0                  # mm per model unit
MIN_ROD, MIN_TUBE = 1.2, 1.1
TAU = 2 * np.pi
UP, RHO = 1 / 3, np.sqrt(8) / 3
LEGS = [np.array([0, -1.0, 0])] + [np.array([RHO * np.cos(k * TAU / 3), UP, RHO * np.sin(k * TAU / 3)]) for k in range(3)]
DIST = [2.0, 1.75, 1.5]
LAM = 0.4


def to_print(v):
    """model frame (y up) -> print frame (z up), in mm."""
    v = np.asarray(v, float)
    return np.array([v[0], -v[2], v[1]]) * S


def rot_from_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3) + 2 * np.outer([1, 0, 0], [1, 0, 0]) if abs(a[0]) < .9 else -np.eye(3) + 2 * np.outer([0, 1, 0], [0, 1, 0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def rot_y(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Frame:
    """Affine frame: x_world = o + s * R @ x_local (model units)."""
    def __init__(self, o=np.zeros(3), R=np.eye(3), s=1.0):
        self.o, self.R, self.s = np.asarray(o, float), np.asarray(R, float), float(s)

    def p(self, x):
        return self.o + self.s * self.R @ np.asarray(x, float)

    def d(self, x):
        v = self.R @ np.asarray(x, float)
        return v / np.linalg.norm(v)

    def child(self, o, R=np.eye(3), s=1.0):
        return Frame(self.p(o), self.R @ R, self.s * s)


parts = []


def rod(a, b, r_mm):
    A, B = to_print(a), to_print(b)
    if np.linalg.norm(B - A) < 1e-6:
        return
    parts.append(trimesh.creation.cylinder(radius=max(r_mm, MIN_ROD), segment=[A, B], sections=16))


def sphere(c, r_mm):
    m = trimesh.creation.icosphere(subdivisions=2, radius=r_mm); m.apply_translation(to_print(c)); parts.append(m)


def torus(F, R_model, r_model):
    """Torus in frame F: axis = F's local z, ring radius R, tube r (model units, scaled by F.s)."""
    Rm, rm = R_model * F.s * S, max(r_model * F.s * S, MIN_TUBE)
    m = trimesh.creation.torus(major_radius=Rm, minor_radius=rm, major_sections=72, minor_sections=18)
    # trimesh torus axis is z in its own frame; map local x,y,z through F.R then to print frame
    M = np.eye(4)
    Rw = F.R                                     # model-frame rotation of the torus local axes
    to_p = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])   # model -> print axes
    M[:3, :3] = to_p @ Rw
    M[:3, 3] = to_print(F.o)
    m.apply_transform(M)
    parts.append(m)
    return Rm, rm


def throat(F, length=0.7):
    """Funnel into the tube along local -z of frame F, as a solid of revolution."""
    ys = np.linspace(0, length, 20)
    rs = np.maximum(0.24 * np.exp(-ys / 0.3) * F.s * S, MIN_ROD)
    prof = np.column_stack([rs, ys * F.s * S])
    prof = np.vstack([[0, 0], prof, [0, prof[-1, 1]]])
    m = trimesh.creation.revolve(prof, sections=32)      # axis = +z (print units)
    d = to_print(F.d([0, 0, -1])) / S
    M = np.eye(4); M[:3, :3] = rot_from_to(np.array([0, 0, 1.0]), d); M[:3, 3] = to_print(F.o)
    m.apply_transform(M); parts.append(m)


def unit(net, i, F):
    """Tetrahedral unit for node i in frame F (local y = the node's axis)."""
    n = net.nodes[i]
    Fs = F.child(np.zeros(3), rot_y(np.angle(n["z"][0])))       # frame turned to the node's phase
    for j, L in enumerate(LEGS):
        rod(Fs.p([0, 0, 0]), Fs.p(L * (2.5 if j else 1.0)), (2.0 if j == 0 else 1.6) * max(Fs.s, .55))
    sphere(Fs.p([0, 0, 0]), 2.6 * max(Fs.s, .6))
    for c in n["kids"]:
        ch = net.nodes[c]
        if not ch["alive"]:
            continue
        L = LEGS[ch["k"] + 1]
        f = ch["phi"] / n["phi"]
        a = float(np.clip(ch["a"], 0, 1))
        sc = .25 + .75 * a
        Rm, rm = (.25 + 2.6 * f) * sc, (.05 + .45 * f) * sc
        Ft = Fs.child(L * DIST[ch["k"]], rot_from_to(np.array([0, 0, 1.0]), L))
        # turn the torus about its own axis to the child's toroidal phase
        c_, s_ = np.cos(np.angle(ch["z"][0])), np.sin(np.angle(ch["z"][0]))
        Ft = Ft.child(np.zeros(3), np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]))
        torus(Ft, Rm, rm)
        for q in range(3):                              # spokes from the leg to the ring
            ang = q * TAU / 3
            rod(Ft.p([0, 0, 0]), Ft.p([Rm * np.cos(ang), Rm * np.sin(ang), 0]), 0.9)
        if any(net.nodes[g]["alive"] for g in ch["kids"]):
            top = [Rm, 0, rm]
            throat(Ft.child(top))
            Fc = Ft.child([Rm, 0, rm - .5], rot_from_to(np.array([0, 1.0, 0]), np.array([0, 0, -1.0])), LAM)
            rod(Ft.p(top), Fc.p([0, 0, 0]), 1.2)
            unit(net, c, Fc)


def plate(net, size=7.0, n=150, base=3.0, relief=1.6):
    """Closed heightfield solid: phase relief on top, flat bottom, side walls."""
    xs = np.linspace(-size / 2, size / 2, n)
    X, Z = np.meshgrid(xs, xs)
    r = np.hypot(X, Z)
    s = net.nodes[0]["s"]
    th = np.arctan2(Z, X) + 1.1 * np.log(r + 1e-6) + 2.4 * s * Z * np.tanh(X / .15) * np.exp(-(Z / 2.2) ** 2)
    amp = np.tanh(r / .45)                         # relief fades into the vortex (|A| -> 0)
    H = base + relief * amp * (0.5 + 0.5 * np.cos(th))
    P = np.column_stack([X.ravel() * S, -Z.ravel() * S, H.ravel()])
    Pb = P.copy(); Pb[:, 2] = 0
    V = np.vstack([P, Pb]); off = len(P)
    F = []
    idx = lambda i, j: i * n + j
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            F += [[a, c, b], [a, d, c], [a + off, b + off, c + off], [a + off, c + off, d + off]]
    ring = [idx(0, j) for j in range(n)] + [idx(i, n - 1) for i in range(1, n)] + \
           [idx(n - 1, j) for j in range(n - 2, -1, -1)] + [idx(i, 0) for i in range(n - 2, 0, -1)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        F += [[a, a + off, b], [b, a + off, b + off]]
    m = trimesh.Trimesh(V, np.array(F), process=True)
    m.fix_normals()
    parts.append(m)


def build(T=150.0, dw=0.6, K=0.8, max_depth=2):
    net = N.Network(dw=dw, K=K, max_depth=max_depth)
    for _ in range(int(T / 0.02)):
        net.step(0.02)
    C0 = np.array([0, 2.3, 0])
    plate(net)
    rod([0, 0.15, 0], C0, 2.2)                                   # vortex axis (into the plate)
    Fb = Frame([0, 1.0, 0], rot_from_to(np.array([0, 0, 1.0]), np.array([0, 1.0, 0])))
    Rb, _ = torus(Fb, 1.35, .2)
    for q in range(4):
        ang = q * TAU / 4
        rod([0, 1.0, 0], [1.35 * np.cos(ang), 1.0, 1.35 * np.sin(ang)], 1.0)
    unit(net, 0, Frame(C0))
    live = net.alive()
    info = dict(T=T, dw=dw, K=K, max_depth=max_depth, open_nodes=sum(1 for i in live if net.nodes[i]["a"] > .5),
                live_nodes=len(live), root_shear=net.nodes[0]["s"],
                events=[list(e) for e in net.events])
    return net, info


if __name__ == "__main__":
    os.makedirs("out/print", exist_ok=True)
    net, info = build()
    for p in parts:
        if not p.is_watertight:
            p.fill_holes()
    try:
        solid = trimesh.boolean.union(parts, engine="manifold")
        how = "boolean union (manifold)"
    except Exception as e:      # fall back: overlapping closed shells, which slicers merge
        solid = trimesh.util.concatenate(parts)
        how = f"concatenated closed shells ({type(e).__name__})"
    solid.export("out/print/vortex_snapshot.stl")
    bodies = solid.split(only_watertight=False)
    ext = solid.bounds[1] - solid.bounds[0]
    info.update(method=how, watertight=bool(solid.is_watertight), bodies=len(bodies),
                faces=int(len(solid.faces)), size_mm=[round(float(x), 1) for x in ext],
                volume_cm3=round(float(solid.volume) / 1000, 1) if solid.is_watertight else None,
                parts_all_watertight=all(p.is_watertight for p in parts))
    json.dump(info, open("out/print/vortex_snapshot.json", "w"), indent=1, default=float)
    print({k: v for k, v in info.items() if k != "events"})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    tri = solid.vertices[solid.faces]
    nrm = solid.face_normals; light = np.clip(nrm @ np.array([.4, -.3, .85]) / 1.0, 0, 1)
    cols = plt.cm.bone(0.25 + 0.7 * light)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolor="none"))
    lo, hi = solid.bounds; c = (lo + hi) / 2; R = (hi - lo).max() / 2
    ax.set_xlim(c[0] - R, c[0] + R); ax.set_ylim(c[1] - R, c[1] + R); ax.set_zlim(lo[2], lo[2] + 2 * R)
    ax.view_init(elev=22, azim=-60); ax.set_axis_off()
    ax.set_title(f"Printable snapshot: model state at t = {info['T']:.0f} (Δω = {info['dw']}, K = {info['K']}), "
                 f"{info['live_nodes']} nodes\n{info['size_mm'][0]} × {info['size_mm'][1]} × {info['size_mm'][2]} mm", fontsize=10)
    fig.tight_layout(); fig.savefig("out/print/vortex_snapshot.png", dpi=130)
