"""Schematic of the described structure (an illustration, not a simulation):

phase surface with a shear seam rolling into a vortex -> the vortex opens an axis
(normal, out of the parent coordinates) -> a tetrahedral frame of 4 normals sits on
it, one leg down into the vortex opening, free to spin (not phase-locked) ->
base torus linked to the vortex axis (flux in/out at its perimeter) + 3 branch tori
of unequal flux, each with its own toroidal/poloidal winding ratio -> one branch
spawns its own smaller tetrahedron (self-similar level).

python picture.py            -> out/picture/structure.png
python picture.py --gif      -> also out/picture/structure.gif (frame spins, windings run)
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

TET_ANGLE = np.arccos(-1 / 3)  # 109.47 deg between any two legs


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tet_legs(spin):
    """Four unit legs at tetrahedral angles: leg 0 points straight down into the
    vortex opening; legs 1-3 open upward. `spin` turns the frame about the axis."""
    up = -np.cos(TET_ANGLE)            # = 1/3: z-component of the three upper legs
    rho = np.sqrt(1 - up**2)
    legs = [np.array([0, 0, -1.0])]
    for k in range(3):
        a = 2 * np.pi * k / 3
        legs.append(np.array([rho * np.cos(a), rho * np.sin(a), up]))
    R = rot_z(spin)
    return [R @ v for v in legs]


def frame_for(axis):
    """Orthonormal (e1, e2, axis)."""
    axis = axis / np.linalg.norm(axis)
    t = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, t); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    return e1, e2, axis


def torus_xyz(center, axis, R, r, u, v):
    e1, e2, n = frame_for(axis)
    ring = np.cos(u)[..., None] * e1 + np.sin(u)[..., None] * e2
    return center + (R + r * np.cos(v))[..., None] * ring + (r * np.sin(v))[..., None] * n


def draw_torus(ax, center, axis, R, r, color, alpha=0.18, res=(48, 18)):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, res[0]), np.linspace(0, 2 * np.pi, res[1]))
    P = torus_xyz(center, axis, R, r, u, v)
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], color=color, alpha=alpha, linewidth=0, shade=True)


def winding_curve(center, axis, R, r, iota, turns, phase=0.0, n=900):
    """Line on the torus: poloidal angle advances iota times per toroidal turn."""
    u = np.linspace(0, 2 * np.pi * turns, n)
    v = iota * u + phase
    return torus_xyz(center, axis, R, r, u, v)


def phase_surface(ax, spin, z0=0.0, L=3.2, n=140):
    x, y = np.meshgrid(np.linspace(-L, L, n), np.linspace(-L, L, n))
    r = np.hypot(x, y)
    # vortex + log-spiral roll-up + shear seam (phase gradient jumps across x ~ 0)
    theta = np.arctan2(y, x) + 1.1 * np.log(r + 1e-9) + 1.8 * y * np.tanh(x / 0.12) * np.exp(-(y / 2.2) ** 2) + spin
    hsv = np.empty(x.shape + (3,))
    hsv[..., 0] = (theta % (2 * np.pi)) / (2 * np.pi)
    hsv[..., 1] = 0.85
    hsv[..., 2] = np.tanh(r / 0.45) * 0.95          # amplitude -> 0 at the vortex
    ax.plot_surface(x, y, np.full_like(x, z0), facecolors=hsv_to_rgb(hsv),
                    rstride=2, cstride=2, linewidth=0, antialiased=False, shade=False, zorder=0)


# torus parameters: unequal flux (size) and incommensurate winding ratios (iota)
BRANCH = [  # (distance along leg, major R, minor r, iota, color, label)
    (2.0, 0.85, 0.16, (1 + 5**0.5) / 2, "#d9480f", "branch 1  ι=φ≈1.618  (largest flux)"),
    (1.7, 0.55, 0.12, 2**0.5, "#2b8a3e", "branch 2  ι=√2"),
    (1.45, 0.38, 0.09, np.e / 2, "#1c7ed6", "branch 3  ι=e/2"),
]
BASE = dict(z=1.0, R=1.35, r=0.28, iota=0.5 * (3**0.5), color="#7048e8")
CENTER = np.array([0, 0, 2.3])


def draw_scene(ax, spin=0.0, flow=0.0, labels=True):
    phase_surface(ax, spin * 2.0)                        # vorticity ~ 2 x frame spin
    # vortex axis: the normal that the surface's own coordinates cannot express
    ax.plot([0, 0], [0, 0], [-0.05, CENTER[2]], color="k", lw=2.2)
    legs = tet_legs(spin)

    # base torus, linked to the axis (axis threads its hole)
    bc = np.array([0, 0, BASE["z"]])
    draw_torus(ax, bc, np.array([0, 0, 1.0]), BASE["R"], BASE["r"], BASE["color"], alpha=0.16)
    W = winding_curve(bc, np.array([0, 0, 1.0]), BASE["R"], BASE["r"], BASE["iota"], 6, flow)
    ax.plot(W[:, 0], W[:, 1], W[:, 2], color=BASE["color"], lw=0.9)
    # flux in/out through the base torus perimeter (poloidal circulation arrows)
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        p = np.array([BASE["R"] * np.cos(a), BASE["R"] * np.sin(a), BASE["z"]])
        ax.quiver(*(p * [0.62, 0.62, 1] + [0, 0, -0.35]), 0, 0, 0.7, color=BASE["color"],
                  arrow_length_ratio=0.35, lw=1.1)

    # tetrahedral frame
    for i, v in enumerate(legs):
        end = CENTER + (1.1 if i == 0 else 2.5) * v
        ax.plot(*zip(CENTER, end), color="#212529", lw=1.6 if i else 2.4,
                ls="-" if i else (0, (4, 2)))
    tips = [CENTER + 0.75 * v for v in legs]
    for i in range(4):
        for j in range(i + 1, 4):
            ax.plot(*zip(tips[i], tips[j]), color="#868e96", lw=0.8)
    ax.scatter(*CENTER, color="k", s=18)

    # branch tori on the three upper legs: each leg threads its torus
    for (d, R, r, iota, col, _), v in zip(BRANCH, legs[1:]):
        c = CENTER + d * v
        draw_torus(ax, c, v, R, r, col, alpha=0.2)
        W = winding_curve(c, v, R, r, iota, 7, flow * iota)
        ax.plot(W[:, 0], W[:, 1], W[:, 2], color=col, lw=0.8)
        # coupling to the base torus: a flux line from the base ring up to the branch
        b0 = np.array([BASE["R"] * v[0] / np.hypot(v[0], v[1]), BASE["R"] * v[1] / np.hypot(v[0], v[1]), BASE["z"]])
        t = np.linspace(0, 1, 40)[:, None]
        mid = (b0 + c) / 2 + np.array([0, 0, 0.6])
        C = (1 - t) ** 2 * b0 + 2 * (1 - t) * t * mid + t**2 * (c - R * 0 * v)
        ax.plot(C[:, 0], C[:, 1], C[:, 2], color=col, lw=0.9, ls=":")

    # self-similar level: a vortex opens ON the branch-1 torus surface; its void punches
    # INTO that surface along the local surface normal (detail in the zoom inset)
    d, R, r, iota, col, _ = BRANCH[0]
    c1 = CENTER + d * legs[1]
    e1, e2, n1 = frame_for(legs[1])
    view = np.array([np.cos(np.deg2rad(-58)) * np.cos(np.deg2rad(18)),
                     np.sin(np.deg2rad(-58)) * np.cos(np.deg2rad(18)), np.sin(np.deg2rad(18))])
    us = np.linspace(0, 2 * np.pi, 360)
    rings = np.cos(us)[:, None] * e1 + np.sin(us)[:, None] * e2
    u0 = us[np.argmax(rings @ view)]
    ring0 = np.cos(u0) * e1 + np.sin(u0) * e2
    spot = c1 + (R + r) * ring0                      # outer equator, facing the viewer
    inward = -ring0                                  # surface normal, pointing in
    ax.scatter(*spot, color="k", s=28, zorder=5)
    # the throat: shrinking rings marching inward (equal steps, ratio lambda)
    lam, depth = 0.55, 0.0
    a1 = np.cross(inward, n1); a1 /= np.linalg.norm(a1)
    for k in range(4):
        rad = 0.16 * lam**k
        tt = np.linspace(0, 2 * np.pi, 60)
        P = spot + depth * inward + rad * (np.cos(tt)[:, None] * a1 + np.sin(tt)[:, None] * n1)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color="k", lw=1.0 * lam**(k / 2), zorder=6)
        depth += 0.14
    ax.plot(*zip(spot, spot + depth * inward), color="k", lw=1.2, zorder=6)
    sub_c = spot

    if labels:
        kw = dict(fontsize=8.5, color="#212529")
        ax.text2D(0.04, 0.12, "phase surface (hue = phase, dark = |A|→0):\nthe shear seam rolls up into the vortex", transform=ax.transAxes, **kw)

        ax.text(-0.25, -0.2, 3.4 + 2.5 / 3, "", **kw)
        ax.text(-3.9, 0.0, 1.05, "base torus, linked to the\nvortex axis; flux in/out\nat its perimeter", color=BASE["color"], fontsize=8.5)
        ax.text(0.2, 0.25, CENTER[2] - 0.55, "axis = new normal\n(outside the surface's\ncoordinates)", fontsize=8)
        ax.text(*(CENTER + np.array([-0.3, 0.3, 0.35])), "tetrahedral frame\n(spins: not phase-locked)", fontsize=8)
        ax.text(*(sub_c + np.array([0.35, -0.2, 0.25])), "vortex on this sub-surface:\nits void punches in along\nthe surface normal (zoom →)",
                fontsize=8, color="#212529")


def draw_throat(ax, spin=0.0, lam=0.55, c=0.95, R0=1.0, levels=3):
    """Zoom: the void punching into a sub-surface. With r -> lam*r per level and a
    throat z = c*log(r/R0), every level sits one EQUAL step deeper (self-similarity
    = translation in log r) and the copies shrink so they never collide."""
    L = 2.2
    pr, pt = np.meshgrid(np.linspace(R0, L * 1.25, 50), np.linspace(0, 2 * np.pi, 120))
    x, y = pr * np.cos(pt), pr * np.sin(pt)
    th = pt + 0.9 * np.log(pr) + spin
    hsv = np.stack([(th % (2 * np.pi)) / (2 * np.pi), np.full_like(x, 0.8),
                    0.95 * np.tanh(pr - R0 + 0.4)], -1)
    ax.plot_surface(x, y, np.zeros_like(x), facecolors=hsv_to_rgb(hsv), rstride=1, cstride=1,
                    linewidth=0, shade=False, zorder=0)
    # throat wall: surface of revolution z = c log(r/R0), coloured by the continuing phase,
    # darkening with depth (amplitude -> 0 into the void)
    rmin = R0 * lam ** (levels + 0.6)
    rs = np.geomspace(R0, rmin, 40); ts = np.linspace(0, 2 * np.pi, 60)
    Rg, Tg = np.meshgrid(rs, ts)
    Z = c * np.log(Rg / R0)
    hue = ((Tg + 0.9 * np.log(Rg) + spin) % (2 * np.pi)) / (2 * np.pi)
    col = hsv_to_rgb(np.stack([hue, np.full_like(hue, 0.7), 0.85 * (Rg / R0) ** 0.35], -1))
    ax.plot_surface(Rg * np.cos(Tg), Rg * np.sin(Tg), Z, facecolors=col, alpha=0.22,
                    linewidth=0, shade=False, zorder=1)
    cols = ["#d9480f", "#2b8a3e", "#1c7ed6"]
    for k in range(1, levels + 1):
        s_k = R0 * lam**k
        z_k = c * np.log(lam**k)
        cen = np.array([0, 0, z_k])
        legs = tet_legs(spin * (1 + 0.6 * k))     # leg 0 down; flip: leg 0 back UP to the opening
        legs = [np.array([v[0], v[1], -v[2]]) for v in legs]
        for i, v in enumerate(legs):
            ax.plot(*zip(cen, cen + (1.0 if i else 1.3) * s_k * v), color="k",
                    lw=1.4 * lam ** (k / 2), ls="-" if i else (0, (3, 2)), zorder=4)
        for i, (v, frac) in enumerate(zip(legs[1:], (0.42, 0.3, 0.21))):
            draw_torus(ax, cen + 0.75 * s_k * v, v, 1.3 * frac * s_k, 0.11 * s_k, cols[i], alpha=0.7, res=(30, 12))
        ax.text(0.9 * s_k + 0.1, -0.2, z_k, f"level {k}: scale λ{'¹²³'[k-1]}", fontsize=8)
    ax.plot([0, 0], [0, 0], [c * np.log(rmin / R0), 0.6], color="k", lw=0.8, ls=":", zorder=3)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_zlim(c * np.log(rmin / R0) - 0.1, 0.5)
    ax.set_box_aspect((1, 1, 0.9)); ax.view_init(elev=24, azim=-62); ax.set_axis_off()


def draw_poincare_tree(ax, depth=6, step=1.25, seed=3):
    """The same branching in the hyperbolic (Poincare) disk, with the FLOW shown:
    every node has one leg back to its opening and three onward (tetrahedral vertex).
    Flux splits unequally at each node (width ~ flux); hue = phase accumulated along the
    path from the primary, each branch adding 2*pi * iota_j * (its flux share), with
    iota_j = golden ratio, sqrt2, e/2 for the three branch types. Different routes reach
    the rim with different phase: path-dependent holonomy. Node discs have equal
    hyperbolic size (Euclidean size shrinks toward the rim)."""
    rng = np.random.default_rng(seed)
    iotas = [(1 + 5**0.5) / 2, 2**0.5, np.e / 2]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#495057", lw=1))

    def rho(dh):
        return np.tanh(dh / 2)

    def colour(phase, flux):
        return hsv_to_rgb([(phase % (2 * np.pi)) / (2 * np.pi), 0.9, 0.35 + 0.6 * min(1, flux ** 0.35)])

    def node(level, ang, width, parent, phase, flux):
        p = rho(level * step) * np.array([np.cos(ang), np.sin(ang)])
        t = np.linspace(0, 1, 24)
        # colour changes ALONG the edge as the phase accumulates
        ph0 = phase_parent[0]
        for a0, a1 in zip(t[:-1], t[1:]):
            q0, q1 = (1 - a0) * parent + a0 * p, (1 - a1) * parent + a1 * p
            ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color=colour(ph0 + a1 * (phase - ph0), flux),
                    lw=0.4 + 7 * flux * (1 - rho(level * step) ** 2) ** 0.5, solid_capstyle="round")
        ax.add_patch(plt.Circle(p, 0.045 * (1 - rho(level * step) ** 2) + 0.002, color=colour(phase, flux), zorder=3))
        if level < depth:
            share = rng.dirichlet([2.5, 1.6, 1.0])             # unequal split of the flux
            for j in range(3):
                phase_parent[0] = phase
                node(level + 1, ang + (j - 1) * width / 3, width / 3, p,
                     phase + 2 * np.pi * iotas[j] * share[j], flux * share[j])

    phase_parent = [0.0]
    ax.plot([0, -0.999], [0, 0], color="k", ls=(0, (3, 2)), lw=1.4)
    ax.text(-0.98, 0.04, "to the opening", fontsize=7.5)
    share = np.array([0.5, 0.3, 0.2])
    for j in range(3):
        phase_parent[0] = 0.0
        node(1, np.deg2rad(j * 120), 2 * np.pi / 3.3, np.zeros(2), 2 * np.pi * iotas[j] * share[j], share[j])
    ax.add_patch(plt.Circle((0, 0), 0.05, color=colour(0, 1), zorder=3))
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.set_axis_off()


def setup(ax, elev=18, azim=-58):
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2); ax.set_zlim(-0.3, 5.6)
    ax.set_box_aspect((1, 1, 0.95))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def static(out):
    fig = plt.figure(figsize=(21, 10.5))
    ax = fig.add_axes([0.0, 0.0, 0.47, 0.95], projection="3d", computed_zorder=False)
    setup(ax)
    draw_scene(ax, spin=0.35)
    lines = [("base torus  ι=√3/2", BASE["color"])] + [(b[5], b[4]) for b in BRANCH]
    for i, (t, c) in enumerate(lines):
        ax.text2D(0.03, 0.93 - 0.035 * i, "▬  " + t, color=c, transform=ax.transAxes, fontsize=10)
    ax.text2D(0.03, 0.76, "torus size ∝ flux (unequal); ι = poloidal/toroidal turns,\n"
                          "all incommensurate → nothing locks; coupled → can go aperiodic.\n"
                          "dashed leg: down into the vortex opening · dotted: coupling to base",
              transform=ax.transAxes, fontsize=8.5, color="#495057", va="top")

    zx = fig.add_axes([0.46, 0.40, 0.30, 0.50], projection="3d", computed_zorder=False)
    draw_throat(zx, spin=0.35)
    fig.text(0.61, 0.91, "zoom: the void punches into the sub-surface\n"
             "each level one equal step deeper, scaled by λ: the copies never collide",
             ha="center", fontsize=10)

    px = fig.add_axes([0.49, 0.02, 0.24, 0.38])
    draw_poincare_tree(px)
    px.set_title("same branching in the hyperbolic disk, with the flow:\n"
                 "width = flux (unequal splits) · hue = phase accumulated along the path",
                 fontsize=9)

    qx = fig.add_axes([0.76, 0.10, 0.22, 0.5])
    qx.set_aspect("equal"); qx.set_xlim(-2.2, 2.2); qx.set_ylim(-2.4, 2.2); qx.set_axis_off()
    fluxes = [(0, 0, 1.0, BASE["color"], "Φ₀")] + [
        (1.2 * np.cos(a), 1.2 * np.sin(a), s_, b[4], f"Φ{i+1}")
        for i, (a, s_, b) in enumerate(zip(np.deg2rad([90, 210, 330]), [0.8, 0.55, 0.38], BRANCH))]
    for x, y, s_, c, lab in fluxes:
        qx.add_patch(plt.Circle((x, y), 0.18 * s_ + 0.08, color=c, alpha=0.85))
        qx.text(x + 0.25, y + 0.15, lab, fontsize=9, color=c)
    t = np.linspace(0, 2 * np.pi, 200)
    qx.plot(0.6 * np.cos(t), 0.6 * np.sin(t), color="k", lw=1.2)
    qx.plot(1.75 * np.cos(t), 1.75 * np.sin(t) * 0.92 + 0.12, color="k", lw=1.2, ls="--")
    qx.text(-2.2, -2.4, "solid loop:   Δφ = Φ₀\ndashed loop: Δφ = Φ₀+Φ₁+Φ₂+Φ₃\n"
                        "unequal Φᵢ ⇒ phase depends on the path", fontsize=9)
    qx.set_title("path-dependent phase (top view)", fontsize=10)

    fig.suptitle("Shear seam → vortex → new normal → tetrahedral frame → base torus + 3 unequal coupled tori"
                 " → a vortex on a sub-surface punches a void inward → hyperbolic room → self-similar repeat",
                 fontsize=12, y=0.985)
    fig.savefig(os.path.join(out, "structure.png"), dpi=140)
    plt.close(fig)


def gif(out, frames=72):
    from PIL import Image
    ims = []
    for k in range(frames):
        fig = plt.figure(figsize=(7.5, 7.5))
        ax = fig.add_axes([0, 0, 1, 1], projection="3d", computed_zorder=False)
        setup(ax, elev=16, azim=-58 + 0.8 * k)
        draw_scene(ax, spin=0.5 * 2 * np.pi * k / frames * 1.3, flow=2 * np.pi * k / frames, labels=False)
        fig.canvas.draw()
        ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    ims = [im.convert("P", palette=Image.ADAPTIVE) for im in ims]
    ims[0].save(os.path.join(out, "structure.gif"), save_all=True, append_images=ims[1:], duration=70, loop=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gif", action="store_true")
    p.add_argument("--out", default="out/picture")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    static(a.out)
    if a.gif:
        gif(a.out)
