"""Lifted core seen by the swept spiral probe: is it two angles (a torus), and is the cubic N fixed?

Around each lifted core, at radius r: toroidal angle = the in-plane phase (turns once per revolution
about the axis); poloidal angle Theta = atan2(|A|, h) (0 at the out-of-plane pole, 90 deg in-plane).
The core profile locks r to Theta. Per scale band (swept starting axis, as in spiral_probe.py):
  rotation part n, scale part g = d ln|A| / d ln r, out-of-plane height h, and
  N = h * D+ * D-  with  D+ D- = g^2 - n^2.
python torus_probe.py out/lift_calm/final_field.npz
"""
import sys
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0, '.')
import cgl, viz

F = np.load(sys.argv[1] if len(sys.argv) > 1 else 'out/lift_calm/final_field.npz')
A0, H0 = F['A'], F['h']; N = A0.shape[0]
W = cgl.plaquette_winding(A0); pos, q = cgl.defect_positions(W)
d = np.abs(pos[:, None] - pos[None]); d = np.minimum(d, N - d); D = np.sqrt((d ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
th = np.linspace(0, 2 * np.pi, 48, endpoint=False)          # swept starting axes
radii = np.exp(np.linspace(np.log(0.15), np.log(10), 15))
order = np.argsort(-D.min(1))[:6]
rows = []
for c in order:
    cy, cx = pos[c]; f = 8
    A = viz.spectral_upsample(np.roll(A0, (N // 2 - int(cy), N // 2 - int(cx)), (0, 1)), f)
    H = viz.spectral_upsample(np.roll(H0, (N // 2 - int(cy), N // 2 - int(cx)), (0, 1)) + 0j, f).real
    L = (N // 2) * f
    win = np.abs(A[L - 3 * f:L + 3 * f, L - 3 * f:L + 3 * f]); iy, ix = np.unravel_index(np.argmin(win), win.shape)
    iy += L - 3 * f; ix += L - 3 * f
    at = lambda Fm, r, t: map_coordinates(Fm, [iy + r * np.sin(t) * f, ix + r * np.cos(t) * f], order=3, mode='nearest')
    hc = at(H, np.zeros(1), np.zeros(1))[0]
    prof = []
    for r in radii:
        if r > 0.45 * D[c].min(): break
        # loop sampled densely; the starting axis only rotates where the loop begins, so average over it
        tt = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        a = at(A.real, r, tt) + 1j * at(A.imag, r, tt); hh = at(H, r, tt)
        n_r = cgl.wrap(np.diff(np.r_[np.angle(a), np.angle(a[0])])).sum() / (2 * np.pi)
        e = 1e-3 * r
        lnp = np.log(np.abs(at(A.real, r + e, tt) + 1j * at(A.imag, r + e, tt))).mean()
        lnm = np.log(np.abs(at(A.real, r - e, tt) + 1j * at(A.imag, r - e, tt))).mean()
        g = (lnp - lnm) / (np.log(r + e) - np.log(r - e))
        Theta = np.degrees(np.arctan2(np.abs(a), np.abs(hh))).mean()
        hm = np.abs(hh).mean()
        prof.append((r, n_r, g, hm, Theta, hm * (g * g - n_r * n_r)))
    rows.append((c, q[c], np.sign(hc), D[c].min(), prof))
for c, wn, sh, dn, prof in rows:
    print(f"core winding {wn:+d}, escaped to h {'+' if sh > 0 else '-'}, neighbour {dn:.1f} cells")
    for r, n_r, g, hm, Th, Nv in prof:
        print(f"   r={r:6.3f}  rotation {n_r:+.3f}  scale {g:.3f}  |h| {hm:.3f}  poloidal angle {Th:5.1f} deg  N = |h|(g^2-n^2) = {Nv:+.4f}")
