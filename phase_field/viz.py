"""Rendering: phase/amplitude field with defect overlay, time series, N(eps)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from cgl import defect_positions


def field_rgb(A):
    """hue = phase, brightness = r / max r."""
    th = np.angle(A)
    r = np.abs(A)
    hsv = np.empty(A.shape + (3,))
    hsv[..., 0] = (th + np.pi) / (2 * np.pi)
    hsv[..., 1] = 1.0
    hsv[..., 2] = r / max(r.max(), 1e-12)
    return hsv_to_rgb(hsv)


def draw_field(ax, A, W, title="", markers=True):
    ax.imshow(field_rgb(A), origin="lower", interpolation="nearest")
    if markers:
        pos, q = defect_positions(W)
        # imshow pixel centres are at integer coords; plaquette centre = corner+0.5
        p, m = pos[q > 0], pos[q < 0]
        ms = 18 if A.shape[0] <= 128 else 10
        ax.scatter(p[:, 1], p[:, 0], marker="o", facecolors="white", edgecolors="black",
                   s=ms, linewidths=0.6, label="+1")
        ax.scatter(m[:, 1], m[:, 0], marker="o", facecolors="black", edgecolors="white",
                   s=ms, linewidths=0.6, label="−1")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def save_field(path, A, W, title=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_field(ax, A, W, title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def save_summary(path, A, W, ts, eps_list, Neps, title=""):
    """Field + N(t) + total charge + N(eps) in one figure."""
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.05, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    draw_field(ax0, A, W, title)
    t = np.asarray(ts["t"])

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, ts["N"], lw=1.2, color="#2b6cb0", label="total")
    ax1.plot(t, ts["Np"], lw=0.8, color="#c05621", alpha=0.8, label="+")
    ax1.plot(t, ts["Nm"], lw=0.8, ls="--", color="#2f855a", alpha=0.8, label="−")
    late = np.asarray(ts["N"])[t >= 10]
    if late.size:
        ax1.set_ylim(0, 1.15 * late.max())
    ax1.set_ylabel("defect count N(t)"); ax1.legend(fontsize=8, frameon=False)
    ax1.grid(alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax2.plot(t, ts["Q"], lw=1.2, color="#444")
    ax2.set_ylim(-1, 1)
    ax2.set_ylabel("total charge ΣW"); ax2.set_xlabel("t")
    ax2.grid(alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 1])
    ax3.loglog(eps_list, np.maximum(Neps, 0.8), "o-", color="#2b6cb0")
    ax3.set_xlabel("coarse-graining scale ε (cells)"); ax3.set_ylabel("N(ε)")
    ax3.grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def save_compare(path, panels):
    """panels: list of (A, W, title). Side-by-side fields."""
    fig, axs = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5.8))
    for ax, (A, W, title) in zip(np.atleast_1d(axs), panels):
        draw_field(ax, A, W, title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def spectral_upsample(A, f):
    """Exact band-limited (Fourier) interpolation of a periodic field by factor f."""
    N = A.shape[0]
    Ah = np.fft.fftshift(np.fft.fft2(A))
    pad = (f - 1) * N // 2
    Ah = np.pad(Ah, pad)
    return np.fft.ifft2(np.fft.ifftshift(Ah)) * f * f


def most_isolated(pos, N):
    d = np.abs(pos[:, None, :] - pos[None, :, :]); d = np.minimum(d, N - d)
    D = np.sqrt((d**2).sum(-1)); np.fill_diagonal(D, np.inf)
    return pos[np.argmax(D.min(1))]


def save_zoom(path, A, W, center=None, half=8, f=8):
    """Zoom on one core, spectrally upsampled x f: phase/brightness, |A|, Re A, Im A.
    The core is where the Re=0 (black) and Im=0 (white dashed) curves cross; |A|
    falls smoothly to zero there while Re/Im pass smoothly through zero."""
    N = A.shape[0]
    if center is None:
        center = most_isolated(defect_positions(W)[0], N)
    cy, cx = center
    # roll so the core sits at the window centre, then upsample a local window
    A = np.roll(A, (N // 2 - int(cy), N // 2 - int(cx)), axis=(0, 1))
    U = spectral_upsample(A, f)
    c0 = (N // 2) * f
    sub = U[c0 - half * f: c0 + (half + 1) * f, c0 - half * f: c0 + (half + 1) * f]
    ext = [-half, half + 1, -half, half + 1]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    axs[0].imshow(field_rgb(sub), origin="lower", extent=ext); axs[0].set_title("phase (hue), r (brightness)")
    for ax, arr, name in zip(axs[1:], [np.abs(sub), sub.real, sub.imag], ["|A|", "Re A", "Im A"]):
        im = ax.imshow(arr, origin="lower", extent=ext, cmap="viridis" if name == "|A|" else "RdBu_r",
                       vmin=0 if name == "|A|" else None)
        ax.contour(sub.real, levels=[0], colors="k", linewidths=0.9, extent=ext)
        ax.contour(sub.imag, levels=[0], colors="w", linewidths=0.9, linestyles="--", extent=ext)
        ax.set_title(name + "  (black Re=0, white-dashed Im=0)", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axs[0].set_xlabel(f"grid cells (spectrally upsampled x{f})")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
