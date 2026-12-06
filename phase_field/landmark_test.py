"""What does the field itself distinguish as a landmark? (owner: before count, the field needs a
point of reference that is separately distinguishable from the rest; and measure correlation of
correlation.)

Nothing about voids is told to the measure. For patches of the field (8x8 cells, stride 4), over a
window of frames:
  persistence   how much a patch resembles its own past: mean over lags tau = 1..L of
                |<P(t), P(t - tau)>| / (|P(t)| |P(t - tau)|)   (modulus removes any common phase shift)
  distinctness  how little it resembles its neighbours at the same moment: 1 - mean over the 8
                neighbouring patches of the same normalised |inner product|
  signature     the patch's correlation-with-its-past as a function of lag, c(tau)
  stability     correlation of correlation: the signature measured in the first half of the window
                correlated with the signature measured in the second half
Landmark score = persistence x distinctness. Only afterwards: do the top-scoring patches contain
voids more often than patches in general?

Fields: calm (b = c = 0, coarsening from noise) and turbulent (b = 2, c = -1). N = 128.

python landmark_test.py   -> out/landmark/landmarks.json, landmarks.png
"""
import json
import os

import numpy as np

import cgl

N, P, S, LAGS = 128, 8, 4, 10


def patches(A):
    n = (N - P) // S + 1
    out = np.empty((n, n, P * P), complex)
    for i in range(n):
        for j in range(n):
            out[i, j] = A[i * S:i * S + P, j * S:j * S + P].ravel()
    return out


def ncorr(a, b):
    num = np.abs(np.sum(np.conj(a) * b, axis=-1))
    return num / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def analyse(frames):
    Ps = np.array([patches(F) for F in frames])               # T x n x n x P*P
    T, n = Ps.shape[0], Ps.shape[1]
    half = T // 2

    def signature(seg):
        return np.stack([np.mean([ncorr(seg[t], seg[t - tau]) for t in range(tau, len(seg))], axis=0)
                         for tau in range(1, LAGS + 1)], axis=-1)   # n x n x LAGS
    sig_all, sig1, sig2 = signature(Ps), signature(Ps[:half]), signature(Ps[half:])
    persistence = sig_all.mean(-1)
    neigh = []
    for t in range(0, T, max(1, T // 10)):
        Q = Ps[t]; acc = np.zeros((n, n)); cnt = np.zeros((n, n))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0:
                    continue
                R = np.roll(np.roll(Q, di, 0), dj, 1)
                acc += ncorr(Q, R); cnt += 1
        neigh.append(acc / cnt)
    distinct = 1 - np.mean(neigh, axis=0)
    s1 = sig1 - sig1.mean(-1, keepdims=True); s2 = sig2 - sig2.mean(-1, keepdims=True)
    stability = (s1 * s2).sum(-1) / (np.linalg.norm(s1, axis=-1) * np.linalg.norm(s2, axis=-1) + 1e-12)
    score = persistence * distinctness_safe(distinct)
    # voids in each patch, counted over the window (only now)
    void_frac = np.zeros((n, n))
    for F in frames:
        W = cgl.plaquette_winding(F) != 0
        for i in range(n):
            for j in range(n):
                void_frac[i, j] += W[i * S:i * S + P - 1, j * S:j * S + P - 1].any()
    void_frac /= len(frames)
    return persistence, distinct, stability, score, void_frac


def distinctness_safe(d):
    return np.clip(d, 0, None)


def run(kind, seed=3):
    b, c = (0.0, 0.0) if kind == "calm" else (2.0, -1.0)
    sim = cgl.CGL(N=N, b=b, c=c, dt=0.05)
    sim.set_field(cgl.init_noise(N, 1e-2, seed))
    for _ in range(4000):
        sim.step()
    frames = []
    for k in range(60):
        for _ in range(20):
            sim.step()
        frames.append(sim.A.copy())
    pers, dist, stab, score, vf = analyse(frames)
    has_void = vf > 0.5
    top = score >= np.quantile(score, 0.9)
    res = dict(kind=kind, seed=seed,
               void_fraction_all=round(float(has_void.mean()), 3),
               void_fraction_top10_landmarks=round(float(has_void[top].mean()), 3),
               persistence_void=round(float(pers[has_void].mean()), 3) if has_void.any() else None,
               persistence_other=round(float(pers[~has_void].mean()), 3),
               distinct_void=round(float(dist[has_void].mean()), 3) if has_void.any() else None,
               distinct_other=round(float(dist[~has_void].mean()), 3),
               stability_void=round(float(np.median(stab[has_void])), 3) if has_void.any() else None,
               stability_other=round(float(np.median(stab[~has_void])), 3),
               stability_top10=round(float(np.median(stab[top])), 3))
    return res, (pers, dist, stab, score, vf, frames[-1])


def main():
    os.makedirs("out/landmark", exist_ok=True)
    out, maps = [], {}
    for kind in ("calm", "turbulent"):
        r, m = run(kind); out.append(r); maps[kind] = m
        print(json.dumps(r, indent=1))
    json.dump(out, open("out/landmark/landmarks.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import viz
    fig, axs = plt.subplots(2, 4, figsize=(18, 9))
    for row, kind in enumerate(("calm", "turbulent")):
        pers, dist, stab, score, vf, A = maps[kind]
        viz.draw_field(axs[row, 0], A, cgl.plaquette_winding(A), f"{kind}: field (voids marked, for comparison only)")
        for ax, F, t in ((axs[row, 1], score, "landmark score (persistence × distinctness)"),
                         (axs[row, 2], stab, "correlation of correlation (signature stability)"),
                         (axs[row, 3], vf, "where voids were (not used by the score)")):
            im = ax.imshow(F, origin="lower", cmap="magma"); ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig("out/landmark/landmarks.png", dpi=110)


if __name__ == "__main__":
    main()
