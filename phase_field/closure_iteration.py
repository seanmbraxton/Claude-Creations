"""Does an iterative branching process, returning to closure, reveal a count?

Owner: don't count unless an iterative method of branching arrives back at closure and the method
reveals the count. Only continuous inputs here.

The structure: a node with the owner's four axes (one back, three onward), fixed in the node's own
frame. One iteration:
  1. turn about the incoming (back) axis by a continuous angle 2*pi*iota   (circulation carried);
  2. branch along the onward axis the turned frame now points most toward  (choice made by the turn);
  3. transfer: the next node's back axis is the axis just travelled (most direct rotation).
The accumulated frame is a unit quaternion (the 3-sphere). Closure: the accumulated rotation returns
to within an angle eps of the start, either as an orientation (q ~ +1 or -1) or as a full return on
the 3-sphere (q ~ +1 only). The 'count', if any, is the number of iterations to first closure, read
as a function of the continuous iota and of eps. Choices of mine: the most-aligned branching rule
and the most-direct transfer.

python closure_iteration.py   -> out/closure/closure.json, closure.png
"""
import json
import os

import numpy as np

UP, RHO = 1 / 3, np.sqrt(8) / 3
LEGS = np.array([[0, 0, -1.0]] + [[RHO * np.cos(k * 2 * np.pi / 3), RHO * np.sin(k * 2 * np.pi / 3), UP] for k in range(3)])


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qaxis(axis, ang):
    a = axis / np.linalg.norm(axis)
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * a]


def qrot(q, v):
    p = np.r_[0.0, v]
    return qmul(qmul(q, p), q * np.array([1, -1, -1, -1]))[1:]


def q_from_to(u, v):
    """Most direct rotation taking unit u to unit v."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = u @ v
    if c < -1 + 1e-12:
        perp = np.cross(u, [1, 0, 0]); perp = perp if np.linalg.norm(perp) > 1e-6 else np.cross(u, [0, 1, 0])
        return qaxis(perp, np.pi)
    w = np.cross(u, v)
    q = np.r_[1 + c, w]
    return q / np.linalg.norm(q)


# transfer rotations: travelling out along leg k, the next node's back axis (LEGS[0]) must point back
# along the way it came, i.e. along -LEGS[k] in the current frame
TRANSFER = [None] + [q_from_to(LEGS[0], -LEGS[k]) for k in (1, 2, 3)]
MARK = LEGS[1]                                   # a marker fixed in each node's frame


def iterate(iota, n_max=400):
    q = np.array([1.0, 0, 0, 0])
    T = qaxis(LEGS[0], 2 * np.pi * iota)        # turning about the back axis
    marker = qrot(T, MARK)
    k = 1 + int(np.argmax([marker @ LEGS[j] for j in (1, 2, 3)]))   # branch: the axis the turn points to
    step = qmul(T, TRANSFER[k])
    angs, legs = [], []
    for n in range(1, n_max + 1):
        q = qmul(q, step)
        q /= np.linalg.norm(q)
        angs.append((q[0], n)); legs.append(k)
    return np.array([a for a, _ in angs]), k


def first_closure(w, eps, full):
    """w = scalar part of the accumulated quaternion per step. Rotation angle = 2 acos(|w|)
    (orientation) or the 3-sphere distance from +1 = 2 acos(w) (full)."""
    ang = 2 * np.arccos(np.clip(w if full else np.abs(w), -1, 1))
    hit = np.nonzero(ang < eps)[0]
    return int(hit[0] + 1) if len(hit) else None


def main():
    os.makedirs("out/closure", exist_ok=True)
    iotas = np.linspace(0, 1, 2001)
    out = {}
    for eps in (0.2, 0.05, 0.01):
        rows = []
        for io in iotas:
            w, k = iterate(io)
            rows.append((float(io), k, first_closure(w, eps, False), first_closure(w, eps, True)))
        out[str(eps)] = rows
    json.dump(out, open("out/closure/closure.json", "w"))
    # what counts appear, and over how much of the continuous iota range
    for eps, rows in out.items():
        for label, idx in (("orientation", 2), ("full 3-sphere", 3)):
            vals = [r[idx] for r in rows if r[idx] is not None]
            u, c = np.unique(vals, return_counts=True)
            top = sorted(zip(c, u), reverse=True)[:8]
            frac_none = np.mean([r[idx] is None for r in rows])
            print(f"eps={eps:5s} {label:14s}: never closes within 400 steps for {frac_none:.0%} of iota; "
                  f"most common first-closure step counts: {[(int(n), round(cc / len(rows), 3)) for cc, n in top]}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (label, idx) in zip(axs, (("orientation returns", 2), ("full return on the 3-sphere", 3))):
        for eps, col in (("0.2", "#adb5bd"), ("0.05", "#1c7ed6"), ("0.01", "#d9480f")):
            rows = out[eps]
            xs = [r[0] for r in rows if r[idx] is not None]; ys = [r[idx] for r in rows if r[idx] is not None]
            ax.scatter(xs, ys, s=2, color=col, label=f"resolution ε = {eps}")
        ax.set_yscale("log"); ax.set_xlabel("continuous turning per branch ι"); ax.set_ylabel("iterations to first closure")
        ax.set_title(label); ax.legend(frameon=False, markerscale=4); ax.grid(alpha=.25)
    fig.suptitle("Branching iterated until it returns: how many steps closure takes, as the continuous turning varies")
    fig.tight_layout(); fig.savefig("out/closure/closure.png", dpi=120)


if __name__ == "__main__":
    main()
