"""A lineage of noncommutative tori (draft 9).

Each torus has two motions, shift X (succession, toroidal) and clock Z (rotation, poloidal), with
ZX = e^{2 pi i theta} XZ: every elementary loop encloses a fractional vortex of charge theta.
A child's theta is its parent's remainder: theta' = frac(1/theta), and the parent brings back
floor(1/theta) whole turns (its counts). Outcomes:
  rest     - theta reaches 0 (rational parent): the neutral child;
  inward   - theta returns to an earlier value (quadratic irrational): the lineage turns inward
             through its own opening, with a loop of some length;
  onward   - neither within the depth examined.
The Hofstadter butterfly: for theta = p/q the energies of the almost-Mathieu (Harper) operator
are {E : |tr T_q(E)| <= 4}, T_q the transfer matrix at phase pi/(2q) (Chambers); q bands.
"""
from fractions import Fraction
from math import cos, pi, floor


def climb(theta, depth=40, tol=1e-9):
    exact = isinstance(theta, Fraction)
    seen, counts, thetas = [], [], [theta]
    x = theta
    for _ in range(depth):
        if x == 0 or (not exact and abs(x) < tol):
            return {"outcome": "rest", "counts": counts, "thetas": thetas}
        for i, y in enumerate(seen):
            if (x == y) if exact else abs(x - y) < tol:
                return {"outcome": "inward", "loop_start": i, "loop_length": len(seen) - i,
                        "counts": counts, "thetas": thetas}
        seen.append(x)
        inv = 1 / x
        n = floor(inv)
        counts.append(int(n))
        x = inv - n
        thetas.append(x)
    return {"outcome": "onward", "counts": counts, "thetas": thetas}


def transfer_trace(p, q, E):
    nu = pi / (2 * q)
    a, b, c, d = 1.0, 0.0, 0.0, 1.0
    for n in range(q):
        v = E - 2 * cos(2 * pi * p * n / q + nu)
        a, b, c, d = v * a - c, v * b - d, a, b
    return a + d


def bands(p, q, grid=4001):
    """Energy intervals (approximate) of the butterfly at theta = p/q."""
    out, inside, start = [], False, None
    for k in range(grid):
        E = -4 + 8 * k / (grid - 1)
        ok = abs(transfer_trace(p, q, E)) <= 4
        if ok and not inside:
            start, inside = E, True
        if not ok and inside:
            out.append((start, E))
            inside = False
    if inside:
        out.append((start, 4.0))
    return out
