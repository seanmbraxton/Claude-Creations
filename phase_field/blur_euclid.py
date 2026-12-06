"""As the medium's distinction blurs, do recognised returns follow the record-closeness steps?

Rings of landmarks made by the medium (ring_arithmetic.py, saved in out/ring/rings.npz). A walker
steps k landmarks at a time; a return is recognised when the landmark reached is at least tau-similar
(normalised |inner product| of field patches, patch 11 cells) to the start. tau is lowered from 0.999
to 0.3: more and more landmarks look like home.

Prediction (geometry only): the first recognised return is a step m at which the walker lands closer
to its start (ring distance of m*k mod n) than at any earlier step - a record-closeness step. For
k/n these are the steps Euclid's algorithm on k and n produces. The field decides similarity; nothing
here assumes similarity falls with ring distance (it is measured).

python blur_euclid.py   -> out/ring/blur_euclid.json
"""
import json
import os

import numpy as np

from ring_arithmetic import ring_landmarks, patch, similarity


def record_steps(n, k):
    best, out = n, []
    for m in range(1, n + 1):
        r = (m * k) % n; d = min(r, n - r)
        if d < best:
            best = d; out.append(m)
        if d == 0:
            break
    return out


def main():
    rings = np.load("out/ring/rings.npz")
    res = []
    for key in sorted(rings.files, key=lambda s: float(s[1:])):
        A = rings[key]; R_D = float(key[1:])
        L = ring_landmarks(A, R_D); n = len(L)
        if n < 5:
            continue
        P = [patch(A, p, 5, 1) for p in L]
        S = np.array([[similarity(P[i], P[j]) for j in range(n)] for i in range(n)])
        by_dist = [round(float(np.mean([S[i, (i + d) % n] for i in range(n)])), 3) for d in range(0, n // 2 + 1)]
        checks, in_record, total = [], 0, 0
        for tau in np.linspace(0.999, 0.3, 40):
            for k in range(1, n):
                rec = record_steps(n, k)
                for start in range(n):
                    m, j = 0, start
                    while True:
                        m += 1; j = (j + k) % n
                        if S[start, j] >= tau or m >= n:
                            break
                    total += 1; in_record += m in rec
        res.append(dict(ring=n, similarity_by_ring_distance=by_dist,
                        first_returns_that_are_record_steps=round(in_record / total, 4), cases=total))
        print(f"ring of {n}: similarity by ring distance 0..{n // 2}: {by_dist}")
        print(f"   first recognised returns that are record-closeness steps: {in_record / total:.1%} of {total} (step size x start x threshold)")
    # chance baseline: a random first-return step in 1..n is a record step this often
    base = []
    for r in res:
        n = r["ring"]; base.append(np.mean([len(record_steps(n, k)) / n for k in range(1, n)]))
    print("chance that a step chosen uniformly from 1..n is a record step:", [round(float(b), 3) for b in base])
    os.makedirs("out/ring", exist_ok=True)
    json.dump(dict(results=res, chance=[float(b) for b in base]), open("out/ring/blur_euclid.json", "w"), indent=1)


if __name__ == "__main__":
    main()
