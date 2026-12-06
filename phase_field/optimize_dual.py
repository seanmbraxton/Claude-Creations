"""Tune the lifted model for the dual-pair effect, with held-out validation.

Objective: contrast = birth ratio of dual pairs (counter-rotating, opposite escape) divided by the
birth ratio of neutral pairs (counter-rotating, same escape), from tetra_dual.py.
Guardrails: at least 40 dual-pair births per seed; closure and dual share are reported alongside.
Search: mu x beta x D grid on seeds 3, 4 (the turbulent field b = 2, c = -1 fixed).
Validation: the three best settings, re-run on seeds 11-14, which the search never saw.

python optimize_dual.py   -> out/optimize/search.json, validation.json
"""
import json
import os
from itertools import product
from multiprocessing import Pool

import numpy as np

import tetra_dual as td

DUAL, NEUTRAL = td.CLASSES[0], td.CLASSES[1]
GRID_MU, GRID_BETA, GRID_D = (0.65, 0.75, 0.85), (1.1, 1.25, 1.4), (0.02, 0.05, 0.1)


def one(args):
    mu, beta, D, seed = args
    td.MU, td.BETA, td.D_H = mu, beta, D
    r = td.main(seed)["classes"]
    d, n = r[DUAL], r[NEUTRAL]
    return dict(mu=mu, beta=beta, D=D, seed=seed, dual_ratio=d["birth_ratio"], neutral_ratio=n["birth_ratio"],
                dual_births=d["n_births"], dual_share=d["share_of_cores"], dual_closed=d["closed_all"],
                contrast=(d["birth_ratio"] / n["birth_ratio"]) if d["birth_ratio"] and n["birth_ratio"] else None)


def summarise(rows):
    out = {}
    for r in rows:
        k = (r["mu"], r["beta"], r["D"]); out.setdefault(k, []).append(r)
    table = []
    for (mu, beta, D), rs in out.items():
        ok = all(r["contrast"] is not None and r["dual_births"] >= 40 for r in rs)
        table.append(dict(mu=mu, beta=beta, D=D, ok=ok,
                          contrast=[round(r["contrast"], 2) if r["contrast"] else None for r in rs],
                          contrast_mean=round(float(np.mean([r["contrast"] for r in rs if r["contrast"]])), 3) if any(r["contrast"] for r in rs) else None,
                          dual_births=[r["dual_births"] for r in rs], dual_share=[r["dual_share"] for r in rs],
                          dual_closed=[r["dual_closed"] for r in rs]))
    return sorted(table, key=lambda t: -(t["contrast_mean"] or 0) if t["ok"] else 1e9)


def main():
    os.makedirs("out/optimize", exist_ok=True)
    jobs = [(mu, b, D, s) for mu, b, D in product(GRID_MU, GRID_BETA, GRID_D) for s in (3, 4)]
    with Pool(4) as pool:
        rows = pool.map(one, jobs)
    search = summarise(rows)
    json.dump(search, open("out/optimize/search.json", "w"), indent=1)
    best = [t for t in search if t["ok"]][:3]
    vjobs = [(t["mu"], t["beta"], t["D"], s) for t in best for s in (11, 12, 13, 14)]
    vjobs += [(0.75, 1.25, 0.05, s) for s in (11, 12, 13, 14)]          # the original setting, same new seeds
    with Pool(4) as pool:
        vrows = pool.map(one, vjobs)
    val = summarise(vrows)
    json.dump(val, open("out/optimize/validation.json", "w"), indent=1)
    print("SEARCH (seeds 3, 4), best first:")
    for t in search:
        print(f"  mu={t['mu']} beta={t['beta']} D={t['D']}  ok={t['ok']}  contrast {t['contrast']} mean {t['contrast_mean']}  dual births {t['dual_births']}  dual closed {t['dual_closed']}")
    print("VALIDATION (seeds 11-14):")
    for t in val:
        print(f"  mu={t['mu']} beta={t['beta']} D={t['D']}  contrast {t['contrast']} mean {t['contrast_mean']}  dual births {t['dual_births']}  dual share {t['dual_share']}  dual closed {t['dual_closed']}")


if __name__ == "__main__":
    main()
