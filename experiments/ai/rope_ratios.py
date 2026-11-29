"""Experiment A2: long-range position is carried by the few slowest rotary pairs.
Hold the slowest frequency fixed (period ~47,000, as in standard rotary) and build m slow pairs
with a fixed ratio r between neighbours. Measure the first false return (all m angles within
delta of a whole turn) for rational ratios (1/2, 3/4) versus irrational ones (standard 10^-1/8,
1/phi, 1/sqrt2)."""
import json, math
import numpy as np

W_MIN = 2 * math.pi / 47117.24
RATIOS = {"1/2 (octaves, rational)": 0.5, "3/4 (rational)": 0.75,
          "10^(-1/8) (standard)": 10 ** (-1 / 8), "1/phi (golden)": 2 / (1 + 5 ** 0.5),
          "1/sqrt2": 2 ** -0.5}


def first_return(w, delta, max_d=3_000_000, chunk=500_000):
    """First D after the pattern has departed (some angle beyond 1 radian of a whole turn) at
    which every angle is back within delta of a whole turn: a genuine echo."""
    departed = False
    for start in range(1, max_d, chunk):
        d = np.arange(start, min(start + chunk, max_d), dtype=np.float64)
        dev = np.abs((np.outer(d, w) + math.pi) % (2 * math.pi) - math.pi).max(1)
        if not departed:
            away = np.nonzero(dev > 1.0)[0]
            if not len(away):
                continue
            departed, first_away = True, away[0]
            dev[:first_away] = np.inf
        hit = np.nonzero(dev < delta)[0]
        if len(hit):
            return int(d[hit[0]])
    return None


res = {}
for m in (2, 3, 4, 5):
    for name, r in RATIOS.items():
        w = W_MIN / r ** np.arange(m)          # slowest is W_MIN, each next one faster by 1/r
        res[f"m={m} | {name}"] = {str(dl): first_return(w, dl) for dl in (0.2, 0.05)}
for k, v in res.items():
    print(f"{k:38s} delta=0.2: {v['0.2']}   delta=0.05: {v['0.05']}")
json.dump(res, open("results/ai_rope_ratios.json", "w"), indent=1)
