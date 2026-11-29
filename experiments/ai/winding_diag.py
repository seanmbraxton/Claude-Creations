"""Diagnostic: what winding did each prime's ring actually learn?

Train the phase + level memory on multiplication chains (with returns) for primes 13 and 17 only,
from several random starts. Then, for each factor x = 2..9, read the learned turn angle and express
it in ring steps (2pi/(p-1)). Compare with the true step count, the discrete log of x for a prime
root g. If learned = m * true (mod p-1) with m sharing a factor with p-1, the model has learned a
smaller loop (a sub-ring): the wrong winding.
"""
import json, sys, time
from math import gcd
import numpy as np
import torch
sys.path.insert(0, "experiments/ai")
import chord_tokens as ct
ct.PR = [13, 17]
import hole_level as hl


def learned_steps(net, j, p):
    d = ct.chord(np.array([1])).shape[-1] + 2
    out = {}
    for x in range(2, 10):
        if x % p == 0:
            continue
        feat = np.concatenate([ct.chord(np.array([x]))[0], [0, 1]])          # x as a multiplication step
        v = net.turn[j](torch.tensor(feat, dtype=torch.float32))
        ang = float(torch.atan2(v[1], v[0]))
        out[x] = round((ang / (2 * np.pi / (p - 1))) % (p - 1), 2)
    return out


def best_m(learned, p):
    """The multiplier m (and offset-free) that best maps true step counts to learned ones."""
    g = ct.prime_root(p); true = {pow(g, k, p): k for k in range(p - 1)}
    best = None
    for m in range(p - 1):
        err = np.mean([min(abs((learned[x] - m * true[x % p]) % (p - 1)), (p - 1) - abs((learned[x] - m * true[x % p]) % (p - 1)))
                       for x in learned])
        if best is None or err < best[1]:
            best = (m, err)
    return {"m": best[0], "mean error (steps)": round(best[1], 2), "gcd(m, p-1)": gcd(best[0], p - 1)}


if __name__ == "__main__":
    hl.TRAIN_KS[:] = [1, 2, 3, 8, 9, 10, 11, 12]
    res = {}
    for seed in (0, 1, 2):
        torch.manual_seed(seed); ct.rng = np.random.default_rng(seed)
        t = time.time()
        ct.OPSET[:] = [1]; ct.N = 10 ** 30
        d = ct.chord(np.array([1])).shape[-1] + 2
        net = hl.HoleLevel(d); opt = torch.optim.Adam(net.parameters(), 5e-3); ce = torch.nn.CrossEntropyLoss()
        for s in range(2000):
            X, lens, Y = ct.encode_chains(ct.chain_batch(hl.TRAIN_KS, 256), "chord")
            out = net(X, lens); loss = sum(ce(o, Y[:, j]) for j, o in enumerate(out))
            opt.zero_grad(); loss.backward(); opt.step()
        X, lens, Y = ct.encode_chains(ct.chain_batch([20, 24], 2000), "chord")
        with torch.no_grad():
            out = net(X, lens)
        acc = {p: round(float((o.argmax(1) == Y[:, j]).float().mean()), 3) for j, (p, o) in enumerate(zip(ct.PR, out))}
        row = {}
        for j, p in enumerate(ct.PR):
            ls = learned_steps(net, j, p)
            row[p] = {"accuracy at 20-24 factors": acc[p], "learned steps": ls, **best_m(ls, p)}
        res[f"seed {seed}"] = row
        print(f"seed {seed} ({time.time()-t:.0f}s)")
        for p, r in row.items():
            print(f"  p={p}: acc {r['accuracy at 20-24 factors']}  winding multiplier m={r['m']} (gcd with {p-1}: {r['gcd(m, p-1)']}), fit error {r['mean error (steps)']} steps")
        sys.stdout.flush()
    json.dump(res, open("results/ai_winding_diag.json", "w"), indent=1)
