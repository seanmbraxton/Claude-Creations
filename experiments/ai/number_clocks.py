"""Experiment B: how a small network learns arithmetic from three representations of numbers.

  digits        : 5 base-10 digits, one-hot (place value with carries)
  additive      : for primes 7, 11, 13, 17, the angle 2*pi*(n mod p)/p  (adding numbers = adding angles)
  multiplicative: for the same primes, the angle 2*pi*k/(p-1) where n = g^k mod p for a prime root g,
                  plus a flag for n = 0 mod p  (multiplying numbers = adding angles)
Every model predicts the same target: the result's remainder for each prime (exact answer mod 17017
by the Chinese remainder theorem), so only the input representation differs.
Train on a, b < 2000; test on held-out pairs in that range, and on a, b in [2000, 17017).
"""
import json, math, time
import numpy as np
import torch, torch.nn as nn

PR = [7, 11, 13, 17]
N = 7 * 11 * 13 * 17
torch.manual_seed(0); rng = np.random.default_rng(0)


def prime_root(p):
    for g in range(2, p):
        if len({pow(g, k, p) for k in range(p - 1)}) == p - 1:
            return g


DLOG = {p: {pow(prime_root(p), k, p): k for k in range(p - 1)} for p in PR}


def enc(n, kind):
    n = np.asarray(n)
    if kind == "digits":
        out = [np.eye(10)[(n // 10 ** k) % 10] for k in range(5)]
        return np.concatenate(out, 1)
    cols = []
    for p in PR:
        r = n % p
        if kind == "additive":
            a = 2 * np.pi * r / p
            cols += [np.cos(a), np.sin(a)]
        else:
            k = np.array([DLOG[p].get(int(x), 0) for x in r])
            a = 2 * np.pi * k / (p - 1)
            z = (r == 0).astype(float)
            cols += [np.cos(a) * (1 - z), np.sin(a) * (1 - z), z]
    return np.stack(cols, 1)


def target(a, b, op):
    res = (a + b) if op == "add" else (a * b)
    return np.stack([res % p for p in PR], 1)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(256, p) for p in PR])

    def forward(self, x):
        h = self.body(x)
        return [hd(h) for hd in self.heads]


def run(kind, op, steps=4000):
    tr_a, tr_b = rng.integers(0, 2000, 40000), rng.integers(0, 2000, 40000)
    te_a, te_b = rng.integers(0, 2000, 5000), rng.integers(0, 2000, 5000)
    ex_a, ex_b = rng.integers(2000, N, 5000), rng.integers(2000, N, 5000)
    X = lambda a, b: torch.tensor(np.concatenate([enc(a, kind), enc(b, kind)], 1), dtype=torch.float32)
    Y = lambda a, b: torch.tensor(target(a, b, op), dtype=torch.long)
    xtr, ytr = X(tr_a, tr_b), Y(tr_a, tr_b)
    net = Net(xtr.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        i = torch.randint(0, len(xtr), (512,))
        out = net(xtr[i]); loss = sum(ce(o, ytr[i, j]) for j, o in enumerate(out))
        opt.zero_grad(); loss.backward(); opt.step()

    def acc(a, b):
        with torch.no_grad():
            out = net(X(a, b)); y = Y(a, b)
            ok = torch.stack([o.argmax(1) == y[:, j] for j, o in enumerate(out)], 1).all(1)
        return round(float(ok.float().mean()), 4)
    return {"seen range, new pairs": acc(te_a, te_b), "larger numbers": acc(ex_a, ex_b)}


if __name__ == "__main__":
    res = {}
    for op in ("add", "mul"):
        for kind in ("digits", "additive", "multiplicative"):
            t = time.time(); r = run(kind, op); res[f"{op} | {kind}"] = r
            print(f"{op:3s} | {kind:14s} {r}  ({time.time()-t:.0f}s)", flush=True)
    json.dump(res, open("results/ai_number_clocks.json", "w"), indent=1)
