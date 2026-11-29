"""Experiment C: residue-clock "chords" versus digit tokens, including the known weak spots.

Primes 7, 11, 13, 17, 19 -> numbers are exact below N = 323,323 (Chinese remainder theorem).
A number's chord = for each prime p: additive clock (cos, sin of 2pi (n mod p)/p) and
multiplicative clock (cos, sin of 2pi k/(p-1) with n = g^k mod p, plus a zero flag).
Hybrid chord = chord + a slow magnitude clock (log(1+n)/log(N), and n/N).

Tasks:
 1. chains  : x0 op x1 op x2 ... (op in +, x; x in 1..9; left to right; result kept < N).
              Read token by token by a GRU. Train with 1-3 operations, test 1-3 and 4-6.
              Digit model reads digit tokens and writes the result's 6 digits; chord model reads
              one chord per number and writes the result's chord (its remainder per prime).
 2. compare : is a < b, for a, b < N. Digits vs chord vs hybrid (MLP).
 3. decode  : chord -> the 6 digits of n (conversion back), for n < N, tested on unseen n (MLP).
"""
import json, math, sys, time
import numpy as np
import torch, torch.nn as nn

torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(4)
PR = [7, 11, 13, 17, 19]
N = int(np.prod(PR))
ND = 6


def prime_root(p):
    for g in range(2, p):
        if len({pow(g, k, p) for k in range(p - 1)}) == p - 1:
            return g


DLOG = {p: {pow(prime_root(p), k, p): k for k in range(p - 1)} for p in PR}


def chord(n, hybrid=False):
    n = np.asarray(n, dtype=np.int64); cols = []
    for p in PR:
        r = n % p; a = 2 * np.pi * r / p
        k = np.array([DLOG[p].get(int(x), 0) for x in r.ravel()]).reshape(r.shape); z = (r == 0).astype(float)
        m = 2 * np.pi * k / (p - 1)
        cols += [np.cos(a), np.sin(a), np.cos(m) * (1 - z), np.sin(m) * (1 - z), z]
    if hybrid:
        cols += [np.log1p(n) / np.log(N), n / N]
    return np.stack(cols, -1)


def digits(n):
    n = np.asarray(n, dtype=np.int64)
    return np.stack([(n // 10 ** k) % 10 for k in range(ND)], -1)          # least significant first


# ---------- task 1: arithmetic chains ----------
OPSET = [0, 1]


def make_chain(k):
    while True:
        xs = rng.integers(1, 10, k + 1); ops = rng.choice(OPSET, k); v = int(xs[0]); ok = True
        for o, x in zip(ops, xs[1:]):
            v = v + int(x) if o == 0 else v * int(x)
            if v >= N: ok = False; break
        if ok: return xs, ops, v


def chain_batch(ks, n):
    return [make_chain(int(rng.choice(ks))) for _ in range(n)]


OPS = ["+", "*"]


def tok_digits(xs, ops):
    toks = [str(xs[0])]
    for o, x in zip(ops, xs[1:]): toks += [OPS[o], str(x)]
    return toks


VOC = {t: i for i, t in enumerate([str(d) for d in range(10)] + OPS + ["pad"])}


class Seq(nn.Module):
    def __init__(self, d_in, out_sizes, emb=None):
        super().__init__()
        self.emb = emb; self.rnn = nn.GRU(d_in, 192, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(192, s) for s in out_sizes])

    def forward(self, x, lens):
        if self.emb is not None: x = self.emb(x)
        h, _ = self.rnn(x)
        last = h[torch.arange(len(lens)), torch.tensor(lens) - 1]
        return [hd(last) for hd in self.heads]


def encode_chains(batch, kind):
    if kind == "digits":
        seqs = [[VOC[t] for t in tok_digits(xs, ops)] for xs, ops, _ in batch]
        L = max(map(len, seqs)); X = torch.full((len(seqs), L), VOC["pad"], dtype=torch.long)
        for i, s in enumerate(seqs): X[i, :len(s)] = torch.tensor(s)
        Y = torch.tensor(np.array([digits(v) for *_, v in batch]), dtype=torch.long)
        return X, [len(s) for s in seqs], Y
    # chord: one step per number; op given as two extra channels on that step
    d = chord(np.array([1])).shape[-1] + 2; rows = []
    for xs, ops, _ in batch:
        steps = [np.concatenate([chord(np.array([xs[0]]))[0], [0, 0]])]
        for o, x in zip(ops, xs[1:]):
            steps.append(np.concatenate([chord(np.array([x]))[0], [1 - o, o]]))
        rows.append(steps)
    L = max(map(len, rows)); X = torch.zeros((len(rows), L, d))
    for i, r in enumerate(rows): X[i, :len(r)] = torch.tensor(np.array(r), dtype=torch.float32)
    Y = torch.tensor(np.array([[v % p for p in PR] for *_, v in batch]), dtype=torch.long)
    return X, [len(r) for r in rows], Y


def task_chains(kind, steps=3000):
    if kind == "digits":
        net = Seq(32, [10] * ND, nn.Embedding(len(VOC), 32))
    else:
        net = Seq(chord(np.array([1])).shape[-1] + 2, PR)
    opt = torch.optim.Adam(net.parameters(), 2e-3); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        X, lens, Y = encode_chains(chain_batch([1, 2, 3], 256), kind)
        out = net(X, lens); loss = sum(ce(o, Y[:, j]) for j, o in enumerate(out))
        opt.zero_grad(); loss.backward(); opt.step()

    def acc(ks):
        X, lens, Y = encode_chains(chain_batch(ks, 3000), kind)
        with torch.no_grad():
            out = net(X, lens)
        return round(float(torch.stack([o.argmax(1) == Y[:, j] for j, o in enumerate(out)], 1).all(1).float().mean()), 4)
    return {"1-3 ops (trained lengths)": acc([1, 2, 3]), "4-6 ops (longer than trained)": acc([4, 5, 6])}


# ---------- tasks 2 and 3: MLPs ----------
def mlp(d, out_sizes):
    body = nn.Sequential(nn.Linear(d, 384), nn.ReLU(), nn.Linear(384, 384), nn.ReLU())
    heads = nn.ModuleList([nn.Linear(384, s) for s in out_sizes]); return body, heads


def train_mlp(Xtr, Ytr, Xte, Yte, out_sizes, steps=4000):
    body, heads = mlp(Xtr.shape[1], out_sizes)
    opt = torch.optim.Adam(list(body.parameters()) + list(heads.parameters()), 1e-3); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        i = torch.randint(0, len(Xtr), (512,)); h = body(Xtr[i])
        loss = sum(ce(hd(h), Ytr[i, j]) for j, hd in enumerate(heads)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        h = body(Xte)
        return round(float(torch.stack([hd(h).argmax(1) == Yte[:, j] for j, hd in enumerate(heads)], 1).all(1).float().mean()), 4)


def onehot_digits(n):
    d = digits(n); return np.concatenate([np.eye(10)[d[..., k]] for k in range(ND)], -1)


def task_compare(kind):
    def feats(n):
        return onehot_digits(n) if kind == "digits" else chord(n, hybrid=(kind == "hybrid"))
    a, b = rng.integers(0, N, 60000), rng.integers(0, N, 60000)
    ta, tb = rng.integers(0, N, 8000), rng.integers(0, N, 8000)
    T = lambda x, y: torch.tensor(np.concatenate([feats(x), feats(y)], 1), dtype=torch.float32)
    Yl = lambda x, y: torch.tensor((x < y).astype(np.int64))[:, None]
    return train_mlp(T(a, b), Yl(a, b), T(ta, tb), Yl(ta, tb), [2])


def task_decode(kind):
    alln = rng.permutation(N); tr, te = alln[:200000], alln[200000:208000]
    F = lambda n: torch.tensor(chord(n, hybrid=(kind == "hybrid")), dtype=torch.float32)
    D = lambda n: torch.tensor(digits(n), dtype=torch.long)
    return train_mlp(F(tr), D(tr), F(te), D(te), [10] * ND)


if __name__ == "__main__":
    which = sys.argv[1:] or ["chains", "compare", "decode"]
    if "plus" in which: OPSET[:] = [0]; which = ["chains"]; tag = "plus"
    elif "times" in which: OPSET[:] = [1]; which = ["chains"]; tag = "times"
    else: tag = ""
    res = {}
    for task in which:
        kinds = {"chains": ["digits", "chord"], "compare": ["digits", "chord", "hybrid"], "decode": ["chord", "hybrid"]}[task]
        for kind in kinds:
            t = time.time()
            r = {"chains": task_chains, "compare": task_compare, "decode": task_decode}[task](kind)
            res[f"{task} | {kind}"] = r; print(f"{task:8s}| {kind:7s} {r}  ({time.time()-t:.0f}s)", flush=True)
    json.dump(res, open(f"results/ai_chord_tokens_{'_'.join(which)}{('_' + tag) if tag else ''}.json", "w"), indent=1)
