"""Experiment F: phase + level memory with turns snapped to exact steps of each prime's ring.

As hole_level.py, but every turn (and the starting phase) is a choice among the p-1 exact steps
w^k, w = e^{2 pi i/(p-1)}. Training: a soft choice (softmax-weighted mix of the exact steps,
renormalised). Testing: hard choice (argmax), so the memory holds an exact ring position and each
factor turns it relative to where it already is: no drift is possible.
Multiplication-only chains, trained on 1-3 factors, tested on 4-6, 10-12 and 20-24.
"""
import json, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, "experiments/ai")
import chord_tokens as ct

torch.manual_seed(0)


class SnapLevel(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.turn = nn.ModuleList([nn.Linear(d_in, p - 1) for p in ct.PR])
        self.start = nn.ModuleList([nn.Linear(d_in, p - 1) for p in ct.PR])
        self.fall = nn.ModuleList([nn.Linear(d_in, 1) for _ in ct.PR])
        self.read = nn.ModuleList([nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, p)) for p in ct.PR])
        self.roots = [torch.exp(2j * torch.pi * torch.arange(p - 1) / (p - 1)) for p in ct.PR]
        self.hard = False

    def step(self, logits, j):
        hard = self.roots[j][logits.argmax(1)]
        if self.hard:
            return hard
        # straight-through: the forward pass uses the exact step (same as at test time); gradients
        # flow through the soft mixture
        w = torch.softmax(logits, 1).to(torch.complex64)
        soft = (w * self.roots[j][None, :]).sum(1)
        return hard + (soft - soft.detach())

    def forward(self, X, lens):
        outs, L = [], torch.tensor(lens)
        for j, p in enumerate(ct.PR):
            z = self.step(self.start[j](X[:, 0]), j)
            k = nn.functional.softplus(self.fall[j](X[:, 0]))[:, 0]
            for t in range(1, X.shape[1]):
                live = L > t
                z = torch.where(live, z * self.step(self.turn[j](X[:, t]), j), z)
                k = torch.where(live, k + nn.functional.softplus(self.fall[j](X[:, t]))[:, 0], k)
            outs.append(self.read[j](torch.stack([z.real, z.imag, torch.tanh(k)], 1)))
        return outs


def run(steps=3000, lr=5e-3):
    ct.OPSET[:] = [1]; ct.N = 10 ** 30
    d = ct.chord(np.array([1])).shape[-1] + 2
    net = SnapLevel(d); opt = torch.optim.Adam(net.parameters(), lr); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        X, lens, Y = ct.encode_chains(ct.chain_batch([1, 2, 3], 256), "chord")
        out = net(X, lens); loss = sum(ce(o, Y[:, j]) for j, o in enumerate(out))
        opt.zero_grad(); loss.backward(); opt.step()
    net.hard = True

    def acc(ks):
        X, lens, Y = ct.encode_chains(ct.chain_batch(ks, 3000), "chord")
        with torch.no_grad():
            out = net(X, lens)
        per = {p: round(float((o.argmax(1) == Y[:, j]).float().mean()), 3) for j, (p, o) in enumerate(zip(ct.PR, out))}
        allok = round(float(torch.stack([o.argmax(1) == Y[:, j] for j, o in enumerate(out)], 1).all(1).float().mean()), 4)
        return {"all primes": allok, "per prime": per}
    return {"1-3 factors (trained)": acc([1, 2, 3]), "4-6 factors": acc([4, 5, 6]),
            "10-12 factors": acc([10, 11, 12]), "20-24 factors": acc([20, 22, 24])}


if __name__ == "__main__":
    t = time.time(); r = run()
    print(json.dumps(r, indent=1), f"({time.time()-t:.0f}s)", flush=True)
    json.dump(r, open("results/ai_snap_level.json", "w"), indent=1)
