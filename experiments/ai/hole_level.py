"""Experiment E: the hole as a new dimension, not a collapse to 0 (user's correction).

For each prime p the memory is (phase z, level k): a number is p^k * u with u not divisible by p.
Each factor x turns the phase by a learned turn (from x's features) and adds a learned
non-negative step to the level (how far x falls into p's hole). Nothing is erased: the phase keeps
rotating with the part of x that p does not divide, and the level records the descent.
Readout of the remainder mod p uses the phase and whether the level is above zero.
Same multiplication-only chains as clock_state.py: trained on 1-3 factors, tested on 4-6, 10-12.
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, "experiments/ai")
import chord_tokens as ct

torch.manual_seed(0)


class HoleLevel(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.turn = nn.ModuleList([nn.Linear(d_in, 2) for _ in ct.PR])
        self.start = nn.ModuleList([nn.Linear(d_in, 2) for _ in ct.PR])
        self.fall = nn.ModuleList([nn.Linear(d_in, 1) for _ in ct.PR])     # step down into the hole
        self.read = nn.ModuleList([nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, p)) for p in ct.PR])
        self.snap = False      # after training: round every turn to the nearest exact step of p's ring
        self.lock_eps = None   # fuzzy locking: within eps (fraction of a ring step) of a ring position,
        self.lock_k = 0.5      #   pull the phase toward it by fraction lock_k each step; outside eps, leave it free

    def forward(self, X, lens):
        outs, L = [], torch.tensor(lens)
        for j, p in enumerate(ct.PR):
            def unit(v, p=p):
                v = v / (v.abs() + 1e-6)
                if self.snap:
                    step = 2 * torch.pi / (p - 1)
                    v = torch.exp(1j * torch.round(torch.angle(v) / step) * step)
                return v
            z = unit(torch.view_as_complex(self.start[j](X[:, 0]).contiguous()))
            k = nn.functional.softplus(self.fall[j](X[:, 0]))[:, 0]
            for t in range(1, X.shape[1]):
                live = L > t
                u = unit(torch.view_as_complex(self.turn[j](X[:, t]).contiguous()))
                z = torch.where(live, z * u, z)
                if self.lock_eps is not None:
                    step = 2 * torch.pi / (p - 1)
                    th = torch.angle(z); d = th - torch.round(th / step) * step          # offset from nearest ring position
                    w = torch.clamp(1 - (d / (self.lock_eps * step)) ** 2, min=0)    # smooth basin of width eps
                    z = torch.where(live, z * torch.exp(-1j * self.lock_k * w * d), z)
                k = torch.where(live, k + nn.functional.softplus(self.fall[j](X[:, t]))[:, 0], k)
            feats = torch.stack([z.real, z.imag, torch.tanh(k)], 1)
            outs.append(self.read[j](feats))
        return outs


TRAIN_KS = [1, 2, 3]


def run(steps=3000, lr=5e-3, snap_after=False, lock_eps=None):
    ct.OPSET[:] = [1]; ct.N = 10 ** 30
    d = ct.chord(np.array([1])).shape[-1] + 2
    net = HoleLevel(d); net.lock_eps = lock_eps; opt = torch.optim.Adam(net.parameters(), lr); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        X, lens, Y = ct.encode_chains(ct.chain_batch(TRAIN_KS, 256), "chord")
        out = net(X, lens); loss = sum(ce(o, Y[:, j]) for j, o in enumerate(out))
        opt.zero_grad(); loss.backward(); opt.step()
    net.snap = snap_after

    def acc(ks):
        X, lens, Y = ct.encode_chains(ct.chain_batch(ks, 3000), "chord")
        with torch.no_grad():
            out = net(X, lens)
        per = {p: round(float((o.argmax(1) == Y[:, j]).float().mean()), 3) for j, (p, o) in enumerate(zip(ct.PR, out))}
        allok = round(float(torch.stack([o.argmax(1) == Y[:, j] for j, o in enumerate(out)], 1).all(1).float().mean()), 4)
        return {"all primes": allok, "per prime": per}
    return {"1-3 factors (trained)": acc([1, 2, 3]), "4-6 factors": acc([4, 5, 6]), "10-12 factors": acc([10, 11, 12]),
            "20-24 factors": acc([20, 22, 24]), "30-36 factors": acc([30, 33, 36])}


if __name__ == "__main__":
    snap = "snap" in sys.argv
    lock = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("lock=")), None)
    if "returns" in sys.argv:            # train on chains long enough to go round the ring and return
        TRAIN_KS[:] = [1, 2, 3, 8, 9, 10, 11, 12]
    t = time.time(); r = run(snap_after=snap, lock_eps=lock)
    print(json.dumps(r, indent=1), f"({time.time()-t:.0f}s)", flush=True)
    name = "results/ai_hole_level" + ("_returns" if "returns" in sys.argv else "") + ("_snapped_after" if snap else "") + (f"_lock{lock}" if lock is not None else "") + ".json"
    json.dump(r, open(name, "w"), indent=1)
