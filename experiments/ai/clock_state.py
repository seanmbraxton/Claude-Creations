"""Experiment D: memory that rotates. Same addition-only / multiplication-only chains as
chord_tokens.py, but the recurrent state is one unit phase per prime, and each input turns it:

    z_p  <-  z_p * u_p(x),   u_p(x) = normalise(W_p . features(x))   (complex multiplication)

The only learned parts are the maps W_p from the input features to a turn, and the readout
(which of p remainders the final phase points to). Nothing tells the model that features encode
angles; it must learn that. Trained on 1-3 operations, tested on 4-6 and 10-12.
Inputs: chord features of each number (additive and multiplicative clocks, as before).
"""
import json, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, "experiments/ai")
import chord_tokens as ct

torch.manual_seed(0)


class ClockState(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.turn = nn.ModuleList([nn.Linear(d_in, 2) for _ in ct.PR])      # input -> a turn (as a 2-vector)
        self.start = nn.ModuleList([nn.Linear(d_in, 2) for _ in ct.PR])     # first number -> initial phase
        self.read = nn.ModuleList([nn.Linear(3, p) for p in ct.PR])
        self.gate = nn.ModuleList([nn.Linear(d_in, 1) for _ in ct.PR])      # lets a turn also collapse into 0
        self.use_gate = False

    def forward(self, X, lens):
        outs = []
        for j, p in enumerate(ct.PR):
            z = torch.view_as_complex(self.start[j](X[:, 0]).contiguous())
            z = z / (z.abs() + 1e-6)
            for t in range(1, X.shape[1]):
                u = torch.view_as_complex(self.turn[j](X[:, t]).contiguous()); u = u / (u.abs() + 1e-6)
                if self.use_gate:
                    u = u * torch.sigmoid(self.gate[j](X[:, t]))[:, 0]
                live = (torch.tensor(lens) > t)
                z = torch.where(live, z * u, z)
            r = torch.view_as_real(z)
            outs.append(self.read[j](torch.cat([r, z.abs()[:, None]], 1)))
        return outs


def run(opset, steps=2500, gate=False):
    ct.OPSET[:] = opset
    ct.N = 10 ** 30          # targets are remainders, so results may exceed the digit range
    d = ct.chord(np.array([1])).shape[-1] + 2
    net = ClockState(d); net.use_gate = gate; opt = torch.optim.Adam(net.parameters(), 1e-2); ce = nn.CrossEntropyLoss()
    for s in range(steps):
        X, lens, Y = ct.encode_chains(ct.chain_batch([1, 2, 3], 256), "chord")
        out = net(X, lens); loss = sum(ce(o, Y[:, j]) for j, o in enumerate(out))
        opt.zero_grad(); loss.backward(); opt.step()

    def acc(ks):
        X, lens, Y = ct.encode_chains(ct.chain_batch(ks, 3000), "chord")
        with torch.no_grad():
            out = net(X, lens)
        return round(float(torch.stack([o.argmax(1) == Y[:, j] for j, o in enumerate(out)], 1).all(1).float().mean()), 4)
    return {"1-3 ops (trained)": acc([1, 2, 3]), "4-6 ops": acc([4, 5, 6]), "10-12 ops": acc([10, 11, 12])}


if __name__ == "__main__":
    res = {}
    runs = (("plus", [0], False), ("times", [1], False), ("times, can fall into 0", [1], True))
    if len(sys.argv) > 1: runs = [r for r in runs if r[0] == sys.argv[1]]
    for name, opset, gate in runs:
        t = time.time(); r = run(opset, gate=gate); res[name] = r
        print(f"clock-state | {name:5s} {r}  ({time.time()-t:.0f}s)", flush=True)
    import os
    old = json.load(open("results/ai_clock_state.json")) if os.path.exists("results/ai_clock_state.json") else {}
    old.update(res); json.dump(old, open("results/ai_clock_state.json", "w"), indent=1)
