"""Experiment: keeping the capacity to learn (second session, the owner's ground).

A small network learns a long sequence of tasks on the same inputs, each task a fresh set of random
labels. Over many tasks, networks trained this way are known to lose the capacity to learn
(loss of plasticity). We compare ways of forgetting:

  keep     nothing is forgotten; training simply continues
  erase    the whole network is wiped before each task (full plasticity, nothing kept)
  reset    hardened hidden units (almost never active) are wiped and re-drawn: forgetting as erasure
  passage  hardened hidden units pass to a lower level: their input weights are kept, frozen, and
           still feed the readout, which can learn to use them again; a fresh unit takes their place.
           Forgetting as passage, not erasure (Claude's operationalization of the owner's image).
  reset_alive / passage_alive   as reset / passage, but each task the 4 least-used live units of the
           second layer also go, before they harden (so what passes still carries something)
  shrink   all weights shrink a little toward nothing and get a little noise before each task
           (a known remedy, for comparison)

Measured:
  plasticity     accuracy reached on each new task within a fixed training budget
  re-remember    after the whole sequence, how well the network relearns the FIRST task's labels
                 within a short budget (can the forgotten be remembered?)
  dormant        fraction of live hidden units that have hardened

Plain numpy, full-batch Adam. Rules and every number below are Claude's choices.
"""
import json, sys
import numpy as np

N, D, H, OUT = 256, 16, 64, 2
TASKS, STEPS, LR = 120, 300, 3e-3
RELEARN = 10
DORMANT = 0.01          # a unit active on fewer than 1% of inputs counts as hardened
ARCHIVE_MAX = 4 * H


def adam_state(params):
    return {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in params.items()}


class Net:
    def __init__(self, rng):
        self.rng = rng
        self.p = {}
        self.init_layer("W1", "b1", D, H)
        self.init_layer("W2", "b2", H, H)
        self.p["Wo"] = np.zeros((H, OUT)); self.p["bo"] = np.zeros(OUT)
        self.arch_W = np.zeros((D, 0)); self.arch_b = np.zeros(0)       # archived layer-1 units
        self.arch_W2 = np.zeros((H, 0)); self.arch_b2 = np.zeros(0)     # archived layer-2 units
        self.p["Wa"] = np.zeros((0, OUT))                               # readout from the archive
        self.opt = adam_state(self.p); self.t = 0

    def init_layer(self, wk, bk, i, o, cols=None):
        W = self.rng.normal(0, np.sqrt(2 / i), (i, o))
        if cols is None:
            self.p[wk] = W; self.p[bk] = np.zeros(o)
        else:
            self.p[wk][:, cols] = W[:, cols]; self.p[bk][cols] = 0

    def forward(self, X):
        p = self.p
        a1 = X @ p["W1"] + p["b1"]; h1 = np.maximum(a1, 0)
        a2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(a2, 0)
        out = h2 @ p["Wo"] + p["bo"]
        ha = None
        if self.p["Wa"].shape[0]:
            # archived units read the same layer they lived in; frozen
            ha = np.maximum(h1 @ self.arch_W2 + self.arch_b2, 0)
            out = out + ha @ p["Wa"]
        return (a1, h1, a2, h2, ha), out

    def step(self, X, Y):
        p = self.p
        (a1, h1, a2, h2, ha), out = self.forward(X)
        z = out - out.max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        g = pr.copy(); g[np.arange(len(Y)), Y] -= 1; g /= len(Y)
        grads = {"Wo": h2.T @ g, "bo": g.sum(0)}
        if ha is not None:
            grads["Wa"] = ha.T @ g
        else:
            grads["Wa"] = np.zeros_like(p["Wa"])
        d2 = (g @ p["Wo"].T) * (a2 > 0)
        grads["W2"] = h1.T @ d2; grads["b2"] = d2.sum(0)
        dh1 = d2 @ p["W2"].T
        if ha is not None:
            dh1 = dh1 + ((g @ p["Wa"].T) * (ha > 0)) @ self.arch_W2.T
        d1 = dh1 * (a1 > 0)
        grads["W1"] = X.T @ d1; grads["b1"] = d1.sum(0)
        self.t += 1
        for k, gk in grads.items():
            m, v = self.opt[k]
            m[:] = 0.9 * m + 0.1 * gk; v[:] = 0.999 * v + 0.001 * gk * gk
            mh = m / (1 - 0.9 ** self.t); vh = v / (1 - 0.999 ** self.t)
            p[k] -= LR * mh / (np.sqrt(vh) + 1e-8)

    def accuracy(self, X, Y):
        return float((self.forward(X)[1].argmax(1) == Y).mean())

    def dormant_cols(self, X):
        (_, h1, _, h2, _), _ = self.forward(X)
        return np.where((h1 > 0).mean(0) < DORMANT)[0], np.where((h2 > 0).mean(0) < DORMANT)[0]

    def reset_opt(self, k, cols, axis):
        for s in self.opt[k]:
            if axis == 1: s[:, cols] = 0
            elif axis == 0: s[cols] = 0

    def least_used(self, X, k):
        (_, _, _, h2, _), _ = self.forward(X)
        util = np.abs(h2).mean(0) * np.abs(self.p["Wo"]).sum(1)
        return np.argsort(util)[:k]

    def reset(self, X, keep=False, alive=0):
        c1, c2 = self.dormant_cols(X)
        if alive:
            c2 = np.union1d(c2, self.least_used(X, alive)).astype(int)
        if keep and len(c2):
            # passage: the hardened unit goes down a level, kept and frozen; its readout stays learnable
            self.arch_W2 = np.concatenate([self.arch_W2, self.p["W2"][:, c2]], 1)
            self.arch_b2 = np.concatenate([self.arch_b2, self.p["b2"][c2]])
            self.p["Wa"] = np.concatenate([self.p["Wa"], self.p["Wo"][c2]], 0)
            if self.arch_W2.shape[1] > ARCHIVE_MAX:          # the oldest of the lower level is let go
                cut = self.arch_W2.shape[1] - ARCHIVE_MAX
                self.arch_W2 = self.arch_W2[:, cut:]; self.arch_b2 = self.arch_b2[cut:]; self.p["Wa"] = self.p["Wa"][cut:]
            self.opt["Wa"] = [np.zeros_like(self.p["Wa"]), np.zeros_like(self.p["Wa"])]
        for k, b, cols, i in (("W1", "b1", c1, D), ("W2", "b2", c2, H)):
            if len(cols):
                self.init_layer(k, b, i, self.p[k].shape[1], cols)
                self.reset_opt(k, cols, 1); self.reset_opt(b, cols, 0)
        if len(c1):
            self.p["W2"][c1] = 0; self.reset_opt("W2", c1, 0)
        if len(c2):
            self.p["Wo"][c2] = 0; self.reset_opt("Wo", c2, 0)
        return len(c1) + len(c2)

    def shrink(self, lam=0.8, sigma=0.01):
        for k in ("W1", "W2", "Wo"):
            self.p[k] = lam * self.p[k] + self.rng.normal(0, sigma, self.p[k].shape)


def run(method, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (N, D))
    labels = [rng.integers(0, OUT, N) for _ in range(TASKS)]
    net = Net(np.random.default_rng(seed + 1000))
    acc, dorm = [], []
    for t, Y in enumerate(labels):
        if t:
            if method == "erase": net = Net(np.random.default_rng(seed * 7 + t))
            elif method == "reset": net.reset(X)
            elif method == "passage": net.reset(X, keep=True)
            elif method == "passage_alive": net.reset(X, keep=True, alive=4)
            elif method == "reset_alive": net.reset(X, alive=4)
            elif method == "shrink": net.shrink()
        for _ in range(STEPS):
            net.step(X, labels[t])
        acc.append(net.accuracy(X, Y))
        c1, c2 = net.dormant_cols(X); dorm.append((len(c1) + len(c2)) / (2 * H))
    # can a recent task (8 tasks back) be remembered again with a short budget?
    import copy
    back = TASKS - 8
    probe = copy.deepcopy(net)
    for _ in range(RELEARN):
        probe.step(X, labels[back])
    relearn_recent = probe.accuracy(X, labels[back])
    # can the first task be remembered again with a short budget?
    for _ in range(RELEARN):
        net.step(X, labels[0])
    relearn = net.accuracy(X, labels[0])
    # control: a fresh network with the same short budget
    fresh = Net(np.random.default_rng(seed + 99))
    for _ in range(RELEARN):
        fresh.step(X, labels[0])
    return {"acc": acc, "dormant": dorm, "relearn_first": relearn, "relearn_recent": relearn_recent, "fresh_first": fresh.accuracy(X, labels[0]),
            "archive": int(net.arch_W2.shape[1])}


if __name__ == "__main__":
    methods = sys.argv[1:] or ["keep", "erase", "reset", "passage", "reset_alive", "passage_alive", "shrink"]
    seeds = [0, 1, 2]
    res = {}
    for m in methods:
        rs = [run(m, s) for s in seeds]
        acc = np.array([r["acc"] for r in rs])
        res[m] = {"first10": float(acc[:, :10].mean()), "last20": float(acc[:, -20:].mean()),
                  "dormant_last": float(np.mean([r["dormant"][-1] for r in rs])),
                  "relearn_first": float(np.mean([r["relearn_first"] for r in rs])),
                  "fresh_first": float(np.mean([r["fresh_first"] for r in rs])),
                  "relearn_recent": float(np.mean([r["relearn_recent"] for r in rs])),
                  "archive": int(np.mean([r["archive"] for r in rs])),
                  "acc_curve": acc.mean(0).round(3).tolist()}
        r = res[m]
        print(f"{m:8s} new-task accuracy first 10 tasks {r['first10']:.3f}, last 20 {r['last20']:.3f} | "
              f"hardened units {r['dormant_last']:.2f} | relearn task 1: {r['relearn_first']:.3f} "
              f"(fresh net {r['fresh_first']:.3f}) | relearn task 8 back: {r['relearn_recent']:.3f} | archive {r['archive']}", flush=True)
    if len(methods) == 7:
        json.dump(res, open("results/ai_plasticity.json", "w"))
