"""Experiment A: rotary position embeddings as returns at finite resolution.

A rotary encoding turns pair i of a vector by angle w_i * position. Two positions are told
apart only if their rotations differ by more than the numerical resolution. We measure:
  1. exact collisions: positions whose rotation angles are identical once position and angle
     are stored at a given precision (fp32, fp16, bf16);
  2. false returns: the smallest distance D > 0 at which every pair has come back to within a
     tolerance delta (all angles within delta of a whole turn), for several frequency designs.
"""
import json, math
import numpy as np
import torch

D_HEAD = 64
M = D_HEAD // 2


def designs():
    i = np.arange(M)
    std = 10000.0 ** (-2 * i / D_HEAD)                       # standard rotary frequencies
    P = 4096                                                  # commensurate: multiples of 2*pi/P
    comm = np.maximum(1, np.round(std * P / (2 * math.pi))) * 2 * math.pi / P
    rng = np.random.default_rng(0)
    rand = np.sort(np.exp(rng.uniform(np.log(std.min()), np.log(std.max()), M)))[::-1]
    return {"standard (geometric, base 10000)": std,
            "commensurate (all multiples of 2pi/4096)": comm,
            "random log-uniform, same band": rand}


def collisions(dtype, n=65536):
    """Count positions in [0, n) whose full set of rotation angles collides with another's."""
    w = torch.tensor(designs()["standard (geometric, base 10000)"], dtype=torch.float32)
    pos = torch.arange(n, dtype=torch.float32).to(dtype)        # position stored at this precision
    ang = (pos[:, None].to(dtype) * w.to(dtype)[None, :])         # angle computed at this precision
    c, s = torch.cos(ang.float()).to(dtype), torch.sin(ang.float()).to(dtype)
    key = torch.cat([c, s], 1).float().numpy()
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    distinct = len(counts)
    return {"positions": n, "distinct rotations": int(distinct),
            "first collision at position": int(np.argmax(counts[inv] > 1)) if (counts > 1).any() else None}


def false_returns(w, deltas=(0.3, 0.1, 0.03), max_d=2_000_000, chunk=200_000):
    """Smallest D>0 where all angles w_i*D are within delta (radians) of a multiple of 2pi."""
    out = {}
    for delta in deltas:
        found = None
        for start in range(1, max_d, chunk):
            d = np.arange(start, min(start + chunk, max_d), dtype=np.float64)
            ang = np.outer(d, w)
            dev = np.abs((ang + math.pi) % (2 * math.pi) - math.pi).max(1)
            hit = np.nonzero(dev < delta)[0]
            if len(hit):
                found = int(d[hit[0]])
                break
        out[str(delta)] = found
    return out


if __name__ == "__main__":
    res = {"collisions": {k: collisions(v) for k, v in
                          {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.items()},
           "false_returns": {name: false_returns(w) for name, w in designs().items()},
           "slowest period": {name: float(2 * math.pi / w.min()) for name, w in designs().items()}}
    print(json.dumps(res, indent=1))
    json.dump(res, open("results/ai_rope_returns.json", "w"), indent=1)
