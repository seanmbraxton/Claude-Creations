"""Fair baseline for B: digits in, digits of the sum out (place value with carries), same network
size and training, same splits (train a, b < 2000; test new pairs < 2000 and a, b in [2000, 17017))."""
import json, numpy as np, torch, torch.nn as nn
torch.manual_seed(0); rng = np.random.default_rng(0)
D = 6
onehot = lambda n: np.concatenate([np.eye(10)[(np.asarray(n) // 10 ** k) % 10] for k in range(5)], 1)
digs = lambda n: np.stack([(np.asarray(n) // 10 ** k) % 10 for k in range(D)], 1)
X = lambda a, b: torch.tensor(np.concatenate([onehot(a), onehot(b)], 1), dtype=torch.float32)
Y = lambda a, b: torch.tensor(digs(a + b), dtype=torch.long)
body = nn.Sequential(nn.Linear(100, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
heads = nn.ModuleList([nn.Linear(256, 10) for _ in range(D)])
opt = torch.optim.Adam(list(body.parameters()) + list(heads.parameters()), 1e-3); ce = nn.CrossEntropyLoss()
a, b = rng.integers(0, 2000, 40000), rng.integers(0, 2000, 40000); xtr, ytr = X(a, b), Y(a, b)
for s in range(4000):
    i = torch.randint(0, 40000, (512,)); h = body(xtr[i])
    loss = sum(ce(hd(h), ytr[i, j]) for j, hd in enumerate(heads)); opt.zero_grad(); loss.backward(); opt.step()
def acc(a, b):
    with torch.no_grad():
        h = body(X(a, b)); y = Y(a, b)
        return round(float(torch.stack([hd(h).argmax(1) == y[:, j] for j, hd in enumerate(heads)], 1).all(1).float().mean()), 4)
res = {"seen range, new pairs": acc(rng.integers(0, 2000, 5000), rng.integers(0, 2000, 5000)),
       "larger numbers": acc(rng.integers(2000, 17017, 5000), rng.integers(2000, 17017, 5000))}
print("add | digits -> digits of the sum", res)
json.dump(res, open("results/ai_digits_baseline.json", "w"), indent=1)
