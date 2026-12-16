from fractions import Fraction as Fr
from collections import defaultdict
K=12
T=[None]+[defaultdict(int) for _ in range(K)]; T[1][Fr(1)]=1
seq=[None]+[defaultdict(int) for _ in range(K)]
for k in range(1,K+1):
    if k>=2:
        for a in range(1,k):
            for v1,c1 in T[a].items():
                for s,c2 in seq[k-a].items(): T[k][1/(v1+s)]+=c1*c2
    for v,c in T[k].items(): seq[k][v]+=c
    for a in range(1,k):
        for v1,c1 in T[a].items():
            for s,c2 in seq[k-a].items(): seq[k][v1+s]+=c1*c2
first={}
for k in range(1,K+1):
    for v in T[k]:
        first.setdefault(v,k)
def climb(v):  # whole turns at each level of v -> 1/v -> ...
    out=[]; x=v
    while True:
        a=x.numerator//x.denominator; out.append(a); r=x-a
        if r==0: return out
        x=1/r
print("return  fewest-tips  climb-counts(1/v)")
for v in sorted(first):
    if v<=1 and v.denominator<=7:
        c=climb(1/v); print(f"{str(v):6} {first[v]:4}   {c}  sum={sum(c)}")
