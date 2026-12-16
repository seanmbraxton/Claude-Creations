# All tips at the same depth (like the original examples). Ordered children, >=2 per joint.
from fractions import Fraction as Fr
from collections import defaultdict
K=24
def joints_from(L):
    seq=[defaultdict(int) for _ in range(K+1)]  # length>=1
    J=[defaultdict(int) for _ in range(K+1)]
    for k in range(1,K+1):
        for a in range(1,k):
            for v,c in L[a].items():
                for s,c2 in seq[k-a].items(): J[k][1/(v+s)]+=c*c2
        for v,c in L[k].items(): seq[k][v]+=c
        for a in range(1,k):
            for v,c in L[a].items():
                for s,c2 in seq[k-a].items(): seq[k][v+s]+=c*c2
    return J
L=[defaultdict(int) for _ in range(K+1)]; L[1][Fr(1)]=1
tot=defaultdict(int)
for d in range(1,5):
    L=joints_from(L)
    row={k:L[k][Fr(1)] for k in range(K+1) if L[k].get(Fr(1))}
    print("depth",d,row)
