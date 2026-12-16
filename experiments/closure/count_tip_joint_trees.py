# Tips = 1. Joint = 1/(sum of its children), at least 2 children. Children ordered.
from fractions import Fraction as Fr
from collections import defaultdict
K=13
T=[None]+[defaultdict(int) for _ in range(K)]   # T[k][value] = #trees with k tips
T[1][Fr(1)]=1
# S[m][k][sigma]: sequences of m>=1 trees, k tips, value-sum sigma (built incrementally)
for k in range(2,K+1):
    # sequences of >=2 trees with k tips: build seq[j] for j<k tips, any length>=1
    pass
# simpler: compute seq1[k] (length>=1) and joint from length>=2 = seq(len>=1) minus single tree
seq=[None]+[defaultdict(int) for _ in range(K)]  # length >=1
for k in range(1,K+1):
    # joints with k tips: sequences of length>=2 = first tree (a tips) + seq of length>=1 (k-a tips)
    if k>=2:
        for a in range(1,k):
            for v1,c1 in T[a].items():
                for s,c2 in seq[k-a].items():
                    T[k][1/(v1+s)] += c1*c2
    # seq length>=1 with k tips
    for v,c in T[k].items(): seq[k][v]+=c
    for a in range(1,k):
        for v1,c1 in T[a].items():
            for s,c2 in seq[k-a].items():
                seq[k][v1+s]+=c1*c2
print("tips  trees  value=1  distinct values")
for k in range(1,K+1):
    print(k, sum(T[k].values()), T[k].get(Fr(1),0), len(T[k]))
# smallest-tip examples of value 1 already known; list which values appear for k=4
print(sorted(T[4].items()))
