# Every "1" written as 1*1*1: three signed objects (exponent +1 or -1 each) on a base x.
# A cluster's net exponent m is 3,1,-1,-3 in 1,3,3,1 ways. 13 clusters, 39 objects, 2^39 sign patterns.
# Count patterns whose root reads exactly 1, for base x = 2 and x = 3 (with x = 1 every pattern reads 1).
from fractions import Fraction as F
from collections import Counter
from itertools import product
M={3:1,1:3,-1:3,-3:1}
for x in (F(2),F(3)):
    B=Counter()                                   # branch value x^a / (x^t1 + x^t2 + x^t3), weighted
    for (a,wa),(t1,w1),(t2,w2),(t3,w3) in product(M.items(),repeat=4):
        B[x**a/(x**t1+x**t2+x**t3)]+=wa*w1*w2*w3
    S2=Counter()
    for (b1,w1),(b2,w2) in product(B.items(),repeat=2): S2[b1+b2]+=w1*w2
    hits=0
    for (s,ws) in S2.items():
        for (b3,w3) in B.items():
            tot=s+b3
            for r,wr in M.items():
                if x**r==tot: hits+=ws*w3*wr
    print(f'base {x}: patterns reading exactly 1 = {hits} of {2**39}  (fraction {hits/2**39:.3e});  distinct branch values: {len(B)}')
