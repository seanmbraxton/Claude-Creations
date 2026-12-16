# Every 1 opens: closure of size n has n^2 inner units + n branch numerators + 1 outer numerator
# F(x) = x + sum_{n>=2} F(x)^(n^2+n+1)
K=120
def mul(a,b):
    c=[0]*(K+1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b[:K+1-i]):
                if y: c[i+j]+=x*y
    return c
def pw(a,e):
    r=[1]+[0]*K
    while e:
        if e&1: r=mul(r,a)
        a=mul(a,a); e>>=1
    return r
F=[0]*(K+1); F[1]=1
for _ in range(25):
    G=[0]*(K+1); G[1]=1
    n=2
    while n*n+n+1<=K:
        G=[g+p for g,p in zip(G,pw(F,n*n+n+1))]; n+=1
    F=G
for k in range(K+1):
    if F[k]: print(k,F[k])
print("missing totals:",[k for k in range(1,K+1) if not F[k]])
print("missing odd totals:",[k for k in range(1,K+1,2) if not F[k]])
