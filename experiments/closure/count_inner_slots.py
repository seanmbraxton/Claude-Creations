# F(x) = x + sum_{n>=2} F(x)^(n^2); coefficient of x^k = number of forms of 1 with k unit leaves
K=60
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
for _ in range(10):
    G=[0]*(K+1); G[1]=1
    n=2
    while n*n<=K:
        P=pw(F,n*n); G=[g+p for g,p in zip(G,P)]; n+=1
    F=G
print([(k,F[k]) for k in range(K+1) if F[k]])
# depth view, fixed n: leaves after d levels
for n in (2,3): print(n,[n**(2*d) for d in range(5)])
