# A dweller = leading point z(t) and lagging reflection z(t - tau).
# Its extent in log terms: span(t) = ln z(t) - ln z(t - tau), taken as the small step (no wrapping).
import cmath, math
def run(path, T, tau, n=20000):
    dt=T/n; total=0; peak=0
    for k in range(1,n+1):
        t=k*dt
        a,b=path(t),path(t-tau)
        span=cmath.log(a/b)            # small ratio -> principal log is the honest local step
        total+=span*dt/tau             # sum of span over time, per unit lag
        peak=max(peak,abs(span))
    return total, peak
# 1) circle around the hole (0) twice
circ=lambda t: 1.3*cmath.exp(1j*t)
tot,pk=run(circ,4*math.pi,0.01)
print('two loops around 0: accumulated extent /(2*pi*i) =', round((tot/(2j*math.pi)).real,4), ' peak span', round(pk,4))
# 2) loop that does NOT enclose the hole
off=lambda t: 3+1.3*cmath.exp(1j*t)
tot,pk=run(off,2*math.pi,0.01)
print('loop not around 0:  accumulated /(2*pi*i) =', round((tot/(2j*math.pi)).real,4))
# 3) straight pass near the hole at distance d: extent swells near it, total = half turn
for d in (0.5,0.1,0.01):
    line=lambda t,d=d: (t-50)+1j*d
    tot,pk=run(line,100,0.01,200000)
    print(f'straight pass at distance {d}: peak span {pk:.4f} (lag 0.01 -> ~0.01/{d}={0.01/d:.3f}),  phase gathered {tot.imag:.4f} (pi={math.pi:.4f})')
