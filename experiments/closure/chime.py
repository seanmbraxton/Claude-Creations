# The lag rings: a(t) is the lag's deviation, a'' + 2*g*a' + W^2 a = drive(t),
# driven by how fast the lead turns about the hole (its phase rate). Straight pass at distance d, speed 1.
import math, cmath
def ring(d, W, g=0.0, side=+1, L=60, n=600000):
    dt=2*L/n; a=0.0; va=0.0; prev=complex(-L, side*d)
    for k in range(1,n+1):
        t=-L+k*dt; cur=complex(t, side*d)
        drive=cmath.phase(cur/prev)/dt; prev=cur
        acc=drive-2*g*va-W*W*a; va+=acc*dt; a+=va*dt     # semi-implicit step
    amp=math.hypot(a, va/W)                               # ring amplitude after passage
    ph=math.atan2(-va/W, a)
    return amp, ph
print('chime amplitude after a straight pass (undamped), compared with (pi/W)*exp(-W*d):')
for W in (1.0,4.0):
    for d in (0.05,0.25,0.5,1.0):
        amp,ph=ring(d,W)
        print(f'  W={W}  d={d:<5} amp={amp:.4f}  predicted={math.pi/W*math.exp(-W*d):.4f}')
print('which side of the hole:')
for s in (+1,-1):
    amp,ph=ring(0.25,4.0,side=s); print(f'  side {s:+d}: amp={amp:.4f}  ring phase={ph:+.3f}')
