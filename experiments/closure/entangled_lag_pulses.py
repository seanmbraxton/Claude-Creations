# Ent(A,B) then G(F(A), P(B), tau) with finite pulses. Rotating frame: each ion's clock = its detuning dA, dB.
# F: drive on A, Rabi rate OmF for duration tF (flip angle = OmF*tF, pi = full flip).
# P: extra Z turning on B at rate wP for duration tP (angle = wP*tP).
import numpy as np
X=np.array([[0,1],[1,0]],complex); Z=np.diag([1,-1]).astype(complex); I=np.eye(2)
def expm2(H,dt):
    w,v=np.linalg.eigh(H); return v@np.diag(np.exp(-1j*w*dt))@v.conj().T
def run(tau, flip=np.pi, tF=0.2, Pang=0.8, tP=0.2, dA=3.0, dB=1.0, T=4.0, analysis=False, n=4000):
    psi=np.array([1,0,0,1],complex)/np.sqrt(2); dt=T/n
    cF,cP=T/2-tau/2,T/2+tau/2
    for k in range(n):
        t=(k+0.5)*dt
        HA=dA/2*Z + (flip/tF/2*X if abs(t-cF)<tF/2 else 0*X)
        HB=dB/2*Z + (Pang/tP/2*Z if abs(t-cP)<tP/2 else 0*Z)
        psi=np.kron(expm2(HA,dt),expm2(HB,dt))@psi
    if analysis:
        Ry=expm2(np.array([[0,-1j],[1j,0]])/2*np.pi/2,1)       # quarter-turn on both before reading
        psi=np.kron(Ry,Ry)@psi
    p=abs(psi)**2; return p   # order 00,01,10,11
print('Read directly in 0/1 (full flip):   P(00) P(01) P(10) P(11)')
for tau in (-1,0,1):
    print(f'  tau={tau:+d}:', np.round(run(tau),3))
print('Partial flips, read directly (tau=0):')
for f in (np.pi/4,np.pi/2,3*np.pi/4):
    print(f'  flip={f/np.pi:.2f} pi:', np.round(run(0,flip=f),3))
print('With a quarter-turn on both before reading: parity = P(same) - P(different)')
for tau in (-1,-0.5,0,0.5,1):
    p=run(tau,analysis=True); print(f'  tau={tau:+.1f}: parity={p[0]+p[3]-p[1]-p[2]:+.3f}   probs={np.round(p,3)}')
