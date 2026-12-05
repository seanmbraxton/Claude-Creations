"""Spiral probe around a vortex core (the owner's measurement).

Out along a spiral r = r_in exp(eps*theta/2pi), counter-clockwise; back clockwise offset by one
turn (eps in log-scale), closing a thin band. The band reading is the vorticity of the
amplitude-weighted flow |A|^2 grad(phase) passing through it. Bands tile the window from the inner
radius to the outer one. The starting axis is swept over 48 directions, because r tied to theta
locks each point to one crossing direction.

Usage: python spiral_probe.py out/calm/final_field.npz   (any final_field.npz from run.py)
"""
import numpy as np, sys
from scipy.ndimage import map_coordinates
sys.path.insert(0, '.')
import cgl, viz
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIELD = sys.argv[1] if len(sys.argv) > 1 else 'out/calm/final_field.npz'
A0=np.load(FIELD)['A']; N=A0.shape[0]
W=cgl.plaquette_winding(A0); pos,q=cgl.defect_positions(W)
d=np.abs(pos[:,None]-pos[None]); d=np.minimum(d,N-d); D=np.sqrt((d**2).sum(-1)); np.fill_diagonal(D,np.inf)
def prep(c):
    cy,cx=pos[c]; A=np.roll(A0,(N//2-int(cy),N//2-int(cx)),axis=(0,1)); f=8
    U=viz.spectral_upsample(A,f); y0=(N//2)*f; L=44*f; Uc=U[y0-L:y0+L,y0-L:y0+L]
    iy,ix=np.unravel_index(np.argmin(np.abs(Uc[L-3*f:L+3*f,L-3*f:L+3*f])),(6*f,6*f)); iy+=L-3*f; ix+=L-3*f
    gy,gx=np.gradient(Uc); jx=np.imag(np.conj(Uc)*gx)*f; jy=np.imag(np.conj(Uc)*gy)*f
    at=lambda F,yy,xx: map_coordinates(F,[iy+yy*f,ix+xx*f],order=3,mode='nearest')
    def loopint(theta,s):
        r=np.exp(s); x=r*np.cos(theta); y=r*np.sin(theta); dx=np.diff(x); dy=np.diff(y); xm=(x[1:]+x[:-1])/2; ym=(y[1:]+y[:-1])/2
        return (at(jx,ym,xm)*dx+at(jy,ym,xm)*dy).sum()/(2*np.pi)
    return loopint, q[c], D[c].min()
def bands(loopint, eps, th0, s_in, s_out, M=500):
    turns=int(round((s_out-s_in)/eps)); out=[]
    for t in range(turns):
        T=th0+np.linspace(2*np.pi*t,2*np.pi*(t+1),M+1); S=s_in+eps*(T-th0)/(2*np.pi)
        loop=np.r_[T,T[-1]*np.ones(16),T[::-1],T[0]*np.ones(16)]
        Sl=np.r_[S,np.linspace(S[-1],S[-1]+eps,16),S[::-1]+eps,np.linspace(S[0]+eps,S[0],16)]
        out.append(-loopint(loop,Sl))          # sign: report in the core's own sense
    return np.array(out)
eps=0.4; starts=np.linspace(0,2*np.pi,48,endpoint=False)
iso=int(np.argmax(D.min(1))); crowd=int(np.argmin(D.min(1)))
fig,axs=plt.subplots(1,3,figsize=(16,4.6))
for c,label,col in ((iso,'isolated core','#1c7ed6'),(crowd,'crowded core','#d9480f')):
    loopint,n,dn=prep(c)
    s_in=np.log(0.15); s_out=min(np.log(12.0),np.log(0.45*dn)); s_out=s_in+eps*int((s_out-s_in)/eps)
    B=np.array([bands(loopint,eps,t0,s_in,s_out) for t0 in starts])      # starts x bands
    tot=B.sum(1)
    print(f"{label}: winding {n:+d}, neighbour at {dn:.1f} cells, window r 0.15..{np.exp(s_out):.2f}")
    print(f"   total over window, across 48 start axes: mean {tot.mean():+.4f}  spread (max-min) {tot.max()-tot.min():.4f}")
    # continuous scale profile: band flux per unit log-scale vs band centre, every start axis
    centres=s_in+eps*(np.arange(B.shape[1])+1)    # a band spans s..s+2eps around its middle turn
    for k in range(B.shape[1]):
        sh=centres[k]+eps*starts/(2*np.pi)*0      # start axis rotates the band, its scale span is fixed
    spread=(B.max(0)-B.min(0)); rel=spread/np.maximum(np.abs(B.mean(0)),1e-9)
    print("   per band: mean flux, directional spread (max-min across start axes):")
    for k in range(B.shape[1]):
        print(f"     r {np.exp(s_in+eps*k):6.2f}-{np.exp(s_in+eps*(k+2)):6.2f}: {B[:,k].mean():+.4f}  spread {spread[k]:.4f}")
    axs[0].plot(starts*180/np.pi, tot, color=col, label=label)
    axs[1].errorbar(np.exp(centres), B.mean(0)/(2*eps), yerr=spread/(4*eps), color=col, marker='o', ms=3, capsize=2, label=label)
    kmax=int(np.argmax(spread)); axs[2].plot(starts*180/np.pi, B[:,kmax], color=col, label=f"{label}: band r≈{np.exp(centres[kmax]):.1f}")
axs[0].set_xlabel('starting axis (degrees)'); axs[0].set_ylabel('total over window / 2π'); axs[0].legend(frameon=False)
axs[1].set_xscale('log'); axs[1].set_xlabel('radius (cells, log)'); axs[1].set_ylabel('flux per unit log-scale'); axs[1].legend(frameon=False)
axs[2].set_xlabel('starting axis (degrees)'); axs[2].set_ylabel('band flux / 2π'); axs[2].legend(frameon=False, fontsize=8)
for a in axs: a.grid(alpha=.25)
fig.suptitle('Spiral probe with the starting axis swept: what is direction-free and what carries direction')
fig.tight_layout(); import os; os.makedirs('out/spiral', exist_ok=True); fig.savefig('out/spiral/' + os.path.basename(os.path.dirname(FIELD) or 'field') + '_spiral_sweep.png', dpi=120)
