# Dipole emission from an ion with field B along z, imaged by a lens of numerical aperture NA along a
# direction tilted by beta from B. pi light (dm=0): I ~ sin^2(theta); sigma light (dm=+-1): I ~ (1+cos^2 theta)/2.
# Each normalised to 1 over the full sphere. Also the average degree of circular polarisation seen for sigma+.
import numpy as np
def collect(beta_deg, NA=0.6, n=400):
    a=np.arcsin(NA); b=np.radians(beta_deg)
    # sample directions inside the collection cone around axis n=(sin b,0,cos b)
    u=np.linspace(0,a,n); v=np.linspace(0,2*np.pi,2*n,endpoint=False); U,V=np.meshgrid(u,v)
    d=np.stack([np.sin(U)*np.cos(V),np.sin(U)*np.sin(V),np.cos(U)],-1)          # cone around +z'
    R=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]])       # tilt cone to beta
    d=d@R.T; ct=d[...,2]; w=np.sin(U)*(u[1]-u[0])*(v[1]-v[0])
    pi=(3/(8*np.pi))*(1-ct**2); sig=(3/(16*np.pi))*(1+ct**2)
    Ppi=(pi*w).sum(); Psig=(sig*w).sum()
    circ=((3/(16*np.pi))*2*ct*w).sum()/Psig                                       # net circular fraction of sigma+ light
    return Ppi,Psig,circ
print('NA=0.6 lens. Fraction of all emitted light collected, and circular polarisation of sigma+ light seen')
print(' angle B-to-imaging   pi light   sigma light   sigma+ seen as circular')
for beta in (0,30,45,60,90):
    p,s,c=collect(beta); print(f'   {beta:3d} deg          {p:.3f}      {s:.3f}        {c:+.2f}')
