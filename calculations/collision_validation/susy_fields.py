"""Continuum SUSY map evaluated with covariant lattice differences.

This diagnostic does not assert that the bosonic lattice is supersymmetric.
Its independent first-order Dirac residual should converge with spacing.
"""
import numpy as np
from lattice import State,force,magnetic

def crop(s,i0,i1,j0,j1):
    return State(s.phi[j0:j1+1,i0:i1+1],s.ax[j0:j1+1,i0:i1],s.az[j0:j1,i0:i1+1],
                 s.pi[j0:j1+1,i0:i1+1],s.px[j0:j1+1,i0:i1],s.pz[j0:j1,i0:i1+1])

def central(s,h):
    ux=np.exp(-1j*h*s.ax);uz=np.exp(-1j*h*s.az)
    dx=(ux[1:-1,1:]*s.phi[1:-1,2:]-ux[1:-1,:-1].conj()*s.phi[1:-1,:-2])/(2*h)
    dz=(uz[1:,1:-1]*s.phi[2:,1:-1]-uz[:-1,1:-1].conj()*s.phi[:-2,1:-1])/(2*h)
    px=(s.px[1:-1,1:]+s.px[1:-1,:-1])/2
    pz=(s.pz[1:,1:-1]+s.pz[:-1,1:-1])/2
    B=magnetic(s,h);Bv=(B[1:,1:]+B[1:,:-1]+B[:-1,1:]+B[:-1,:-1])/4
    return dx,dz,px,pz,Bv,ux,uz

def spin_map(W,qt,qx,qz,px,pz,B,eps,e):
    ans=np.empty((3,2)+B.shape,dtype=complex)
    for a in range(2):
        ans[a,0]=W[a]*eps[0]+1j*qt[a]*eps[0]+(1j*qx[a]+qz[a])*eps[1]
        ans[a,1]=W[a]*eps[1]-1j*qt[a]*eps[1]+(-1j*qx[a]+qz[a])*eps[0]
    ans[2,0]=((px-1j*pz)*eps[1]-1j*B*eps[0])/e
    ans[2,1]=((px+1j*pz)*eps[0]+1j*B*eps[1])/e
    return ans

def map_fields(s,h,wall_speed=0.,m=1.,g=1.,e=1.,residual=False,sector=1):
    if sector not in (-1,1):raise ValueError('Fermion mass-sector sign must be +/-1')
    eta=np.arctanh(wall_speed);ep=np.array([1,sector*1j])/np.sqrt(2)
    eps=np.cosh(eta/2)*ep+np.sinh(eta/2)*ep[::-1]
    dx,dz,px,pz,B,ux,uz=central(s,h)
    phi=s.phi[1:-1,1:-1];pi=s.pi[1:-1,1:-1]
    pair=lambda v:np.sqrt(2)*np.array([v.real,v.imag])
    q=pair(phi);qt=pair(pi);qx=pair(dx);qz=pair(dz)
    mass_h=m-g*abs(phi)**2;W=mass_h*q
    psi=spin_map(sector*W,qt,qx,qz,px,pz,B,eps,sector*e)
    N=np.sum(abs(psi)**2,axis=(0,1));cross=np.sum(psi[:,0].conj()*psi[:,1],axis=0)
    Jx=2*cross.real;Jz=2*cross.imag
    rho=(np.sum(qt*qt+qx*qx+qz*qz+W*W,axis=0)+(px*px+pz*pz+B*B)/e**2)/2
    Sx=-np.sum(qt*qx,axis=0)-B*pz/e**2;Sz=-np.sum(qt*qz,axis=0)+B*px/e**2
    Wx=np.sum(W*qx,axis=0);Wz=np.sum(W*qz,axis=0)
    gamma=1/np.sqrt(1-wall_speed**2)
    identity=2*(gamma*(rho-wall_speed*Sx)-sector*Sz-Wx+sector*gamma*wall_speed*Wz)
    ans={'psi':psi,'norm_density':N,'current_x':Jx,'current_z':Jz,'rho_central':rho,
         'momentum_x':Sx,'momentum_z':Sz,'local_norm_identity_max':float(np.max(abs(N-identity)))}
    if not residual:return ans
    ap,axacc,azacc=force(s,h,m,g,e)
    dxt=(ux[1:-1,1:]*(s.pi[1:-1,2:]-1j*h*s.px[1:-1,1:]*s.phi[1:-1,2:])
         -ux[1:-1,:-1].conj()*(s.pi[1:-1,:-2]+1j*h*s.px[1:-1,:-1]*s.phi[1:-1,:-2]))/(2*h)
    dzt=(uz[1:,1:-1]*(s.pi[2:,1:-1]-1j*h*s.pz[1:,1:-1]*s.phi[2:,1:-1])
         -uz[:-1,1:-1].conj()*(s.pi[:-2,1:-1]+1j*h*s.pz[:-1,1:-1]*s.phi[:-2,1:-1]))/(2*h)
    Wt=mass_h*qt-g*q*np.sum(q*qt,axis=0)
    pxt=(axacc[1:-1,1:]+axacc[1:-1,:-1])/2;pzt=(azacc[1:,1:-1]+azacc[:-1,1:-1])/2
    Bt=(np.diff(s.pz,axis=1)-np.diff(s.px,axis=0))/h
    Bt=(Bt[1:,1:]+Bt[1:,:-1]+Bt[:-1,1:]+Bt[:-1,:-1])/4
    psit=spin_map(sector*Wt,pair(ap[1:-1,1:-1]),pair(dxt),pair(dzt),pxt,pzt,Bt,eps,sector*e)
    # Covariant real-flavor differences via both complex charge combinations.
    charged=[psi[0]+1j*psi[1],psi[0]-1j*psi[1]]
    derivatives=[]
    for field,U,V in [(charged[0],ux[1:-1,1:-1],uz[1:-1,1:-1]),
                      (charged[1],ux[1:-1,1:-1].conj(),uz[1:-1,1:-1].conj())]:
        ddx=(U[1:-1,1:]*field[:,1:-1,2:]-U[1:-1,:-1].conj()*field[:,1:-1,:-2])/(2*h)
        ddz=(V[1:,1:-1]*field[:,2:,1:-1]-V[:-1,1:-1].conj()*field[:,:-2,1:-1])/(2*h)
        derivatives.append((ddx,ddz))
    Dpx=np.array([(derivatives[0][0]+derivatives[1][0])/2,
                  (derivatives[0][0]-derivatives[1][0])/(2j),
                  (psi[2,:,1:-1,2:]-psi[2,:,1:-1,:-2])/(2*h)])
    Dpz=np.array([(derivatives[0][1]+derivatives[1][1])/2,
                  (derivatives[0][1]-derivatives[1][1])/(2j),
                  (psi[2,:,2:,1:-1]-psi[2,:,:-2,1:-1])/(2*h)])
    qq=q[:,1:-1,1:-1];hh=mass_h[1:-1,1:-1];ps=psi[:,:,1:-1,1:-1]
    masspsi=np.zeros_like(ps)
    for aa in range(2):
        for bb in range(2):masspsi[aa]+=(hh*(aa==bb)-g*qq[aa]*qq[bb])*ps[bb]
    masspsi[0]+=-e*qq[1]*ps[2];masspsi[1]+=e*qq[0]*ps[2]
    masspsi[2]=-e*qq[1]*ps[0]+e*qq[0]*ps[1]
    masspsi*=sector
    H=np.empty_like(ps)
    H[:,0]=-1j*Dpx[:,1]-Dpz[:,1]+masspsi[:,0]
    H[:,1]=-1j*Dpx[:,0]+Dpz[:,0]-masspsi[:,1]
    rr=1j*psit[:,:,1:-1,1:-1]-H
    ans['Dirac_residual']=rr
    ans['Dirac_residual_L2_over_mode_L2']=float(np.linalg.norm(rr.ravel())/np.linalg.norm(ps.ravel()))
    ans['Dirac_residual_max']=float(np.max(abs(rr)))
    return ans

def rectangle_balance(fields,h):
    N=fields['norm_density'];Jx=fields['current_x'];Jz=fields['current_z']
    # Trapezoidal integration includes the four corner contributions with
    # their proper endpoint weights; all boundaries are physical vertices.
    norm=float(np.trapezoid(np.trapezoid(N,dx=h,axis=1),dx=h))
    outward=float(np.trapezoid(Jx[:,-1]-Jx[:,0],dx=h)+np.trapezoid(Jz[-1,:]-Jz[0,:],dx=h))
    return norm,outward
