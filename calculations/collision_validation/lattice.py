"""Conservative noncompact Maxwell/link-scalar lattice in temporal gauge.

Frozen scalar boundary vertices and tangential perimeter gauge links form a
closed finite box. Adjacent normal links remain dynamical. No damping or Gauss
projection is applied. All formulas use the same discrete Hamiltonian.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit
from numpy.polynomial.legendre import leggauss

@dataclass
class Grid:
    x: np.ndarray
    z: np.ndarray
    h: float
    @classmethod
    def make(cls,xmin,xmax,zmin,zmax,h):
        nx=round((xmax-xmin)/h); nz=round((zmax-zmin)/h)
        if abs(nx*h-(xmax-xmin))>1e-9 or abs(nz*h-(zmax-zmin))>1e-9:
            raise ValueError('The requested lengths must be integer multiples of h')
        return cls(np.linspace(xmin,xmax,nx+1),np.linspace(zmin,zmax,nz+1),h)

@dataclass
class State:
    phi: np.ndarray
    ax: np.ndarray
    az: np.ndarray
    pi: np.ndarray
    px: np.ndarray
    pz: np.ndarray
    def copy(self):return State(*(getattr(self,k).copy() for k in ['phi','ax','az','pi','px','pz']))

def freeze_velocity(s):
    s.pi[[0,-1],:]=0; s.pi[:,[0,-1]]=0
    s.px[[0,-1],:]=0; s.pz[:,[0,-1]]=0

def magnetic(s,h):return (np.diff(s.az,axis=1)-np.diff(s.ax,axis=0))/h

def force(s,h,m=1.,g=1.,e=1.):
    phi=s.phi
    ux=np.exp(-1j*h*s.ax); uz=np.exp(-1j*h*s.az)
    tx=ux*phi[:,1:]; tz=uz*phi[1:,:]
    lap=np.zeros_like(phi)
    lap[:,:-1]+=tx-phi[:,:-1]
    lap[:,1:]+=np.conj(ux)*phi[:,:-1]-phi[:,1:]
    lap[:-1,:]+=tz-phi[:-1,:]
    lap[1:,:]+=np.conj(uz)*phi[:-1,:]-phi[1:,:]
    rho2=abs(phi)**2
    ap=lap/(h*h)-phi*(m-g*rho2)*(m-3*g*rho2)
    ap[[0,-1],:]=0; ap[:,[0,-1]]=0
    jx=2/h*np.imag(np.conj(phi[:,:-1])*tx)
    jz=2/h*np.imag(np.conj(phi[:-1,:])*tz)
    B=magnetic(s,h)
    ax=np.zeros_like(s.ax); az=np.zeros_like(s.az)
    ax[1:-1,:]=-np.diff(B,axis=0)/h+e*e*jx[1:-1,:]
    az[:,1:-1]=np.diff(B,axis=1)/h+e*e*jz[:,1:-1]
    return ap,ax,az

def advance(s,h,dt,acc=None,m=1.,g=1.,e=1.):
    if acc is None:acc=force(s,h,m,g,e)
    for velocity,aa in zip((s.pi,s.px,s.pz),acc):velocity+=.5*dt*aa
    s.phi+=dt*s.pi; s.ax+=dt*s.px; s.az+=dt*s.pz
    acc=force(s,h,m,g,e)
    for velocity,aa in zip((s.pi,s.px,s.pz),acc):velocity+=.5*dt*aa
    return acc

def energy(s,h,m=1.,g=1.,e=1.):
    rho2=abs(s.phi)**2
    dx=(np.exp(-1j*h*s.ax)*s.phi[:,1:]-s.phi[:,:-1])/h
    dz=(np.exp(-1j*h*s.az)*s.phi[1:,:]-s.phi[:-1,:])/h
    vals={'scalar_kinetic':np.sum(abs(s.pi)**2)*h*h,
          'scalar_gradient':(np.sum(abs(dx)**2)+np.sum(abs(dz)**2))*h*h,
          'scalar_potential':np.sum(rho2*(m-g*rho2)**2)*h*h,
          'electric':(np.sum(s.px*s.px)+np.sum(s.pz*s.pz))*h*h/(2*e*e),
          'magnetic':np.sum(magnetic(s,h)**2)*h*h/(2*e*e)}
    vals={k:float(v) for k,v in vals.items()}; vals['total']=sum(vals.values())
    return vals

def gauss(s,h,e=1.):
    div=(s.px[1:-1,1:]-s.px[1:-1,:-1]+s.pz[1:,1:-1]-s.pz[:-1,1:-1])/h
    return div/(e*e)-2*np.imag(np.conj(s.phi[1:-1,1:-1])*s.pi[1:-1,1:-1])

def gauge_transform(s,h,angle):
    ans=s.copy()
    phase=np.exp(1j*angle)
    ans.phi*=phase; ans.pi*=phase
    ans.ax+=np.diff(angle,axis=1)/h; ans.az+=np.diff(angle,axis=0)/h
    return ans

def rectangle(s,h,i0,i1,j0,j1,rho_threshold=.3):
    """Counterclockwise lattice contour; B flux and Adot circulation exact."""
    if not (0<=i0<i1<s.phi.shape[1] and 0<=j0<j1<s.phi.shape[0]):
        raise ValueError('Contour outside lattice')
    B=magnetic(s,h)
    flux=float(np.sum(B[j0:j1,i0:i1])*h*h)
    rate=float(h*(np.sum(s.px[j0,i0:i1])+np.sum(s.pz[j0:j1,i1])
                  -np.sum(s.px[j1,i0:i1])-np.sum(s.pz[j0:j1,i0])))
    loopA=float(h*(np.sum(s.ax[j0,i0:i1])+np.sum(s.az[j0:j1,i1])
                   -np.sum(s.ax[j1,i0:i1])-np.sum(s.az[j0:j1,i0])))
    p=s.phi
    vertices=np.concatenate([p[j0,i0:i1],p[j0:j1,i1],p[j1,i0+1:i1+1][::-1],p[j0+1:j1+1,i0][::-1]])
    links=np.concatenate([s.ax[j0,i0:i1],s.az[j0:j1,i1],-s.ax[j1,i0:i1][::-1],-s.az[j0:j1,i0][::-1]])
    finite=bool(np.all(np.isfinite(vertices)) and np.all(np.isfinite(links)))
    minimum=float(np.min(abs(vertices))) if finite else None
    valid=bool(finite and minimum>=rho_threshold)
    if valid:
        covphase=np.angle(np.conj(vertices)*np.exp(-1j*h*links)*np.roll(vertices,-1))
        winding=float((np.sum(covphase)+loopA)/(2*np.pi))
        max_covphase=float(np.max(abs(covphase)))
    else:winding=None; max_covphase=None
    return {'flux':flux,'flux_rate_from_Adot':rate,'stokes_residual':flux-loopA,
            'higgs_contour_valid':valid,'minimum_modulus':minimum,'rho_threshold':rho_threshold,
            'winding':winding,'maximum_covariant_phase_increment':max_covphase}

def seed(grid,profile=None,n=0,center=(0.,0.),wall=False,wall_x=0.,wall_speed=0.,m=1.,g=1.):
    """Separated radial-vortex and optionally boosted-wall product data.

    Gauge potentials are integrated along links by 5-point quadrature. This
    is continuum static vortex input sampled consistently, not a solution of
    the interacting finite-separation or discrete static equations.
    """
    x,z=np.meshgrid(grid.x,grid.z); h=grid.h; v=np.sqrt(m/g)
    if n:
        data=np.load(Path(profile)); rr=data['r']; fs=CubicSpline(rr,data['f']); ac=CubicSpline(rr,data['a'])
        def radial_f(r):
            out=fs(np.maximum(r,rr[0])); out=np.where(r>=rr[-1],v,out)
            return np.where(r<rr[0],0.,out)
        # The regular small-r a/r^2 limit is inferred away from the artificial
        # epsilon Dirichlet point of the radial BVP, not from a(epsilon)=0.
        ii=min(15,len(rr)-1); small_a=float(data['a'][ii]/rr[ii]**2)
        def ar2(r):
            safe=np.maximum(r,rr[ii]); value=ac(safe)/(safe*safe)
            value=np.where(r>=rr[-1],1/np.maximum(r*r,1e-300),value)
            return np.where(r<rr[ii],small_a,value)
        xx=x-center[0]; zz=z-center[1]; rad=np.hypot(xx,zz)
        phi=radial_f(rad)*np.exp(1j*n*np.arctan2(zz,xx))
        gx,gw=leggauss(5)
        ax=np.zeros((len(grid.z),len(grid.x)-1)); az=np.zeros((len(grid.z)-1,len(grid.x)))
        for node,weight in zip(gx,gw/2):
            xl=xx[:,:-1]+(node+1)*h/2; zl=zz[:,:-1]
            ax+=weight*(-n*zl*ar2(np.hypot(xl,zl)))
            xl=xx[:-1,:]; zl=zz[:-1,:]+(node+1)*h/2
            az+=weight*(n*xl*ar2(np.hypot(xl,zl)))
    else:
        phi=np.full(x.shape,v,dtype=complex)
        ax=np.zeros((len(grid.z),len(grid.x)-1)); az=np.zeros((len(grid.z)-1,len(grid.x)))
    pi=np.zeros_like(phi)
    if wall:
        gamma=1/np.sqrt(1-wall_speed**2)
        fw=np.sqrt(expit(2*m*gamma*(x-wall_x)))
        pi=-wall_speed*gamma*m*fw*(1-fw*fw)*phi
        phi=fw*phi
    state=State(phi,ax,az,pi,np.zeros_like(ax),np.zeros_like(az))
    freeze_velocity(state)
    return state

def save_state(path,s,grid,**extra):
    np.savez_compressed(path,x=grid.x,z=grid.z,h=grid.h,phi=s.phi,ax=s.ax,az=s.az,
                        pi=s.pi,px=s.px,pz=s.pz,**extra)
