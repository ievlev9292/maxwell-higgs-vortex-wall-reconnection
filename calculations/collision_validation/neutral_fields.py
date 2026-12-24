"""Infinitesimal N=2 vector-scalar: two real quadratures, real potential."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Neutral:
    value:np.ndarray
    velocity:np.ndarray

def force(q,potential,h):
    ans=-potential*q
    ans[1:-1,1:-1]+=(q[1:-1,2:]+q[1:-1,:-2]+q[2:,1:-1]+q[:-2,1:-1]-4*q[1:-1,1:-1])/(h*h)
    ans[[0,-1],:]=0;ans[:,[0,-1]]=0
    return ans

def energy(q,p,potential,h):
    return float(.5*h*h*np.sum(abs(p)**2+potential*abs(q)**2)
                 +.5*(np.sum(abs(np.diff(q,axis=0))**2)+np.sum(abs(np.diff(q,axis=1))**2)))

def density(q,p,potential,h):
    out=.5*(abs(p)**2+potential*abs(q)**2)
    gx=abs(np.diff(q,axis=1)/h)**2/4;gz=abs(np.diff(q,axis=0)/h)**2/4
    out[:,:-1]+=gx;out[:,1:]+=gx;out[:-1,:]+=gz;out[1:,:]+=gz
    return out

def kg(q,p,h):return float(-2*h*h*np.sum(np.imag(q.conj()*p)))

def rectangle(q,p,potential,potential_t,h,i0,i1,j0,j1):
    """Interior vertex set [i0,i1]x[j0,j1], currents through half-grid edges."""
    if not (1<=i0<i1<q.shape[1]-1 and 1<=j0<j1<q.shape[0]-1):
        raise ValueError('Neutral observation region needs one outside vertex layer')
    sl=(slice(j0,j1+1),slice(i0,i1+1))
    jx=2*np.imag(q[:,:-1].conj()*q[:,1:])/h
    jz=2*np.imag(q[:-1,:].conj()*q[1:,:])/h
    kg_out=h*(np.sum(jx[j0:j1+1,i1]-jx[j0:j1+1,i0-1])
              +np.sum(jz[j1,i0:i1+1]-jz[j0-1,i0:i1+1]))
    # Split each link's gradient energy equally between its endpoints.
    # The corresponding exact semidiscrete energy flux uses the mean velocity.
    ex=-np.real((p[:,:-1]+p[:,1:]).conj()*np.diff(q,axis=1))/(2*h)
    ez=-np.real((p[:-1,:]+p[1:,:]).conj()*np.diff(q,axis=0))/(2*h)
    energy_out=h*(np.sum(ex[j0:j1+1,i1]-ex[j0:j1+1,i0-1])
                  +np.sum(ez[j1,i0:i1+1]-ez[j0-1,i0:i1+1]))
    return {'K':float(-2*h*h*np.sum(np.imag(q[sl].conj()*p[sl]))),
            'K_outward_current':float(kg_out),'energy':float(h*h*np.sum(density(q,p,potential,h)[sl])),
            'energy_outward_current':float(energy_out),
            'background_work_rate':float(.5*h*h*np.sum(potential_t[sl]*abs(q[sl])**2))}
