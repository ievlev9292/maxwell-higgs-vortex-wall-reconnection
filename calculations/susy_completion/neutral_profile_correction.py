"""First radial correction to the normalized physical neutral cavity mode."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_bvp
from scipy.special import expit

def construct(path,left=-24.,right=16.,tol=2e-10):
    data=np.load(path);aeff=float(data['aeff'])
    ps=CubicSpline(data['s'],data['p']);f1s=CubicSpline(data['s'],data['f1'])
    def eq(s,q):
        f=np.sqrt(expit(2*s));p=ps(s)
        return np.array([q[1],2*f*f*q[0]-ps(s,1)+4*f*f1s(s)*p])
    def bc(a,b):
        return np.array([a[1]-(left-aeff),b[1]+np.sqrt(2)*b[0]+.5*ps(right)])
    s=np.linspace(left,right,1001);guess=.5*(s-aeff)**2*(1-expit(2*s))
    answer=solve_bvp(eq,bc,s,np.array([guess,np.gradient(guess,s)]),tol=tol,max_nodes=30000)
    if not answer.success:raise RuntimeError(answer.message)
    # This polynomial extension matches the fixed normalization of p, not an
    # independently adjustable homogeneous contribution to k.
    constant=float(answer.sol(left)[0]-.5*(left-aeff)**2)
    def pfun(s):
        s=np.asarray(s);value=ps(np.clip(s,data['s'][0],data['s'][-1]))
        value=np.where(s<data['s'][0],-s+aeff,value)
        return np.where(s>data['s'][-1],ps(data['s'][-1])*np.exp(-np.sqrt(2)*(s-data['s'][-1])),value)
    def pprime(s):
        s=np.asarray(s);value=ps(np.clip(s,data['s'][0],data['s'][-1]),1)
        value=np.where(s<data['s'][0],-1.,value)
        return np.where(s>data['s'][-1],-np.sqrt(2)*pfun(s),value)
    def kfun(s):
        s=np.asarray(s);value=answer.sol(np.clip(s,left,right))[0]
        value=np.where(s<left,.5*(s-aeff)**2+constant,value)
        delta=s-right;tail=np.exp(-np.sqrt(2)*delta)*(answer.sol(right)[0]-.5*delta*ps(right))
        return np.where(s>right,tail,value)
    return {'p':pfun,'pprime':pprime,'k':kfun,'aeff':aeff,'solution':answer,
            'core_constant':constant,'left':left,'right':right}
