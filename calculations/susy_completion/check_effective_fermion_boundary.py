"""Independent wall-coupling coefficient and extended-space orthogonality checks."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys
import numpy as np
from scipy.integrate import solve_ivp,solve_bvp,simpson,quad
from scipy.special import expit,jv
from scipy.optimize import brentq
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent/'output'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py')
couplings=[]
for e,eta in [(.35,0.),(1.,0.),(3.,0.),(1.,-.5),(1.,1.)]:
    # A family with h(rho)=(1-rho)(1+eta*rho) changes the wall shape,
    # tension, and Higgs mass on the selected 0-to-1 branch. Negative eta
    # adds another Higgs vacuum outside this branch; no global two-vacuum claim.
    forward=solve_ivp(lambda s,l:2*(1+eta*expit(l)),(0,64),[0.],method='DOP853',rtol=2e-13,atol=2e-14,dense_output=True,max_step=.1)
    backward=solve_ivp(lambda s,l:2*(1+eta*expit(l)),(0,-64),[0.],method='DOP853',rtol=2e-13,atol=2e-14,dense_output=True,max_step=.1)
    def wall(s):
        s=np.asarray(s);logit=np.where(s>=0,forward.sol(np.maximum(s,0))[0],backward.sol(np.minimum(s,0))[0])
        rho=expit(logit);f=np.sqrt(rho);hh=expit(-logit)*(1+eta*rho)
        return f,hh,f*hh
    kappa=np.sqrt(2)*e
    sol=solve_ivp(lambda xi,q:[q[1],2*e*e*wall(-xi)[0]**2*q[0]],(-36,60),[1,kappa],method='DOP853',rtol=2e-12,atol=2e-13,dense_output=True,max_step=.08)
    slope=sol.y[1,-1]
    def pfun(s):return sol.sol(-np.asarray(s))[0]/slope
    def rhs(s,b):
        f,h,fp=wall(s);k=kappa*f
        return np.array([-h*b[0]-k*b[1]-pfun(s)*fp,-k*b[0]])
    grid=np.linspace(-28,28,1121)
    bvp=solve_bvp(rhs,lambda a,b:np.array([a[0],b[0]-b[1]]),grid,np.zeros((2,len(grid))),tol=2e-10,max_nodes=15000)
    s=np.linspace(-28,28,28001);f,hh,fp=wall(s);p=pfun(s)
    Ip=float(simpson(p*p*f*fp,x=s));If=float(simpson(fp*fp,x=s));pred=-1/(2*np.sqrt(2)*e)
    couplings.append({'e':e,'eta':eta,'sigma':.5+eta/6,'If':If,'If_expected':(.5+eta/6)/2,'Ip':Ip,'Ip_expected':1/(4*e*e),'Ip_error':Ip-1/(4*e*e),
                      'forced_BVP_success':bool(bvp.success),'forced_BVP_max_residual':float(max(bvp.rms_residuals)),
                      'core_b3':float(bvp.y[1,0]),'predicted_core_b3':pred,'core_b3_error':float(bvp.y[1,0]-pred)})
spectra=[]
for ell in range(4):
    j=ell+.5
    def equation(x):
        if abs(x)<1e-7:
            # For ell>0 remove the common normalization zero. Analytic leading
            # limit at zero is ell/(2^ell ell!), which is nonzero.
            import math
            if ell:return ell/(2**ell*math.factorial(ell))
        raw=(x+ell)*jv(ell,x)+(x+ell+1)*jv(ell+1,x)
        return raw/x**ell if ell else raw
    xx=np.linspace(-12,12,2401);roots=[]
    for a,b in zip(xx[:-1],xx[1:]):
        va,vb=equation(a),equation(b)
        if va==0:
            r=a
        elif va*vb<0:r=brentq(equation,a,b,xtol=2e-13)
        else:continue
        if not roots or abs(r-roots[-1])>1e-7:roots.append(float(r))
    edge=np.array([-(jv(ell,x)-jv(ell+1,x))/(2*(x+j)) for x in roots])
    norms=np.array([quad(lambda r:r*(jv(ell,x*r)**2+jv(ell+1,x*r)**2),0,1,epsabs=2e-13)[0]+c*c for x,c in zip(roots,edge)])
    core=np.empty((len(roots),len(roots)))
    for i,a in enumerate(roots):
        for k,b in enumerate(roots):
            core[i,k]=quad(lambda r:r*(jv(ell,a*r)*jv(ell,b*r)+jv(ell+1,a*r)*jv(ell+1,b*r)),0,1,epsabs=2e-13)[0]/np.sqrt(norms[i]*norms[k])
    edge_norm=edge/np.sqrt(norms);extended=core+np.outer(edge_norm,edge_norm)
    off=~np.eye(len(roots),dtype=bool)
    spectra.append({'ell':ell,'roots':roots,'neutral_fractions':np.diag(core).tolist(),
                    'max_core_only_offdiagonal':float(max(abs(core[off]))),
                    'max_extended_orthonormality_error':float(np.max(abs(extended-np.eye(len(roots))))),
                    'core_inner_product':core.tolist(),'extended_inner_product':extended.tolist()})
rng=np.random.default_rng(602036);a=rng.normal(size=2)+1j*rng.normal(size=2);c=rng.normal(size=2)+1j*rng.normal(size=2)
lam=1/np.sqrt(2);b=-lam*c
boundary=np.conj(a[0])*b[1]-np.conj(b[0])*a[1]
edge_boundary=-lam*np.conj(c[0])*a[1]+lam*np.conj(a[0])*c[1]
u=(a+b)/np.sqrt(2);v=(a-b)/np.sqrt(2);outward=2*np.imag(u.conj()*v);gain=2*lam*np.imag(a.conj()*c)
result={'wall_projection_checks':couplings,'spectra':spectra,
        'self_adjoint_boundary_form_residual':float(abs(boundary+edge_boundary)),
        'core_to_edge_current_residual':float(max(abs(outward-gain))),
        'limits':['Effective fixed-angular-momentum large-radius model; these checks do not prove uniformity at high angular momentum.',
                  'Wall coefficient BVP is independent of the smooth-vortex spectral matching implementation.',
                  'Extended-space orthogonality is a structural check; eigenvalues were not fitted to smooth spectra.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps({k:v for k,v in result.items() if k!='spectra'},indent=2))
for row in spectra:print(row['ell'],row['max_extended_orthonormality_error'],row['max_core_only_offdiagonal'])
print('Saved',out.relative_to(root).as_posix())
