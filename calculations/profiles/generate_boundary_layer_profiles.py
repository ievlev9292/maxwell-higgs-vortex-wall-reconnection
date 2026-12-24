"""Large-radius canonical U=rho h(rho)^2 backgrounds with h=(1-rho)(1+eta rho).

The far core is matched to its analytic uniform magnetic solution. The omitted
scalar tail is exponentially small, and must be tested by varying match depth.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.integrate import solve_bvp,solve_ivp,simpson
from scipy.interpolate import CubicSpline
from scipy.special import expit,digamma
from threadpoolctl import threadpool_limits
import psutil
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--n',type=int,nargs='+',default=[2048,8192,32768])
p.add_argument('--depth',type=float,nargs='+',default=[12,18,24]);p.add_argument('--padding',type=float,default=16)
p.add_argument('--tol',type=float,default=2e-10);p.add_argument('--e',type=float,default=1.);p.add_argument('--eta',type=float,default=0.)
p.add_argument('--seed',choices=['translated','planar'],default='planar');args=p.parse_args()
if args.e<=0:raise ValueError('Gauge coupling must be positive')
if args.eta<=-1:raise ValueError('The selected 0-to-1 wall requires eta > -1')
sigma=.5+args.eta/6
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent/'output'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter();records=[]
if args.seed=='translated':
    prior=root/'data/radial/n2048.npz';data=np.load(prior)
    Rprior=(4*2048**2)**(1/3);Bprior=2*2048/Rprior**2
    oldf=CubicSpline(data['r'],data['f']);oldfp=CubicSpline(data['r'],data['fp'])
    oldP=2048*(1-data['a'])/data['r'];oldPp=-2048*data['ap']/data['r']-oldP/data['r']
    oldp=CubicSpline(data['r'],oldP/Bprior);oldpp=CubicSpline(data['r'],oldPp/Bprior)
planar_info=None
if args.seed=='planar':
    forward=solve_ivp(lambda x,q:[2*(1+args.eta*expit(q[0]))],(0,64),[0.],method='DOP853',rtol=2e-13,atol=2e-14,dense_output=True,max_step=.1)
    backward=solve_ivp(lambda x,q:[2*(1+args.eta*expit(q[0]))],(0,-96),[0.],method='DOP853',rtol=2e-13,atol=2e-14,dense_output=True,max_step=.1)
    def planar_scalar(s):
        s=np.asarray(s);l=np.where(s>=0,forward.sol(np.maximum(s,0))[0],backward.sol(np.minimum(s,0))[0])
        f=np.sqrt(expit(l));fp=f*expit(-l)*(1+args.eta*expit(l));return f,fp
    gauge=solve_ivp(lambda xi,q:[q[1],2*args.e**2*planar_scalar(-xi)[0]**2*q[0]],(-48,80),[1.,np.sqrt(2)*args.e],
                    method='DOP853',rtol=2e-12,atol=2e-13,dense_output=True,max_step=.1)
    if not (forward.success and backward.success and gauge.success):raise RuntimeError('Independent planar seed did not converge')
    slope=float(gauge.y[1,-1]);aeff=float(gauge.y[0,-1]/slope-80)
    planar_info={'a_eff':aeff,'method':'Independent planar wall and slope-normalized zero-energy gauge ODE; translated to R_bag-a_eff'}
    checks=np.linspace(-8,8,801)
    if args.eta in [0.,1.]:
        closed=np.sqrt(expit(2*checks)) if args.eta==0 else (1+3*np.exp(-4*checks))**(-.25)
        planar_info['max_scalar_ODE_minus_exact_wall']=float(max(abs(planar_scalar(checks)[0]-closed)))
    if args.eta==0:
        a=args.e/np.sqrt(2);exact=-(2*np.euler_gamma+digamma(a)+digamma(1+a))/2
        planar_info.update({'known_digamma_a_eff':float(exact),'ODE_minus_known_a_eff':aeff-float(exact)})
for nn in args.n:
    R=(2*nn*nn/(args.e**2*sigma))**(1/3);Bs=2*nn/R**2
    for depth in args.depth:
        left=R-depth;right=R+args.padding
        if left<=1:raise ValueError('Boundary-layer construction needs a large positive core radius')
        grid=np.linspace(left,right,round((right-left)/.05)+1)
        if args.seed=='translated':
            mapped=np.clip(grid-R+Rprior,data['r'][0],data['r'][-1])
            initial=np.array([oldf(mapped),oldfp(mapped),oldp(mapped),oldpp(mapped)])
            exterior=grid-R+Rprior>data['r'][-1];initial[:,exterior]=np.array([1,0,0,0])[:,None]
        if args.seed=='planar':
            shifted=grid-R+aeff;sf,sfp=planar_scalar(shifted);gp=gauge.sol(-shifted)/slope
            initial=np.array([sf,sfp,gp[0],-gp[1]])
        def rhs(r,y):
            f,fp,p,pp=y
            rho=f*f;hh=(1-rho)*(1+args.eta*rho);hp=args.eta-1-2*args.eta*rho
            return np.array([fp,-fp/r+(Bs*Bs*p*p+hh*hh+2*rho*hh*hp)*f,pp,-pp/r+p/r**2+2*args.e**2*f*f*p])
        def jac(r,y):
            f,fp,p,pp=y;J=np.zeros((4,4,len(r)))
            rho=f*f;hh=(1-rho)*(1+args.eta*rho);hp=args.eta-1-2*args.eta*rho
            J[0,1]=1;J[1,0]=Bs*Bs*p*p+hh*hh+10*rho*hh*hp+4*rho*rho*(hp*hp-2*args.eta*hh);J[1,1]=-1/r;J[1,2]=2*Bs*Bs*p*f
            J[2,3]=1;J[3,0]=4*args.e**2*f*p;J[3,2]=1/r**2+2*args.e**2*f*f;J[3,3]=-1/r
            return J
        def bc(a,b):
            rate=np.sqrt(1+(Bs*a[2])**2)-.5/left
            return np.array([a[1]-rate*a[0],a[2]/left-a[3]-R*R/(left*left),b[0]-1,b[2]])
        sol=solve_bvp(rhs,bc,grid,initial,fun_jac=jac,tol=args.tol,max_nodes=30000)
        rr=np.unique(np.r_[np.linspace(1e-5,left,max(1001,round(left/.1)+1)),np.linspace(left,right,round((right-left)/.002)+1)])
        tail=rr<left;yy=sol.sol(np.maximum(rr,left));f,fp,pv,ppv=yy
        Pint=Bs*float(sol.y[2,0]);Bint=2*(nn-left*Pint)/left**2
        aa=1-rr*Bs*pv/nn;ap=-Bs*(pv+rr*ppv)/nn
        aa[tail]=Bint*rr[tail]**2/(2*nn);ap[tail]=Bint*rr[tail]/nn
        rate=np.sqrt(1+Pint*Pint)-.5/left
        f[tail]=sol.y[0,0]*np.exp(rate*(rr[tail]-left));fp[tail]=rate*f[tail]
        f[0]=0;fp[0]=0;aa[0]=Bint*rr[0]**2/(2*nn)
        Rh=float(np.interp(1/np.sqrt(2),f,rr))
        EB=2*np.pi*simpson(nn*nn*ap*ap/(2*args.e**2*rr),x=rr);EU=2*np.pi*simpson(rr*f*f*((1-f*f)*(1+args.eta*f*f))**2,x=rr)
        EG=2*np.pi*simpson(rr*fp*fp+nn*nn*(1-aa)**2*f*f/rr,x=rr)
        prefix=f'background_n{nn}' if args.e==1 else f'background_e{args.e:g}_n{nn}'
        if args.eta!=0:prefix=f'background_e{args.e:g}_eta{args.eta:g}_n{nn}'
        filename=f'{prefix}_depth{depth:g}.npz'
        np.savez_compressed(out/filename,r=rr,f=f,fp=fp,a=aa,ap=ap,e=args.e,m=1.,g=1.,eta=args.eta,sigma=sigma)
        row={'n':nn,'e':args.e,'eta':args.eta,'sigma':sigma,'depth':depth,'success':bool(sol.success),'message':sol.message,'max_residual':float(max(sol.rms_residuals)),
             'nodes':len(sol.x),'R_bag':R,'R_half':Rh,'B_core':Bint,'core_match_scalar':float(sol.y[0,0]),
             'energy':float(EB+EU+EG),'magnetic':float(EB),'potential':float(EU),'gradient':float(EG),
             'virial_residual':float(EB/EU-1),'output':filename}
        if args.seed=='translated' and nn==2048 and args.e==1 and args.eta==0:
            compare=np.linspace(R-10,R+10,4001);new=sol.sol(compare);oldr=compare
            row['max_f_difference_from_full_origin']=float(max(abs(new[0]-oldf(oldr))))
            row['max_P_difference_from_full_origin']=float(max(abs(Bs*new[2]-Bprior*oldp(oldr))))
        records.append(row);print(json.dumps(row),flush=True)
        if sol.success and depth==max(args.depth):
            shutil.copy2(out/filename,out/f'{prefix}.npz')
        (out/'checkpoint.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
result={'parameters':vars(args),'planar_seed':planar_info,'all_successful':all(r['success'] for r in records),'records':records,'seconds':time.perf_counter()-tic,'available_memory_bytes':psutil.virtual_memory().available,
        'limits':['Uniform-core matching omits exponentially small scalar stress below the declared matching radius.','The regular scalar tail is approximated by its local growing exponent; depth variation bounds its influence.','Only successful largest-depth profiles are given the canonical reusable filename.','Vary the matching depth to estimate truncation errors.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print('Saved',out.relative_to(root).as_posix())
if not result['all_successful']:raise SystemExit(1)
