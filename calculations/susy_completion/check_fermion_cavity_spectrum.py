"""Smooth canonical SUSY vortex Dirac spectrum by oriented subspace matching."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm,eigh,svd,svdvals
from scipy.optimize import brentq
from scipy.special import kve,jv
from threadpoolctl import threadpool_limits
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--n',type=int,nargs='+',default=[32])
p.add_argument('--j',type=float,nargs='+',default=[.5,1.5,2.5]);p.add_argument('--step',type=float,nargs='+',default=[.1,.05])
p.add_argument('--xmax',type=float,default=8.);p.add_argument('--dx',type=float,default=.25)
p.add_argument('--core-depth',type=float,default=None);p.add_argument('--match-shift',type=float,default=0.)
p.add_argument('--rstart',type=float,default=.001)
p.add_argument('--profile-dir',default=None);p.add_argument('--edge-only',action='store_true')
p.add_argument('--profile-pattern',default=None,help='Workspace-relative profile filename, with {n} substituted')
args=p.parse_args()
root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter();records=[]
Jenergy=np.block([[np.zeros((3,3)),np.eye(3)],[-np.eye(3),np.zeros((3,3))]])
def qr(A):
    Q,R=np.linalg.qr(A);sg=np.sign(np.diag(R));sg[sg==0]=1
    return Q*sg[None,:],sg[:,None]*R
def core_pair(r,j,E):
    rr=np.asarray(r)
    if abs(E)<1e-9:
        uu=rr**j;vv=-E*rr*uu/(2*j+1)
    else:
        ell=int(round(j-.5));fac=np.sign(E)**ell
        uu=np.sqrt(rr)*jv(ell,E*rr)*fac;vv=-np.sqrt(rr)*jv(ell+1,E*rr)*fac
    return np.array([uu,vv])
for nn in args.n:
    path=(root/args.profile_pattern.format(n=nn)) if args.profile_pattern else (root/args.profile_dir if args.profile_dir else root/'data/radial')/f'n{nn}.npz'
    data=np.load(path);ec=float(data['e']) if 'e' in data else 1.;eta=float(data['eta']) if 'eta' in data else 0.
    if ec<=0 or eta<=-1:raise ValueError('Invalid canonical model parameters')
    fs=CubicSpline(data['r'],data['f']);aa=CubicSpline(data['r'],data['a'])
    fps=CubicSpline(data['r'],data['fp']);aps=CubicSpline(data['r'],data['ap'])
    Rhlinear=float(np.interp(1/np.sqrt(2),data['f'],data['r']));Rhalf=brentq(lambda r:float(fs(r))-1/np.sqrt(2),Rhlinear-.1,Rhlinear+.1)
    outer=float(data['r'][-1]);match=Rhalf+args.match_shift
    start=max(args.rstart,Rhalf-args.core_depth) if args.core_depth is not None else args.rstart
    if not start<match<outer:raise ValueError('Matching radius is outside propagation intervals')
    def base_generator(r,j):
        f=float(fs(r));P=nn*(1-float(aa(r)))/r
        K=np.eye(3)*j/r;K[0,1]=K[1,0]=-P
        rho=f*f;hh=(1-rho)*(1+eta*rho);hp=eta-1-2*eta*rho
        M=np.array([[hh+2*rho*hp,0,0],[0,hh,np.sqrt(2)*ec*f],[0,np.sqrt(2)*ec*f,0]])
        return np.block([[K,M],[M,-K]])
    for jj in args.j:
        if jj<=0 or abs(jj-.5-round(jj-.5))>1e-12:raise ValueError('Use positive half-integer j and both energy signs')
        flavors=[np.array([1,1,0])/np.sqrt(2),np.array([1,-1,0])/np.sqrt(2),np.array([0,0,1.])]
        def regular(E):
            Q=np.zeros((6,3))
            if start<=args.rstart*(1+1e-9):
                for k,(vec,kap,mass) in enumerate(zip(flavors,[jj-nn,jj+nn,jj],[1.,1.,0.])):
                    if kap>0:Q[:3,k]=vec;Q[3:,k]=(mass-E)*start/(2*kap+1)*vec
                    else:Q[3:,k]=vec;Q[:3,k]=(mass+E)*start/(1-2*kap)*vec
            else:
                P=nn*(1-float(aa(start)))/start
                for k,(vec,K) in enumerate(zip(flavors[:2],[jj/start-P,jj/start+P])):
                    rate=np.sqrt(K*K+1-E*E)
                    if K>=0:Q[:3,k]=vec;Q[3:,k]=(1-E)/(rate+K)*vec
                    else:Q[3:,k]=vec;Q[:3,k]=(1+E)/(rate-K)*vec
                pair=core_pair(start,jj,E);Q[2,2]=pair[0];Q[5,2]=pair[1]
            return qr(Q)[0]
        mu,Vmass=eigh(np.array([[-2*(1+eta),0,0],[0,0,np.sqrt(2)*ec],[0,np.sqrt(2)*ec,0]]))
        def decaying(E):
            if abs(E)>=min(abs(mu)):raise ValueError('Energy outside fully gapped exterior')
            Q=np.zeros((6,3))
            for k in range(3):
                decay=np.sqrt(mu[k]*mu[k]-E*E)
                ratio=kve(jj+.5,decay*outer)/kve(jj-.5,decay*outer)
                Q[:3,k]=Vmass[:,k];Q[3:,k]=-decay/(mu[k]+E)*ratio*Vmass[:,k]
            return qr(Q)[0]
        for maxstep in args.step:
            def make_path(a,b):
                r=a;sign=np.sign(b-a);locations=[a];matrices=[];steps=[]
                while sign*(b-r)>1e-12:
                    ds=sign*min(maxstep,abs(b-r),.7/(2+(nn+jj)/r))
                    matrices.append(base_generator(r+ds/2,jj));steps.append(ds);r+=ds;locations.append(r)
                return np.array(locations),np.array(steps),matrices
            left=make_path(start,match);right=make_path(outer,match)
            def propagate(Q,path,E,history=False):
                Qs=[Q.copy()] if history else None;Rs=[] if history else None
                for ds,A in zip(path[1],path[2]):
                    Q,R=qr(expm(ds*(A+E*Jenergy))@Q)
                    if history:Qs.append(Q.copy());Rs.append(R)
                return (Q,Qs,Rs) if history else Q
            cache={}
            def matching(x):
                key=float(x)
                if key not in cache:
                    E=x/Rhalf;L=propagate(regular(E),left,E);R=propagate(decaying(E),right,E)
                    W=np.column_stack([L,R]);cache[key]=(float(np.linalg.det(W)),float(svdvals(W)[-1]))
                return cache[key][0]
            energy_cap=.98*min(abs(mu))
            if args.core_depth is not None:energy_cap=min(energy_cap,.98)
            if args.edge_only:
                ell=jj-.5
                if ell<=0:raise ValueError('The high-angular edge scan requires j>1/2')
                xmin=max(-energy_cap*Rhalf,-jj+max(.500001,.2*ell**(1/3)))
                xmax=min(energy_cap*Rhalf,-jj+min(jj-1e-6,1.5*ell**(1/3)))
                if xmin>=xmax:raise ValueError('No admissible low-energy edge scan interval')
            else:
                xmax=min(args.xmax,energy_cap*Rhalf);xmin=-xmax
            grid=np.linspace(xmin,xmax,max(2,round((xmax-xmin)/args.dx)+1))
            dets=np.array([matching(x) for x in grid]);roots=[]
            for x0,x1,d0,d1 in zip(grid[:-1],grid[1:],dets[:-1],dets[1:]):
                if d0*d1<0:
                    xroot=brentq(matching,x0,x1,xtol=3e-10,rtol=2e-12)
                    if not roots or abs(xroot-roots[-1])>1e-7:roots.append(xroot)
            modes=[]
            for kk,xroot in enumerate(roots):
                E=xroot/Rhalf;L,LQ,LR=propagate(regular(E),left,E,True);R,RQ,RR=propagate(decaying(E),right,E,True)
                W=np.column_stack([L,R]);_,svals,Vh=svd(W);coeff=Vh[-1]
                def recover(Qs,Rs,c):
                    vals=[Qs[-1]@c]
                    for k in range(len(Rs)-1,-1,-1):
                        c=np.linalg.solve(Rs[k],c);vals.append(Qs[k]@c)
                    return np.array(vals[::-1])
                lv=recover(LQ,LR,coeff[:3]);rv=recover(RQ,RR,-coeff[3:])
                rr=np.r_[left[0],right[0][-2::-1]];wave=np.vstack([lv,rv[-2::-1]])
                missing_est=0.
                if start>args.rstart*(1+1e-9):
                    inner=np.linspace(args.rstart,start,max(100,round(start/.05)+1))
                    vals=core_pair(inner,jj,E);endpoint=vals[:,-1]
                    amp=float(endpoint@wave[0,[2,5]]/(endpoint@endpoint))
                    core=np.zeros((len(inner),6));core[:,2]=amp*vals[0];core[:,5]=amp*vals[1]
                    missing_est=float(np.sum(wave[0,[0,1,3,4]]**2)/2)
                    rr=np.r_[inner[:-1],rr];wave=np.vstack([core[:-1],wave])
                norm=float(np.trapezoid(np.sum(wave*wave,axis=1),x=rr));wave/=np.sqrt(norm)
                neutral=float(np.trapezoid(wave[:,2]**2+wave[:,5]**2,x=rr))
                wallmask=abs(rr-Rhalf)<4
                wallnorm=float(np.trapezoid(np.sum(wave[wallmask]**2,axis=1),x=rr[wallmask]))
                row={'E':float(E),'E_R':float(xroot),'matching_singular_value':float(svals[-1]),
                     'neutral_norm_fraction':neutral,'norm_in_R_plusminus_4':wallnorm,
                     'omitted_deep_core_charged_norm_estimate':missing_est/norm}
                if jj==.5 and abs(xroot)<.01:
                    f=fs(rr);P=nn*(1-aa(rr))/rr;B=nn*aps(rr)/rr
                    exact=np.sqrt(rr[:,None])*np.column_stack([np.sqrt(2)*f*(1-f*f)*(1+eta*f*f),np.zeros_like(rr),-B/ec,
                                                                np.sqrt(2)*fps(rr),np.sqrt(2)*P*f,np.zeros_like(rr)])
                    exnorm=float(np.trapezoid(np.sum(exact*exact,axis=1),x=rr))
                    overlap=float(np.trapezoid(np.sum(exact*wave,axis=1),x=rr)/np.sqrt(exnorm))
                    row['absolute_overlap_with_exact_SUSY_mode']=abs(overlap)
                    row['exact_SUSY_neutral_fraction_on_same_grid']=float(np.trapezoid(exact[:,2]**2,x=rr)/exnorm)
                modes.append(row)
                np.savez_compressed(out/f'mode_n{nn}_j{jj:g}_h{maxstep:g}_index{kk}.npz',r=rr,real_phase_components=wave,E=E,E_R=xroot,j=jj,n=nn)
            record={'n':nn,'e':ec,'eta':eta,'j':jj,'max_step':maxstep,'radius':Rhalf,'linear_interpolated_radius':Rhlinear,'inner_start':start,'matching_radius':match,'outer':outer,
                    'scan_x':grid.tolist(),'scan_determinant':dets.tolist(),'roots':modes,'evaluations':len(cache),
                    'input':path.relative_to(root).as_posix(),'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            records.append(record)
            (out/'checkpoint.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
            print('n',nn,'j',jj,'step',maxstep,'roots',np.round(roots,8),'seconds',round(time.perf_counter()-tic,1),flush=True)
result={'parameters':vars(args),'spectra':records,'seconds':time.perf_counter()-tic,
        'limits':['Finite energy/angular scan: roots may be missed if two crossings lie within one scan interval; refine scan before classification.',
                  'Nonzero generator propagated with a general matrix exponential, unlike the symmetric zero-energy shortcut.',
                  'Optional core truncation uses local charged growing directions and an exact free neutral Bessel pair; independently validate depth dependence.',
                  'Norm reconstruction uses stable QR factors; omitted charged deep-core norm is only an estimated truncation bound.',
                  'No asymptotic boundary equation or universal spectrum is inferred solely by fitting these roots.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print('Saved',out.relative_to(root).as_posix(),'seconds',round(time.perf_counter()-tic,2),flush=True)
