"""No-fit first finite-radius scalar contact correction on planar backgrounds.

Components distinguish the static-profile seed, transverse curvature, and
magnetic forcing. They are linear response fields, not a nonlinear solution.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.integrate import solve_ivp,simpson
from scipy.interpolate import CubicSpline
from scipy.special import expit
from threadpoolctl import threadpool_limits
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--h',type=float,default=.05);p.add_argument('--speed',type=float,default=.3)
p.add_argument('--gap',type=float,default=4.);p.add_argument('--ymax',type=float,default=4.);p.add_argument('--dy',type=float,default=.05)
p.add_argument('--t-final',type=float,default=16.);p.add_argument('--xmin',type=float,default=-30.);p.add_argument('--xmax',type=float,default=45.)
p.add_argument('--profile-correction',required=True)
p.add_argument('--neutral-correction',action='store_true')
p.add_argument('--scalar-order',type=int,choices=[2,4],default=4)
args=p.parse_args();root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent/'output'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
data=np.load(root/args.profile_correction);fc=CubicSpline(data['s'],data['f1'])
def f1(s):return np.where((s>=data['s'][0])&(s<=data['s'][-1]),fc(np.clip(s,data['s'][0],data['s'][-1])),0.)
zero=solve_ivp(lambda xi,q:[q[1],2*expit(-2*xi)*q[0]],(-28,55),[1.,np.sqrt(2.)],method='DOP853',
               rtol=2e-12,atol=2e-13,dense_output=True,max_step=.1)
slope=zero.y[1,-1]
def G(xi):return zero.sol(np.clip(xi.ravel(),-28,55))[0].reshape(xi.shape)/slope
def lap4(q):
    out=np.zeros_like(q);out[...,2:-2]=(-q[...,4:]+16*q[...,3:-1]-30*q[...,2:-2]+16*q[...,1:-3]-q[...,:-4])/(12*args.h**2)
    return out
def lap2(q):
    out=np.zeros_like(q);out[...,1:-1]=(q[...,2:]-2*q[...,1:-1]+q[...,:-2])/args.h**2;return out
scalar_lap=lap4 if args.scalar_order==4 else lap2
def dyy(q):
    # Even reflection is physical at y=0. The far-y closure is excluded from claims.
    ex=np.pad(q,((2,2),(0,0)),mode='reflect')
    return (-ex[4:]+16*ex[3:-1]-30*ex[2:-2]+16*ex[1:-3]-ex[:-4])/(12*args.dy**2)
x=np.linspace(args.xmin,args.xmax,round((args.xmax-args.xmin)/args.h)+1)
y=np.linspace(0,args.ymax,round(args.ymax/args.dy)+1);D=args.gap+y*y/2;s=D[:,None]-x[None,:]
gamma=1/np.sqrt(1-args.speed**2);fw=np.sqrt(expit(2*gamma*x))[None,:];fwt=-args.speed*gamma*fw*expit(-2*gamma*x)[None,:]
fa=np.sqrt(expit(2*s));fap=fa*expit(-2*s);u=fw*fa;ut=fwt*fa
chi=G(-s);chit=np.zeros_like(chi);s1=-s*y[:,None]**2/2+y[:,None]**4/8
if args.neutral_correction:
    sys.path.insert(0,str(root/'calculations/susy_completion'))
    from neutral_profile_correction import construct
    shutil.copy2(root/'calculations/susy_completion/neutral_profile_correction.py',out/'neutral_profile_correction.py')
    neutral_profile=construct(root/args.profile_correction);aeff=neutral_profile['aeff']
    chi=neutral_profile['p'](s)
    zeta=neutral_profile['k'](s)-2*aeff*chi+s1*neutral_profile['pprime'](s)
    zetat=np.zeros_like(zeta)
w=np.zeros((3,)+u.shape);wt=np.zeros_like(w)
w[0]=fw*f1(s);w[1]=fw*s1*fap;wt[0]=fwt*f1(s);wt[1]=fwt*s1*fap
ut[:,:2]=0;ut[:,-2:]=0;wt[...,:2]=0;wt[...,-2:]=0
def forces():
    ua=scalar_lap(u)-u*(1-u*u)*(1-3*u*u)
    ca=lap2(chi)-2*u*u*chi
    wa=scalar_lap(w)-(1-12*u*u+15*u**4)[None,:,:]*w
    wa[1]+=dyy(u);wa[2]-=chi*chi*u
    ua[:,:2]=0;ua[:,-2:]=0;ca[:,0]=0;ca[:,-1]=0;wa[...,:2]=0;wa[...,-2:]=0
    if args.neutral_correction:
        za=lap2(zeta)-2*u*u*zeta+dyy(chi)-4*u*w.sum(axis=0)*chi
        za[:,0]=0;za[:,-1]=0
    else:za=None
    return ua,ca,wa,za
ua,ca,wa,za=forces();ds=.125*args.h;steps=round(args.t_final/ds);ds=args.t_final/steps;every=round(.025/ds)
times=[];barriers=[];corrections=[];maximum_positions=[];snap_times=[];snap_u=[];snap_w=[];snap_chi=[]
kernel_times=[];leading_energy=[];first_energy=[];left=x<=1e-10;left_weights=left.astype(float);left_weights[np.argmin(abs(x))]=.5
def neutral_measure(t):
    if not args.neutral_correction:return
    den0=.5*(chit*chit+2*u*u*chi*chi)
    edge0=np.diff(chi,axis=1)**2/(4*args.h**2);den0[:,:-1]+=edge0;den0[:,1:]+=edge0
    den1=chit*zetat+2*u*u*chi*zeta+2*u*w.sum(axis=0)*chi*chi
    edge1=np.diff(chi,axis=1)*np.diff(zeta,axis=1)/(2*args.h**2)
    den1[:,:-1]+=edge1;den1[:,1:]+=edge1
    chy=np.gradient(chi,args.dy,axis=0,edge_order=2);chy[0]=0
    den1+=.5*chy*chy
    leading_energy.append(2*simpson(args.h*np.sum(den0*left_weights,axis=1),x=y))
    first_energy.append(2*simpson(args.h*np.sum(den1*left_weights,axis=1),x=y));kernel_times.append(t)
def measure(t):
    # The barrier lies left of the nominal bag side; a quadratic local maximum
    # supplies the same physical observable as the independent planar control.
    inds=np.argmax(u*u,axis=1);rows=np.arange(len(y));interior=(inds>0)&(inds<len(x)-1)
    i=np.clip(inds,1,len(x)-2);lo=u[rows,i-1]**2;mid=u[rows,i]**2;hi=u[rows,i+1]**2
    den=lo-2*mid+hi;shift=np.clip(np.divide(.5*(lo-hi),den,out=np.zeros_like(den),where=abs(den)>1e-25),-1,1)
    best=mid+.5*(hi-lo)*shift+.5*den*shift*shift
    # Interpolate u and each linear field at the same extremum. A shifted
    # extremum contributes no additional first-order value correction.
    def atmax(q):return q[...,rows,i]+.5*(q[...,rows,i+1]-q[...,rows,i-1])*shift+.5*(q[...,rows,i+1]-2*q[...,rows,i]+q[...,rows,i-1])*shift*shift
    delta=2*atmax(u)[None,:]*atmax(w)
    times.append(t);barriers.append(best);corrections.append(delta);maximum_positions.append(x[i]+args.h*shift)
measure(0.)
neutral_measure(0.)
for step in range(1,steps+1):
    ut+=.5*ds*ua;chit+=.5*ds*ca;wt+=.5*ds*wa
    if args.neutral_correction:zetat+=.5*ds*za;zeta+=ds*zetat
    u+=ds*ut;chi+=ds*chit;w+=ds*wt
    ua,ca,wa,za=forces();ut+=.5*ds*ua;chit+=.5*ds*ca;wt+=.5*ds*wa
    if args.neutral_correction:zetat+=.5*ds*za
    if step%every==0 or step==steps:measure(step*ds)
    if step%max(1,round(.1/ds))==0 or step==steps:neutral_measure(step*ds)
    if step%round(4/ds)==0:
        snap_times.append(step*ds);snap_u.append(u.astype(np.float32));snap_w.append(w.astype(np.float32));snap_chi.append(chi.astype(np.float32))
        print('t',step*ds,'max correction at y=0',float(max(abs(w[:,0,:].sum(axis=0)))),'barrier',barriers[-1][0],flush=True)
times=np.asarray(times);barriers=np.asarray(barriers);corrections=np.asarray(corrections)
events=[]
for q in [.25,.5,.75]:
    for k,yv in enumerate(y):
        ids=np.flatnonzero((barriers[:-1,k]>=q)&(barriers[1:,k]<q))
        if not len(ids):continue
        ii=ids[0];fraction=(q-barriers[ii,k])/(barriers[ii+1,k]-barriers[ii,k]);tt=times[ii]+fraction*(times[ii+1]-times[ii])
        slopeq=(barriers[ii+1,k]-barriers[ii,k])/(times[ii+1]-times[ii]);dq=corrections[ii,:,k]+fraction*(corrections[ii+1,:,k]-corrections[ii,:,k])
        events.append({'q':q,'y':float(yv),'planar_first_time':float(tt),'predicted_R_times_time_shift':float(-sum(dq)/slopeq),
                       'profile_curvature_magnetic_pieces':(-dq/slopeq).tolist()})
np.savez_compressed(out/'first_contact_correction.npz',x=x,y=y,D=D,times=times,barrier=barriers,
                    barrier_correction_components=corrections,maximum_positions=maximum_positions,
                    snapshot_times=snap_times,scalar_snapshots=snap_u,correction_snapshots=snap_w,photon_snapshots=snap_chi)
result={'parameters':vars(args),'events':events,'seconds':time.perf_counter()-tic,
        'limits':['Formal first-order response; require |u1|/R small in the claimed region.',
                  'Far-y reflection is only a derivative closure; use y<=ymax-0.2 and test enlargement.',
                  'No fermion/quantum production or full vortex survival claim.',
                  'At symmetry axis the imaginary scalar vanishes; elsewhere the modulus correction is still radial at this order.']}
if args.neutral_correction:
    C0=np.asarray(leading_energy)-leading_energy[0];C1raw=np.asarray(first_energy)-first_energy[0]
    C1=C1raw+2*aeff*C0
    result['neutral_response']={'C0':float(C0[-1]),'C1_raw':float(C1raw[-1]),'C1_normalized':float(C1[-1]),
        'a_eff':aeff,'static_boundary_residual':float(max(neutral_profile['solution'].rms_residuals)),
        'includes_transverse_gradient_energy':True,
        'max_abs_axis_scalar_correction':float(max(abs(w[:,0].sum(axis=0)))),
        'max_abs_axis_neutral_correction':float(max(abs(zeta[0]))),
        'max_abs_left_scalar_correction':float(np.max(abs(w.sum(axis=0)[:,left]))),
        'max_abs_left_neutral_correction':float(np.max(abs(zeta[:,left])))}
    np.savez_compressed(out/'neutral_response_correction.npz',times=kernel_times,C0=C0,C1_raw=C1raw,C1=C1,
                        x=x,y=y,final_chi=chi,final_zeta=zeta,final_u=u,final_u1=w.sum(axis=0))
    print('Neutral response',result['neutral_response'],flush=True)
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps([r for r in events if r['y']==0],indent=2));print('Saved',out.relative_to(root).as_posix())
