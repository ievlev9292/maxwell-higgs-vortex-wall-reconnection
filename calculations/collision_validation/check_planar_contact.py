"""Independent one-dimensional phi-six collision family for local contact."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, datetime as dt, hashlib, json, shutil, sys, time
import numpy as np
from scipy.special import expit
import psutil
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser()

p.add_argument('--diagnostic-interval',type=float,default=.025)
p.add_argument('--h',type=float,nargs='+',default=[.1,.05,.025])
p.add_argument('--gaps',type=float,nargs='+',default=[3.,3.5,3.9,4.,4.1,4.5,5.,5.5,6.,6.5,7.,8.])
p.add_argument('--speed',type=float,default=.3)
p.add_argument('--t-final',type=float,default=30.)
p.add_argument('--dt-factor',type=float,default=.125)
p.add_argument('--initialization',choices=['product','sum'],default='product')
p.add_argument('--space-order',type=int,choices=[2,4],default=4)
p.add_argument('--xmin',type=float,default=-40.);p.add_argument('--xmax',type=float,default=50.)
args=p.parse_args()
root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter();results=[]

def laplacian(u,h):
    L=np.zeros_like(u)
    if args.space_order==4:
        L[:,2:-2]=(-u[:,4:]+16*u[:,3:-1]-30*u[:,2:-2]+16*u[:,1:-3]-u[:,:-4])/(12*h*h)
    else:L[:,1:-1]=(u[:,2:]-2*u[:,1:-1]+u[:,:-2])/(h*h)
    return L
def force(u,h):
    a=laplacian(u,h)-u*(1-u*u)*(1-3*u*u)
    a[:,:2]=0;a[:,-2:]=0
    return a
def energy(u,vel,h):
    if args.space_order==4:
        grad=(4/3*np.sum(np.diff(u,axis=1)**2,axis=1)-1/12*np.sum((u[:,2:]-u[:,:-2])**2,axis=1))/h
    else:grad=np.sum(np.diff(u,axis=1)**2,axis=1)/h
    return h*np.sum(vel*vel+u*u*(1-u*u)**2,axis=1)+grad
def peak(u):
    values=u*u;inds=np.argmax(values,axis=1);rows=np.arange(len(u));inds=np.clip(inds,1,u.shape[1]-2)
    lo=values[rows,inds-1];mid=values[rows,inds];hi=values[rows,inds+1]
    denom=lo-2*mid+hi
    shift=np.divide(.5*(lo-hi),denom,out=np.zeros_like(denom),where=abs(denom)>1e-20)
    shift=np.clip(shift,-1,1)
    return mid+.5*(hi-lo)*shift+.5*denom*shift*shift

for hh in args.h:
    x=np.linspace(args.xmin,args.xmax,round((args.xmax-args.xmin)/hh)+1)
    if abs((x[1]-x[0])-hh)>1e-10:raise ValueError('Domain not a multiple of h')
    gaps=np.asarray(args.gaps);gamma=1/np.sqrt(1-args.speed**2)
    fw=np.sqrt(expit(2*gamma*x))[None,:];fa=np.sqrt(expit(2*(gaps[:,None]-x[None,:])))
    if args.initialization=='product':
        u=fw*fa;vel=-args.speed*gamma*fw*(1-fw*fw)*fa
    else:u=fw+fa-1;vel=np.broadcast_to(-args.speed*gamma*fw*(1-fw*fw),u.shape).copy()
    u[:,:2]=0;u[:,-2:]=0;vel[:,:2]=0;vel[:,-2:]=0
    dtstep=args.dt_factor*hh;steps=round(args.t_final/dtstep);dtstep=args.t_final/steps
    diag=max(1,round(args.diagnostic_interval/dtstep));snap=max(1,round(.5/dtstep))
    E0=energy(u,vel,hh);a=force(u,hh)
    times=[0.];maxima=[peak(u)];energies=[E0];snap_times=[0.];fields=[u.astype(np.float32)]
    for step in range(1,steps+1):
        vel+=.5*dtstep*a;u+=dtstep*vel;a=force(u,hh);vel+=.5*dtstep*a
        if step%diag==0 or step==steps:
            times.append(step*dtstep);maxima.append(peak(u));energies.append(energy(u,vel,hh))
        if step%snap==0 or step==steps:
            snap_times.append(step*dtstep)
            if hh==min(args.h):fields.append(u.astype(np.float32))
    times=np.asarray(times);maxima=np.asarray(maxima);energies=np.asarray(energies)
    first={};crossings={}
    for threshold in [.25,.5,.75]:
        first[str(threshold)]=[];crossings[str(threshold)]=[]
        for j in range(len(gaps)):
            cross=np.flatnonzero((maxima[:-1,j]>=threshold)&(maxima[1:,j]<threshold))
            vals=[float(times[k]+(times[k+1]-times[k])*(maxima[k,j]-threshold)/(maxima[k,j]-maxima[k+1,j])) for k in cross]
            first[str(threshold)].append(vals[0] if vals else None);crossings[str(threshold)].append(vals)
    record={'h':hh,'dt':dtstep,'gaps':list(args.gaps),'first_barrier_opening':first,'all_downcrossings':crossings,
        'initial_energy':E0.tolist(),'max_relative_energy_error':np.max(abs(energies/E0-1),axis=0).tolist(),
        'finite':bool(np.all(np.isfinite(u))),'seconds_so_far':time.perf_counter()-tic}
    results.append(record)
    np.savez_compressed(out/f'planar_h{hh:g}.npz',x=x,gaps=gaps,times=times,barrier_maximum_squared=maxima,energy=energies,
                        snapshot_times=np.asarray(snap_times) if hh==min(args.h) else np.array([0.]),
                        fields=np.asarray(fields))
    (out/'checkpoint.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('h',hh,'tau_q=.5',first['0.5'],'max energy',float(np.max(abs(energies/E0-1))),flush=True)

result={'parameters':vars(args),'runs':results,'environment':{'python':sys.executable,'numpy':np.__version__,
    'threads':1,'seconds':time.perf_counter()-tic,'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None)},
    'scope':f'{args.space_order}-order spatial finite differences, second-order velocity Verlet, exact matching graph-gradient energy; threshold event interpolation.',
    'limits':['A family of one-dimensional solutions, not independent validation of the large-R reduction.',
    'Product or sum preparation is specified and not an exact asymptotic scattering state.',
    'First barrier loss may be followed by reopening and does not imply complete annihilation.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')

print('Saved',out.relative_to(root).as_posix(),'seconds',round(time.perf_counter()-tic,2),flush=True)
