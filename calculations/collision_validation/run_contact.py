"""Bounded conservative wall/vortex control or contact evolution with evidence."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, datetime as dt, hashlib, json, shutil, sys, time
import numpy as np
import scipy
from scipy.ndimage import label
import psutil
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from lattice import Grid,force,advance,energy,gauss,magnetic,rectangle,seed,save_state
sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser()
p.add_argument('--case',choices=['wall','vortex','contact'],default='contact')
p.add_argument('--name', choices=['wide','fine','event','opening','coarse'])
p.add_argument('--n',type=int,default=8)
p.add_argument('--profile',default='data/radial/n8.npz')
p.add_argument('--h',type=float,default=.2)
p.add_argument('--dt-factor',type=float,default=.125)
p.add_argument('--t-final',type=float,default=25.)
p.add_argument('--speed',type=float,default=.3)
p.add_argument('--gap',type=float,default=4.)
p.add_argument('--xmin',type=float,default=-40.)
p.add_argument('--xmax',type=float,default=50.)
p.add_argument('--zhalf',type=float,default=40.)
p.add_argument('--diagnostic-interval',type=float,default=.5)
p.add_argument('--snapshot-interval',type=float,default=5.)
p.add_argument('--barrier-xmax',type=float,default=None)
p.add_argument('--susy-bounds',type=float,nargs=4,default=None,metavar=('XMIN','XMAX','ZMIN','ZMAX'))
args=p.parse_args()
root=Path(__file__).resolve().parents[2]
stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/(args.name or stamp);out.mkdir(parents=True,exist_ok=False)
code_names=['run_contact.py','lattice.py']+(['susy_fields.py'] if args.susy_bounds is not None else [])
for name in code_names:shutil.copy2(Path(__file__).with_name(name),out/name)
tic=time.perf_counter()
profile=root/args.profile; pp=np.load(profile)
radius=float(np.interp(1/np.sqrt(2),pp['f'],pp['r']))
center=radius+args.gap
grid=Grid.make(args.xmin,args.xmax,-args.zhalf,args.zhalf,args.h)
s=seed(grid,profile=profile,n=args.n if args.case!='wall' else 0,center=(center,0.),
       wall=args.case!='vortex',wall_speed=args.speed if args.case!='vortex' else 0.)
dtstep=args.dt_factor*args.h;steps=round(args.t_final/dtstep);dtstep=args.t_final/steps
every=max(1,round(args.diagnostic_interval/dtstep));snap=max(1,round(args.snapshot_interval/dtstep))
ix=lambda value:int(np.argmin(abs(grid.x-value)))
iz=lambda value:int(np.argmin(abs(grid.z-value)))
i0,i1=ix(center-radius-2),ix(center+radius+2)
j0,j1=iz(-radius-2),iz(radius+2)
ci,cj=ix(center),iz(0.)
xcell=(grid.x[:-1]+grid.x[1:])/2;zcell=(grid.z[:-1]+grid.z[1:])/2
xx,zz=np.meshgrid(xcell,zcell)
first_contacts={str(q):None for q in [.25,.5,.75]}
records=[];wall_tracks=[];wall_crossings=[]
barrier_tracks=[]
barrier_i=ix(center if args.barrier_xmax is None else args.barrier_xmax)
if args.susy_bounds is not None:
    from susy_fields import crop,map_fields,rectangle_balance
    si0,si1=ix(args.susy_bounds[0]),ix(args.susy_bounds[1])
    sj0,sj1=iz(args.susy_bounds[2]),iz(args.susy_bounds[3])
    if not (1<=si0<si1<len(grid.x)-1 and 1<=sj0<sj1<len(grid.z)-1):
        raise ValueError('SUSY observation rectangle requires one outer lattice layer on each side')
initial_energy=energy(s,grid.h)
initial_flux=float(magnetic(s,grid.h).sum()*grid.h**2)
status='running';message=''
save_state(out/'initial_state.npz',s,grid,t=0.)

def diagnose(t):
    rho2=abs(s.phi)**2; finite=bool(np.all(np.isfinite(rho2)) and np.all(np.isfinite(s.ax)) and np.all(np.isfinite(s.az)))
    if not finite:raise FloatingPointError('Nonfinite field encountered')
    en=energy(s,grid.h); G=gauss(s,grid.h); B=magnetic(s,grid.h)
    row={'t':t,'energy':en,'relative_energy_error':en['total']/initial_energy['total']-1,
         'Gauss_max':float(np.max(abs(G))),'Gauss_rms':float(np.sqrt(np.mean(G*G))),
         'global_flux':float(B.sum()*grid.h**2),'core_rectangle':rectangle(s,grid.h,i0,i1,j0,j1),
         'flux_x_negative':float(B[:,xcell<0].sum()*grid.h**2),'max_modulus':float(np.sqrt(np.max(rho2))),
         'core_connected_to_left_Coulomb':{}}
    if args.case=='contact':
        for q in [.25,.5,.75]:
            labels,_=label(rho2<q)
            core=int(labels[cj,ci]); left=np.unique(labels[:,0]);connected=bool(core!=0 and core in left)
            row['core_connected_to_left_Coulomb'][str(q)]=connected
            if connected and first_contacts[str(q)] is None:first_contacts[str(q)]=t
    if args.case!='wall':
        weight=B*B; total=weight.sum()
        row['magnetic_energy_centroid']=[float((weight*xx).sum()/total),float((weight*zz).sum()/total)]
    up=(rho2[:,:-1]<.5)&(rho2[:,1:]>=.5)
    count=np.sum(up,axis=1)
    first=np.argmax(up,axis=1)
    rlo=rho2[np.arange(len(grid.z)),first];rhi=rho2[np.arange(len(grid.z)),first+1]
    wallx=grid.x[first]+grid.h*(.5-rlo)/np.maximum(rhi-rlo,1e-30)
    wallx[count==0]=np.nan
    wall_tracks.append(wallx);wall_crossings.append(count)
    values=rho2[:,:barrier_i+1]
    inds=np.argmax(values,axis=1);rows=np.arange(len(grid.z))
    interior=(inds>0)&(inds<values.shape[1]-1)
    best=values[rows,inds].copy()
    ri=rows[interior];ii=inds[interior]
    lo=values[ri,ii-1];mid=values[ri,ii];hi=values[ri,ii+1];denom=lo-2*mid+hi
    shift=np.divide(.5*(lo-hi),denom,out=np.zeros_like(denom),where=abs(denom)>1e-20)
    shift=np.clip(shift,-1,1)
    best[interior]=mid+.5*(hi-lo)*shift+.5*denom*shift*shift
    barrier_tracks.append(best)
    row['central_normal_barrier_maximum_squared']=float(best[cj])
    if args.susy_bounds is not None:
        cut=crop(s,si0-1,si1+1,sj0-1,sj1+1)
        susy=map_fields(cut,grid.h,args.speed)
        nn,jj=rectangle_balance(susy,grid.h)
        row['susy']={'norm':nn,'outward_current':jj,'local_algebra_identity_max':susy['local_norm_identity_max'],
                     'bounds':[float(grid.x[si0]),float(grid.x[si1]),float(grid.z[sj0]),float(grid.z[sj1])]}
        susy_minus=map_fields(cut,grid.h,args.speed,sector=-1)
        nn_minus,jj_minus=rectangle_balance(susy_minus,grid.h)
        row['susy_minus']={'norm':nn_minus,'outward_current':jj_minus,
                           'local_algebra_identity_max':susy_minus['local_norm_identity_max']}
    row['central_upward_crossings']=int(count[cj])
    row['central_first_wall_position']=float(wallx[cj]) if np.isfinite(wallx[cj]) else None
    records.append(row)
    return row

try:
    row=diagnose(0.);acc=force(s,grid.h)
    print('Start',args.case,'n',args.n,'grid',s.phi.shape,'dt',dtstep,'R',radius,'center',center,flush=True)
    for step in range(1,steps+1):
        acc=advance(s,grid.h,dtstep,acc)
        t=step*dtstep
        if step%every==0 or step==steps:
            row=diagnose(t)
            if abs(row['relative_energy_error'])>.02 or row['max_modulus']>3:
                raise FloatingPointError('Pilot validity limit exceeded (energy or field amplitude)')
        if step%snap==0 or step==steps:
            save_state(out/f'state_t{t:08.3f}.npz',s,grid,t=t)
            (out/'checkpoint.json').write_text(json.dumps({'last_time':t,'first_contact_by_rho_squared':first_contacts,
                'last_diagnostic':row,'elapsed_seconds':time.perf_counter()-tic},indent=2,allow_nan=False),encoding='utf-8')
            print('t',round(t,3),'dE/E',f"{row['relative_energy_error']:.3g}",'Gauss',f"{row['Gauss_max']:.2g}",
                  'local flux',round(row['core_rectangle']['flux'],6),'contact',first_contacts,flush=True)
    status='completed'
except Exception as exc:
    status='failed';message=f'{type(exc).__name__}: {exc}'
    save_state(out/'failed_state.npz',s,grid,t=records[-1]['t'] if records else 0.)
    print(message,flush=True)

result={'status':status,'message':message,'parameters':vars(args),'resolved':{'dt':dtstep,'steps':steps,
    'radius_half_scalar':radius,'center_x':center,'grid_shape':list(s.phi.shape),'core_rectangle_indices':[i0,i1,j0,j1]},
    'initial_energy':initial_energy,'initial_flux':initial_flux,'first_contact_by_rho_squared':first_contacts,
    'diagnostics':records,'environment':{'python':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'threads':1,
    'available_memory_bytes':psutil.virtual_memory().available,'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),
    'seconds':time.perf_counter()-tic},
    'limits':['Conservative closed box; global flux cannot diagnose absorption.',
    'Continuum radial seed and separated product wall data, not a fully equilibrated interacting discrete configuration.',
    'Contact times refer to a declared modulus-squared threshold and fixed initial core point; not a continuum topology theorem.',
    'A single execution is not spatial, domain, velocity or initialization convergence.',
    'Boundary causal influence and infrared wall response must be checked before interpreting long-time dynamics.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
np.savez_compressed(out/'wall_tracks.npz',z=grid.z,times=np.array([row['t'] for row in records]),
                    first_upward_crossing=np.array(wall_tracks),upward_crossing_count=np.array(wall_crossings))
np.savez_compressed(out/'barrier_tracks.npz',z=grid.z,times=np.array([row['t'] for row in records]),
                    barrier_maximum_squared=np.array(barrier_tracks),x_interval=np.array([grid.x[0],grid.x[barrier_i]]))
(out/'execution.json').write_text(json.dumps({'case_name':args.name,
    'python':sys.executable,'argv':sys.argv,'workdir':str(root),
    'started_local':stamp,'snapshots':code_names,
    'code_sha256':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in code_names},
    'input_profile':args.profile,'input_sha256':hashlib.sha256(profile.read_bytes()).hexdigest(),
    'outputs':['measurements.json','checkpoint.json','initial_state.npz','state_t*.npz','wall_tracks.npz','barrier_tracks.npz']},indent=2),encoding='utf-8')
print('Saved',out.relative_to(root).as_posix(),status,'seconds',round(time.perf_counter()-tic,2),flush=True)
if status!='completed':sys.exit(1)
