"""Seeded physical N=2 neutral-scalar response on conservative contact fields."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import psutil
from lattice import Grid,seed,force as boson_force,advance,energy as boson_energy,gauss,magnetic,rectangle as flux_rectangle,save_state
from neutral_fields import force as neutral_force,energy as neutral_energy,density,kg,rectangle as neutral_rectangle
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=8);p.add_argument('--profile',required=True)
p.add_argument('--mode-file',required=True);p.add_argument('--mode-index',type=int,default=0)
p.add_argument('--case',choices=['vortex','contact'],default='contact');p.add_argument('--freeze-background',action='store_true')
p.add_argument('--h',type=float,default=.2);p.add_argument('--dt-factor',type=float,default=.125)
p.add_argument('--t-final',type=float,default=50.);p.add_argument('--speed',type=float,default=.3);p.add_argument('--gap',type=float,default=4.)
p.add_argument('--xmin',type=float,default=-60.);p.add_argument('--xmax',type=float,default=80.);p.add_argument('--zhalf',type=float,default=80.)
p.add_argument('--diagnostic-interval',type=float,default=.1);p.add_argument('--snapshot-interval',type=float,default=10.)
args=p.parse_args();root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
for name in ['run_neutral_release.py','lattice.py','neutral_fields.py']:
    shutil.copy2(Path(__file__).with_name(name),out/name)
tic=time.perf_counter();pp=np.load(root/args.profile);mm=np.load(root/args.mode_file)
R=float(np.interp(1/np.sqrt(2),pp['f'],pp['r']));center=R+args.gap
if int(mm['n'])!=args.n:raise ValueError('Neutral mode and vortex winding differ')
ell=int(mm['ell']);omega=float(mm['omega'][args.mode_index])
grid=Grid.make(args.xmin,args.xmax,-args.zhalf,args.zhalf,args.h);h=grid.h
s=seed(grid,root/args.profile,args.n,(center,0.),args.case=='contact',wall_speed=args.speed if args.case=='contact' else 0.)
xx,zz=np.meshgrid(grid.x-center,grid.z);rr=np.hypot(xx,zz)
mode=CubicSpline(mm['r'],mm['modes'][:,args.mode_index],bc_type=((1,0.),(2,0.)) if ell==0 else 'not-a-knot')
u=np.where(rr<=mm['r'][-1],mode(np.minimum(rr,mm['r'][-1])),0.)*np.cos(ell*np.arctan2(zz,xx))
u[[0,-1],:]=0;u[:,[0,-1]]=0
q=u.astype(complex);velocity=-1j*omega*q
potential=2*abs(s.phi)**2;accn=neutral_force(q,potential,h)
accb=boson_force(s,h) if not args.freeze_background else None
dtstep=args.dt_factor*h;steps=round(args.t_final/dtstep);dtstep=args.t_final/steps
every=max(1,round(args.diagnostic_interval/dtstep));snap=max(1,round(args.snapshot_interval/dtstep))
ix=lambda x:int(np.argmin(abs(grid.x-x)));iz=lambda z:int(np.argmin(abs(grid.z-z)))
ci,cj=ix(center),iz(0.)
clamp_i=lambda i:min(max(i,1),len(grid.x)-2);clamp_j=lambda j:min(max(j,1),len(grid.z)-2)
regions={'core':(clamp_i(ix(args.gap-2)),clamp_i(ix(center+R+2)),clamp_j(iz(-R-2)),clamp_j(iz(R+2))),
         'left':(1,ix(0.),1,len(grid.z)-2)}
circle=rr<=R;left=(grid.x<0).astype(float);left[ix(0.)]=.5
norm_reference=float(h*h*np.sum(u*u));K0=kg(q,velocity,h);E0=neutral_energy(q,velocity,potential,h)
Eb0=boson_energy(s,h)['total'];flux0=float(h*h*np.sum(magnetic(s,h)))
records=[];barriers=[];tracks=[];status='running';message=''
def save(name,t):save_state(out/name,s,grid,t=t,neutral=q,neutral_velocity=velocity)
def diagnose(t):
    V=2*abs(s.phi)**2;Vt=np.zeros_like(V) if args.freeze_background else 4*np.real(s.phi.conj()*s.pi)
    ed=density(q,velocity,V,h);K=kg(q,velocity,h)
    c=h*h*np.sum(u*q);cdot=h*h*np.sum(u*velocity);ap=(c+1j*cdot/omega)/2;am=(c-1j*cdot/omega)/2
    rho2=abs(s.phi)**2;labels,_=label(rho2<.5);corelabel=int(labels[cj,ci]);leftlabels=np.unique(labels[:,0])
    connected=bool(corelabel!=0 and corelabel in leftlabels)
    row={'t':t,'neutral_energy':neutral_energy(q,velocity,V,h),'neutral_K':K,'relative_K_error':K/K0-1,
         'background_work_rate':float(.5*h*h*np.sum(Vt*abs(q)**2)),
         'energy_inside_initial_radius':float(h*h*np.sum(ed[circle])),
         'energy_x_negative':float(h*h*np.sum(ed*left[None,:])),
         'real_quadrature_energy':neutral_energy(q.real,velocity.real,V,h),
         'imaginary_quadrature_energy':neutral_energy(q.imag,velocity.imag,V,h),
         'real_quadrature_energy_x_negative':float(h*h*np.sum(density(q.real,velocity.real,V,h)*left[None,:])),
         'imaginary_quadrature_energy_x_negative':float(h*h*np.sum(density(q.imag,velocity.imag,V,h)*left[None,:])),
         'initial_mode_positive_overlap_squared':float(abs(ap)**2),'initial_mode_negative_overlap_squared':float(abs(am)**2),
         'regions':{key:neutral_rectangle(q,velocity,V,Vt,h,*indices) for key,indices in regions.items()},
         'background_energy':boson_energy(s,h)['total'],'background_Gauss_max':float(np.max(abs(gauss(s,h)))),
         'global_magnetic_flux':float(h*h*np.sum(magnetic(s,h))),
         'core_connected_to_left_q_half':connected,
         'core_flux':flux_rectangle(s,h,*regions['core'])}
    row['relative_background_energy_error']=row['background_energy']/Eb0-1
    if not (np.isfinite(row['neutral_energy']) and np.isfinite(row['background_energy'])):
        raise FloatingPointError('Nonfinite energy')
    if abs(row['relative_background_energy_error'])>.02:raise FloatingPointError('Background energy validity limit')
    barrier=np.max(rho2[:,:ci+1],axis=1);barriers.append(barrier)
    up=(rho2[:,:-1]<.5)&(rho2[:,1:]>=.5);first=np.argmax(up,axis=1);num=up.sum(axis=1)
    lo=rho2[np.arange(len(grid.z)),first];hi=rho2[np.arange(len(grid.z)),first+1]
    wx=grid.x[first]+h*(.5-lo)/np.maximum(hi-lo,1e-30);wx[num==0]=np.nan;tracks.append(wx)
    records.append(row);return row
save('initial_state.npz',0.);row=diagnose(0.)
print('Start',args.case,'neutral mode',args.mode_index,'n',args.n,'omega',omega,'shape',q.shape,'freeze',args.freeze_background,flush=True)
try:
    for step in range(1,steps+1):
        velocity+=.5*dtstep*accn;q+=dtstep*velocity
        if not args.freeze_background:accb=advance(s,h,dtstep,accb)
        potential=2*abs(s.phi)**2;accn=neutral_force(q,potential,h);velocity+=.5*dtstep*accn
        t=step*dtstep
        if step%every==0 or step==steps:row=diagnose(t)
        if step%snap==0 or step==steps:
            save(f'state_t{t:08.3f}.npz',t)
            (out/'checkpoint.json').write_text(json.dumps({'last':row,'seconds':time.perf_counter()-tic},indent=2),encoding='utf-8')
            print('t',round(t,3),'Es/E0',round(row['neutral_energy']/E0,6),'dK/K',f'{row["relative_K_error"]:.2g}',
                  'Eleft/E0',round(row['energy_x_negative']/E0,6),'connected',row['core_connected_to_left_q_half'],flush=True)
    status='completed'
except Exception as exc:
    status='failed';message=f'{type(exc).__name__}: {exc}';save('failed_state.npz',records[-1]['t'])
    print(message,flush=True)
result={'status':status,'message':message,'parameters':vars(args),'resolved':{'R':R,'center':center,'omega':omega,'dt':dtstep,'shape':list(q.shape)},
        'initial':{'neutral_energy':E0,'neutral_K':K0,'sampled_mode_L2':norm_reference,'background_energy':Eb0,'flux':flux0,
                   'complete_isolated_mode_reference_energy':omega**2,'complete_isolated_mode_reference_K':2*omega},
        'diagnostics':records,'seconds':time.perf_counter()-tic,'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),
        'limits':['Infinitesimal seeded linear response: no order-amplitude-squared backreaction, automatic production or quantum occupations.',
                  'Complex field records two real quadratures. Klein-Gordon density can be signed; its regional fraction is not probability.',
                  'Initial isolated-vortex mode is not an eigenmode of the finite-separation composite geometry.',
                  'Energy changes through work by the background. Spacing, preparation and boundary errors require separate controls.',
                  'If the box clips the vortex or mode, initial global grid energy contains boundary truncation artifacts; only causally isolated observations normalized to the complete isolated-mode reference may be interpreted.',
                  'Initial-mode overlaps use a fixed reference, not an instantaneous spectral or particle decomposition.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
np.savez_compressed(out/'barrier_tracks.npz',z=grid.z,times=[r['t'] for r in records],barrier_maximum_squared=barriers)
np.savez_compressed(out/'wall_tracks.npz',z=grid.z,times=[r['t'] for r in records],first_upward_crossing=tracks)

print('Saved',out.relative_to(root).as_posix(),status,'seconds',round(time.perf_counter()-tic,2),flush=True)
if status!='completed':sys.exit(1)
