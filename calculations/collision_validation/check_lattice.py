"""Independent conservation, gauge, gradient and contour tests of the new lattice."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, datetime as dt, hashlib, json, shutil, sys, time
import numpy as np
import scipy
import psutil
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from lattice import Grid,State,force,advance,energy,gauss,gauge_transform,rectangle,seed,freeze_velocity
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--profile',default='data/radial/n8.npz')

args=p.parse_args()
stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp; out.mkdir(parents=True,exist_ok=False)
for name in ['check_lattice.py','lattice.py']:shutil.copy2(Path(__file__).with_name(name),out/name)
tic=time.perf_counter(); rng=np.random.default_rng(180712)
grid=Grid.make(-4,4,-4,4,.25); shape=(len(grid.z),len(grid.x)); h=grid.h
phi=.5+.12*(rng.normal(size=shape)+1j*rng.normal(size=shape))
ax=.08*rng.normal(size=(shape[0],shape[1]-1)); az=.08*rng.normal(size=(shape[0]-1,shape[1]))
s=State(phi,ax,az,np.zeros_like(phi),np.zeros_like(ax),np.zeros_like(az))
direction=State(rng.normal(size=shape)+1j*rng.normal(size=shape),rng.normal(size=ax.shape),rng.normal(size=az.shape),
                np.zeros_like(phi),np.zeros_like(ax),np.zeros_like(az))
direction.phi[[0,-1],:]=0;direction.phi[:,[0,-1]]=0
direction.ax[[0,-1],:]=0;direction.az[:,[0,-1]]=0
acc=force(s,h)
expected=-h*h*(2*np.real(np.vdot(acc[0],direction.phi))+np.sum(acc[1]*direction.ax)+np.sum(acc[2]*direction.az))
result={'directional_derivative':[],'gauge':{},'evolution':[],'contours':[]}
for eps in [1e-3,1e-4,1e-5,1e-6]:
    sp=s.copy();sm=s.copy()
    for name in ['phi','ax','az']:
        getattr(sp,name)[:]+=eps*getattr(direction,name);getattr(sm,name)[:]-=eps*getattr(direction,name)
    actual=(energy(sp,h)['total']-energy(sm,h)['total'])/(2*eps)
    result['directional_derivative'].append({'epsilon':eps,'expected':float(expected),'actual':actual,'absolute_error':float(actual-expected)})
angle=rng.normal(size=shape)
gauged=gauge_transform(s,h,angle); ag=force(gauged,h)
result['gauge']={'energy_change':energy(gauged,h)['total']-energy(s,h)['total'],
    'scalar_force_covariance_max':float(np.max(abs(ag[0]-np.exp(1j*angle)*acc[0]))),
    'gauge_force_invariance_max':float(max(np.max(abs(ag[1]-acc[1])),np.max(abs(ag[2]-acc[2]))))}
snapshots=[]
for dt in [.04,.02,.01]:
    st=s.copy(); ac=force(st,h); start=energy(st,h)['total']; maxde=0.; maxg=0.; maxfar=0.
    steps=round(1.6/dt)
    for it in range(steps):
        before=rectangle(st,h,7,23,6,24,rho_threshold=.01)['flux']
        # During the drift the midpoint momenta give an exact contour law.
        pxhalf=st.px+.5*dt*ac[1]; pzhalf=st.pz+.5*dt*ac[2]
        rate=h*(pxhalf[6,7:23].sum()+pzhalf[6:24,23].sum()-pxhalf[24,7:23].sum()-pzhalf[6:24,7].sum())
        ac=advance(st,h,dt,ac)
        after=rectangle(st,h,7,23,6,24,rho_threshold=.01)['flux']
        maxfar=max(maxfar,abs(after-before-dt*rate))
        maxde=max(maxde,abs(energy(st,h)['total']/start-1))
        maxg=max(maxg,float(np.max(abs(gauss(st,h)))))
    result['evolution'].append({'dt':dt,'steps':steps,'max_relative_energy_error':maxde,'max_Gauss':maxg,
        'max_discrete_Faraday_residual':maxfar,'final_global_flux':rectangle(st,h,0,shape[1]-1,0,shape[0]-1)['flux']})
    snapshots.append(st)
result['time_refinement']={'phi_dt04_vs_02':float(np.linalg.norm(snapshots[0].phi-snapshots[1].phi)),
    'phi_dt02_vs_01':float(np.linalg.norm(snapshots[1].phi-snapshots[2].phi))}
big=Grid.make(-14,14,-14,14,.2)
profile=root/args.profile
sv=seed(big,profile,n=8)
cont=rectangle(sv,big.h,10,130,10,130)
trans=gauge_transform(sv,big.h,rng.normal(size=sv.phi.shape))
contg=rectangle(trans,big.h,10,130,10,130)
broken=sv.copy();broken.phi[10,10]=0
nan=sv.copy();nan.phi[10,10]=complex(np.nan,0)
result['contours']={'n8':cont,'random_gauge_n8':contg,'non_Higgs':rectangle(broken,big.h,10,130,10,130),
    'NaN':rectangle(nan,big.h,10,130,10,130)}
result['environment']={'python':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'threads':1,
    'available_memory_bytes':psutil.virtual_memory().available,'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),
    'seconds':time.perf_counter()-tic,'random_seed':180712}
result['limits']=['Small structural and temporal convergence tests, not a collision or spatial/domain convergence claim.',
    'Random initial velocities vanish, giving exactly zero initial Gauss; evolution tests all interior vertices including those adjacent to the boundary.',
    'Winding is declared unavailable on low-modulus or nonfinite contours; this is not an erasure classification.']
(out/'measurements.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')

print(json.dumps(result,indent=2),flush=True)
print('Saved',out.relative_to(root).as_posix(),flush=True)
