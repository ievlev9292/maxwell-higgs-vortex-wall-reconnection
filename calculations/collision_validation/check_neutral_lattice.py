"""Independent mode-ODE, local-current and work checks for the neutral field."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.integrate import solve_ivp,cumulative_trapezoid
from threadpoolctl import threadpool_limits
from neutral_fields import force,energy,kg,rectangle
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
for name in ['check_neutral_lattice.py','neutral_fields.py']:shutil.copy2(Path(__file__).with_name(name),out/name)
tic=time.perf_counter();h=.25;length=8.;x=np.linspace(0,length,33);xx,zz=np.meshgrid(x,x)
u=np.sin(np.pi*xx/length)*np.sin(2*np.pi*zz/length);u[[0,-1],:]=0;u[:,[0,-1]]=0
lam=4/h**2*(np.sin(np.pi*h/(2*length))**2+np.sin(2*np.pi*h/(2*length))**2)
V=lambda t:2+.3*np.sin(.4*t);Vdot=lambda t:.12*np.cos(.4*t)
w0=np.sqrt(lam+V(0));reference=solve_ivp(lambda t,y:[y[1],-(lam+V(t))*y[0]],(0,20),[1+0j,-1j*w0],
                                      method='DOP853',rtol=3e-13,atol=3e-14,dense_output=True)
rows=[]
for ds in [.05,.025,.0125]:
    q=u.astype(complex);p=-1j*w0*q;a=force(q,np.full_like(u,V(0)),h)
    K0=kg(q,p,h);E0=energy(q,p,np.full_like(u,V(0)),h);times=[0.];energies=[E0];works=[.5*Vdot(0)*h*h*np.sum(abs(q)**2)];err=[];Kerr=[]
    for k in range(1,round(20/ds)+1):
        p+=.5*ds*a;q+=ds*p;t=k*ds;a=force(q,np.full_like(u,V(t)),h);p+=.5*ds*a
        times.append(t);energies.append(energy(q,p,np.full_like(u,V(t)),h));works.append(.5*Vdot(t)*h*h*np.sum(abs(q)**2))
        exact=reference.sol(t);err.append(float(np.linalg.norm(q-exact[0]*u)/np.linalg.norm(u)));Kerr.append(abs(kg(q,p,h)/K0-1))
    work=cumulative_trapezoid(works,times,initial=0)
    row={'dt':ds,'max_mode_amplitude_error':max(err),'max_relative_K_error':max(Kerr),
         'max_energy_work_balance_over_initial_energy':float(np.max(abs(np.asarray(energies)-E0-work))/E0)}
    rows.append(row);print(row,flush=True)

# A general smooth two-quadrature snapshot, with independent local time derivative.
q=(u+1j*np.sin(3*np.pi*xx/length)*np.sin(np.pi*zz/length)).astype(complex)
p=(.3*np.sin(2*np.pi*xx/length)*np.sin(3*np.pi*zz/length)+.2j*u).astype(complex)
q[[0,-1],:]=0;q[:,[0,-1]]=0;p[[0,-1],:]=0;p[:,[0,-1]]=0
pot=2+.2*np.cos(xx)*np.cos(zz);potdot=.3*np.sin(.2*xx)*np.cos(.3*zz);acc=force(q,pot,h)
indices=(5,24,7,26);row=rectangle(q,p,pot,potdot,h,*indices);sl=(slice(7,27),slice(5,25))
Kdot=-2*h*h*np.sum(np.imag(q[sl].conj()*acc[sl]));local=[]
for eps in [1e-3,1e-4,1e-5]:
    plus=rectangle(q+eps*p,p+eps*acc,pot+eps*potdot,potdot,h,*indices)
    minus=rectangle(q-eps*p,p-eps*acc,pot-eps*potdot,potdot,h,*indices)
    dE=(plus['energy']-minus['energy'])/(2*eps)
    local.append({'difference_step':eps,'energy_current_work_residual':float(dE+row['energy_outward_current']-row['background_work_rate'])})
result={'mode_ODE_comparisons':rows,'local_energy_balance_checks':local,
        'local_K_current_residual':float(Kdot+row['K_outward_current']),
        'seconds':time.perf_counter()-tic,'scope':'Real time-dependent potential; two real quadratures; exact semidiscrete currents and independent single-mode ODE.'}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print('Local current',result['local_K_current_residual'],'energy',local,flush=True)
print('Saved',out.relative_to(root).as_posix(),flush=True)
