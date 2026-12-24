"""Finite-time planar neutral-scalar kernel for the large-R contact limit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from scipy.integrate import solve_ivp,simpson,cumulative_trapezoid
from scipy.special import expit,digamma
from threadpoolctl import threadpool_limits
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--h',type=float,nargs='+',default=[.1,.05,.025])
p.add_argument('--speed',type=float,default=.3);p.add_argument('--gap',type=float,default=4.)
p.add_argument('--ymax',type=float,default=4.);p.add_argument('--dy',type=float,default=.05)
p.add_argument('--t-final',type=float,default=16.);p.add_argument('--dt-factor',type=float,default=.125)
p.add_argument('--xmin',type=float,default=-30.);p.add_argument('--xmax',type=float,default=45.)
p.add_argument('--observe-xmax',type=float,default=0.);p.add_argument('--static-control',action='store_true')
p.add_argument('--scalar-order',type=int,choices=[2,4],default=4)
args=p.parse_args();root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
kappa=np.sqrt(2.);aeff=-(2*np.euler_gamma+digamma(kappa/2)+digamma(1+kappa/2))/2
zero=solve_ivp(lambda xi,q:[q[1],2*expit(-2*xi)*q[0]],(-25,55),[1.,kappa],method='DOP853',
               rtol=2e-12,atol=2e-13,dense_output=True,max_step=.1)
slope=float(zero.y[1,-1]);inferred=float(zero.y[0,-1]/slope-55)
def G(xi):
    xi=np.asarray(xi)
    return zero.sol(np.clip(xi.ravel(),-25,55))[0].reshape(xi.shape)/slope
def lap4(q,h):
    ans=np.zeros_like(q);ans[:,2:-2]=(-q[:,4:]+16*q[:,3:-1]-30*q[:,2:-2]+16*q[:,1:-3]-q[:,:-4])/(12*h*h)
    return ans
def lap2(q,h):
    ans=np.zeros_like(q);ans[:,1:-1]=(q[:,2:]+q[:,:-2]-2*q[:,1:-1])/(h*h)
    return ans
def fforce(u,h):
    out=(lap4 if args.scalar_order==4 else lap2)(u,h)-u*(1-u*u)*(1-3*u*u);out[:,:2]=0;out[:,-2:]=0;return out
def sforce(q,u,h):
    out=lap2(q,h)-2*u*u*q;out[:,0]=0;out[:,-1]=0;return out
def senergy(q,vel,u,h):return .5*h*np.sum(vel*vel+2*u*u*q*q,axis=1)+.5/h*np.sum(np.diff(q,axis=1)**2,axis=1)
records=[];y=np.linspace(0,args.ymax,round(args.ymax/args.dy)+1);D=args.gap+y*y/2
for hh in args.h:
    x=np.linspace(args.xmin,args.xmax,round((args.xmax-args.xmin)/hh)+1);gamma=1/np.sqrt(1-args.speed**2)
    fw=np.sqrt(expit(2*gamma*x))[None,:];fa=np.sqrt(expit(2*(D[:,None]-x[None,:])))
    u=fa.copy() if args.static_control else fw*fa
    uv=np.zeros_like(u) if args.static_control else -args.speed*gamma*fw*(1-fw*fw)*fa
    q=G(x[None,:]-D[:,None]);qv=np.zeros_like(q)
    uv[:,:2]=0;uv[:,-2:]=0
    ua=fforce(u,hh);qa=sforce(q,u,hh)
    ds=args.dt_factor*hh;steps=round(args.t_final/ds);ds=args.t_final/steps;diag=max(1,round(.05/ds))
    observe=x<=args.observe_xmax+1e-10;jj=np.flatnonzero(observe)[-1]
    weights_left=observe.astype(float);weights_left[jj]=.5
    times=[];Eall=[];Eleft=[];EMleft=[];EMnativeleft=[];power=[];power_left=[];flux=[];snaps=[];snap_times=[]
    boundary_field=[];boundary_velocity=[];scalar_snaps=[];velocity_snaps=[]
    def measure(t):
        den=.5*(qv*qv+2*u*u*q*q)
        edge=np.diff(q,axis=1)**2/(4*hh*hh);den[:,:-1]+=edge;den[:,1:]+=edge
        times.append(t);Eall.append(senergy(q,qv,u,hh));Eleft.append(hh*np.sum(den*weights_left,axis=1))
        EMleft.append(hh*np.sum((den-u*u*q*q)*weights_left,axis=1))
        # The Maxwell lattice places B at x-link centers, whereas neutral
        # energy is distributed over vertices. Match that regional observable
        # separately before multiplying a continuum/grid offset by a large R.
        native_links=(x[:-1]+x[1:])/2<args.observe_xmax
        EMnativeleft.append(.5*hh*np.sum(qv*qv*weights_left,axis=1)
                            +.5/hh*np.sum(np.diff(q,axis=1)[:,native_links]**2,axis=1))
        boundary_field.append(q[:,jj].copy());boundary_velocity.append(qv[:,jj].copy())
        power.append(2*hh*np.sum(u*uv*q*q,axis=1))
        power_left.append(2*hh*np.sum(u*uv*q*q*weights_left,axis=1))
        flux.append(-((qv[:,jj+1]+qv[:,jj])*(q[:,jj+1]-q[:,jj])
                      +(qv[:,jj]+qv[:,jj-1])*(q[:,jj]-q[:,jj-1]))/(4*hh))
    measure(0.)
    for step in range(1,steps+1):
        qv+=.5*ds*qa;q+=ds*qv
        if not args.static_control:
            uv+=.5*ds*ua;u+=ds*uv;ua=fforce(u,hh);uv+=.5*ds*ua
        qa=sforce(q,u,hh);qv+=.5*ds*qa
        if step%diag==0 or step==steps:measure(step*ds)
        if step%max(1,round(4/ds))==0:
            snap_times.append(step*ds);snaps.append(q[[0,len(y)//2,-1]].astype(np.float32))
            scalar_snaps.append(u[[0,len(y)//2,-1]].astype(np.float32))
            velocity_snaps.append(qv[[0,len(y)//2,-1]].astype(np.float32))
    times=np.asarray(times);Eall=np.asarray(Eall);Eleft=np.asarray(Eleft);power=np.asarray(power);flux=np.asarray(flux)
    work=cumulative_trapezoid(power,times,axis=0,initial=0)
    left_balance=Eleft-Eleft[0]+cumulative_trapezoid(flux-np.asarray(power_left),times,axis=0,initial=0)
    kernel=2*simpson(Eleft-Eleft[0],x=y,axis=1)
    EMleft=np.asarray(EMleft);boundary_field=np.asarray(boundary_field)
    flux_kernel=2*simpson(boundary_field-boundary_field[0],x=y,axis=1)
    maxwell_kernel=2*simpson(EMleft-EMleft[0],x=y,axis=1)
    EMnativeleft=np.asarray(EMnativeleft)
    native_maxwell_kernel=2*simpson(EMnativeleft-EMnativeleft[0],x=y,axis=1)
    native_photon_phase_kernel=native_maxwell_kernel+kernel-maxwell_kernel
    row={'h':hh,'dt':ds,'final_kernel':float(kernel[-1]),'final_flux_kernel':float(flux_kernel[-1]),
         'final_maxwell_kernel':float(maxwell_kernel[-1]),'final_native_maxwell_kernel':float(native_maxwell_kernel[-1]),
         'final_native_photon_phase_kernel':float(native_photon_phase_kernel[-1]),'axis_energy_change':float(Eleft[-1,0]-Eleft[0,0]),
         'max_global_energy_work_residual':float(np.max(abs(Eall-Eall[0]-work))),
         'max_left_energy_current_work_residual':float(np.max(abs(left_balance))),
         'tail_ymax_energy_change':float(Eleft[-1,-1]-Eleft[0,-1]),
         'static_boundary_layer_second_difference_residual':float(np.max(abs(lap2(G(x[None,:]-D[:,None]),hh)[:,2:-2]
                    -2*fa[:,2:-2]**2*G(x[None,:]-D[:,None])[:,2:-2])))}
    records.append(row)
    np.savez_compressed(out/f'kernel_h{hh:g}.npz',x=x,y=y,D=D,times=times,kernel=kernel,left_energy=Eleft,
                        total_energy=Eall,work=work,boundary_energy_current=flux,left_work_rate=power_left,
                        snapshot_times=snap_times,selected_fields=snaps,selected_scalar_fields=scalar_snaps,
                        selected_velocities=velocity_snaps,boundary_field=boundary_field,
                        boundary_velocity=np.asarray(boundary_velocity),left_maxwell_energy=EMleft,
                        flux_kernel=flux_kernel,maxwell_kernel=maxwell_kernel,
                        native_maxwell_kernel=native_maxwell_kernel,native_photon_phase_kernel=native_photon_phase_kernel)
    print(row,flush=True)
result={'parameters':vars(args),'zero_energy_boundary_layer':{'analytic_a_eff':float(aeff),'ODE_inferred_a_eff':inferred,
        'difference':inferred-aeff,'slope_normalized':1.},'kernels':records,'seconds':time.perf_counter()-tic,
        'limits':['Formal finite-time large-R response kernel, not a resonance width or quantum production probability.',
                  'The reported regional energy change includes work and is not identical to an outgoing-flux integral.',
                  'Scalar spatial order is specified in parameters; neutral wave and time evolution are second order.',
                  'The observation boundary is a physical vertex with half weight and symmetric adjacent-link current.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print('Saved',out.relative_to(root).as_posix(),'seconds',round(time.perf_counter()-tic,2),flush=True)
