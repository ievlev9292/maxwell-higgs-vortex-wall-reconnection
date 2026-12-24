"""Wall integrals and finite-winding radial backgrounds."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt, hashlib, json, shutil, sys, time
import numpy as np
import scipy
from scipy.integrate import quad, solve_bvp, simpson
from scipy.special import k0,k1,expit
import sympy as s
import psutil
from threadpoolctl import threadpool_limits
sys.stdout.reconfigure(encoding='utf-8')
threadpool_limits(1)
root=Path(__file__).resolve().parents[2]
stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp
out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py')
t0=time.time()
result={'checks':{},'radial_bvp':[]}
z,m,g=s.symbols('z m g',positive=True,real=True)
q=s.symbols('q',positive=True,real=True)
v=s.sqrt(m/g)
f=v/s.sqrt(1+s.exp(-2*m*z))
U=q**2*(m-g*q**2)**2
wall_res=s.simplify(-s.diff(f,z,2)+s.diff(U,q).subs(q,f)/2)
bps_res=s.simplify(s.diff(f,z)-f*(m-g*f**2))
tension=s.integrate(2*q*(m-g*q**2),(q,0,v))
scalar_mass_sq=s.simplify(s.diff(U,q,2).subs(q,v)/2)
result['checks']['wall']={'equation_residual':str(wall_res),'first_order_residual':str(bps_res),'tension':str(tension),'higgs_mass_squared':str(scalar_mass_sq),'pass':wall_res==0 and bps_res==0 and s.simplify(tension-m*m/(2*g))==0}
R,n,e,sigma=s.symbols('R n e sigma',positive=True,real=True)
energy=2*s.pi*n**2/(e**2*R**2)+2*s.pi*sigma*R
Rn=(2*n**2/(e**2*sigma))**s.Rational(1,3)
result['checks']['bag']={'stationary_residual':str(s.simplify(s.diff(energy,R).subs(R,Rn))),'energy_residual':str(s.simplify(energy.subs(R,Rn)-3*s.pi*sigma*Rn)),'second_derivative':str(s.diff(energy,R,2)),'R_n':str(Rn),'scope':'Thin interface, degenerate vacua, isolated axisymmetric vortex, leading order only.'}
numeric_tension=quad(lambda x:2*(np.sqrt(expit(2*x))*(1-expit(2*x)))**2,-30,30,epsabs=1e-12)[0]
result['checks']['wall']['numeric_m_g_1']=numeric_tension
result['checks']['london']={'normalization':[],'bessel_asymptotic_ratio':[]}
for mass in [.3,1.0,2.0]:
    flux=quad(lambda x:2*np.pi*x*mass**2*k0(mass*x),0,np.inf,epsabs=1e-10)[0]
    result['checks']['london']['normalization'].append({'M_gamma':mass,'flux':flux,'expected':2*np.pi,'early_note_wrong_flux':1/mass**2})
for distance in [5.,10.,20.]:
    ratio=k1(2*distance)/(np.sqrt(np.pi/(4*distance))*np.exp(-2*distance))
    result['checks']['london']['bessel_asymptotic_ratio'].append({'M_gamma_R':distance,'exact_over_leading':ratio})
result['checks']['london']['correct_formulas']='B=n*M_gamma^2*K0(M_gamma*r); V_image=-pi*n^2*M_gamma^2/e^2*K0(2*M_gamma*d); F=-2*pi*n^2*M_gamma^3/e^2*K1(2*M_gamma*d). Rigid zero-field Coulomb interface and strict point-core London limit.'
ka,kb,la,lb=s.symbols('ka kb la lb',positive=True)
r=(la**2*ka-lb**2*kb)/(la**2*ka+lb**2*kb)
matching=s.simplify(la**2*ka*(1-r)-lb**2*kb*(1+r))
mode=s.simplify((la**2*ka*(r*r+2*r-1)+lb**2*kb*(1+r)**2)/2-la**2*ka*r)
result['checks']['higgs_interface']={'matching_residual':str(matching),'mode_energy_residual':str(mode),'equal_media_reflection':str(s.simplify(r.subs({kb:ka,lb:la}))),'scope':'Piecewise constant London masses; common electromagnetic normalization. Does not verify microscopic realizability of a two-Higgs wall.'}
result['checks']['scalar_proximity']=[]
for mr in [10.,30.,100.]:
    integ=quad(lambda x:np.exp(-(mr-np.sqrt(max(0.,mr*mr-x*x)))),-mr,mr,epsabs=1e-11)[0]
    result['checks']['scalar_proximity'].append({'M_H_R':mr,'curved_integral_over_gaussian':integ/np.sqrt(2*np.pi*mr),'scope':'Checks geometric integration of assumed scalar pressure; does not establish it as total force or at contact.'})
# Independent radial BVP: f=|phi|/v, A_theta=n*a/r; m=g=e=1.
# f(epsilon)=a(epsilon)=0; f(rmax)=a(rmax)=1. A large-n wall-bag seed.
for winding in [8,32,128]:
    pred=(4*winding*winding)**(1/3)
    eps=1e-4
    rmax=pred+14
    grid=np.unique(np.r_[np.linspace(eps,max(eps,pred-5),140),np.linspace(max(eps,pred-5),rmax,600)])
    f0=np.sqrt(expit(2*(grid-pred)))
    fp0=f0*(1-f0*f0)
    a0=np.minimum((grid/pred)**2,1.)
    ap0=np.where(grid<pred,2*grid/pred**2,0.)
    def fun(x,y):
        ff,fp,aa,ap=y
        return np.vstack((fp,-fp/x+winding*winding*(1-aa)**2*ff/x**2+ff*(1-ff**2)*(1-3*ff**2),ap,ap/x-2*(1-aa)*ff**2))
    def bc(yl,yr): return np.array([yl[0],yl[2],yr[0]-1,yr[2]-1])
    sol=solve_bvp(fun,bc,grid,np.vstack((f0,fp0,a0,ap0)),tol=2e-6,max_nodes=14000)
    xx=np.linspace(eps,rmax,12001)
    ff,fp,aa,ap=sol.sol(xx)
    emag=winding*winding*ap*ap/(2*xx*xx)
    epot=ff*ff*(1-ff*ff)**2
    ekin=fp*fp+winding*winding*(1-aa)**2*ff*ff/(xx*xx)
    totals={name:float(2*np.pi*simpson(xx*val,x=xx)) for name,val in [('magnetic',emag),('potential',epot),('covariant_gradient',ekin)]}
    total=sum(totals.values())
    radius=float(np.interp(1/np.sqrt(2),ff,xx))
    boundary_flux=float(2*np.pi*winding*(aa[-1]-aa[0]))
    row={'n':winding,'success':bool(sol.success),'message':sol.message,'nodes':len(sol.x),'max_bvp_rms_residual':float(max(sol.rms_residuals)),'radius_f_1_over_sqrt2':radius,'bag_radius':pred,'radius_ratio':radius/pred,'energy':total,'bag_energy':1.5*np.pi*pred,'energy_ratio':total/(1.5*np.pi*pred),'components':totals,'virial_magnetic_over_potential':totals['magnetic']/totals['potential'],'flux':boundary_flux,'expected_flux':2*np.pi*winding,'rmax':rmax,'epsilon':eps,'tolerance':2e-6}
    result['radial_bvp'].append(row)
    np.savez_compressed(out/f'radial_n{winding}.npz',r=xx,f=ff,fp=fp,a=aa,ap=ap)
    print(json.dumps(row))
result['limits']=['Radial BVPs are a bounded independent sanity check, not a grid/domain extrapolation or a test of nonaxisymmetric stability.','BVP flux is fixed by boundary values; independent diagnostics are EOM residual and Derrick magnetic/potential balance.','Scalar proximity integral verifies the assumed geometric approximation only; magnetic stress and core matching remain necessary near contact.']
result['environment']={'python':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'sympy':s.__version__,'threads':1,'free_memory_bytes':psutil.virtual_memory().available,'elapsed_seconds':time.time()-t0}
(out/'measurements.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf-8')
