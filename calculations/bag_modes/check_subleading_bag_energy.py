"""No-fit constant term in the classical giant-vortex energy."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys
import numpy as np
from scipy.integrate import simpson
from scipy.special import digamma,polygamma,expit
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
root=Path(__file__).resolve().parents[2];base=Path(__file__).resolve().parent/'output'
out=base/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py')
sigma=.5;m=1.;e=1.;aeff=-(2*np.euler_gamma+digamma(1/np.sqrt(2))+digamma(1+1/np.sqrt(2)))/2
s=np.linspace(-30,20,50001);f=np.sqrt(expit(2*s));fp=f*expit(-2*s)
S1=float(simpson(s*2*fp*fp,x=s));pred=2*np.pi*(S1-sigma*aeff)
aa=1/np.sqrt(2);e_times_a_derivative=-aa*(polygamma(1,aa)+polygamma(1,1+aa))/2
magnetic_constant=np.pi*sigma*e_times_a_derivative
goldstino_coefficient=(magnetic_constant-pred/3)/(3*np.pi*sigma)
rows=[]
for n in [8,32,128,512,2048,8192,32768]:
    path=root/'data/radial'/f'n{n}.npz';d=np.load(path);r=d['r'];f=d['f'];fp=d['fp'];a=d['a'];ap=d['ap']
    Rbag=(4*n*n)**(1/3);fs=CubicSpline(r,f);R=brentq(lambda rr:float(fs(rr)-1/np.sqrt(2)),Rbag-2,Rbag+2)
    EB=2*np.pi*simpson(n*n*ap*ap/(2*r),x=r);EP=2*np.pi*simpson(r*f*f*(1-f*f)**2,x=r)
    EG=2*np.pi*simpson(r*fp*fp+n*n*(1-a)**2*f*f/r,x=r)
    EE=EB+EP+EG;leading=3*np.pi*sigma*Rbag;difference=EE-leading
    rows.append({'n':n,'R_half':R,'R_bag':Rbag,'energy':float(EE),'leading_energy':leading,
                 'constant_remainder':float(difference),'predicted_constant':pred,'error':float(difference-pred),
                 'R_times_error':float(R*(difference-pred)),'virial_residual':float(EB/EP-1),
                 'magnetic_constant_remainder':float(EB-leading/3),'predicted_magnetic_constant':float(magnetic_constant),
                 'magnetic_constant_error':float(EB-leading/3-magnetic_constant),
                 'goldstino_neutral_fraction':float(EB/EE),
                 'Rbag_times_fraction_difference':float(Rbag*(EB/EE-1/3)),
                 'predicted_fraction_coefficient':float(goldstino_coefficient),
                 'profile_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
result={'wall_energy_first_moment':S1,'expected_first_moment':-.25,'a_eff':aeff,'constant_prediction':pred,
        'e_times_a_derivative':float(e_times_a_derivative),'magnetic_constant':float(magnetic_constant),
        'goldstino_fraction_coefficient':float(goldstino_coefficient),'records':rows,
        'limits':['Classical fixed-parameter large-n expansion; no quantum Casimir or one-loop term is computed.',
                  'The constant follows from the same leading planar layer and fixed-flux matching, without fitting energies.',
                  'Finite-n curvature corrections remain beyond this constant term.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps(result,indent=2));print('Saved',out.relative_to(root).as_posix())
