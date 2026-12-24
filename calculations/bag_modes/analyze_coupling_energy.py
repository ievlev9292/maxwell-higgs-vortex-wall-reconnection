"""Reserved coupling tests of the no-fit classical constant and SUSY norm."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import digamma,polygamma
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');args=p.parse_args()
root=Path(__file__).resolve().parents[2];base=root/'calculations/profiles/output'
out=base/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');gx,gw=leggauss(8);rows=[]
for run in args.runs:
    data=json.loads((base/run/'measurements.json').read_text())
    for old in data['records']:
        if not old['success']:continue
        if old.get('eta',0.)!=0:raise ValueError('This digamma prediction is restricted to the sextic eta=0 model')
        file=base/run/old['output'];d=np.load(file);n=old['n'];e=old['e'];R=old['R_bag']
        fs=CubicSpline(d['r'],d['f']);fp=CubicSpline(d['r'],d['fp'])
        aa=CubicSpline(d['r'],d['a']);ap=CubicSpline(d['r'],d['ap'])
        Rh=brentq(lambda r:float(fs(r)-1/np.sqrt(2)),R-4,R+4)
        # Independent Gauss quadrature on a coarser mesh, distinct from the
        # generator's Simpson quadrature and including the supplied core.
        edges=np.r_[d['r'][0],np.arange(.1,d['r'][-1],.1),d['r'][-1]]
        h=np.diff(edges);rr=(edges[:-1,None]+edges[1:,None])/2+h[:,None]*gx/2
        weights=h[:,None]*gw/2;f=fs(rr);P=n*(1-aa(rr))/rr
        EB=float(2*np.pi*np.sum(weights*n*n*ap(rr)**2/(2*e*e*rr)))
        EU=float(2*np.pi*np.sum(weights*rr*f*f*(1-f*f)**2))
        EG=float(2*np.pi*np.sum(weights*rr*(fp(rr)**2+P*P*f*f)))
        E=EB+EU+EG;a=e/np.sqrt(2);ae=-(2*np.euler_gamma+digamma(a)+digamma(1+a))/2
        ea=-a*(polygamma(1,a)+polygamma(1,1+a))/2;C=2*np.pi*(-.25-.5*ae)
        CM=np.pi*.5*ea;K=(CM-C/3)/(1.5*np.pi);lead=1.5*np.pi*R
        row={'run':run,'n':n,'e':e,'depth':old['depth'],'R_bag':R,'R_half':Rh,
             'a_eff':ae,'ell':ae+.5,'constant_prediction':C,'constant_remainder':E-lead,
             'constant_error':E-lead-C,'R_times_constant_error':R*(E-lead-C),
             'magnetic_constant_prediction':CM,'magnetic_constant_remainder':EB-lead/3,
             'magnetic_constant_error':EB-lead/3-CM,
             'neutral_fraction':EB/E,'fraction_coefficient_prediction':K,
             'R_times_fraction_shift':R*(EB/E-1/3),
             'virial_residual':EB/EU-1,'gauss_minus_simpson_energy':E-old['energy'],
             'radius_intercept_error':Rh-R+ae,'profile_sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
        rows.append(row);print(row,flush=True)
fig,axes=plt.subplots(1,3,figsize=(14,4))
for e in sorted(set(r['e'] for r in rows)):
    selected={}
    for r in rows:
        if r['e']==e and (r['n'] not in selected or r['depth']>selected[r['n']]['depth']):selected[r['n']]=r
    rr=sorted(selected.values(),key=lambda r:r['n']);xx=[1/r['R_bag'] for r in rr]
    for ax,key,pred in zip(axes,['constant_remainder','magnetic_constant_remainder','R_times_fraction_shift'],
                          ['constant_prediction','magnetic_constant_prediction','fraction_coefficient_prediction']):
        line=ax.plot(xx,[r[key] for r in rr],'o-',label=f'e={e:.5g}')[0]
        ax.axhline(rr[-1][pred],color=line.get_color(),ls='--')
for ax,label in zip(axes,['E - leading E','magnetic E - leading E / 3','R (neutral fraction - 1/3)']):
    ax.set(xlabel='1 / R_bag',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'coupling_energy_constants.png',dpi=170);plt.close(fig)
result={'parameters':vars(args),'records':rows,'limits':[
    'Fixed scalar couplings m=g=1 and classical canonical Maxwell theory.',
    'Predictions were derived before these reserved couplings; no fitted coefficient.',
    'Gauss-versus-Simpson is a quadrature control on shared profiles, not a second background solver.',
    'The equal-mass cancellation concerns a classical asymptotic coefficient and is not BPS saturation.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('Saved',out.relative_to(root).as_posix())
