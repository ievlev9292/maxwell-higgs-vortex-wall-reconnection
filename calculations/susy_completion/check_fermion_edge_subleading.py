"""Predicted subleading edge dispersion and composition; no parameter fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
import sympy as sp
from scipy.special import airy,jv,jvp
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];base=Path(__file__).resolve().parent/'output'
out=base/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
c,b=sp.symbols('c b',positive=True)
d=3*c**2*(4*c**3-3)/(40*(1-c**3));e=c/6
L1=2*c-c**-2;L2=-6+2*c**-3;L3=-8*c**2+20/c-6*c**-4
H1=sp.Rational(7,10)-3*c**3/5;H2=21*c**2/5-12/(5*c)
residuals={
    'constant_shift_equation':sp.factor((sp.Rational(1,2)-b)*L1-c+(b+sp.Rational(1,2))/c**2),
    'order_epsilon3':sp.simplify(-d*L1+L2/8+H1+sp.Rational(1,2)-1/(4*c**3)+d/c**2),
    'order_epsilon4':sp.simplify(-e*L1-d*L2/2+L3/48+H2/2-d-c**2-d/c**3+e/c**2+1/(8*c**4))}
N0=4*c**3-2;D0=4*c**3-4;N2=12*c**2*d+c;D2=12*c**2*d+3*c
f2=c*(10-23*c**3+4*c**6)/(80*(1-c**3)**3)
residuals['norm_epsilon2']=sp.simplify((N2*D0-N0*D2)/D0**2-f2)
residuals['norm_epsilon3']=sp.simplify(((12*c**2*e-1)*D0-N0*(12*c**2*e-2))/D0**2)
assert all(v==0 for k,v in residuals.items() if k!='constant_shift_equation')
zeta=brentq(lambda z:-z*airy(z)[1]/airy(z)[0]-1,.1,2.,xtol=1e-14)
cv=zeta/2**(1/3);dv=float(d.subs(c,cv));ev=cv/6;f2v=float(f2.subs(c,cv))
Finf=(1-zeta**3)/(2-zeta**3);rows=[]
for ell in [16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072]:
    eps=ell**(-1/3);j=ell+.5
    def det(y):
        z=j-y
        return y-.5-(y+.5)*jv(ell+1,z)/jv(ell,z)
    y=brentq(det,.500001,2/eps,xtol=5e-13,rtol=9e-16);z=j-y
    log_res=jvp(ell,z)/jv(ell,z)-(y-.5)/z-1/(y+.5)
    F=(4*y**3+y-2*j)/(4*y**3+3*y-4*j)
    leading=cv/eps;first=leading+dv*eps;second=first+ev*eps**2
    row={'ell':ell,'previously_inspected':ell<=8192,'y':y,'E_R':-j+y,
         'leading_prediction':leading,'two_term_prediction':first,'three_term_prediction':second,
         'leading_error':y-leading,'two_term_error':y-first,'three_term_error':y-second,
         'inferred_d':(y-leading)/eps,'inferred_d_after_e_subtraction':(y-leading-ev*eps**2)/eps,
         'inferred_e':(y-first)/eps**2,'ell_times_three_term_error':ell*(y-second),
         'neutral_fraction':F,'leading_neutral_fraction':Finf,
         'corrected_neutral_fraction':Finf+f2v*eps**2,
         'inferred_f2':(F-Finf)/eps**2,'ell_four_thirds_norm_error':(F-Finf-f2v*eps**2)/eps**4,
         'Bessel_boundary_residual':det(y),'independent_recurrence_log_residual':float(log_res)}
    rows.append(row)
fig,axes=plt.subplots(1,3,figsize=(14,4.2));ells=[r['ell'] for r in rows]
for key,label in [('leading_error','leading'),('two_term_error','+ d ell^(-1/3)'),('three_term_error','+ (c/6) ell^(-2/3)')]:
    axes[0].loglog(ells,[abs(r[key]) for r in rows],'o-',label=label)
axes[0].set(xlabel='Angular order ell',ylabel='Absolute error in ER',title='Unfitted dispersion predictions')
axes[1].semilogx(ells,[r['inferred_d'] for r in rows],'o-',label='From leading remainder')
axes[1].semilogx(ells,[r['inferred_d_after_e_subtraction'] for r in rows],'s-',label='After predicted e term')
axes[1].axhline(dv,color='k',ls='--',label='Analytic d');axes[1].set(xlabel='Angular order ell',ylabel='Inferred d',title='First coefficient')
axes[2].semilogx(ells,[r['inferred_f2'] for r in rows],'o-',label='Exact Bessel norm')
axes[2].axhline(f2v,color='k',ls='--',label='Analytic f2');axes[2].set(xlabel='Angular order ell',ylabel='ell^(2/3) (F - F_infinity)',title='Composition correction')
for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(out/'fermion_edge_subleading.png',dpi=180);plt.close(fig)
result={'symbolic_residuals':{k:str(v) for k,v in residuals.items()},'zeta':zeta,'c':cv,'d':dv,'e':ev,
        'limiting_neutral_fraction':Finf,'f2':f2v,'records':rows,'seconds':time.perf_counter()-tic,
        'limits':['Effective model only, with R large before angular order grows.',
                  'The ell<=8192 leading-root data were already inspected before deriving this correction; larger orders are new checks.',
                  'Bessel evaluations use SciPy double precision; symbolic residuals and numerical asymptotic trends have distinct scope.',
                  'No fitted asymptotic coefficient; no finite-width uniformity or quantum occupation claim.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2));print(json.dumps(rows[-1],indent=2))
print('Saved',out.relative_to(root).as_posix())
