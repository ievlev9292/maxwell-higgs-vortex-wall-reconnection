"""Independent zero-mode quadrature for the first large-radius scalar profile.

Also compares the published hypergeometric center-shift integral with the
digamma form derived from zero-energy scattering, without fitting a radius.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys
import numpy as np
from scipy.integrate import solve_ivp,simpson,cumulative_simpson,quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit,digamma,hyp2f1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent/'output'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py')
kappa=np.sqrt(2.);aeff=-(2*np.euler_gamma+digamma(kappa/2)+digamma(1+kappa/2))/2
sol=solve_ivp(lambda xi,q:[q[1],2*expit(-2*xi)*q[0]],(-28,55),[1.,kappa],
              method='DOP853',rtol=2e-13,atol=2e-14,dense_output=True,max_step=.04)
slope=sol.y[1,-1]
def ff(s):return np.sqrt(expit(2*s))
def fp(s):return ff(s)*expit(-2*s)
def pp(s):return sol.sol(-np.asarray(s))[0]/slope
checks=[];fields=[]
for h in [.004,.002,.001]:
    s=np.linspace(-24,16,round(40/h)+1);f=ff(s);fprime=fp(s);p=pp(s)
    source=-fprime+p*p*f;integrand=fprime*source
    left=cumulative_simpson(integrand,x=s,initial=0)
    right=-cumulative_simpson(integrand[::-1],x=-s[::-1],initial=0)[::-1]
    numerator=np.where(s<=0,left,right);vp=numerator/(fprime*fprime)
    v=np.zeros_like(s);lower=s<=0;upper=s>=0
    v[lower]=-cumulative_simpson(vp[lower][::-1],x=-s[lower][::-1],initial=0)[::-1]
    v[upper]=cumulative_simpson(vp[upper],x=s[upper],initial=0)
    f1=fprime*v;fields.append((s,f1))
    keep=abs(s)<=8
    deriv=CubicSpline(s,f1)
    residual=deriv(s[keep],2)-(1-12*f[keep]**2+15*f[keep]**4)*f1[keep]-source[keep]
    checks.append({'h':h,'translation_solvability':float(simpson(integrand,x=s)),
                   'source_ODE_residual_max_abs_s_le_8':float(max(abs(residual))),
                   'integral_fprime_squared':float(simpson(fprime*fprime,x=s)),
                   'integral_p_squared_f_fprime':float(simpson(p*p*f*fprime,x=s)),
                   'f1_at_zero':float(np.interp(0,s,f1))})
test=np.linspace(-8,8,1601);f1s=CubicSpline(s,f1);comparisons=[];fig,axes=plt.subplots(1,2,figsize=(11,4.4))
axes[0].plot(test,f1s(test),'k--',lw=2,label='independent first correction')
for n in [512,2048,8192,32768]:
    path=root/'data/radial'/f'n{n}.npz';bg=np.load(path)
    fn=CubicSpline(bg['r'],bg['f']);Rbag=(4*n*n)**(1/3)
    R=brentq(lambda r:float(fn(r)-1/np.sqrt(2)),Rbag-2,Rbag+2,xtol=1e-12)
    delta=R*(fn(R+test)-ff(test));difference=delta-f1s(test)
    comparisons.append({'n':n,'R':R,'R_minus_Rbag':R-Rbag,'predicted_shift':-aeff,
                        'scaled_shift_remainder':R*(R-Rbag+aeff),
                        'max_first_correction_error':float(max(abs(difference))),
                        'R_times_max_first_correction_error':float(R*max(abs(difference))),
                        'rms_first_correction_error':float(np.sqrt(np.mean(difference*difference))),
                        'profile_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    axes[0].plot(test,delta,label=f'n={n}');axes[1].plot(test,R*difference,label=f'n={n}')
axes[0].set(xlabel='s = r - R',ylabel='R [f_n(R+s)-f(s)]',title='First scalar correction without a fitted shift')
axes[1].set(xlabel='s = r - R',ylabel='R times first-correction error',title='Next-order remainder check')
for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'first_scalar_correction.png',dpi=180);plt.close(fig)
shifts=[]
for beta in [.1,.2,.5,1.,2.,4.,10.,40.,100.]:
    a=1/np.sqrt(beta)
    def integrand(z):
        if z==0:return (2-beta)/beta * -1
        # Euler transform avoids the known power divergence at z=1.
        hyper=hyp2f1(-a,1-a,1,z)
        ratio=(1-z)**(2*a-1)/(hyper*hyper)
        return (1-ratio)/z
    low,errlow=quad(integrand,0,.5,epsabs=3e-11,epsrel=3e-11,limit=300)
    # Handle the known integrable endpoint power explicitly, rather than
    # repeatedly subdividing a singular integrand in ordinary quadrature.
    tail,errtail=quad(lambda z:1/(z*hyp2f1(-a,1-a,1,z)**2),.5,1,
                      weight='alg',wvar=(0,2*a-1),epsabs=3e-11,epsrel=3e-11,limit=300)
    value=low+np.log(2)-tail;error=errlow+errtail
    expected=2*np.euler_gamma+digamma(a)+digamma(1+a)
    shifts.append({'beta':beta,'published_integral_scaled':value,'digamma_scaled':float(expected),
                   'absolute_difference':float(abs(value-expected)),
                   'estimated_quadrature_error':error,'y0':value/np.sqrt(2*beta)})
np.savez_compressed(out/'first_correction.npz',s=s,f=ff(s),p=pp(s),f1=f1,aeff=aeff)
result={'profile_checks':checks,'large_radius_comparisons':comparisons,'published_shift_integral':shifts,
        'limits':['Formal fixed-s expansion, not a uniform approximation to the whole disk.',
                  'Background half-height radii are measured from retained radial solutions.',
                  'The center shift itself is known; only its digamma rewriting is tested here.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps(result,indent=2));print('Saved',out.relative_to(root).as_posix())
