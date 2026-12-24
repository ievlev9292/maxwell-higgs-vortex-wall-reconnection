"""Radial or angular vortex ODE spectra when fine P2 matrices lose precision.

The radial default is retained. --angular-k >= 1 selects the four-channel
background-gauge Hessian. Controls test the propagator and disk modes.
The reported errors are numerical diagnostics.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
import scipy
import psutil
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm,svdvals
from scipy.optimize import brentq
from scipy.special import jv,jvp,kve,jn_zeros
from threadpoolctl import threadpool_limits
threadpool_limits(1);sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--profile',required=True);p.add_argument('--n',type=int,required=True)
p.add_argument('--tol',nargs='+',type=float,default=[2e-11,2e-12]);p.add_argument('--depth',nargs='+',type=float,default=[18.])
p.add_argument('--modes',type=int,default=3);p.add_argument('--match-shift',type=float,default=0.)
p.add_argument('--outer-padding',type=float,default=0.)
p.add_argument('--angular-k',type=int,default=0)
p.add_argument('--max-seconds',type=float,default=600.)
p.add_argument('--controls-only',action='store_true')

args=p.parse_args()
if args.angular_k<0 or args.outer_padding<0:raise ValueError('Negative angular index or exterior padding')
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent/'output'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
available=psutil.virtual_memory().available
print(json.dumps({'output':str(out.relative_to(root)),'available_memory_bytes':available,'threads':1}),flush=True)
def qr(A):
    q,r=np.linalg.qr(A);s=np.sign(np.diag(r));s[s==0]=1
    return q*s[None,:]
def propagate(q,start,stop,generator,tol):
    shape=q.shape
    positions=np.linspace(start,stop,max(2,int(np.ceil(abs(stop-start)/1.5))+1))
    for lo,hi in zip(positions[:-1],positions[1:]):
        if time.perf_counter()-tic>args.max_seconds:raise TimeoutError('Declared runtime budget exceeded')
        sol=solve_ivp(lambda r,y:(generator(r)@y.reshape(shape)).ravel(),(lo,hi),q.ravel(),
                      method='DOP853',rtol=tol,atol=tol/10,max_step=.15)
        if not sol.success:raise RuntimeError(sol.message)
        q=qr(sol.y[:,-1].reshape(shape))
    return q
bench=[]
for tol in args.tol:
    count=4 if args.angular_k else 2
    mat=np.diag(np.linspace(1.,2.,count))+.1*np.ones((count,count))
    A=np.block([[np.zeros((count,count)),np.eye(count)],[mat,-.1*np.eye(count)]])
    seed=qr(np.vstack([np.eye(count),.2*np.ones((count,count))-.5*np.eye(count)]))
    actual=propagate(seed,0.,3.,lambda r:A,tol);exact=qr(expm(3*A)@seed)
    error=float(np.linalg.norm(actual@actual.T-exact@exact.T))
    changed=A.copy();changed[count,0]*=1.02
    altered=propagate(seed,0.,3.,lambda r:changed,tol)
    wrong=float(np.linalg.norm(altered@altered.T-exact@exact.T))
    control={'tol':tol,'constant_matrix_projector_error':error,
             'mutated_matrix_projector_error':wrong,'threshold':1e-9}
    bench.append(control)
    if not error<1e-9 or not wrong>1e-9:raise AssertionError(control)
disk=[]
if args.angular_k or args.controls_only:
    orders=np.array([1,2,3,4]);count=4;length=5.;start=.4;meet=2.3
    for ell in [1,3]:
        target=float(jn_zeros(ell,1)[0])
        def disk_root(scale):
            def determinant(x):
                w=x/length;z=w*start
                left=qr(np.vstack([np.diag(jv(orders,z)),np.diag(w*jvp(orders,z))]))
                right=np.vstack([np.zeros((count,count)),np.eye(count)])
                def gen(r):
                    return np.block([[np.zeros((count,count)),np.eye(count)],
                         [np.diag(orders**2/r**2-scale*w*w),-np.eye(count)/r]])
                L=propagate(left,start,meet,gen,min(args.tol))
                D=propagate(right,length,meet,gen,min(args.tol))
                return float(np.linalg.det(np.column_stack([L,D])))
            return brentq(determinant,target-.1,target+.1,xtol=2e-12)
        value=disk_root(1.);mutated=disk_root(1.01)
        row={'order':ell,'expected':target,'actual':value,'error':abs(value-target),
             'mutated_actual':mutated,'mutated_error':abs(mutated-target),'threshold':1e-8}
        disk.append(row)
        if not row['error']<1e-8 or not row['mutated_error']>1e-8:raise AssertionError(row)
(out/'controls.json').write_text(json.dumps({'propagator':bench,'disk':disk},indent=2),encoding='utf-8')
print(json.dumps({'propagator_controls':bench,'disk_controls':disk,'control_seconds':time.perf_counter()-tic}),flush=True)
if args.controls_only:
    print('Controls passed; no background loaded.',flush=True)
    sys.exit(0)

path=root/args.profile;data=np.load(path);n=args.n;e=float(data['e']) if 'e' in data else 1.
if 'n' in data and int(data['n'])!=n:raise ValueError('Profile winding does not match --n')
if 'eta' in data and float(data['eta'])!=0:raise ValueError('Sextic operator only')
for key in ('m','g'):
    if key in data and float(data[key])!=1.:raise ValueError('This operator requires m=g=1')
if n<=0 or e<=0:raise ValueError('Positive winding and gauge coupling required')
f0=CubicSpline(data['r'],data['f']);a0=CubicSpline(data['r'],data['a'])
fp0=CubicSpline(data['r'],data['fp']);end=float(data['r'][-1])
Qbag=(4*n*n/e**2)**(1/3);R=brentq(lambda r:float(f0(r)-1/np.sqrt(2)),Qbag-5,Qbag+5)
match=R+args.match_shift;outer=end+args.outer_padding
k=args.angular_k;nf=4 if k else 2
U=np.array([[1,1,0,0],[1,-1,0,0],[0,0,1,1],[0,0,1,-1]])/np.sqrt(2)
def generator(r,x):
    f=float(f0(r)) if r<=end else 1.;a=float(a0(r)) if r<=end else 1.
    P=n*(1-a)/r;lam=(x/Qbag)**2
    V=np.array([[P*P+1-12*f*f+15*f**4,-2*np.sqrt(2)*e*P*f],
                [-2*np.sqrt(2)*e*P*f,1/(r*r)+2*e*e*f*f]])
    if k:
        fp=float(fp0(r)) if r<=end else 0.
        V=np.diag([k*k/r**2+P*P+1-12*f*f+15*f**4,
                   k*k/r**2+P*P+1-4*f*f+3*f**4+2*e*e*f*f,
                   (k*k+1)/r**2+2*e*e*f*f,(k*k+1)/r**2+2*e*e*f*f])
        V[0,1]=V[1,0]=2*k*P/r
        V[0,3]=V[3,0]=-2*np.sqrt(2)*e*P*f
        V[1,2]=V[2,1]=2*np.sqrt(2)*e*fp
        V[2,3]=V[3,2]=-2*k/r**2
    return np.block([[np.zeros((nf,nf)),np.eye(nf)],[V-lam*np.eye(nf),-np.eye(nf)/r]])
def initial_left(r,x):
    w=x/Qbag;P=n*(1-float(a0(r)))/r;rate=np.sqrt(1+P*P-w*w)-.5/r
    if k:
        q=np.zeros((8,4))
        for j,sign in enumerate([1,-1]):
            q[:4,j]=U[:,j]
            q[4:,j]=U[:,j]*(np.sqrt(1+(P+sign*k/r)**2-w*w)-.5/r)
        for j,ell in [(2,abs(k-1)),(3,k+1)]:
            q[:4,j]=U[:,j]*jv(ell,w*r)
            q[4:,j]=U[:,j]*w*jvp(ell,w*r)
        return qr(q)
    z=w*r;q=np.zeros((4,2));q[0,0]=1.;q[2,0]=rate
    q[1,1]=jv(1,z);q[3,1]=w*jvp(1,z)
    return qr(q)
def initial_right(r,x):
    w=x/Qbag;q=np.zeros((4,2))
    if k:
        q=np.zeros((8,4))
        directions=np.column_stack([np.eye(4)[:,0],np.eye(4)[:,1],U[:,2],U[:,3]])
        for j,(mass,ell) in enumerate([(2.,k),(np.sqrt(2)*e,k),
                                    (np.sqrt(2)*e,abs(k-1)),(np.sqrt(2)*e,k+1)]):
            rate=np.sqrt(mass*mass-w*w);z=rate*r
            q[:4,j]=directions[:,j]
            q[4:,j]=directions[:,j]*(-.5*rate*(kve(ell-1,z)+kve(ell+1,z))/kve(ell,z))
        return qr(q)
    for j,(mass,ell) in enumerate([(2.,0),(np.sqrt(2)*e,1)]):
        rate=np.sqrt(mass*mass-w*w);z=rate*r
        q[j,j]=1.;q[j+2,j]=-.5*rate*(kve(ell-1,z)+kve(ell+1,z))/kve(ell,z)
    return qr(q)
def sharp(x):return (k*k-1-x*x)*jvp(k,x)-2*x*jv(k,x)

def local_gauss(x,L,D):
    if not k:return None
    W=np.column_stack([L,D]);_,singular,vh=np.linalg.svd(W)
    c=vh[-1];y=(L@c[:nf]-D@c[nf:])/2
    rr=np.linspace(match-3.,match+3.,121);values=[]
    for bounds,points in [((match,rr[0]),rr[rr<=match][::-1]),
                          ((match,rr[-1]),rr[rr>match])]:
        sol=solve_ivp(lambda r,z:generator(r,x)@z,bounds,y,method='DOP853',
                      t_eval=points,rtol=min(args.tol),atol=min(args.tol)/10,max_step=.1)
        if not sol.success:raise RuntimeError(sol.message)
        values.extend(zip(sol.t,sol.y.T))
    values.sort(key=lambda pair:pair[0]);rr=np.array([v[0] for v in values]);yy=np.array([v[1] for v in values])
    ff=np.where(rr<=end,f0(np.minimum(rr,end)),1.)
    cons=yy[:,6]+yy[:,2]/rr-k*yy[:,3]/rr-np.sqrt(2)*e*ff*yy[:,1]
    norm=np.trapezoid(rr*np.sum(yy[:,:4]**2,axis=1),rr)
    ratio=float(np.trapezoid(rr*cons**2,rr)/((x/Qbag)**2*norm))
    return {'wall_window':[float(rr[0]),float(rr[-1])],
            'wall_window_gauss_ratio':ratio,'smallest_matching_singular_value':float(singular[-1]),
            'scope':'Local wall-window diagnostic only, not the full radial Gauss norm.'}
grid=np.linspace(.01,30,12000);vals=sharp(grid);roots=[]
for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
    if fa*fb<0:roots.append(brentq(sharp,a,b))
    if len(roots)>=args.modes:break
rows=[]
for depth in args.depth:
    start=R-depth
    if not 0<start<match<outer:raise ValueError('Invalid core/outer matching interval')
    for tol in args.tol:
        cache={}
        def determinant(x):
            if x not in cache:
                A=lambda r:generator(r,x)
                L=propagate(initial_left(start,x),start,match,A,tol)
                D=propagate(initial_right(outer,x),outer,match,A,tol)
                W=np.column_stack([L,D]);cache[x]=(float(np.linalg.det(W)),float(svdvals(W)[-1]),L,D)
            return cache[x][0]
        modes=[]
        for x0 in roots:
            lo=x0-.15;hi=x0+.15
            if determinant(lo)*determinant(hi)>=0:raise ValueError(f'No bracket for root near{x0}')
            x=brentq(determinant,lo,hi,xtol=2e-11,rtol=3e-13)
            modes.append({'omega_R_bag':x,'sharp_root':x0,'R_times_shift':Qbag*(x-x0),
                          'matching_singular_value':cache[x][1],
                          'gauss':local_gauss(x,cache[x][2],cache[x][3])})
        row={'n':n,'e':e,'angular_k':k,'R_bag':Qbag,'R_half':R,'depth':depth,'tol':tol,'match':match,'outer':outer,
             'modes':modes,'evaluations':len(cache)}
        rows.append(row);(out/'checkpoint.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
result={'parameters':vars(args),'propagator_controls':bench,'disk_controls':disk,'spectra':rows,'seconds':time.perf_counter()-tic,
        'environment':{'python':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'threads':1,
                       'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None)},
        'limits':['The charged deep-core direction uses a local growing asymptote; depth changes test its exponentially suppressed omitted direction.',
                  'Neutral-vector core directions use exact regular Coulomb-region Bessel solutions; omitted wall tails require depth controls.',
                  'Exterior directions use exact massive Bessel K asymptotes; padding and matching-shift controls remain distinct.',
                  'Angular Gauss diagnostics cover a finite wall window, not the whole norm.',
                  'This independently discretizes the same continuum Hessian and uses the same retained background profiles; those inputs are shared.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
record=json.loads((out/'execution.json').read_text(encoding='utf-8'))
record.update(profile=str(path.relative_to(root)),profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              finished_local=dt.datetime.now().astimezone().isoformat(),seconds=result['seconds'])

print('Saved',out.relative_to(root).as_posix(),'seconds',round(time.perf_counter()-tic,2))
