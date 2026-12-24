"""Physical N=2 neutral-scalar radial cavity modes, regular P2 elements."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,datetime as dt,hashlib,json,shutil,sys,time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros,digamma
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--n',type=int,nargs='+',default=[8,32,128,512,2048])
p.add_argument('--ell',type=int,nargs='+',default=[0,1,2]);p.add_argument('--h',type=float,nargs='+',default=[.2,.1,.05])
p.add_argument('--modes',type=int,default=4);p.add_argument('--extra-padding',type=float,default=0.)
p.add_argument('--profile-dir',default=None)
args=p.parse_args();root=Path(__file__).resolve().parents[2]
stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=Path(__file__).resolve().parent/'output'/stamp
out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
gx,gw=leggauss(8);xi=(gx+1)/2;ww=gw/2
N=np.array([2*xi*xi-3*xi+1,4*xi*(1-xi),2*xi*xi-xi]).T
DN=np.array([4*xi-3,4-8*xi,4*xi-1]).T
def assemble(length,h,ell,potential):
    ne=round(length/h);hh=length/ne;nodes=np.linspace(0,length,2*ne+1)
    rr=(np.arange(ne)[:,None]+xi)*hh;V=potential(rr)
    ke=np.einsum('eq,qi,qj->eij',ww[None,:]*rr/hh,DN,DN)
    ke+=np.einsum('eq,qi,qj->eij',ww[None,:]*hh*(rr*V+ell*ell/rr),N,N)
    me=np.einsum('eq,qi,qj->eij',ww[None,:]*rr*hh,N,N)
    ix=2*np.arange(ne)[:,None]+np.arange(3)[None,:]
    rows=np.broadcast_to(ix[:,:,None],ke.shape).ravel();cols=np.broadcast_to(ix[:,None,:],ke.shape).ravel()
    K=coo_matrix((ke.ravel(),(rows,cols)),shape=(len(nodes),len(nodes))).tocsc()
    M=coo_matrix((me.ravel(),(rows,cols)),shape=K.shape).tocsc()
    keep=np.arange(1 if ell else 0,len(nodes)-1)
    return K[keep][:,keep],M[keep][:,keep],nodes,keep,hh
bench=[]
for ell in [0,1,2]:
    exact=jn_zeros(ell,3)**2/25
    for h in [.4,.2,.1]:
        K,M,r,keep,hh=assemble(5,h,ell,lambda rr:np.zeros_like(rr))
        values=np.sort(eigsh(K,k=3,M=M,sigma=0,which='LM',tol=1e-12,return_eigenvectors=False))
        bench.append({'ell':ell,'h':hh,'relative_errors':(values/exact-1).tolist()})
kappa=np.sqrt(2);aeff=-(2*np.euler_gamma+digamma(kappa/2)+digamma(1+kappa/2))/2
records=[]
for nn in args.n:
    path=(root/args.profile_dir if args.profile_dir else root/'data/radial')/f'n{nn}.npz'
    data=np.load(path);fs=CubicSpline(data['r'],data['f']);rend=float(data['r'][-1])
    R=float(np.interp(1/np.sqrt(2),data['f'],data['r']))
    def potential(rr):return 2*np.where(rr>rend,1,fs(rr))**2
    for ell in args.ell:
        zeros=jn_zeros(ell,args.modes)
        for hh in args.h:
            K,M,r,keep,h=assemble(rend+args.extra_padding,hh,ell,potential)
            values,vectors=eigsh(K,k=args.modes,M=M,sigma=0.,which='LM',tol=2e-12)
            order=np.argsort(values);values=values[order];vectors=vectors[:,order]
            residual=np.linalg.norm(K@vectors-M@vectors*values,axis=0)
            omega=np.sqrt(values);allvec=np.zeros((len(r),args.modes));allvec[keep]=vectors
            allvec/=np.sqrt(2*np.pi if ell==0 else np.pi)
            for k in range(args.modes):
                if allvec[np.argmax(abs(allvec[:,k])),k]<0:allvec[:,k]*=-1
            record={'n':nn,'ell':ell,'h':h,'R_half':R,'outer':float(r[-1]),'omega':omega.tolist(),
                'omega_R':(omega*R).tolist(),'bessel_zeros':zeros.tolist(),'inferred_boundary_shift':(zeros/omega-R).tolist(),
                'planar_boundary_shift':float(aeff),'relative_bare_error':(omega*R/zeros-1).tolist(),
                'relative_phase_corrected_error':(omega*(R+aeff)/zeros-1).tolist(),
                'bound_below_Higgs_threshold':(values<2).tolist(),'matrix_residual_norm':residual.tolist(),
                'input_profile':path.relative_to(root).as_posix(),'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            records.append(record)
            np.savez_compressed(out/f'neutral_n{nn}_ell{ell}_h{hh:g}.npz',r=r,modes=allvec,omega=omega,ell=ell,n=nn,
                                R=R,normalization='Full two-dimensional cosine-mode L2 norm one')
            print('n',nn,'ell',ell,'h',hh,'omegaR',np.round(omega[0]*R,9),'inferred shift',np.round(zeros[0]/omega[0]-R,7),flush=True)
    (out/'checkpoint.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
result={'parameters':vars(args),'bessel_checks':bench,'spectra':records,'seconds':time.perf_counter()-tic,
    'limits':['Isolated static sextic vortex; near a Coulomb wall these modes generically become resonances already before contact.',
              'The physical neutral scalar is distinct from the coincident mathematical gauge-ghost operator.',
              'Large-R phase correction is tested against fixed profile-center convention; finite-R, grid and domain errors differ.']}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print('Saved',out.relative_to(root).as_posix(),'seconds',round(time.perf_counter()-tic,2),flush=True)
