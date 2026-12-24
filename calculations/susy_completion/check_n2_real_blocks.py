"""N=2 real component decomposition and paired wall-preserved fermion norms."""
from pathlib import Path
import datetime as dt,hashlib,json,shutil,sys,time
import sympy as s
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).resolve().parents[2];stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(__file__).resolve().parent/'output'/stamp;out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'code_snapshot.py');tic=time.perf_counter()
s1,s2,t1,t2,c,m,g,e=s.symbols('s1 s2 t1 t2 c m g e',real=True)
S=(s1+s.I*s2)/s.sqrt(2);T=(t1+s.I*t2)/s.sqrt(2)
Q=(S+T)/s.sqrt(2);Qt=(s.conjugate(S)-s.conjugate(T))/s.sqrt(2)
meson=s.expand(Q*Qt);mu=s.expand(Q*s.conjugate(Q)-Qt*s.conjugate(Qt))
Whol=m*meson-g*meson**2
WR=s.expand(Whol+s.conjugate(Whol)+e*c*mu)
coords=[s1,s2,t1,t2,c]
Vreal=s.expand(sum(s.diff(WR,q)**2 for q in coords)/2)
Vtarget=s.expand((Q*s.conjugate(Q)+Qt*s.conjugate(Qt))*(m-2*g*meson)*(m-2*g*s.conjugate(meson))
                 +e*e*mu*mu/2+e*e*c*c*(Q*s.conjugate(Q)+Qt*s.conjugate(Qt)))
locus={t1:0,t2:0,c:0};H=s.hessian(WR,coords).subs(locus)
ss=s.Matrix([s1,s2]);J=s.Matrix([[0,-1],[1,0]])
HS=H[:2,:2]
Mplus=s.zeros(3);Mplus[:2,:2]=HS
for a in range(2):Mplus[a,2]=Mplus[2,a]=e*(J*ss)[a]
normal=s.Matrix([[H[2,2],H[2,3],H[2,4]],[H[3,2],H[3,3],H[3,4]],[H[4,2],H[4,3],H[4,4]]])
R=s.Matrix([[0,1,0],[-1,0,0],[0,0,1]])
block=[str(s.simplify(v)) for v in R*normal*R.T+Mplus]
mixed=[str(s.simplify(H[a,b])) for a in [0,1] for b in [2,3,4]]
gauge=s.Matrix([[0,-1,0],[1,0,0],[0,0,0]])
gauge_res=[str(v) for v in R*gauge*R.T-gauge]

sx=s.Matrix([[0,1],[1,0]]);sy=s.Matrix([[0,-s.I],[s.I,0]]);sz=s.diag(1,-1);I=s.eye(2)
W,dtq,dxq,dzq,Px,Pz,B,gg,gv=s.symbols('W dtq dxq dzq Px Pz B gamma gamma_v',real=True)
Am=-W*I+s.I*sz*dtq-sy*dxq+sx*dzq
Ag=-(sx*Px+sy*Pz-s.I*sz*B)/e
expect=lambda A:s.trace(A)*gg/2+s.trace(sx*A)*gv/2-s.trace(sy*A)/2
rho=(W*W+dtq*dtq+dxq*dxq+dzq*dzq)/2+(Px*Px+Pz*Pz+B*B)/(2*e*e)
Sx=-dtq*dxq-B*Pz/e**2;Sz=-dtq*dzq+B*Px/e**2
Txx=(dtq*dtq+dxq*dxq-dzq*dzq-W*W)/2+(-Px*Px+Pz*Pz+B*B)/(2*e*e)
Tzz=(dtq*dtq-dxq*dxq+dzq*dzq-W*W)/2+(Px*Px-Pz*Pz+B*B)/(2*e*e)
Txz=dxq*dzq-Px*Pz/e**2
targets=[2*(gg*rho-gv*Sx+Sz-W*dxq-gv*W*dzq),
         2*(gg*Sx-gv*Txx+Txz+W*dtq-gg*W*dzq),
         2*(gg*Sz-gv*Txz+Tzz+gv*W*dtq+gg*W*dxq)]
currents=[str(s.simplify(expect(Am.conjugate().T*A*Am+Ag.conjugate().T*A*Ag)-target)) for A,target in zip([I,sx,sy],targets)]
eta=s.symbols('eta',real=True);ep=s.Matrix([1,-s.I])/s.sqrt(2)
boost=(s.cosh(eta/2)*I+s.sinh(eta/2)*sx)*ep
wall=[str(s.simplify(s.expand_trig(v).rewrite(s.exp))) for v in (-I-s.cosh(eta)*sy-s.I*s.sinh(eta)*sz)*boost]
result={'real_superpotential':str(s.factor(WR)),'full_scalar_potential_residual':str(s.simplify(Vreal-Vtarget)),
        'embedded_fermion_mixed_blocks':mixed,'normal_mass_rotated_plus_tangent_mass':block,
        'normal_constant_rotation_preserves_gauge_generator':gauge_res,
        'opposite_sector_norm_and_current_residuals':currents,'boosted_wall_annihilation':wall,
        'seconds':time.perf_counter()-tic,'scope':'Full arbitrary embedded complex S background, canonical N=2 component action; classical fermions.'}
(out/'measurements.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

print(json.dumps(result,indent=2),flush=True)
print('Saved',out.relative_to(root).as_posix(),flush=True)
