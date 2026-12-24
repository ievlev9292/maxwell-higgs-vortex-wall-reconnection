"""Check a cropped Cartesian seed by integrating the independent radial magnetic profile."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

ROOT=Path(__file__).resolve().parents[2]


def sweep_fraction(r, left, right, height):
    """Angular fraction of a circle inside left<=x-centre<=right, |z|<=height."""
    if r==0:
        return float(left<0<right)
    lower=math.acos(min(1,max(-1,right/r)))
    upper=math.acos(min(1,max(-1,left/r)))
    if r<=height:
        return (upper-lower)/math.pi
    angle=math.asin(height/r)
    return (max(0,min(upper,angle)-lower)+max(0,upper-max(lower,math.pi-angle)))/math.pi


def radial_flux(rmin, rmax, derivative, small_disk, left, right, height, internal):
    changes=[abs(left),abs(right),height,math.hypot(left,height),math.hypot(right,height),*internal]
    changes=sorted({q for q in changes if rmin<q<rmax})
    fn=lambda r:float(derivative(r))*sweep_fraction(r,left,right,height)
    value=error=0.
    boundaries=[rmin,*changes,rmax]
    for start,stop in zip(boundaries,boundaries[1:]):
        fraction=sweep_fraction((start+stop)/2,left,right,height)
        if fraction==0:
            continue
        if stop<=min(-left,right,height) and hasattr(derivative,'integrate'):
            value+=derivative.integrate(start,stop)
        else:
            piece,uncertainty=quad(fn,start,stop,epsabs=5e-15,epsrel=5e-12,limit=200)
            value+=piece;error+=uncertainty
    return value+small_disk*sweep_fraction(rmin,left,right,height),error


def main():
    out=Path(sys.argv[1]).resolve()
    target=out/'seed_window_flux.json'
    if target.exists():raise FileExistsError(target)
    full,err=radial_flux(0,4,lambda r:2*r/16,0,-1,2,.75,[])
    expected=3*1.5/(math.pi*16)
    outside,_=radial_flux(0,4,lambda r:2*r/16,0,5,6,1,[])
    if abs(full-expected)>1e-12 or outside!=0:raise ArithmeticError('Failed known-area tests')
    records=json.loads((ROOT/'data/history.json').read_text())
    result={}
    for rec in records:
        rid=rec['index']
        rec['initial_turns']=rec['time_flux'][0][1]/math.tau
        n=rec['nominal_n']
        if n==0:
            result[rid]={'predicted_turns':0.,'difference_turns':-rec['initial_turns']}
            continue
        profile=ROOT/f'data/radial/n{n}.npz'
        with np.load(profile) as table:
            r=table['r']; derivative=CubicSpline(r,table['ap']); small=float(table['a'][0])
        center, radius=rec['center_x'],rec['radius']
        left,right,_,height=rec['box']
        fraction,err=radial_flux(float(r[0]),float(r[-1]),derivative,small,left-center,right-center,height,
                                 [radius+p for p in (-15,-5,0,5,15)])
        result[rid]=dict(profile=profile.relative_to(ROOT).as_posix(),
            n=n,box=rec['box'],vortex_center_x=center,reference_turns=rec['initial_turns'],
            predicted_turns=n*fraction,quadrature_error_estimate_turns=n*err,
            difference_turns=n*fraction-rec['initial_turns'])
    result=dict(method='Integrate radial B over the fraction of each ring inside the Cartesian box. No Cartesian links or plaquettes enter the calculation.',
                planted_checks=dict(analytic_rectangle_in_constant_disk=expected,measured=full,disjoint_window=outside),
                largest_absolute_difference_turns=max(abs(row['difference_turns']) for row in result.values()),
                histories=result,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Measured boxes',len(result['histories']),'largest difference in quanta',result['largest_absolute_difference_turns'])


if __name__=='__main__':
    main()
