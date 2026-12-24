"""Find detached low-modulus cores and translated flux concentrations in saved fields."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label


def detached_cores(phi, ax, az, h, threshold):
    low = abs(phi) ** 2 < threshold
    cells = low[:-1, :-1] | low[1:, :-1] | low[:-1, 1:] | low[1:, 1:]
    labels, count = label(cells)
    edge = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    phase_x = np.angle(phi[:, :-1].conj() * np.exp(-1j*h*ax) * phi[:, 1:])
    phase_z = np.angle(phi[:-1].conj() * np.exp(-1j*h*az) * phi[1:])
    dx = phase_x + h*ax
    dz = phase_z + h*az
    circulation = dx[:-1] + dz[:, 1:] - dx[1:] - dz[:, :-1]
    totals = np.bincount(labels.ravel(), weights=circulation.ravel(), minlength=count+1)
    cores = []
    for index, region in enumerate(find_objects(labels), 1):
        if index in edge:
            continue
        winding = totals[index] / (2*np.pi)
        if abs(winding-round(winding)) > 1e-6:
            raise ValueError(f"Noninteger contour winding {winding}")
        j, i = region
        mask = labels[j,i] == index
        rim_x = np.diff(np.pad(mask,((1,1),(0,0))),axis=0)
        rim_z = np.diff(np.pad(mask,((0,0),(1,1))),axis=1)
        collar_phase = max(abs(phase_x[j.start:j.stop+1,i][rim_x]).max(),
                           abs(phase_z[j,i.start:i.stop+1][rim_z]).max())
        cores.append(dict(winding=round(winding), bounds=[i.start,i.stop,j.start,j.stop],
                          maximum_covariant_phase=float(collar_phase)))
    return cores


def rolling_sum(values, rows, cols):
    prefix = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1,0),(1,0)))
    return prefix[rows:, cols:] - prefix[:-rows, cols:] - prefix[rows:, :-cols] + prefix[:-rows, :-cols]


def controls():
    z, x = np.mgrid[-10:11,-10:11]
    w = (x-3.23)+1j*(z+1.21)
    dip = np.tanh(abs(w))
    vortex = dip * np.exp(1j*np.angle(w))
    gauge = 1.4*x-.83*z+.007*x*z
    ax = np.diff(gauge, axis=1)
    az = np.diff(gauge, axis=0)
    def winding(field):
        cores = detached_cores(field*np.exp(1j*gauge), ax, az, 1., .5)
        return [entry['winding'] for entry in cores]
    assert winding(vortex) == [1] and winding(vortex.conj()) == [-1]
    assert winding(dip) == [0]
    vortex[9, :14] = 0
    assert winding(vortex) == []
    array = x+z
    sums = rolling_sum(array,3,4)
    assert all(sums[j,i] == array[j:j+3,i:i+4].sum() for j,i in np.ndindex(sums.shape))


def scan(path):
    measurements = json.loads((path/'measurements.json').read_text())
    i0,i1,j0,j1 = measurements['resolved']['core_rectangle_indices']
    result = []
    for file in [path/'initial_state.npz', *sorted(path.glob('state_t*.npz'))]:
        with np.load(file) as data:
            h,t = float(data['h']), float(data['t'])
            phi,ax,az = data['phi'],data['ax'],data['az']
            x,z = data['x'],data['z']
        flux = h*(np.diff(az,axis=1)-np.diff(ax,axis=0))
        windows = rolling_sum(flux,j1-j0,i1-i0)
        j,i = map(int,np.unravel_index(windows.argmax(), windows.shape))
        cx,cz = (x >= -10-1e-8) & (x <= 26+1e-8),(abs(z) <= 15+1e-8)
        crop = abs(phi[np.ix_(cz,cx)])**2
        ci = abs(x[cx]-measurements['resolved']['center_x']).argmin()
        cj = abs(z[cz]).argmin()
        connected = {}
        for q in (.25,.5,.75):
            ids,_ = label(crop < q)
            core = ids[cj,ci]
            connected[str(q)] = bool(core and (ids[:,0] == core).any())
        result.append(dict(file=file.name,time=t,thresholds={
            str(q):detached_cores(phi, ax, az, h, q) for q in (.25,.5,.75)},
            connected_in_interior_crop=connected,
            max_signed_window_flux=float(windows[j,i]), min_signed_window_flux=float(windows.min()),
            maximizing_window=[x[i],x[i+i1-i0],z[j],z[j+j1-j0]],
            max_unsigned_window_flux=float(rolling_sum(abs(flux),j1-j0,i1-i0).max()),
            initial_core_flux=float(flux[j0:j1,i0:i1].sum()),
            cauchy_bound=float(np.sqrt((flux**2).sum()*(i1-i0)*(j1-j0)))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    controls()
    evidence = dict(controls='translated gauged plus/minus winding, unwound dip, open channel, exhaustive window sums',
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scans={str(path):scan(path) for path in args.runs})
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
