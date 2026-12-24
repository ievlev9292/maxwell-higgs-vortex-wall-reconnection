"""Central contact-event sampling audit.

Reads completed trajectories only. Manufactured event controls run before data.
No fit of the previously predicted coefficient is performed.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def event(times, values, threshold):
    times, values = np.asarray(times), np.asarray(values)
    if (times.ndim != 1 or values.shape != times.shape or len(times) < 2
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(values))
            or not np.all(np.diff(times) > 0)):
        raise ValueError('Event arrays must be finite, aligned and time ordered')
    indices = np.flatnonzero((values[:-1] >= threshold) & (values[1:] < threshold))
    if not len(indices):
        return None
    k = indices[0]
    return float(times[k]+(times[k+1]-times[k])*(values[k]-threshold)/(values[k]-values[k+1]))


def controls():
    times = np.arange(0, 4.01, .2)
    values = 1-.2*times
    exact = event(times, values, .5)
    shifted = event(times+.05, values, .5)
    bad = values.copy(); bad[3] = np.nan
    try:
        event(times, bad, .5)
        nan_rejected = False
    except ValueError:
        nan_rejected = True
    result = dict(linear_time=exact, expected=2.5, shifted_time=shifted,
                  original_answer_rejects_shift=abs(shifted-2.5) > .04,
                  no_crossing_returns_none=event(times, values, .1) is None,
                  nan_rejected=nan_rejected,
                  first_of_multiple_crossings=event(np.arange(5.), np.array([1., 0., 1., 0., 1.]), .5))
    result['passed'] = bool(abs(exact-2.5) < 1e-12 and result['original_answer_rejects_shift']
                            and result['no_crossing_returns_none'] and nan_rejected
                            and result['first_of_multiple_crossings'] == .5)
    return result


def signature(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def stride_for(times, interval):
    step = float(np.median(np.diff(times)))
    if np.max(abs(np.diff(times)-step)) > 1e-9:
        raise ValueError('Expected uniformly sampled trajectory')
    stride = round(interval/step)
    if stride < 1 or abs(stride*step-interval) > 1e-9:
        raise ValueError('Requested coarse interval must be an integer multiple')
    return stride


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contact', nargs='+', required=True)
    parser.add_argument('--planar', nargs='+', required=True)
    parser.add_argument('--old-contact', nargs='*', default=[])
    parser.add_argument('--expected-n', type=int, choices=[2048, 8192], default=2048)
    parser.add_argument('--coarse-interval', type=float, default=.025)
    args = parser.parse_args()
    checked = controls()
    if not checked['passed']:
        raise RuntimeError('Synthetic event controls failed')
    planar = []
    sources = []
    for name in args.planar:
        folder = ROOT/name
        metadata = json.loads((folder/'measurements.json').read_text())
        sources.append(signature(folder/'measurements.json'))
        for run in metadata['runs']:
            path = folder/f"planar_h{run['h']:g}.npz"
            sources.append(signature(path))
            data = np.load(path)
            for k, gap in enumerate(run['gaps']):
                planar.append(dict(h=run['h'], dt=run['dt'], gap=gap,
                                   parameters=metadata['parameters'], source=str(path.relative_to(ROOT)),
                                   times=data['times'], values=data['barrier_maximum_squared'][:, k]))
    old = []
    for name in args.old_contact:
        path = ROOT/name/'measurements.json'
        metadata = json.loads(path.read_text())
        sources.append(signature(path))
        old.append(dict(h=metadata['parameters']['h'], dt=metadata['resolved']['dt'], parameters=metadata['parameters'], source=str(path.relative_to(ROOT)),
                        times=np.array([x['t'] for x in metadata['diagnostics']]),
                        values=np.array([x['central_normal_barrier_maximum_squared'] for x in metadata['diagnostics']])))
    results = []
    for name in args.contact:
        folder = ROOT/name
        info = json.loads((folder/'measurements.json').read_text())
        if info['status'] != 'completed':
            raise ValueError('Cannot assess incomplete trajectory')
        params, resolved = info['parameters'], info['resolved']
        if (params['case'] != 'contact' or params['n'] != args.expected_n or abs(params['gap']-4.) > 1e-12
                or abs(params['speed']-.3) > 1e-12):
            raise ValueError('This bounded comparison requires the declared winding, gap=4, speed=.3 contact data')
        candidates = [p for p in planar if abs(p['h']-params['h']) < 1e-12
                      and abs(p['dt']-resolved['dt']) < 1e-12 and abs(p['gap']-params['gap']) < 1e-12
                      and p['parameters']['space_order'] == 2 and p['parameters']['initialization'] == 'product'
                      and abs(p['parameters']['speed']-params['speed']) < 1e-12
                      and abs(p['parameters']['xmin']-params['xmin']) < 1e-12
                      and abs(p['parameters']['xmax']-params['xmax']) < 1e-12]
        if len(candidates) != 1:
            raise ValueError(f'Need one matching planar discretization, found {len(candidates)}')
        reference = candidates[0]
        sources.extend([signature(folder/'measurements.json'), signature(folder/'barrier_tracks.npz')])
        data = np.load(folder/'barrier_tracks.npz')
        center = int(np.argmin(abs(data['z'])))
        if abs(data['z'][center]) > 1e-10:
            raise ValueError('No central transverse grid point')
        times, values = data['times'], data['barrier_maximum_squared'][:, center]
        stored = np.array([r['central_normal_barrier_maximum_squared'] for r in info['diagnostics']])
        mismatch = float(np.max(abs(values-stored)))
        if mismatch > 1e-12:
            raise ValueError('Central diagnostic differs from saved barrier track')
        pt, pv = reference['times'], reference['values']
        if len(pt) != len(times) or np.max(abs(pt-times)) > 1e-10:
            raise ValueError('Matched planar and contact time samples differ')
        stride = stride_for(times, args.coarse_interval)
        radius = resolved['radius_half_scalar']
        thresholds = []
        for q in (.25, .5, .75):
            tc, tp = event(times, values, q), event(pt, pv, q)
            if tc is None or tp is None:
                raise ValueError('Requested physical crossing absent')
            coefficient = radius*(tc-tp)
            phases = []
            for offset in range(stride):
                sc = slice(offset, None, stride)
                cc, pp = event(times[sc], values[sc], q), event(pt[sc], pv[sc], q)
                if cc is None or pp is None:
                    raise ValueError(f'Coarse phase {offset} lacks the requested crossing q={q}')
                phases.append(dict(offset=offset, first_time=float(times[offset]), contact_time=cc, planar_time=pp,
                                   contact_shift=cc-tc, planar_shift=pp-tp,
                                   coefficient=radius*(cc-pp), coefficient_shift=radius*((cc-pp)-(tc-tp))))
            old_events = [dict(source=x['source'], contact_time=event(x['times'], x['values'], q),
                               domain_zhalf=x['parameters']['zhalf']) for x in old if abs(x['h']-params['h']) < 1e-12
                          and x['parameters']['n'] == params['n'] and abs(x['dt']-resolved['dt']) < 1e-12
                          and x['parameters']['case'] == 'contact'
                          and abs(x['parameters']['gap']-params['gap']) < 1e-12
                          and abs(x['parameters']['speed']-params['speed']) < 1e-12]
            thresholds.append(dict(q=q, contact_time=tc, planar_time=tp, coefficient=coefficient,
                                   preexisting_qhalf_prediction=4.238715539689534 if q == .5 else None,
                                   coefficient_minus_prediction=coefficient-4.238715539689534 if q == .5 else None,
                                   decimation_phases=phases, old_events=old_events,
                                   max_absolute_sampling_coefficient_shift=max(abs(x['coefficient_shift']) for x in phases),
                                   qhalf_sampling_target_passed=bool(max(abs(x['coefficient_shift']) for x in phases) < 1e-3) if q == .5 else None))
        results.append(dict(contact_source=name, planar_source=reference['source'], n=params['n'], h=params['h'], dt=resolved['dt'],
                            radius=radius, central_diagnostic_mismatch=mismatch, coarse_stride=stride, thresholds=thresholds))
    out = Path(__file__).resolve().parent/'output'/(dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_event_sampling')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out/'code_snapshot.py')
    result = dict(controls=checked, sources=sources, results=results,
                  python=sys.executable, argv=sys.argv,
                  limits=[f'Fixed n={args.expected_n}, speed=.3, gap=4 product preparation and central early-time thresholds.',
                          'Decimation isolates diagnostic interpolation, not integration or continuum error.',
                          'Matched grid/time-step subtraction does not remove every common systematic error.'])
    (out/'measurements.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(output=str(out.relative_to(ROOT)), controls=checked,
                         qhalf=[dict(h=r['h'], dt=r['dt'], **next(x for x in r['thresholds'] if x['q']==.5)) for r in results])))


if __name__ == '__main__':
    main()
