from pathlib import Path
import numpy as np
import json,hashlib
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def extract(wide, opening, profiles, scan, data, pinch=None):
    """Reduce the large numerical states to the plotted crops, traces and time series."""
    data.mkdir(exist_ok=False, parents=True)
    raw = {}
    def record(p):
        raw[p.parent.name+'/'+p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    def dump(name,obj):
        (data/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    frames = read(profiles)['runs'][wide.name]
    for t in (4,6,14,28):
        row, = [r for r in frames if r['t']==t]
        trace, = [m['smooth'] for m in row['measurements'] if m['threshold']==.5 and m['width']==54]
        path=wide/row['file']
        record(path)
        with np.load(path) as d:
            h=float(d['h'])
            assert float(d['t'])==t and np.isclose(h,.2)
            x,z=d['x'],d['z']
            i,k=[int(np.argmin(abs(x-v))) for v in (-6,30)]
            j,l=[int(np.argmin(abs(z-v))) for v in (-20,20)]
            np.savez_compressed(data/f'frame_{t}.npz', x=x[i:k+1],z=z[j:l+1],h=h,
                phi=d['phi'][j:l+1,i:k+1],ax=d['ax'][j:l+1,i:k],az=d['az'][j:l,i:k+1],
                trace_z=trace['z'],tangent=trace['tangent_turns_per_length'])
    for t in (0,2.5,5,7.5):
        path=opening/('initial_state.npz' if t==0 else f'state_t{t:08.3f}.npz')
        record(path)
        with np.load(path) as d:
            j=np.argmin(abs(d['z']))
            np.savez_compressed(data/f'axis_{t:g}.npz',x=d['x'],q=abs(d['phi'][j])**2)
    diag=read(opening/'measurements.json')['diagnostics']
    dump('opening.json',[{'t':r['t'],'central_normal_barrier_maximum_squared':r['central_normal_barrier_maximum_squared']} for r in diag])
    diag=read(wide/'measurements.json')['diagnostics']
    dump('wide.json',[dict(t=r['t'],global_flux=r['global_flux'],core_rectangle={'flux':r['core_rectangle']['flux']},magnetic=r['energy']['magnetic']) for r in diag])
    samples,=read(scan)['scans'].values()
    dump('scan.json',[dict(time=r['time'],max_signed_window_flux=r['max_signed_window_flux']) for r in samples])
    dump('states.json',raw)
    if pinch is not None:
        runs=read(pinch)['runs']
        events=[]
        for key in ('coarse','fine','event'):
            row=runs[key]
            loop=row['pre_contact_loop']
            events.append(dict(case=key, dx=row['h'], before=row['closed_before'],
                               after=row['closed_after'], winding=loop['winding'],
                               flux=loop['flux_turns'], observed=row['jump']['all_interface_turns']))
        dump('pinch.json',events)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=extract.__doc__)
    for key in ('wide','opening','profiles','scan','destination'):
        p.add_argument(key,type=Path)
    p.add_argument('--pinch', type=Path, help='One-step results from the coarse, fine and event replays')
    args=p.parse_args()
    extract(args.wide,args.opening,args.profiles,args.scan,args.destination,args.pinch)
