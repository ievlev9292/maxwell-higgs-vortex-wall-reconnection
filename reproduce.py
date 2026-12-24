"""Check the compact archive, render figures and recalculate both tables."""
import argparse, csv, hashlib, json, math, os, subprocess, shutil, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PLOTS = ('phase_isolated','phase_separated','local_opening','collision_matched','flux_history','fermion_edge')

def rows(name, source=BASE/'data'):
    return json.loads((source/name).read_text(encoding='utf8'))

def tables(out, source):
    with (out/'jump.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dx','last_detached','first_joined','flux_turns','predicted','measured'])
        for r in rows('pinch.json', source):
            prediction = r['winding']-r['flux']
            writer.writerow([r['dx'],r['before'],r['after'],r['flux'],prediction,r['observed']])
    groups, drift, samples = {},0,0
    for r in rows('history.json'):
        flux = [v for _,v in r['time_flux']]
        groups.setdefault(r['nominal_n'],[]).append(flux[0]/math.tau)
        drift = max(drift,max(abs(v-flux[0]) for v in flux)/math.tau)
        samples += len(flux)
    with (out/'box_flux.csv').open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['n','histories','minimum_turns','maximum_turns'])
        for n,g in sorted(groups.items()):
            writer.writerow([n,len(g),min(g),max(g)])
    assert samples == 17382 and drift < 1.37e-14
    assert len(groups[8])==14 and max(abs(v-8) for v in groups[8])<1e-12
    last = rows('wide.json', source)[-1]
    best = rows('scan.json', source)[-1]
    assert last['t']==best['time']==28
    bound = math.sqrt(2*16.4**2*last['magnetic'])
    assert best['max_signed_window_flux'] < bound < 16*math.pi
    summary = dict(samples=samples,maximum_drift_turns=drift,mt=last['t'],
                   max_window_flux=best['max_signed_window_flux'],bound=bound,box_flux=last['global_flux'])
    (out/'flux_check.json').write_text(json.dumps(summary,indent=2))
    print(summary)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('artifacts'))
    p.add_argument('--only',choices=(*PLOTS,'tables','diagrams'))
    p.add_argument('--pdflatex',help='Path to pdfLaTeX, needed only for the three diagrams')
    p.add_argument('--reduced', type=Path, help='Use a fresh extraction for time-dependent plots and Table 1')
    args = p.parse_args()
    source = args.reduced.resolve() if args.reduced else BASE/'data'
    if not __debug__:
        p.error('Use normal Python with assertions enabled.')
    if args.only=='diagrams' and not args.pdflatex:
        p.error('Provide --pdflatex to typeset diagrams.')
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed input '+name)
    out = args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    if args.only in (None,'tables'):
        tables(out, source)
    if args.only is None or args.only in PLOTS:
        from plots import render
        render(out, PLOTS if args.only is None else [args.only], source)
    if args.pdflatex and args.only in (None,'diagrams'):
        exe = shutil.which(args.pdflatex)
        if exe is None:
            raise FileNotFoundError(args.pdflatex)
        for path in sorted((BASE/'diagrams').glob('*.tex')):
            local = out/path.name
            shutil.copyfile(path,local)
            subprocess.run([str(Path(exe).resolve()),'--disable-write18','-interaction=nonstopmode',
                            '-halt-on-error',local.name],cwd=out,check=True,stdout=subprocess.DEVNULL)
    checksums = []
    for path in sorted(out.iterdir()):
        if path.suffix in {'.pdf','.csv','.json'}:
            checksums.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name)
    (out/'SHA256SUMS').write_text('\n'.join(checksums)+'\n',encoding='utf8')
    print('Wrote',out)

if __name__=='__main__':
    main()
