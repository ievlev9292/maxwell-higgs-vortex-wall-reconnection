"""Rebuild the 19 boundary layer profiles and compare physical observables."""
from pathlib import Path
import json
import math
import subprocess
import sys

BASE = Path(__file__).resolve().parent
PROFILE_DIR = BASE/'calculations/profiles/output'
LIMITS = {'constant_remainder': 1e-7, 'magnetic_constant_remainder': 1e-6,
          'R_half': 1e-6, 'neutral_fraction': 1e-8}


def key(r):
    return r['e'], r['n'], r['depth']


def generate(program, *args):
    cmd = [sys.executable, str(BASE/'calculations'/program), *map(str, args)]
    output = subprocess.check_output(cmd, cwd=BASE, text=True)
    directory = BASE/output.splitlines()[-1].removeprefix('Saved ')
    if directory.parent != PROFILE_DIR:
        raise RuntimeError('Unexpected destination: '+str(directory))
    print(directory.relative_to(BASE), flush=True)
    return directory, json.loads((directory/'measurements.json').read_text())['records']


def main():
    references = json.loads((BASE/'data/couplings.json').read_text())
    names = []
    for e in sorted({r['e'] for r in references}):
        selected = [r for r in references if r['e'] == e]
        ns = sorted({r['n'] for r in selected})
        depths = sorted({r['depth'] for r in selected})
        directory, rows = generate('profiles/generate_boundary_layer_profiles.py',
                                   '--seed','planar','--e',e,'--n',*ns,'--depth',*depths)
        if not all(r['success'] and r['max_residual'] <= 2.01e-10 for r in rows):
            raise ArithmeticError('Boundary value residual exceeded tolerance')
        names.append(directory.name)
    result, rows = generate('bag_modes/analyze_coupling_energy.py', *names)
    found = {key(row):row for row in rows}
    if len(found) != 19 or len(rows) != len(found) or set(found) != set(map(key,references)):
        raise ValueError('Incomplete grid of couplings, windings and matching depths')
    maxima = {}
    for field, limit in LIMITS.items():
        differences = [abs(found[key(r)][field]-r[field]) for r in references]
        if not all(math.isfinite(x) and x <= limit for x in differences):
            raise ArithmeticError('Comparison failed for '+field)
        maxima[field] = max(differences)
    check = dict(rows=len(rows), max_absolute_difference=maxima, tolerances=LIMITS)
    (result/'comparison.json').write_text(json.dumps(check,indent=2))
    print(json.dumps(check,indent=2))


if __name__ == '__main__':
    main()
