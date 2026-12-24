"""Print or run the preparation for one box in the flux inventory."""
from pathlib import Path
import argparse
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def arguments(case):
    params = case['parameters']
    for key in ('profile','mode_file'):
        if key in params and not (ROOT/params[key]).is_file():
            raise FileNotFoundError(params[key])
    steps = round(params['t_final']/(params['h']*params['dt_factor']))
    if not math.isclose(params['t_final']/steps,case['dt'],rel_tol=1e-12):
        raise ValueError('Inconsistent time step for case '+str(case['index']))
    solver = 'run_neutral_release.py' if 'mode_file' in params else 'run_contact.py'
    command = [sys.executable, 'calculations/collision_validation/'+solver]
    for name, value in params.items():
        if value is None or value is False:
            continue
        command.append('--'+name.replace('_','-'))
        if value is not True:
            command.extend(map(str, value if isinstance(value,list) else [value]))
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int, choices=range(1,40), metavar='INDEX')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    records = json.loads((ROOT/'data/history_cases.json').read_text())
    selected, = [r for r in records if r['index'] == args.index]
    command = arguments(selected)
    print(' '.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
