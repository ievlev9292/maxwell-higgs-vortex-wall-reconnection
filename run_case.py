"""Run one collision with the parameters used for the paper."""
import argparse, sys, json, subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
cases = json.loads((base/'data/cases.json').read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('case', choices=sorted(cases))
parser.add_argument('--dry-run', action='store_true')
args = parser.parse_args()
script = 'calculations/collision_validation/run_contact.py'
command = [sys.executable, script, '--name', args.case, *cases[args.case]]
print(' '.join(command), flush=True)
if not args.dry_run:
    subprocess.run(command, cwd=base, check=True)
