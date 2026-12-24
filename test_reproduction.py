"""Check the generated tables, independent seed integral and collision plots."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def verify(folder, skip_seed=False):
    def read_json(name):
        return json.loads((folder/name).read_text(encoding='utf8'))

    def read_csv(name):
        with (folder/name).open(newline='') as source:
            return list(csv.DictReader(source))

    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest, name
    plots = read_json('checks.json')
    assert [round(x,10) for x in plots['turns']] == [1,1,-1]
    assert abs(plots['radius'] - 1.26943181916) < 1.e-9
    assert [f['mt'] for f in plots['merger']] == [4,6,14,28]
    assert [f['detached_loops'] for f in plots['merger']] == [1,0,0,0]
    assert all(abs(f['rectangle_stokes_error']) < 2e-12 for f in plots['merger'])
    rows = read_csv('jump.csv')
    assert len(rows) == 3
    for r, h, jump in zip(rows,(.3,.2,.1),(1.0394,1.0633,1.0659)):
        assert float(r['dx']) == h
        assert float(r['last_detached']) < float(r['first_joined'])
        assert abs(float(r['measured'])-jump) < 5.1e-5
        assert abs(float(r['predicted'])+float(r['flux_turns'])-8) < 1e-11
    assert abs(float(rows[-1]['predicted'])-1.0731) < 5.1e-5
    boxes = read_csv('box_flux.csv')
    assert sum(int(r['histories']) for r in boxes) == 39
    flux = read_json('flux_check.json')
    assert flux['samples'] == 17382 and flux['maximum_drift_turns'] < 1.37e-14
    assert abs(flux['box_flux']-16*math.pi) < 1e-10 and flux['mt'] == 28
    assert abs(flux['max_window_flux']-20.15) < .005
    assert abs(flux['bound']-47.41) < .005
    if not skip_seed:
        check = read_json('seed_window_flux.json')
        assert len(check['histories']) == 39 and check['largest_absolute_difference_turns'] < 2e-6
    print('Checked winding, contour topology, circulation jumps, flux and the energy bound.')
    if not skip_seed:
        print('Checked independent initial flux integrals for all 39 boxes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('artifacts'))
    parser.add_argument('--skip-seed', action='store_true', help='Skip independent radial quadrature')
    options = parser.parse_args()
    if not __debug__:
        parser.error('Run Python with assertions enabled.')
    verify(options.directory, options.skip_seed)
