"""Solve the unit-coupling, degree-one radial Maxwell--Higgs equations for phase maps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import scipy
from scipy.integrate import simpson, solve_bvp
from scipy.optimize import brentq


def equations(r, y):
    f, fr, a, ar = y
    scalar = -fr/r + (1-a)**2*f/r**2 + f*(1-f**2)*(1-3*f**2)
    gauge = ar/r - 2*f**2*(1-a)
    return np.vstack((fr, scalar, ar, gauge))


def solve(epsilon, outer, nodes, tolerance):
    def conditions(left, right):
        # Smooth regular-gauge fields have f~r and a~r^2 at the origin.
        return [epsilon*left[1]-left[0], epsilon*left[3]-2*left[2], right[0]-1, right[2]-1]

    r = np.linspace(epsilon, outer, nodes)
    f = np.tanh(r/1.6)
    a = -np.expm1(-r*r/4)
    guess = np.vstack((f, (1-f*f)/1.6, a, r*np.exp(-r*r/4)/2))
    solution = solve_bvp(equations, conditions, r, guess, tol=tolerance, max_nodes=12000)
    if not solution.success:
        raise RuntimeError(solution.message)
    radius = brentq(lambda u: solution.sol(u)[0]**2-.5, epsilon, outer)
    return solution, radius


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    early, radius_check = solve(.001, 18, 301, 1e-6)
    fine, radius = solve(.0004, 24, 601, 2e-8)
    r = np.linspace(.0004, 24, 12001)
    f, fr, a, ar = fine.sol(r)
    magnetic = simpson(ar**2/(2*r), x=r)
    potential = simpson(r*f**2*(1-f**2)**2, x=r)
    gradient = simpson(r*fr**2 + (1-a)**2*f**2/r, x=r)
    common = np.linspace(.001, 14, 3001)
    profile_difference = np.max(abs(early.sol(common)[[0,2]] - fine.sol(common)[[0,2]]))
    assert abs(radius-radius_check) < 2e-5 and profile_difference < 2e-5
    assert abs(magnetic/potential-1) < 2e-6
    assert f.min() >= 0 and np.all(np.diff(f) > -1e-12) and np.all(np.diff(a) > -1e-12)
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output/'n1.npz'
    np.savez_compressed(output, r=np.r_[0,r], f=np.r_[0,f], a=np.r_[0,a],
                        fp=np.r_[f[0]/r[0],fr], ap=np.r_[0,ar])
    result = dict(degree=1, m=1, g=1, e=1, python=sys.executable,
                  numpy=np.__version__, scipy=scipy.__version__,
                  meshes=[[.001,18,301,1e-6], [.0004,24,601,2e-8]],
                  node_count=len(fine.x), maximum_rms_residual=float(max(fine.rms_residuals)),
                  half_height_radius=radius, half_height_radius_check=radius_check,
                  max_two_solve_profile_difference=float(profile_difference),
                  magnetic_over_potential=float(magnetic/potential),
                  energy_over_two_pi=float(magnetic+potential+gradient),
                  radial_flux_over_two_pi=float(a[-1]),
                  input_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  profile_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (args.output/'unit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
