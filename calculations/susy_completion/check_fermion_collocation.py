"""Full-origin adaptive collocation of the retained radial Dirac system.

Independent of legacy QR propagation/reconstruction; shares the physical operator
and background. Check endpoint and mesh sensitivity separately.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import scipy
from scipy.integrate import solve_bvp, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import jv, kve
from threadpoolctl import threadpool_limits

threadpool_limits(1)
ROOT = Path(__file__).resolve().parents[2]


def quadrature(sol, order=8):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    mid = (sol.x[1:] + sol.x[:-1]) / 2
    half = np.diff(sol.x) / 2
    pts = (mid[:, None] + half[:, None] * nodes).ravel()
    vals = sol.sol(pts)[:6].reshape(6, len(mid), order)
    integrals = np.einsum('cmo,m,o->c', vals * vals, half, weights)
    return integrals


def collocate(mesh, guess, guess_x, matrices, bc, radius, tol, max_nodes, energy_scale=1.):
    def rhs(r, y, p):
        K, M = matrices(r)
        E = energy_scale * p[0] / radius
        u, v = y[:3], y[3:6]
        du = np.einsum('abn,bn->an', K, u) + np.einsum('abn,bn->an', M, v) + E*v
        dv = np.einsum('abn,bn->an', M, u) - E*u - np.einsum('abn,bn->an', K, v)
        return np.vstack((du, dv, np.sum(y[:6]**2, axis=0)))

    def jac(r, y, p):
        K, M = matrices(r)
        energy = energy_scale*p[0]/radius*np.eye(3)[:, :, None]
        J = np.zeros((7, 7, len(r)))
        J[:3, :3], J[:3, 3:6] = K, M+energy
        J[3:6, :3], J[3:6, 3:6] = M-energy, -K
        J[6, :6] = 2*y[:6]
        dp = np.zeros((7, 1, len(r)))
        dp[:3, 0], dp[3:6, 0] = energy_scale*y[3:6]/radius, -energy_scale*y[:3]/radius
        return J, dp

    tic = time.perf_counter()
    sol = solve_bvp(rhs, bc, mesh, guess, p=[guess_x], tol=tol, bc_tol=min(tol, 1e-9),
                    max_nodes=max_nodes, fun_jac=jac)
    q8, q16 = quadrature(sol, 8), quadrature(sol, 16)
    norm = float(np.sum(q16))
    record = dict(success=bool(sol.success), status=int(sol.status), message=sol.message,
                  E_R=float(sol.p[0]), E=float(sol.p[0]/radius), radius=float(radius),
                  equation_energy=float(energy_scale*sol.p[0]/radius), energy_scale=energy_scale,
                  tolerance=tol, nodes=len(sol.x), iterations=sol.niter,
                  seconds=time.perf_counter()-tic,
                  maximum_rms_residual=float(np.max(sol.rms_residuals)),
                  maximum_boundary_residual=float(np.max(np.abs(bc(sol.y[:, 0], sol.y[:, -1], sol.p)))),
                  quadrature_norm=norm, integrated_norm=float(sol.y[6, -1]-sol.y[6, 0]),
                  norm_quadrature_order_change=float(np.max(np.abs(q16-q8))),
                  component_norms=q16.tolist(), neutral_norm_fraction=float((q16[2]+q16[5])/norm))
    return sol, record


def normalized_guess(mesh, six):
    z = cumulative_trapezoid(np.sum(six*six, axis=0), mesh, initial=0)
    return np.vstack((six/np.sqrt(z[-1]), z/z[-1]))


def controls(tol, max_nodes):
    direction = np.sqrt([.2, .3, .5])
    first = np.cross(direction, [1., 0., 0.]); first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    Q = np.column_stack((first, second, direction))
    mass = Q @ np.diag([2., 3., 0.]) @ Q.T
    def matrices(r):
        return np.zeros((3, 3, len(r))), np.repeat(mass[:, :, None], len(r), axis=2)
    def bc(ya, yb, p):
        return np.r_[Q.T @ ya[3:6], Q.T @ yb[:3], ya[6], yb[6]-1]
    mesh = np.linspace(0., 1., 60)
    rows = []
    for sign, scale in [(1, 1.), (-1, 1.), (1, 1.02)]:
        u = direction[:, None]*np.cos(np.pi*mesh/2)
        v = -sign*direction[:, None]*np.sin(np.pi*mesh/2)
        sol, row = collocate(mesh, normalized_guess(mesh, np.vstack((u, v))),
                             sign*1.5, matrices, bc, 1., tol, max_nodes, scale)
        expected = sign*np.pi/2
        row.update(kind='manufactured', sign=sign, energy_scale=scale,
                   expected_original_energy=expected, expected_actual_energy=expected/scale,
                   original_energy_error=abs(row['E_R']-expected),
                   rescaled_energy_error=abs(row['E_R']-expected/scale),
                   fraction_error=abs(row['neutral_norm_fraction']-.5),
                   wrong_flavor_fraction=(row['component_norms'][1]+row['component_norms'][4])/row['quadrature_norm'])
        row['passed'] = bool(row['success'] and row['rescaled_energy_error'] < 1e-6
                             and row['fraction_error'] < 1e-6
                             and (scale == 1. or row['original_energy_error'] > 1e-3)
                             and abs(row['wrong_flavor_fraction']-.5) > .1)
        rows.append(row)
    # A massive channel tests a term annihilated by the original massless control.
    for sign, mass_scale in [(1, 1.), (-1, 1.), (1, 1.02)]:
        tested_mass = 2*mass_scale
        altered_mass = Q @ np.diag([tested_mass, 3., 0.]) @ Q.T
        def massive_matrices(r):
            return np.zeros((3, 3, len(r))), np.repeat(altered_mass[:, :, None], len(r), axis=2)
        momentum = np.pi/2
        expected = sign*np.sqrt(tested_mass**2+momentum**2)
        original = sign*np.sqrt(4+momentum**2)
        u = first[:, None]*np.cos(momentum*mesh)
        v = -momentum/(tested_mass+expected)*first[:, None]*np.sin(momentum*mesh)
        sol, row = collocate(mesh, normalized_guess(mesh, np.vstack((u, v))),
                             sign*2.5, massive_matrices, bc, 1., tol, max_nodes)
        target_fraction = float(first[2]**2)
        row.update(kind='manufactured_massive', sign=sign, mass_scale=mass_scale,
                   expected_energy=expected, expected_original_energy=original,
                   energy_error=abs(row['E_R']-expected), original_energy_error=abs(row['E_R']-original),
                   expected_fraction=target_fraction, fraction_error=abs(row['neutral_norm_fraction']-target_fraction))
        row['passed'] = bool(row['success'] and row['energy_error'] < 1e-6 and row['fraction_error'] < 1e-6
                             and (mass_scale == 1. or row['original_energy_error'] > 1e-3))
        rows.append(row)
    return rows


def physical(path, n, j, guess_x, tol, max_nodes, rstart, outer_trim=0., mesh_factor=1):
    data = np.load(path)
    if any(k in data and abs(float(data[k])-1.) > 1e-14 for k in ('m', 'g')):
        raise ValueError('This implementation assumes unit m and g')
    f, a = CubicSpline(data['r'], data['f']), CubicSpline(data['r'], data['a'])
    fp, ap = CubicSpline(data['r'], data['fp']), CubicSpline(data['r'], data['ap'])
    ec = float(data['e']) if 'e' in data else 1.
    eta = float(data['eta']) if 'eta' in data else 0.
    approx = float(np.interp(1/np.sqrt(2), data['f'], data['r']))
    radius = brentq(lambda r: float(f(r))-1/np.sqrt(2), approx-.1, approx+.1)
    outer = float(data['r'][-1])-outer_trim
    if not data['r'][0] <= rstart < radius-12 < outer <= data['r'][-1]:
        raise ValueError('Requested endpoints/mesh outside supplied background')
    eye = np.eye(3)[:, :, None]
    swap = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])[:, :, None]
    def matrices(r):
        rho = f(r)**2
        hh = (1-rho)*(1+eta*rho)
        ww = hh+2*rho*(eta-1-2*eta*rho)
        kk = np.sqrt(2)*ec*f(r)
        M = np.zeros((3, 3, len(r)))
        M[0, 0], M[1, 1], M[1, 2], M[2, 1] = ww, hh, kk, kk
        K = eye*(j/r)[None, None, :]-swap*(n*(1-a(r))/r)[None, None, :]
        return K, M

    masses, eigenvectors = eigh(np.array([[-2*(1+eta), 0., 0.], [0., 0., np.sqrt(2)*ec], [0., np.sqrt(2)*ec, 0.]]))
    def bc(ya, yb, p):
        E = p[0]/radius
        uplus, uminus = (ya[0]+ya[1])/np.sqrt(2), (ya[0]-ya[1])/np.sqrt(2)
        vplus, vminus = (ya[3]+ya[4])/np.sqrt(2), (ya[3]-ya[4])/np.sqrt(2)
        first = uplus-(1+E)*rstart/(1-2*(j-n))*vplus if j < n else vplus-(1-E)*rstart/(1+2*(j-n))*uplus
        second = vminus-(1-E)*rstart/(1+2*(j+n))*uminus
        third = ya[5]+E*rstart/(2*j+1)*ya[2]
        lam = np.sqrt(np.maximum(masses*masses-E*E, 1e-16))
        ratios = -lam/(masses+E)*kve(j+.5, lam*outer)/kve(j-.5, lam*outer)
        exterior = eigenvectors.T @ yb[3:6]-ratios*(eigenvectors.T @ yb[:3])
        return np.r_[first, second, third, exterior, ya[6], yb[6]-1]

    mesh = np.unique(np.r_[np.geomspace(rstart, 1., 60*mesh_factor),
                           np.linspace(1., radius-12, 250*mesh_factor),
                           np.linspace(radius-12, outer, 650*mesh_factor)])
    ell = int(round(j-.5))
    beta = n*ap(mesh)/mesh
    B0 = float(n*ap(radius/4)/(radius/4))
    beta /= B0
    six = np.zeros((6, len(mesh)))
    six[2] = np.sqrt(mesh)*jv(ell, guess_x*mesh/radius)/radius*beta
    six[5] = -np.sqrt(mesh)*jv(ell+1, guess_x*mesh/radius)/radius*beta
    A = (jv(ell, guess_x)-jv(ell+1, guess_x))/np.sqrt(2*radius)
    b = (jv(ell, guess_x)+jv(ell+1, guess_x))/np.sqrt(2*radius)
    C = -2*np.sqrt(2)*ec*b/B0
    six[0] = six[3] = C*fp(mesh)/np.sqrt(2)
    six[1] = six[4] = -ec*A*(n*(1-a(mesh))/mesh)*f(mesh)/B0
    sol, record = collocate(mesh, normalized_guess(mesh, six), guess_x, matrices, bc,
                            radius, tol, max_nodes)
    record.update(kind='physical', n=n, j=j, e=ec, eta=eta, guess_x=guess_x, origin=rstart,
                  outer=outer, outer_trim=outer_trim, mesh_factor=mesh_factor,
                  input=str(path.relative_to(ROOT)), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    record['exterior_gap_margin'] = float(min(abs(masses))-abs(record['E']))
    if record['exterior_gap_margin'] <= 0:
        record['success'] = False
        record['message'] += '; outside exterior gap'
    if j == .5:
        nodes, weights = np.polynomial.legendre.leggauss(12)
        mid, half = (sol.x[:-1]+sol.x[1:])/2, np.diff(sol.x)/2
        pts = (mid[:, None]+half[:, None]*nodes).ravel()
        rho = f(pts)**2
        exact = np.sqrt(pts)[None, :]*np.array([np.sqrt(2)*f(pts)*(1-rho)*(1+eta*rho),
            np.zeros_like(pts), -n*ap(pts)/(ec*pts), np.sqrt(2)*fp(pts),
            np.sqrt(2)*n*(1-a(pts))*f(pts)/pts, np.zeros_like(pts)])
        w = (half[:, None]*weights).ravel()
        en = float(np.sum(exact*exact*w))
        record['overlap_exact_SUSY_zero'] = float(abs(np.sum(exact*sol.sol(pts)[:6]*w))/np.sqrt(en*record['quadrature_norm']))
        record['exact_SUSY_neutral_fraction'] = float(np.sum(exact[[2, 5]]**2*w)/en)
    return sol, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls', action='store_true')
    p.add_argument('--n', type=int, nargs='+', default=[])
    p.add_argument('--j', type=float, nargs='+', default=[.5])
    p.add_argument('--guesses', type=float, nargs='+', default=[-2., 0., 3.3])
    p.add_argument('--tol', type=float, default=1e-6)
    p.add_argument('--max-nodes', type=int, default=25000)
    p.add_argument('--rstart', type=float, default=.001)
    p.add_argument('--outer-trim', type=float, default=0.)
    p.add_argument('--mesh-factor', type=int, default=1)
    p.add_argument('--profile-pattern', default='data/radial/n{n}.npz')
    args = p.parse_args()
    stamp = dt.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    out = Path(__file__).resolve().parent/'output'/(stamp+'_collocation')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out/'code_snapshot.py')
    rows = []
    if args.controls:
        rows.extend(controls(args.tol, args.max_nodes))
    else:
        for n in args.n:
            for j in args.j:
                if j <= 0 or abs(j-.5-round(j-.5)) > 1e-12 or j >= n:
                    raise ValueError('Use positive half-integer j below n')
                for guess_x in args.guesses:
                    sol, row = physical(ROOT/args.profile_pattern.format(n=n), n, j, guess_x,
                                        args.tol, args.max_nodes, args.rstart, args.outer_trim, args.mesh_factor)
                    rows.append(row)
                    np.savez_compressed(out/f'mode_{len(rows):03}.npz', r=sol.x, y=sol.y, polynomial=sol.sol.c,
                                        E_R=sol.p[0], j=j, n=n)
                    (out/'checkpoint.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
                    print(json.dumps({k: row[k] for k in ('n', 'j', 'E_R', 'neutral_norm_fraction', 'success', 'nodes', 'seconds')}), flush=True)
    (out/'measurements.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(out.relative_to(ROOT)), controls_passed=all(r['passed'] for r in rows) if args.controls else None, records=len(rows))))
    if not rows or not all(r['passed'] if args.controls else r['success'] for r in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
