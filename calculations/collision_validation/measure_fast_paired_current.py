"""One-shot evaluation of the paired SUSY current on saved fast-contact fields."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import psutil

DIRECTORY = Path(__file__).resolve().parent
COLLISIONS = DIRECTORY
sys.path.insert(0, str(COLLISIONS))
from lattice import State, gauge_transform
from susy_fields import central, crop, map_fields, rectangle_balance

ROOT = COLLISIONS.parents[1]
RUNS = ("coarse", "fine")
APERTURE = (-9.0, 24.0, -15.0, 15.0)
SPEED = .7
TARGETS = (0., 6., 14., 28.)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measure(state, h):
    pair = [map_fields(state, h, wall_speed=SPEED, sector=sign) for sign in (1, -1)]
    outputs = {key: pair[0][key] + pair[1][key] for key in
               ("norm_density", "current_x", "current_z")}
    norm, outward = rectangle_balance(outputs, h)

    # Independent algebraic route from the bosonic tensor, sharing the same
    # spatial stencil with the spinor map.
    dx, dz, ex, ez, magnetic, _, _ = central(state, h)
    phi = state.phi[1:-1, 1:-1]
    pi = state.pi[1:-1, 1:-1]
    rho = abs(phi)**2
    superpotential_slope = 1-rho
    potential = rho*superpotential_slope**2
    scalar_lagrangian = abs(pi)**2-abs(dx)**2-abs(dz)**2-potential
    maxwell_energy = (ex**2+ez**2+magnetic**2)/2
    stress_xx = 2*abs(dx)**2+scalar_lagrangian+maxwell_energy-ex**2
    stress_xz = 2*np.real(dx.conj()*dz)-ex*ez
    momentum_x = -2*np.real(pi.conj()*dx)-ez*magnetic
    momentum_z = -2*np.real(pi.conj()*dz)+ex*magnetic
    energy_density = abs(pi)**2+abs(dx)**2+abs(dz)**2+potential+maxwell_energy
    grad_W = 2*superpotential_slope*np.real(phi.conj()*dx)
    time_W = 2*superpotential_slope*np.real(phi.conj()*pi)
    gamma = 1/np.sqrt(1-SPEED**2)
    tensor = {
        "norm_density": 4*(gamma*(energy_density-SPEED*momentum_x)-grad_W),
        "current_x": 4*(gamma*(momentum_x-SPEED*stress_xx)+time_W),
        "current_z": 4*gamma*(momentum_z-SPEED*stress_xz),
    }
    differences = {key: float(np.max(abs(outputs[key]-tensor[key]))) for key in outputs}
    if max(differences.values()) > 2e-12:
        raise ValueError(f"Paired spinor and stress routes disagree: {differences}")
    return {"norm": norm, "outward_current": outward, "local_identity_differences": differences}


def coordinate_index(grid, coordinate):
    index = int(np.argmin(abs(grid-coordinate)))
    if abs(grid[index]-coordinate) > 1e-7 or not 0 < index < grid.size-1:
        raise ValueError(f"Aperture coordinate missing or unpadded: {coordinate}")
    return index


def measure_path(path, bounds=APERTURE, check_gauge=False):
    with np.load(path) as fields:
        x, z, h, timestamp = (fields[key] for key in ("x", "z", "h", "t"))
        state = State(*(fields[key] for key in ("phi", "ax", "az", "pi", "px", "pz")))
    i0, i1 = (coordinate_index(x, point) for point in bounds[:2])
    j0, j1 = (coordinate_index(z, point) for point in bounds[2:])
    state = crop(state, i0-1, i1+1, j0-1, j1+1)
    record = {"t": float(timestamp), "h": float(h), "input": str(path.relative_to(ROOT)),
              "sha256": digest(path), **measure(state, float(h))}
    if check_gauge:
        xx, zz = np.meshgrid(x[i0-1:i1+2], z[j0-1:j1+2])
        transformed = gauge_transform(state, float(h), .07*xx-.03*zz+.012*xx*zz)
        repeated = measure(transformed, float(h))
        record["gauge_change"] = {
            key: repeated[key]-record[key] for key in ("norm", "outward_current")
        }
        if max(map(abs, record["gauge_change"].values())) > 1e-10:
            raise ValueError("The integrated paired observables failed gauge invariance")
    return record


def controls():
    # Plant a linear B(x) and constant E_z. A nonzero analytic outward
    # current distinguishes inward from outward orientation.
    h = .2
    x = np.linspace(-1.2, 1.2, 13)
    z = np.linspace(-.8, .8, 9)
    xx, _ = np.meshgrid(x, z[:-1])
    ez, field0, slope = .3, .4, .2
    zeros = np.zeros((z.size, x.size), dtype=complex)
    padded = State(zeros, np.zeros((z.size, x.size-1)), field0*xx+slope*xx**2/2,
                   zeros, np.zeros((z.size, x.size-1)), np.full_like(xx, ez))
    filename = DIRECTORY / "controlled_field.npz"
    np.savez_compressed(filename, x=x, z=z, h=h, t=0., phi=padded.phi, ax=padded.ax,
                        az=padded.az, pi=padded.pi, px=padded.px, pz=padded.pz)
    bounds = (-1., 1., -.6, .6)
    field_l, field_r = field0-slope, field0+slope
    expected = (1.2*4/np.sqrt(1-SPEED**2))*(
        -ez*(field_r-field_l)-SPEED*(field_r**2-field_l**2)/2)
    actual = measure_path(filename, bounds, check_gauge=True)["outward_current"]
    if abs(actual-expected) > 1e-12 or abs(actual+expected) < .1:
        raise ValueError("The controlled field did not distinguish the boundary-current sign")
    try:
        measure_path(filename, (-.95, 1., -.6, .6))
    except ValueError:
        rejected_off_grid = True
    else:
        raise ValueError("A deliberately off-grid aperture was accepted")
    return {"analytic_outward_current": expected, "measured_outward_current": actual,
            "rejected_off_grid": rejected_off_grid}


def measure_run(run, pilot):
    files = [COLLISIONS/"output"/run/"initial_state.npz"]
    if not pilot:
        files.extend(sorted(files[0].parent.glob("state_t*.npz")))
    series = [measure_path(path, check_gauge=index == 3) for index, path in enumerate(files)]
    if pilot:
        return {"series": series}
    times = np.array([row["t"] for row in series])
    norms = np.array([row["norm"] for row in series])
    fluxes = np.array([row["outward_current"] for row in series])
    integrated = np.r_[0., np.cumsum(np.diff(times)*(fluxes[:-1]+fluxes[1:])/2)]
    for row, value, local_norm in zip(series, integrated, norms):
        row["integrated_outward"] = float(value)
        row["balance_defect"] = float(local_norm-norms[0]+value)
    return {
        "series": series,
        "nearest_saved_times": {str(target): series[int(np.argmin(abs(times-target)))]
                                for target in TARGETS},
        "final_trapezoid_stride_two_difference": float(
            np.trapezoid(fluxes[::2], times[::2])-integrated[-1]),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    controls_record = controls()
    measured = {run: measure_run(run, args.pilot) for run in RUNS}
    manifest = {
        "python": sys.executable, "numpy": np.__version__,
        "available_memory": psutil.virtual_memory().available,
        "available_disk": shutil.disk_usage(DIRECTORY).free,
        "aperture": APERTURE, "speed": SPEED, "controls": controls_record,
        "script_sha256": digest(Path(__file__)),
        "lattice_sha256": digest(COLLISIONS/"lattice.py"),
        "susy_map_sha256": digest(COLLISIONS/"susy_fields.py"),
        "runs": measured, "seconds": time.perf_counter()-started,
    }
    output_name = "pilot.json" if args.pilot else "paired_current.json"
    with (DIRECTORY/output_name).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    for key, record in measured.items():
        print(key, [(round(f["t"], 6), f["norm"], f["outward_current"]) for f in
                    record.get("nearest_saved_times", {"0": record["series"][0]}).values()])
    print("seconds", manifest["seconds"])


if __name__ == "__main__":
    main()
