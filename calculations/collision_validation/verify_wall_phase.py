"""Change the gauge of an actual collision and summarize numerical comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

from measure_wall_phase import TURN, controls, measure
import numpy as np


def gauge_check(snapshot):
    with np.load(snapshot) as data:
        x,z = data["x"],data["z"]
        h = float(data["h"])
        i,k = (int(np.argmin(abs(x-edge))) for edge in (-12,30))
        j,l = (int(np.argmin(abs(z-edge))) for edge in (-18,18))
        phi = data["phi"][j:l+1,i:k+1]
        ax = data["ax"][j:l+1,i:k]
        az = data["az"][j:l,i:k+1]
    xs,zs = x[i:k+1],z[j:l+1]
    # A smooth gauge choice on the whole plane, restricted to the measurement region.
    gauge = np.broadcast_to((.4*zs+.9*np.sin(.5*zs))[:,None], phi.shape)
    first = measure(xs,zs,phi,ax,az,.5)
    second = measure(xs,zs,phi*np.exp(1j*gauge),
                     ax+np.diff(gauge,axis=1)/h,az+np.diff(gauge,axis=0)/h,.5)
    def difference(key):
        return float(second[key]-first[key])
    result = dict(file=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                  expected_bare_shift=float((gauge[-1,0]-gauge[0,0])/TURN),
                  observed_bare_shift=difference("wall_bare_turns"),
                  covariant_turns_change=difference("main_arc_turns"),
                  closed_winding_change=difference("closed_winding"),
                  rectangle_flux_change=difference("rectangle_flux_turns"))
    profiles = [np.array(row["smooth"]["tangent_turns_per_length"]) for row in (first,second)]
    result["max_covariant_profile_change"] = float(abs(profiles[1]-profiles[0]).max())
    assert abs(result["observed_bare_shift"]-result["expected_bare_shift"])<1e-10
    for key in ("covariant_turns_change","closed_winding_change","rectangle_flux_change",
                "max_covariant_profile_change"):
        assert abs(result[key])<1e-10
    return result


def main(profiles, pinch, snapshot):
    runs = profiles["runs"]
    rows = [row for frames in runs.values() for frame in frames for row in frame["measurements"]]
    def main_wall(frames):
        return [next(row for row in frame["measurements"] if abs(row["width"]-36)<1e-6
                     and row["threshold"]==.5) for frame in frames]
    central,large,coarse = [main_wall(runs[key]) for key in
                            ("fine","wide","coarse")]
    return dict(
        controls=controls(),collision_gauge=gauge_check(snapshot),contours=len(rows),
        min_cap_rho=min(r["min_rho_on_cap"] for r in rows),
        min_interface_rho=min(r["min_rho_on_interface"] for r in rows),
        max_interface_link_rad=max(r["max_link_phase_interface"] for r in rows),
        max_cap_link_rad=max(r["max_link_phase_cap"] for r in rows),
        closed_winding_max_residual=max(abs(r["closed_integer_residual"]) for r in rows),
        max_digital_smooth_difference=max(abs(r["main_arc_turns"]-r["smooth"]["turns"]) for r in rows
                                          if r["main_arcs"]==1 and r["smooth"]["spanning_arcs"]==1),
        halfheight_window36_digital_smooth=max(abs(r["main_arc_turns"]-r["smooth"]["turns"])
                                               for r in large),
        box_difference_time28=abs(large[-1]["smooth"]["turns"]-central[-1]["smooth"]["turns"]),
        box_difference_max=max(abs(a["smooth"]["turns"]-b["smooth"]["turns"])
                               for a,b in zip(central,large,strict=True)),
        grid_difference_time28=abs(central[-1]["smooth"]["turns"]-coarse[-1]["smooth"]["turns"]),
        max_six_field_restart_error=max(max(r["differences"].values()) for r in pinch["runs"].values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profiles","pinch","snapshot","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = main(json.loads(args.profiles.read_text()), json.loads(args.pinch.read_text()),args.snapshot)
    with args.output.open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
