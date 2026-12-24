"""Replay saved steps about the first half-height change of contour connectivity."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from measure_wall_phase import controls, measure
from lattice import State, advance, force
import numpy as np


def replay(directory):
    metadata = json.loads((directory/"measurements.json").read_text())
    reference_step = metadata["resolved"]["dt"]
    files = sorted(directory.glob("state_t*.npz"))
    start = min(files,key=lambda path:abs(float(path.stem[7:])-4.))
    end = files[files.index(start)+1]
    with np.load(start) as raw:
        x,z,h,t0 = (raw[name] for name in ("x","z","h","t"))
        state = State(*(raw[name] for name in ("phi","ax","az","pi","px","pz")))
    with np.load(end) as expected:
        end_time = float(expected["t"])
    steps = round((end_time-t0)/reference_step)
    acc = force(state,h)
    i0,i1 = (int(np.argmin(abs(x-val))) for val in (-12,30))
    j0,j1 = (int(np.argmin(abs(z-val))) for val in (-18,18))
    xs,zs = slice(i0,i1+1),slice(j0,j1+1)
    history = []
    for step in range(steps+1):
        t = float(t0 + reference_step*step)
        if t<4.51:
            obs = measure(x[xs],z[zs],state.phi[zs,xs],state.ax[zs,i0:i1],
                          state.az[j0:j1,xs],.5,profiles=False)
            history.append(dict(t=t,**obs))
        if step<steps:
            acc = advance(state,h,reference_step,acc)
    with np.load(end) as expected:
        differences = {name:float(abs(getattr(state,name)-expected[name]).max())
                       for name in ("phi","ax","az","pi","px","pz")}
    if max(differences.values())>5e-11:
        raise ValueError(f"Replay missed saved state: {differences}")
    changes = [(before,after) for before,after in zip(history,history[1:])
               if before["closed_winding"]==8 and after["closed_winding"]==0]
    if len(changes)!=1:
        raise ValueError("Need one isolated merger in this interval")
    before,after = changes[0]
    loop, = [row for row in before["detached"] if row["winding"]==8]
    if len(after["detached"]) or not all(row["main_arcs"]==row["wall_components"]==1 for row in (before,after)):
        raise ValueError("Unexpected contour topology at attachment")
    jump = {name:after[name]-before[name] for name in
            ("all_interface_turns","wall_bare_turns","wall_connection_turns","cap_bare_turns")}
    return dict(h=float(h),dt=reference_step,start=start.name,end=end.name,
                closed_before=before["t"],closed_after=after["t"],pre_contact_loop=loop,
                jump=jump,differences=differences,history=history)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    args = parser.parse_args()
    tic = time.perf_counter()
    result = dict(controls=controls(),python=sys.executable,argv=sys.argv,
                  hashes={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("measure_wall_phase.py","check_wall_phase_pinch.py","lattice.py")},
                  runs={path.name:replay(path) for path in args.runs})
    result["seconds"] = time.perf_counter()-tic
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2)
    for key,data in result["runs"].items():
        print(key,data["closed_before"],data["closed_after"],data["pre_contact_loop"],data["jump"])
