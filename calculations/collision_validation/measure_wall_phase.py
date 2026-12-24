"""Gauge-invariant phase change along the wall and closed winding budget on saved fields."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import contourpy
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label
import psutil

TURN = 2*np.pi


def moving_boundary(weights_x, weights_z):
    """Find graph components of the oriented edges between the two cell sets."""
    nz, nx = weights_x.shape[0], weights_z.shape[1]
    starts, ends = [], []
    neighbors = defaultdict(list)
    for weights, step in ((weights_x,1),(weights_z,nx)):
        j,i = np.nonzero(weights)
        for start in (j*nx+i).tolist():
            edge = len(starts)
            starts.append(start)
            ends.append(start+step)
            neighbors[start].append(edge)
            neighbors[start+step].append(edge)
    components = []
    visited = set()
    for first in neighbors:
        if first in visited:
            continue
        nodes = [first]
        visited.add(first)
        edges = set()
        endpoints = []
        branch_points = 0
        while nodes:
            node = nodes.pop()
            incident = neighbors[node]
            if len(incident) == 1:
                endpoints.append(node//nx)
            if len(incident) > 2:
                branch_points += 1
            for edge in incident:
                edges.add(edge)
                other = ends[edge] if node == starts[edge] else starts[edge]
                if other not in visited:
                    nodes.append(other)
                    visited.add(other)
        spans = sorted(endpoints) == [0,nz-1] and not branch_points
        components.append((spans, sorted(edges), branch_points))
    return components


def smooth_arc(x,z,rho,threshold,px,pz,jx,jz,ax,az):
    """Pull back two independent link observables onto a continuous modulus contour."""
    lines = contourpy.contour_generator(x=x,y=z,z=rho,corner_mask=False).lines(threshold)
    candidates = []
    for line in lines:
        if line[0,1] > line[-1,1]:
            line = line[::-1]
        if np.isclose(line[0,1],z[0]) and np.isclose(line[-1,1],z[-1]):
            candidates.append(line)
    if len(candidates) != 1:
        return {"spanning_arcs":len(candidates)}
    arc = candidates[0]
    delta = np.diff(arc,axis=0)
    mid = (arc[1:]+arc[:-1])/2
    length = np.hypot(delta[:,0],delta[:,1])
    good = length > 1e-11
    mid,delta,length = mid[good],delta[good],length[good]
    coordinates = mid[:,::-1]
    xgrid = (z,(x[:-1]+x[1:])/2)
    zgrid = ((z[:-1]+z[1:])/2,x)
    def integral(field_x,field_z):
        vx = RegularGridInterpolator(xgrid,field_x,bounds_error=False,fill_value=None)(coordinates)
        vz = RegularGridInterpolator(zgrid,field_z,bounds_error=False,fill_value=None)(coordinates)
        return vx*delta[:,0]+vz*delta[:,1]
    phase = integral(px,pz)/TURN
    bare = phase+integral(ax,az)/TURN
    current = integral(jx,jz)/TURN
    # Parameter origin at the arc midpoint; the preparation is z-reflection symmetric.
    s = length.cumsum()-.5*length-.5*length.sum()
    return dict(spanning_arcs=1, turns=float(phase.sum()),length=float(length.sum()),
                current_integral_over_2pi=float(current.sum()),
                bare_turns=float(bare.sum()),bare_tangent_turns_per_length=(bare/length).tolist(),
                s=s.tolist(),z=mid[:,1].tolist(),
                tangent_turns_per_length=(phase/length).tolist())


def measure(x,z,phi,ax,az,threshold,profiles=True):
    h = x[1]-x[0]
    rho = abs(phi)**2
    density = (rho[1:,1:]+rho[:-1,1:]+rho[1:,:-1]+rho[:-1,:-1])/4
    regions,_ = label(density < threshold)
    left_ids = np.unique(regions[:,0])
    if len(left_ids) != 1 or left_ids[0] == 0:
        raise ValueError("Left reference edge must belong to one low-modulus component")
    low = regions == left_ids[0]
    if low[:,-1].any():
        raise ValueError("Coulomb component reaches the Higgs reference edge")
    high = ~low
    ux = phi[:,:-1].conj()*np.exp(-1j*h*ax)*phi[:,1:]
    uz = phi[:-1].conj()*np.exp(-1j*h*az)*phi[1:]
    phx,phz = np.angle(ux),np.angle(uz)
    flux = h*(np.diff(az,axis=1)-np.diff(ax,axis=0))
    normal = low.astype(int)
    wx,wz = np.zeros_like(ax,dtype=int),np.zeros_like(az,dtype=int)
    wx[1:-1] = np.diff(normal,axis=0)
    wz[:,1:-1] = -np.diff(normal,axis=1)
    turns = np.r_[wx[wx!=0]*phx[wx!=0],wz[wz!=0]*phz[wz!=0]]/TURN
    components = moving_boundary(wx,wz)
    main = [ids for spans,ids,_ in components if spans]
    widths = np.diff(z)
    # For binning in z, split a horizontal edge exactly on a bin boundary equally.
    xedge_turns = (wx*phx).sum(axis=1)/TURN
    strip_turns = (wz*phz).sum(axis=1)/TURN + .5*(xedge_turns[:-1]+xedge_turns[1:])
    assert np.isclose(strip_turns.sum(),turns.sum(),atol=1e-11)
    caps = (phx[0,high[0]].sum()-phx[-1,high[-1]].sum()
            +phz[high[:,-1],-1].sum()-phz[high[:,0],0].sum())/TURN
    wall_connection = h*((wx*ax).sum()+(wz*az).sum())/TURN
    cap_connection = h*(ax[0,high[0]].sum()-ax[-1,high[-1]].sum()
                        +az[high[:,-1],-1].sum()-az[high[:,0],0].sum())/TURN
    detached = []
    boundary_ids = set(np.r_[regions[:,0],regions[:,-1],regions[0],regions[-1]])
    for idx in np.unique(regions):
        if idx == 0 or idx in boundary_ids:
            continue
        disk = (regions == idx)
        keep = disk.astype(int)
        phase_loop = ((np.diff(keep,axis=0)*phx[1:-1]).sum()
                      -(np.diff(keep,axis=1)*phz[:,1:-1]).sum())/TURN
        disk_flux = float(flux[disk].sum()/TURN)
        loop_winding = float(phase_loop+disk_flux)
        if abs(loop_winding-round(loop_winding))>1e-7:
            raise ValueError("Noninteger detached loop")
        detached.append(dict(winding=round(loop_winding),phase_turns=float(phase_loop),flux_turns=disk_flux))
    magnetic = float(flux[high].sum()/TURN)
    degree = magnetic + caps-turns.sum()
    if not np.isclose(degree,round(degree),atol=1e-7,rtol=0):
        raise ValueError(f"Noninteger closed winding {degree}")
    both_x = np.minimum(rho[:,:-1],rho[:,1:])[wx!=0]
    both_z = np.minimum(rho[:-1],rho[1:])[wz!=0]
    max_phase = np.max(np.abs(np.r_[phx[wx!=0],phz[wz!=0]]))
    cap_phases = np.r_[phx[0,high[0]],phx[-1,high[-1]],phz[high[:,-1],-1],phz[high[:,0],0]]
    rho_x = np.minimum(rho[:,:-1],rho[:,1:])
    rho_z = np.minimum(rho[:-1],rho[1:])
    cap_rho = np.r_[rho_x[0,high[0]],rho_x[-1,high[-1]],rho_z[high[:,-1],-1],rho_z[high[:,0],0]]
    if min(cap_rho.min(),np.r_[both_x,both_z].min())<1e-10:
        raise ValueError("Phase contour has a near-zero vertex")
    data = dict(threshold=threshold,width=float(z[-1]-z[0]),main_arcs=len(main),
                wall_components=len(components),branch_points=sum(b for _,_,b in components),
                main_arc_turns=float(turns[main[0]].sum()) if len(main)==1 else None,
                all_interface_turns=float(turns.sum()),outside_cap_turns=float(caps),
                wall_connection_turns=float(wall_connection),wall_bare_turns=float(wall_connection+turns.sum()),
                cap_bare_turns=float(cap_connection+caps),detached=detached,
                higgs_side_flux_turns=magnetic,closed_winding=int(round(degree)),
                closed_integer_residual=float(degree-round(degree)),
                min_rho_on_interface=float(np.min(np.r_[both_x,both_z])),
                min_rho_on_cap=float(cap_rho.min()),
                max_link_phase_interface=float(max_phase),
                max_link_phase_cap=float(np.abs(cap_phases).max()),
                rectangle_flux_turns=float(flux.sum()/TURN))
    if profiles:
        smooth = smooth_arc(x,z,rho,threshold,phx/h,phz/h,2*ux.imag/h,2*uz.imag/h,ax,az)
        data.update(smooth=smooth,z_mid=((z[1:]+z[:-1])/2).tolist(),
                    wall_turns_per_z=(strip_turns/widths).tolist(),
                    magnetic_turns_per_z=(flux.sum(axis=1)/TURN/widths).tolist())
    return data


def controls():
    x,z = np.linspace(-6,6,61),np.linspace(-3,3,31)
    xx,zz = np.meshgrid(x,z)
    h = x[1]-x[0]
    f = np.sqrt(1/(1+np.exp(-2*(xx-.11))))
    gauge = .81*zz+.02*xx*zz+.09*xx**2
    ax,az = np.diff(gauge,axis=1)/h,np.diff(gauge,axis=0)/h
    phi = f*np.exp(1j*gauge)
    pure = measure(x,z,phi,ax,az,.5)
    assert abs(pure["main_arc_turns"]) < 1e-10 and abs(pure["smooth"]["turns"]) < 1e-10
    wrong = measure(x,z,phi,0*ax,0*az,.5)
    assert abs(wrong["main_arc_turns"]) > .7
    k = -.44
    gradient = measure(x,z,phi*np.exp(1j*k*zz),ax,az,.5)
    target = k*(z[-1]-z[0])/TURN
    assert abs(gradient["main_arc_turns"]-target) < 1e-10
    assert np.max(abs(np.array(gradient["smooth"]["tangent_turns_per_length"])-k/TURN)) < 1e-10
    assert abs(gradient["smooth"]["turns"]-target)<1e-10 and gradient["closed_winding"]==0
    w = xx-3.11+1j*(zz+.13)
    vortex = phi*np.tanh(abs(w))*np.exp(1j*np.angle(w))
    plus = measure(x,z,vortex,ax,az,.5)
    minus = measure(x,z,vortex.conj(),-ax,-az,.5)
    assert plus["closed_winding"] == 1 and minus["closed_winding"] == -1
    assert [r["winding"] for r in plus["detached"]] == [1]
    assert [r["winding"] for r in minus["detached"]] == [-1]
    # A uniform magnetic field with zero bare phase gives a closed degree of zero.
    field = .08
    magnetic = measure(x,z,phi,ax,az+field*xx[:-1],.5)
    assert magnetic["closed_winding"]==0
    assert np.isclose(magnetic["rectangle_flux_turns"],field*(x[-1]-x[0])*(z[-1]-z[0])/TURN)
    return dict(pure_gauge=pure["main_arc_turns"],raw_phase_in_same_gauge=wrong["main_arc_turns"],
                unscreened_target=target,measured=gradient["main_arc_turns"],
                winding_controls=[plus["closed_winding"],minus["closed_winding"]],
                uniform_B_flux_in_turns=magnetic["rectangle_flux_turns"])


def scan(directory,limit,wide):
    frames = []
    files = [directory/"initial_state.npz",*sorted(directory.glob("state_t*.npz"))]
    for path in files[:limit]:
        with np.load(path) as data:
            x,z,phi,ax,az = (data[name] for name in ("x","z","phi","ax","az"))
            t = float(data["t"])
            h = float(data["h"])
        ix0,ix1 = (int(abs(x-v).argmin()) for v in (-12,30))
        rows = []
        for halfwidth in ([12,18,27] if wide else [12,18]):
            j0,j1 = (int(abs(z-v).argmin()) for v in (-halfwidth,halfwidth))
            xs,zs = slice(ix0,ix1+1),slice(j0,j1+1)
            for threshold in ((.25,.5,.75) if halfwidth==18 else (.5,)):
                rows.append(measure(x[xs],z[zs],phi[zs,xs],ax[zs,ix0:ix1],az[j0:j1,xs],threshold))
        frames.append(dict(t=t,h=h,file=path.name,measurements=rows))
    return frames


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--wide",help="Name of the run with the extended tangential window")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    started = time.perf_counter()
    evidence = dict(controls=controls(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    python=sys.executable,numpy=np.__version__,scipy=scipy.__version__,contourpy=contourpy.__version__,
                    available_memory_bytes=psutil.virtual_memory().available)
    evidence["runs"] = {d.name:scan(d,args.limit,d.name==args.wide) for d in args.runs}
    evidence.update(seconds=time.perf_counter()-started)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(evidence,stream,separators=(",",":"),allow_nan=False)
    print(evidence["controls"],evidence["seconds"])
