"""Redraw each panel directly from dimensionless arrays."""
from dataclasses import dataclass
import hashlib, json, sys
from pathlib import Path
import contourpy
import matplotlib
matplotlib.use('Agg')
from matplotlib import colors, pyplot as plt
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
sys.path.insert(0, str(ROOT/'calculations/collision_validation'))
from lattice import Grid, seed

RADIAL = DATA/'radial/n1.npz'
RADIAL_CHECK = DATA/'unit.json'
EDGE_ROOTS = DATA/'edge.json'
TIMES = (4, 6, 14, 28)
B_SCALE = .55


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
MODULUS_CUTOFF_SQUARED = .12
TURN = 2 * np.pi
INK = '#283640'
EDGE = '#a84415'
TRACE = '#126567'
PALETTE = colors.LinearSegmentedColormap.from_list('condensate', [
    (0, '#354f69'), (.19, '#69859a'), (.43, '#a5bdc9'),
    (.66, '#d4e1e3'), (.86, '#ecf1eb'), (1, '#fff9ea')])
NORMALIZE = colors.Normalize(0, 1.05)


@dataclass
class Field:
    x: np.ndarray
    z: np.ndarray
    phi: np.ndarray

    @property
    def q(self):
        return abs(self.phi) ** 2  # v_H=1 in all inputs

    def at(self, points):
        interpolate = RegularGridInterpolator((self.z, self.x), self.phi)
        return interpolate(points[:, ::-1])

    def rims(self):
        return contourpy.contour_generator(x=self.x, y=self.z, z=self.q).lines(.5)

def closed(line):
    return bool(np.linalg.norm(line[0]-line[-1]) < 1e-8)


def orbital_phase(field, center, radius):
    angles = np.linspace(0, TURN, 721)
    points = np.column_stack((center+radius*np.cos(angles), radius*np.sin(angles)))
    phase = np.unwrap(np.angle(field.at(points)))
    return angles/TURN, (phase-phase[0])/TURN


def points_on_line(line, step):
    # Orient all open arcs from bottom to top. Uniform sampling runs from their midpoint.
    is_closed = closed(line)
    if is_closed:
        ring = line[:-1]
        if np.sum(ring[:,0]*np.roll(ring[:,1],-1)-ring[:,1]*np.roll(ring[:,0],-1)) < 0:
            ring = ring[::-1]
        first = np.lexsort((abs(ring[:,1]), -ring[:,0]))[0]
        ring = np.roll(ring, -first, axis=0)
        line = np.vstack((ring, ring[0]))
    elif line[0,1] > line[-1,1]:
        line = line[::-1]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if is_closed:
        samples = np.linspace(0, distance[-1], max(8, round(distance[-1]/step)), endpoint=False)
    else:
        extent = int(np.floor(distance[-1]/(2*step)))
        samples = distance[-1]/2 + np.arange(-extent, extent+1)*step
    return np.column_stack([np.interp(samples, distance, column) for column in line.T])


def arrows(ax, positions, values, scale, color, width):
    ax.quiver(*positions.T, scale*values.real, scale*values.imag, color=color, zorder=5,
              angles='xy', scale_units='xy', scale=1, units='inches', width=width,
              headlength=3.9, headaxislength=3.4, headwidth=3.0, pivot='middle',
              minlength=0, clip_on=True)


def field_map(ax, field, stride, rim_step):
    h = float(field.x[1]-field.x[0])
    ax.imshow(field.q, extent=(field.x[0]-h/2, field.x[-1]+h/2,
                               field.z[0]-h/2, field.z[-1]+h/2),
              origin='lower', cmap=PALETTE, norm=NORMALIZE, interpolation='bilinear', zorder=0)
    rims = field.rims()
    rows = np.flatnonzero(np.rint(field.z/h).astype(int) % stride == 0)
    cols = np.flatnonzero(np.rint(field.x/h).astype(int) % stride == 0)
    x, z = np.meshgrid(field.x[cols], field.z[rows])
    nodes = np.column_stack((x.ravel(), z.ravel()))
    values = field.phi[np.ix_(rows, cols)].ravel()
    distances, _ = cKDTree(np.concatenate(rims)).query(nodes)
    keep = (abs(values)**2 >= MODULUS_CUTOFF_SQUARED) & (distances > .62*stride*h)
    arrows(ax, nodes[keep], values[keep], .78*stride*h, INK, .0084)
    for index, rim in enumerate(rims):
        ax.plot(*rim.T, lw=.72, color=EDGE, zorder=3)
        points = points_on_line(rim, rim_step)
        # Leave the two contours visible where a single phase glyph could cover their gap.
        other_rims = [other for j, other in enumerate(rims) if j != index]
        if other_rims:
            separation, _ = cKDTree(np.concatenate(other_rims)).query(points)
            points = points[separation > 1.2*rim_step]
        arrows(ax, points, field.at(points), 1.28*rim_step, EDGE, .010)
    ax.set(xlim=field.x[[0,-1]], ylim=field.z[[0,-1]], aspect='equal')
    ax.tick_params(direction='out', length=2.5, pad=2)


@dataclass
class Frame:
    time: int
    field: Field
    b: np.ndarray
    trace: dict
    path: Path
    flux_error: float


def static_maps():
    checks = json.loads(RADIAL_CHECK.read_text(encoding='utf-8'))
    assert checks['degree'] == 1 and sha(RADIAL) == checks['profile_sha256']
    radius = checks['half_height_radius']
    isolated_grid = Grid.make(-3.5, 3.5, -3.5, 3.5, .05)
    pair_grid = Grid.make(-2.5, 19, -3.25, 3.25, .05)
    first = seed(isolated_grid, profile=RADIAL, n=1, center=(0.,0.))
    second = seed(pair_grid, profile=RADIAL, n=1, center=(14+radius,0.), wall=True, wall_speed=.7)
    return (Field(isolated_grid.x, isolated_grid.z, first.phi),
            Field(pair_grid.x, pair_grid.z, second.phi), radius)


def curl(ax, az, h):
    return (np.diff(az, axis=1)-np.diff(ax, axis=0))/h


def merger_frames(data=DATA):
    frames = []
    for t in TIMES:
        path = data/f'frame_{t}.npz'
        with np.load(path) as d:
            h, ax, az = float(d['h']), d['ax'], d['az']
            b = curl(ax,az,h)
            boundary = h*(ax[0,:].sum()+az[:,-1].sum()-ax[-1,:].sum()-az[:,0].sum())
            flux_error = abs(b.sum()*h*h-boundary)
            field = Field(d['x'],d['z'],d['phi'])
            trace = dict(tangent_turns_per_length=d['tangent'], z=d['trace_z'])
            frames.append(Frame(t,field,b,trace,path,float(flux_error)))
    return frames

def checks(iso, separated, radius, frames):
    turns = [float(orbital_phase(f, c, radius)[1][-1]) for f,c in
             ((iso,0.), (separated,14+radius), (Field(iso.x,iso.z,iso.phi.conj()),0.))]
    assert np.allclose(turns, (1,1,-1), atol=1e-12)
    assert [len(f.rims()) for f in (iso, separated)] == [1,2]
    assert [sum(closed(r) for r in f.rims()) for f in (iso, separated)] == [1,1]
    x,z = np.meshgrid(np.arange(6.)*.2,np.arange(5.)*.2)
    assert np.allclose(curl(.2*z[:,:-1], .35*x[:-1,:], .2), .15)
    results = []
    for frame in frames:
        f, b, s = frame.field, frame.b, frame.trace
        assert np.allclose([f.x[0],f.x[-1],f.z[0],f.z[-1]],[-6,30,-20,20])
        assert b.shape == (len(f.z)-1,len(f.x)-1)
        assert frame.flux_error < 2e-12 and np.max(abs(b)) < B_SCALE
        assert np.max(f.q) < NORMALIZE.vmax and np.max(np.abs(s['tangent_turns_per_length'])) < .0425
        count = sum(closed(r) for r in f.rims())
        assert len(f.rims()) == count+1 and count == (frame.time == 4)
        results.append(dict(mt=frame.time, snapshot=frame.path.name, sha256=sha(frame.path),
                            b_range=[float(b.min()),float(b.max())], rectangle_stokes_error=frame.flux_error,
                            detached_loops=count))
    return dict(turns=turns,radius=radius,merger=results)

def colorbar(fig, rect, cmap, norm, label, ticks, vertical=False):
    ax = fig.add_axes(rect)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=ax,
                       orientation='vertical' if vertical else 'horizontal', ticks=ticks)
    bar.outline.set_linewidth(.45)
    ax.tick_params(labelsize=8, length=2, pad=2)
    if vertical:
        ax.set_title(label, fontsize=9, pad=6)
    else:
        ax.set_xlabel(label, fontsize=8.8, labelpad=1)


def unit_figure(field):
    fig = plt.figure(figsize=(3.57, 2.80))
    ax = fig.add_axes([.15,.16,.66,.80])
    field_map(ax, field, stride=9, rim_step=.36)
    ax.set(xlabel='$mx$', ylabel='$mz$', xticks=[-3,-2,-1,0,1,2,3], yticks=[-3,-2,-1,0,1,2,3])
    colorbar(fig,[.86,.28,.027,.50],PALETTE,NORMALIZE,'$q$',[0,.5,1],vertical=True)
    return fig


def separated_figure(field):
    fig = plt.figure(figsize=(5.90, 2.24))
    ax = fig.add_axes([.085,.235,.78,.68])
    field_map(ax, field, stride=15, rim_step=.39)
    ax.set(xlabel='$mx$', ylabel='$mz$', xticks=[0,5,10,15], yticks=[-3,0,3])
    top = ax.get_xaxis_transform()
    ax.plot([0,14], [1.065,1.065], color=INK, lw=.7, transform=top, clip_on=False)
    for end in (0,14):
        ax.plot([end,end], [1.028,1.105], color=INK, lw=.7, transform=top, clip_on=False)
    ax.text(7,1.065,'$md=14$', ha='center', va='center', transform=top,
            bbox=dict(facecolor='white', edgecolor='none', pad=2), fontsize=9.5)
    colorbar(fig,[.898,.35,.016,.44],PALETTE,NORMALIZE,'$q$',[0,.5,1],vertical=True)
    return fig


def merger_figure(frames):
    width, height = 5.02, 7.56
    fig = plt.figure(figsize=(width, height))
    def rect(x,y,w,h):
        return [(x+.10)/width,y/height,w/width,h/height]
    normal = Normalize(-B_SCALE,B_SCALE)
    panel_height = 1.51
    panel_width = .9*panel_height
    for row, frame in enumerate(frames):
        field = frame.field
        y = 5.765-row*1.64
        left = fig.add_axes(rect(.43,y,panel_width,panel_height))
        field_map(left, field, stride=12, rim_step=1.25)
        trace = fig.add_axes(rect(1.94,y,.56,panel_height))
        trace.axvline(0, color='#9ba9ab', lw=.62)
        trace.plot(100*np.asarray(frame.trace['tangent_turns_per_length']), frame.trace['z'],
                   color=TRACE, lw=1.05)
        trace.spines[['right','left','top']].set_visible(False)
        trace.set(xlim=(-4.25,4.25), ylim=(-20,20), xticks=[-4,0,4], yticks=[])
        right = fig.add_axes(rect(3.17,y,panel_width,panel_height))
        right.pcolormesh(field.x,field.z,frame.b,cmap='RdBu_r',norm=normal,
                         shading='flat',rasterized=True)
        right.contour(field.x,field.z,field.q,levels=[.5],colors='#4d5358',linewidths=.45,
                      linestyles=[(0,(2,2))])
        for index, ax in enumerate((left,right)):
            ax.set(xlim=(-6,30), ylim=(-20,20), aspect='equal',xticks=[0,10,20,30],yticks=[-20,0,20])
            text = f'({"abcdefgh"[2*row+index]})'
            ax.text(.025,.976,text,transform=ax.transAxes,va='top',ha='left',fontsize=9,
                    bbox=dict(boxstyle='square,pad=.10', facecolor='white', alpha=.90, edgecolor='none'),
                    color='#15232c',zorder=8)
            ax.tick_params(labelsize=7.8, pad=1.6, length=2.3, labelbottom=row==3)
            if row == 3:
                ax.set_xlabel('$mx$',fontsize=9,labelpad=0)
        left.set_ylabel('$mz$',fontsize=9,labelpad=1)
        left.set_xticks([0,10,20])
        right.tick_params(labelleft=False)
        trace.tick_params(labelsize=7.3,pad=1.5,length=2,labelbottom=row==3)
        fig.text(2.91/width, (y+panel_height*.5)/height, rf'$mt={frame.time}$',
                 ha='center', va='center', fontsize=8.6)
        if row == 0:
            trace.set_title('$p_s$',fontsize=9,pad=2.5)
    colorbar(fig,rect(.52,.38,1.03,.065), PALETTE,NORMALIZE,'$q$',[0,.5,1])
    colorbar(fig,rect(3.25,.38,1.16,.065), 'RdBu_r',normal,'$B/m^2$',[-.5,0,.5])
    fig.text(2.32/width,.47/height,r'$10^2p_s/(2\pi m)$',fontsize=8.1,color=TRACE,
             ha='center', va='center')
    return fig


def fermion_figure():
    data = json.loads(EDGE_ROOTS.read_text(encoding='utf-8'))
    rows = data['records']
    ell = [r['ell'] for r in rows]
    fig, axes = plt.subplots(1,3,figsize=(7.0,2.62))
    fig.subplots_adjust(left=.085,right=.993,bottom=.22,top=.86,wspace=.59)
    blues = ['#246789','#ba562a','#137c73']
    for i, (key,label) in enumerate([('leading_error','1 term'),('two_term_error','2 terms'),
                                      ('three_term_error','3 terms')]):
        axes[0].loglog(ell, [abs(r[key]) for r in rows],marker=('o','s','^')[i],
                       lw=1.1,ms=2.3,label=label,color=blues[i])
    axes[0].set(ylabel='Absolute error in $ER$', title='(a)  Dispersion')
    for i,(key,label) in enumerate([('inferred_d','Leading only'),
                                    ('inferred_d_after_e_subtraction','Minus $c/6$ term')]):
        axes[1].semilogx(ell,[r[key] for r in rows],marker=('o','s')[i],lw=1.1,ms=2.3,
                         label=label,color=blues[i])
    axes[1].axhline(data['d'],linestyle='--',lw=1,color=INK,label='Analytic $d$')
    axes[1].set(ylabel='Inferred $d$',title='(b)  First correction')
    axes[2].semilogx(ell,[r['inferred_f2'] for r in rows],marker='o',lw=1.1,ms=2.3,
                     color=blues[0],label='Bessel roots')
    axes[2].axhline(data['f2'],linestyle='--',lw=1,color=INK,label='Predicted $f_2$')
    axes[2].set(ylabel=r'$\ell^{2/3}(\mathcal{F}_N-F_\infty)$', title='(c)  Neutral norm')
    for ax in axes:
        ax.grid(alpha=.2,lw=.55)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel(r'Angular index $\ell$')
        ax.tick_params(labelsize=8,pad=2)
        ax.legend(fontsize=8.2,frameon=True,framealpha=.92,borderpad=.28,handlelength=1.05,
                  handletextpad=.38,labelspacing=.28)
    return fig

def local_opening(data=DATA):
    fig, (profiles, peak) = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
    times = (0, 2.5, 5, 7.5)
    colors = ("#343a40", "#2867a4", "#bd6035", "#11816f")
    for t, color in zip(times, colors):
        with np.load(data/f'axis_{t:g}.npz') as fields:
            x, squared = fields['x'],fields['q']
        profiles.plot(x, squared, color=color, label=f"{t:g}")
    history = json.loads((data/'opening.json').read_text())
    peak.plot([r["t"] for r in history], [r["central_normal_barrier_maximum_squared"] for r in history],
              color=colors[1])
    profiles.set(title="(a)  Profile across the gap", xlim=(-4, 10), xlabel="Normal position  $mx$",
                 ylabel=r"$|\phi(x,0)|^2/v_H^2$")
    profiles.legend(title="$mt$", frameon=False, fontsize=8, loc="upper right")
    peak.set(title="(b)  Height of the barrier", xlim=(0, 7.5), xlabel="Time  $mt$",
             ylabel=r"Peak $|\phi|^2/v_H^2$ on the axis")
    for ax in (profiles, peak):
        ax.axhline(.5, color="#757575", linestyle=":", lw=1.0, zorder=0)
        ax.set_ylim(-.035, 1.06)
    return fig


def magnetic_flux(data=DATA):
    samples = json.loads((data/'scan.json').read_text())
    history = json.loads((data/'wide.json').read_text())
    total = history[0]["global_flux"]
    fig, ax = plt.subplots(figsize=(6.6, 3.65), layout="constrained")
    ax.axhline(0, color="#858585", lw=.8)
    ax.axhline(1, color="#858585", ls=":", lw=1.1)
    t = [r["t"] for r in history]
    ax.plot(t, [r["core_rectangle"]["flux"]/total for r in history],
            color="#21669c", label="Original core window")
    ax.plot([r["time"] for r in samples], [r["max_signed_window_flux"]/total for r in samples],
            color="#a5471d", linestyle="none", marker="o", markersize=4.2,
            label="Largest value over translated windows")
    ax.set(xlim=(-0.5, 28.6), ylim=(-.29, 1.07), xlabel="Time  $mt$",
           ylabel=r"Signed flux / total flux $16\pi$")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(.02,.02), fontsize=9)
    return fig

def render(out, targets, data=DATA):
    def save(name,figure,dpi=None):
        opts = {} if dpi is None else dict(dpi=dpi,metadata={'Title':name.replace('_',' ')})
        with (out/(name+'.pdf')).open('xb') as stream:
            figure.savefig(stream, format='pdf', **opts)
        plt.close(figure)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'mathtext.fontset':'dejavusans',
                         'pdf.fonttype':42,'axes.linewidth':.6,'axes.titlesize':9,'axes.labelpad':2,
                         'xtick.labelsize':8,'ytick.labelsize':8,'savefig.facecolor':'white'})
    if set(targets) & {'phase_isolated','phase_separated','collision_matched'}:
        iso, pair, radius = static_maps()
        if 'phase_isolated' in targets:
            save('phase_isolated',unit_figure(iso),250)
        if 'phase_separated' in targets:
            save('phase_separated',separated_figure(pair),250)
        if 'collision_matched' in targets:
            frames = merger_frames(data)
            status = checks(iso,pair,radius,frames)
            (out/'checks.json').write_text(json.dumps(status,indent=2))
            save('collision_matched',merger_figure(frames),250)
    if 'fermion_edge' in targets:
        save('fermion_edge',fermion_figure(),250)
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "pdf.fonttype": 42, "lines.linewidth": 1.8})
    if 'local_opening' in targets:
        save('local_opening',local_opening(data))
    if 'flux_history' in targets:
        save('flux_history',magnetic_flux(data))
