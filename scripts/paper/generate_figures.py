"""Render the completed manuscript figures from saved HMONet artifacts."""

import argparse

from pathlib import Path

import subprocess

from scipy.spatial import cKDTree

import sys

import numpy as np

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from matplotlib.cm import ScalarMappable

from matplotlib.patches import Rectangle

from matplotlib import patheffects

import yaml



ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0,str(ROOT))

from src.utils.hmonet_runs import formal_hmonet_artifact
from src.evaluation.quality_output import quality_plot_style

from src.utils.visualize import plot_quad_mesh_colored_smooth

from src.evaluation.configuration import create_geometry



CASES=('air_t','esa','rse','run','vsc','tri_p')

METHODS=(('TFI','TFI'),('PDE','PDE'),('MeshONet','MeshONet/direct'),

         ('PI-MeshONet','PI-MeshONet/direct'),('ResMetaMesh','ResMetaMesh/raw'),('HMONet','HMONet/CCAP/raw'))

CONFIG = yaml.safe_load((ROOT/'configs/2D/evaluate.yaml').read_text(encoding='utf-8'))['cases']

SMALL_PARAMETERS = dict(zip(CASES, (.055, .3, .06, .55, 0., .05)))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'savefig.facecolor':'white'})



def read_case(key):

    """Read the six saved 101 x 101 results and select a common detail window."""

    dataset=f'{key}_ext_1_500_41_41'

    value=format(max(CONFIG[dataset]['values']),'g')

    base=ROOT/'outputs/results/2D'/dataset/'101x101'/value

    data=[]

    for name,folder in METHODS:

        p=(formal_hmonet_artifact(base, folder) if name == 'HMONet' else base / folder) / 'grid_quality'

        with np.load(p/'mesh_data.npz') as m, np.load(p/'quality_data.npz') as q:

            vertices,faces,angles=m['vertices'],m['faces'],q['max_angle']

        assert len(faces)==len(angles)==10000

        data.append((name,vertices,faces,angles))

    ref=np.load(base/'PDE/mesh.npy').reshape(101,101,2)

    boundary=np.concatenate([ref[0],ref[1:,-1],ref[-1,-2::-1],ref[-2::-1,0]])

    lo,hi=boundary.min(0),boundary.max(0)

    span=max(hi-lo)

    join_marker = None
    if key == 'tri_p':

        apex = boundary[np.argmax(boundary[:, 1])]

        center = apex - np.array([0.0, 0.039 * span])

        half = 0.075 * span

        zoom = np.stack([center - half, center + half])

    elif key == 'fca_a':
        corner = boundary[np.argmin(np.linalg.norm(boundary, axis=1))]
        half = 0.085 * span
        zoom = np.stack([corner - half, corner + half])
    elif key == 'gsp_a':
        bottom = ref[0]
        peaks = np.flatnonzero((bottom[1:-1, 1] < bottom[:-2, 1]) &
                               (bottom[1:-1, 1] < bottom[2:, 1])) + 1
        core = peaks[np.argmin(np.abs(peaks - 50))] if peaks.size else 50
        center = bottom[core]
        half = 0.10 * span
        zoom = np.stack([center - half, center + half])
    elif key == 'vsc':
        # Center on the cell with the largest four-model maximum-angle spread.
        zoom = np.array([[1.85, 0.186], [2.03, 0.366]])
    elif key == 'rse':
        geometry, _ = create_geometry(2, CONFIG[dataset], float(value))
        joins = np.asarray(geometry.top.evaluate(np.array([0.0, 1.0])))
        join = joins[np.argmin(joins[:, 0])]
        zoom = join + np.array([[-0.012, -0.055], [0.138, 0.095]])
        join_marker = join + np.array([[-0.009, 0.0], [-0.002, 0.0]])
    else:

        zoom = deformation_window(key, dataset, value, span, data)

    full=np.stack([np.minimum(lo-.025*span,zoom[0]-.007*span),np.maximum(hi+.025*span,zoom[1]+.007*span)])

    return data, boundary, full, zoom, join_marker





def deformation_window(key, dataset, value, span, data):

    """Select a window at a moving boundary with contrasting local angles."""

    case=CONFIG[dataset]

    small=SMALL_PARAMETERS[key]

    samples=np.linspace(0,1,801)

    def curve_points(parameter):

        g,_=create_geometry(2,case,parameter)

        sides=('bottom','top') if key=='air_t' else g.names

        return np.concatenate([g.curves()[name].evaluate(samples) for name in sides])

    candidate_points=curve_points(float(value))[::4]

    motion=cKDTree(curve_points(small)).query(candidate_points)[0]

    eligible=motion>=.40*motion.max()

    candidates=candidate_points[eligible]

    motion=motion[eligible]/motion.max()

    half=.054*span

    percentiles=[]

    for _,vertices,faces,angles in data:

        centroids=vertices[faces].mean(axis=1)

        distances=cKDTree(centroids).query_ball_point(candidates,half,p=np.inf)

        percentiles.append([np.nanpercentile(angles[ids],90) if len(ids)>=4 else np.nan for ids in distances])

    local_angles=np.asarray(percentiles).T

    enough=np.isfinite(local_angles).all(axis=1)

    scores=np.full(len(candidates),-np.inf)

    spread=np.ptp(local_angles[enough],axis=1)

    scores[enough]=spread*(.65+.35*motion[enough])

    i=int(np.argmax(scores))

    assert np.isfinite(scores[i])

    center=candidates[i]

    print(key,value,center.tolist(), 'local P90 spread',round(float(np.ptp(local_angles[i])),2),flush=True)

    zoom=np.stack([center-half,center+half])

    return zoom





def panel(ax,data,boundary,bounds,local,cmap,norm, *, dense=False):

    _,vertices,faces,values=data

    edge_color = (0.19, 0.20, 0.23, 0.58) if dense else '#30343a'
    edge_width = .065 if dense else .19
    plot_quad_mesh_colored_smooth(vertices,faces,values,ax=ax,cmap=cmap,norm=norm,
                                 edgecolor=edge_color if local else 'none',
                                 linewidth=edge_width if local else 0)

    ax.plot(*boundary.T,color='#151822',linewidth=.37,alpha=.85,zorder=3)

    ax.set(xlim=bounds[:,0],ylim=bounds[:,1],aspect='equal')

    ax.axis('off')



def label_angle_extrema(bar):
    """Label the endpoints of the maximum-angle metric without numeric ticks."""
    bar.set_ticks([bar.norm.vmin, bar.norm.vmax], labels=["Min.", "Max."])


def comparison(prepared, path, *, angle_limits=None, label_extrema=False, dense_panels=()):

    h = 1.78*len(prepared)+.28

    fig=plt.figure(figsize=(7.12,h))

    bottom = (.13 if label_extrema else .275) / h
    outer=fig.add_gridspec(len(prepared),1,left=.009,right=.992,bottom=bottom,

                         top=1-.16/h,hspace=.18)

    combined=np.concatenate([d[3] for data,*_ in prepared for d in data])

    low, high = angle_limits if angle_limits is not None else (None, None)
    cmap,norm=quality_plot_style('max_angle',combined, vmin=low, vmax=high)

    for j, (data, boundary, full, zoom, join_marker) in enumerate(prepared):

        if label_extrema:
            angles = np.concatenate([row[3] for row in data])
            cmap, norm = quality_plot_style("max_angle", angles, vmin=low, vmax=high)
            block = outer[j].subgridspec(3, 3, height_ratios=(1, 1, .18),
                                         wspace=.19, hspace=.23)
        else:
            block=outer[j].subgridspec(2,3,wspace=.19,hspace=.25)

        if len(prepared)>1:

            bb=outer[j].get_position(fig)

            fig.text(.010,bb.y1+.08/h,f'({chr(97+j)})',fontsize=7,weight='bold')

        for i,row in enumerate(data):

            item=block[i//3,i%3].subgridspec(1,2,width_ratios=(1.28,1),wspace=.046)

            ax=fig.add_subplot(item[0,0])

            detail=fig.add_subplot(item[0,1])

            panel(ax,row,boundary,full,False,cmap,norm)

            panel(detail,row,boundary,zoom,True,cmap,norm, dense=j in dense_panels)
            if join_marker is not None:
                detail.plot(*join_marker.T, color='#b52645', linewidth=.76,
                            zorder=5, solid_capstyle='round')

            ax.set_title(row[0],fontsize=7.6,pad=1.5,x=.81)

            rect=Rectangle(zoom[0],*(zoom[1]-zoom[0]),fill=False,linestyle='--',

                           edgecolor='#121722',linewidth=.65,zorder=5)

            rect.set_path_effects([patheffects.withStroke(linewidth=1.35,foreground='white')])

            ax.add_patch(rect)

            detail.add_patch(Rectangle(zoom[0],*(zoom[1]-zoom[0]),fill=False,

                             edgecolor='#495465',lw=.45,zorder=5,clip_on=False))

        if label_extrema:
            band = block[2, :].get_position(fig)
            y = band.y0 + .055/h
            cax = fig.add_axes([.27, y, .46, .062/h])
            bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                               orientation="horizontal")
            label_angle_extrema(bar)
            bar.ax.tick_params(labelsize=7, length=2, pad=1)
            fig.text(.75, y + .031/h, "Maximum cell angle", va="center", fontsize=7)

    if not label_extrema:
        cax=fig.add_axes([.27,.122/h,.46,.062/h])

        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,

                         orientation='horizontal',ticks=np.linspace(norm.vmin, norm.vmax, 7 if angle_limits is not None else 4))

        bar.ax.tick_params(labelsize=7,length=2,pad=1)

        from matplotlib.ticker import FormatStrFormatter

        bar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))

        fig.text(.75,.149/h,'Maximum angle (deg)',va='center',fontsize=7)

    fig.savefig(path, dpi=460)

    plt.close(fig)



def boundaries(path):

    labels=('Airfoil thickness','Inner-arc offset','Roof height','Notch depth',

            'Channel constriction','Protrusion height')

    fig,axs=plt.subplots(2, 3, figsize=(7.15, 2.33))

    r=np.linspace(0,1,401)

    for i,(k,ax) in enumerate(zip(CASES,axs.flat)):

        case=CONFIG[f'{k}_ext_1_500_41_41']

        a,_=create_geometry(2,case,SMALL_PARAMETERS[k])

        b,_=create_geometry(2,case,max(case['values']))

        names=('bottom','top') if i==0 else ('bottom','right','top','left')

        lo={n:np.asarray(a.curves()[n].evaluate(r)) for n in names}

        hi={n:np.asarray(b.curves()[n].evaluate(r)) for n in names}

        for n in names:

            ax.plot(*hi[n].T,color='#123854',linewidth=1.2)

            if not np.allclose(lo[n],hi[n]):

                ax.plot(*lo[n].T,color='#7695a9',linestyle=(0,(4,2)),linewidth=.9)

        if i==0:

            moving=max(names,key=lambda n:np.linalg.norm(hi[n]-lo[n],axis=1).max())

            options=[(moving,int(np.argmax(hi[moving][:,1]))),(moving,int(np.argmin(hi[moving][:,1])))]

        else:

            varying=('bottom',) if i==1 else ('top',) if i in (2,3) else ('bottom','top')

            options=[(n,len(r)//2) for n in varying]

            if k == 'tri_p':

                options=[('bottom', int(np.argmin(hi['bottom'][:,1]))),

                         ('top', int(np.argmax(hi['top'][:,1])))]

        for n,idx in options:

            assert np.linalg.norm(lo[n][idx]-hi[n][idx])>1e-4

            ax.annotate('',xy=hi[n][idx],xytext=lo[n][idx],

                        arrowprops=dict(arrowstyle='-|>',color='#9c2d24',linewidth=1.35,mutation_scale=9,shrinkA=0,shrinkB=0),

                        zorder=5)

        ax.set_title(f'({chr(97+i)}) {labels[i]}',fontsize=7.6,weight='semibold',pad=3,color='#123854')

        ax.set_aspect('equal'); ax.margins(.075); ax.axis('off')

    fig.subplots_adjust(left=.025,right=.975,top=.93,bottom=.02,wspace=.15,hspace=.28)

    fig.savefig(path, dpi=480)

    plt.close(fig)





MANUSCRIPT_FIGURES = ROOT / "paper" / "IEEE" / "figures"





def convert_pdf_assets(output):

    """Rasterize the archived sources for the architecture and stress figure."""

    for source, destination, pixels in (

        ("hmonet_current_architecture.pdf", "fig01_hmonet_architecture", 5000),


    ):

        subprocess.run(

            ["pdftoppm", "-png", "-singlefile", "-scale-to", str(pixels),

             str(MANUSCRIPT_FIGURES / source), str(output / destination)],

            check=True,

        )






def refinement(output, *, angle_limits=None, label_extrema=False, case='air_t'):
    """Plot local maximum cell angles in the same physical window at each resolution."""
    from matplotlib.collections import PolyCollection
    from src.evaluation.quality_output import quad_quality_fields

    dataset = f"{case}_ext_1_500_41_41"
    value = f"{max(CONFIG[dataset]['values']):g}"
    archive = ROOT / "outputs/results/2D" / dataset
    high_resolution = ROOT / "outputs/reports/2D/mesh_refinement/2D" / dataset
    if case == "air_t":
        bounds = np.array([[-0.625, -0.105], [-0.395, 0.125]])
    else:
        _, _, _, bounds, _ = read_case(case)
    panels = []
    for n in (101, 201, 401, 801):
        base = high_resolution if n == 801 else archive
        path = formal_hmonet_artifact(base / f"{n}x{n}" / value, "HMONet/CCAP/raw/mesh.npy")
        points = np.load(path).reshape(n, n, 2)
        fields, mesh = quad_quality_fields(points.reshape(-1, 2), n, n, ["max_angle"])
        cells = mesh.vertices[mesh.faces]
        in_frame = np.all((cells.max(axis=1) >= bounds[0]) &
                          (cells.min(axis=1) <= bounds[1]), axis=1)
        boundary = points[-1] if case == "air_t" else np.concatenate(
            (points[0], points[1:, -1], points[-1, -2::-1], points[-2::-1, 0])
        )
        panels.append((n, boundary, cells[in_frame], fields["max_angle"][in_frame]))

    angles = np.concatenate([panel[3] for panel in panels])
    if angle_limits is not None:
        low, high = angle_limits
    elif label_extrema:
        low, high = np.nanmin(angles), np.nanmax(angles)
    else:
        low = 5 * np.floor(np.nanmin(angles) / 5)
        high = 5 * np.ceil(np.nanmax(angles) / 5)
    cmap, norm = quality_plot_style("max_angle", angles, vmin=low, vmax=high)
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.36))
    fig.subplots_adjust(left=0.014, right=0.986, top=0.938, bottom=0.161,
                        hspace=0.17, wspace=0.06)
    for ax, (n, boundary, cells, values) in zip(axes.flat, panels):
        edge_width, edge_alpha = {
            101: (0.32, 0.85),
            201: (0.24, 0.75),
            401: (0.16, 0.60),
            801: (0.10, 0.50),
        }[n]
        if case == "vsc":
            edge_width *= 0.45
            edge_alpha *= 0.76
        quads = PolyCollection(cells, array=values, cmap=cmap, norm=norm,
                               edgecolors=(0.15, 0.18, 0.21, edge_alpha),
                               linewidths=edge_width)
        ax.add_collection(quads)
        ax.plot(*boundary.T, color="#b52335", lw=0.84, zorder=4)
        title = f"{n - 1} × {n - 1} cells"
        ax.set(xlim=bounds[:, 0], ylim=bounds[:, 1], aspect="equal",
               title=title, xticks=[], yticks=[])
        for edge in ax.spines.values():
            edge.set_linewidth(0.5)
    color_axis = fig.add_axes((0.18, 0.092, 0.64, 0.025))
    ticks = np.linspace(low, high, 7 if angle_limits is not None else 6).round().astype(int)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                       orientation="horizontal", ticks=ticks)
    if label_extrema:
        label_angle_extrema(bar)
    bar.ax.tick_params(length=2, pad=1, labelsize=7)
    bar.set_label("Maximum cell angle (°)", fontsize=8, labelpad=2)
    fig.savefig(output, dpi=600)
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--only", choices=("all", "quality", "boundaries", "pdf-assets", "tri", "refinement", "stress"),

                        default="all", help="Choose a figure set. The tri preview is generated separately.")

    parser.add_argument("--output-dir", type=Path, help="Output folder. Default: paper/IEEE/figures.")

    parser.add_argument("--refinement-case", choices=CASES, default="air_t",
                        help="Geometry for --only refinement (default: air_t).")

    args = parser.parse_args()

    if args.only == "tri" and args.output_dir is None:

        parser.error("--only tri requires --output-dir")

    output = args.output_dir or MANUSCRIPT_FIGURES

    output.mkdir(parents=True, exist_ok=True)



    if args.only in {"all", "pdf-assets"}:

        convert_pdf_assets(output)

    if args.only in {"all", "boundaries"}:

        boundaries(output / "fig02_2d_boundaries.png")

    if args.only in {"all", "quality"}:

        for i in range(3):

            keys = CASES[2*i:2*i+2]

            pair = [read_case(key) for key in keys]

            comparison(pair, output / f"fig{4+i:02d}_max_angle.png", label_extrema=True,
                       dense_panels=tuple(j for j, key in enumerate(keys) if key == "vsc"))

            for j, (key, prepared) in enumerate(zip(keys, pair)):

                comparison([prepared], output / f"fig{4+i:02d}{chr(97+j)}_{key}_max_angle.png",
                           label_extrema=True, dense_panels=(0,) if key == "vsc" else ())

    if args.only in {"all", "stress"}:
        for key, filename in (("gsp_a", "fig16_gsp_stress.png"),
                              ("fca_a", "fig17_fca_stress.png")):
            comparison([read_case(key)], output / filename, label_extrema=True)

    if args.only == "refinement":
        case = args.refinement_case
        if case != "air_t" and args.output_dir is None:
            parser.error("--refinement-case other than air_t requires --output-dir")
        filename = "fig14_2d_refinement.png" if case == "air_t" else f"{case}_refinement.png"
        refinement(output / filename, label_extrema=True, case=case)

    if args.only == "tri":

        comparison([read_case("tri_p")], output / "tri_p_101_apex_max_angle.png")





if __name__ == "__main__":

    main()

