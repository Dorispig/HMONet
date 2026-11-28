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
from src.evaluation.quality_output import quality_plot_style
from src.utils.visualize import plot_quad_mesh_colored_smooth
from src.evaluation.configuration import create_geometry

CASES=('air_t','esa','rse','run','vsc','tri_p')
METHODS=(('TFI','TFI'),('PDE-Winslow','PDE'),('MeshONet','MeshONet/direct'),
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
        p=base/folder/'grid_quality'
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


def panel(ax,data,boundary,bounds,local,cmap,norm):
    _,vertices,faces,values=data
    plot_quad_mesh_colored_smooth(vertices,faces,values,ax=ax,cmap=cmap,norm=norm,
                                 edgecolor='#30343a' if local else 'none',
                                 linewidth=.19 if local else 0)
    ax.plot(*boundary.T,color='#151822',linewidth=.37,alpha=.85,zorder=3)
    ax.set(xlim=bounds[:,0],ylim=bounds[:,1],aspect='equal')
    ax.axis('off')

def comparison(prepared, path):
    h=1.78*len(prepared)+.28
    fig=plt.figure(figsize=(7.12,h))
    outer=fig.add_gridspec(len(prepared),1,left=.009,right=.992,bottom=.275/h,
                         top=1-.16/h,hspace=.18)
    combined=np.concatenate([d[3] for data,*_ in prepared for d in data])
    cmap,norm=quality_plot_style('max_angle',combined)
    for j, (data, boundary, full, zoom, join_marker) in enumerate(prepared):
        block=outer[j].subgridspec(2,3,wspace=.19,hspace=.25)
        if len(prepared)>1:
            bb=outer[j].get_position(fig)
            fig.text(.010,bb.y1+.08/h,f'({chr(97+j)})',fontsize=7,weight='bold')
        for i,row in enumerate(data):
            item=block[i//3,i%3].subgridspec(1,2,width_ratios=(1.28,1),wspace=.046)
            ax=fig.add_subplot(item[0,0])
            detail=fig.add_subplot(item[0,1])
            panel(ax,row,boundary,full,False,cmap,norm)
            panel(detail,row,boundary,zoom,True,cmap,norm)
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
    cax=fig.add_axes([.27,.122/h,.46,.062/h])
    bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,
                     orientation='horizontal',ticks=np.linspace(norm.vmin,norm.vmax,4))
    bar.ax.tick_params(labelsize=7,length=2,pad=1)
    from matplotlib.ticker import FormatStrFormatter
    bar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    fig.text(.75,.149/h,'Maximum angle (deg)',va='center',fontsize=7)
    fig.savefig(path, dpi=460)
    plt.close(fig)

def boundaries(path):
    labels=('Airfoil thickness','Inner-arc offset','Roof height','Notch depth',
            'Channel constriction','Protrusion height')
    fig,axs=plt.subplots(3, 2, figsize=(3.45, 3.45))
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
        ax.set_title(f'({chr(97+i)}) {labels[i]}',fontsize=7.6,weight='semibold',pad=3)
        ax.set_aspect('equal'); ax.margins(.075); ax.axis('off')
    fig.subplots_adjust(left=.025,right=.975,top=.93,bottom=.02,wspace=.15,hspace=.28)
    fig.savefig(path, dpi=480)
    plt.close(fig)


MANUSCRIPT_FIGURES = ROOT / "paper" / "figures"


def convert_pdf_assets(output):
    """Rasterize the archived sources for the architecture and stress figure."""
    for source, destination, pixels in (
        ("hmonet_current_architecture.pdf", "fig01_hmonet_architecture", 5000),
        ("gsp_stress_six_methods.pdf", "fig20_gsp_stress", 3200),
    ):
        subprocess.run(
            ["pdftoppm", "-png", "-singlefile", "-scale-to", str(pixels),
             str(MANUSCRIPT_FIGURES / source), str(output / destination)],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "quality", "boundaries", "pdf-assets", "tri"),
                        default="all", help="Choose a figure set. The tri preview is generated separately.")
    parser.add_argument("--output-dir", type=Path, help="Output folder. Default: paper/figures.")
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
            comparison(pair, output / f"fig{4+i:02d}_max_angle.png")
            for j, (key, prepared) in enumerate(zip(keys, pair)):
                comparison([prepared], output / f"fig{4+i:02d}{chr(97+j)}_{key}_max_angle.png")
    if args.only == "tri":
        comparison([read_case("tri_p")], output / "tri_p_101_apex_max_angle.png")


if __name__ == "__main__":
    main()
