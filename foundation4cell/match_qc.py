"""Visualize accepted and unmatched nuclei from an existing full-slide match."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from .io import open_slide, read_rgb, load_cells, resolve_slide_mpp
from .quick_train import load_cellvit, load_xenium, match_nuclei, _norm_id

CV_MATCH = "#00CFFF"
XE_MATCH = "#FFD43B"
CV_UNMATCH = "#FF5733"
XE_UNMATCH = "#E63BD5"
NO_REF = "#999999"


def xy_centroids(gdf):
    c = shapely.centroid(gdf.geometry.to_numpy())
    return np.column_stack([shapely.get_x(c), shapely.get_y(c)])


def add_lines(ax, geometries, color, width=.7):
    lines = []
    for geom in geometries:
        polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            if poly.geom_type == "Polygon":
                lines.append(np.asarray(poly.exterior.coords))
    if lines:
        ax.add_collection(LineCollection(lines, colors=color, linewidths=width))


def legend_item(color, label):
    return Line2D([0], [0], color=color, lw=2, label=label)


def savefig(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def validate_pairs(pairs, cv, xe, cvxy, audit):
    required = {"cellvit_pos","xenium_pos","cellvit_id","xenium_id","x","y",
                "match_iou","match_distance_um"}
    if not required.issubset(pairs.columns):
        raise ValueError(f"Saved match table missing {required-set(pairs.columns)}")
    if pairs.empty or pairs.cellvit_id.duplicated().any() or pairs.xenium_id.duplicated().any():
        raise ValueError("Expected nonempty one-to-one matches.")
    ci = pairs.cellvit_pos.to_numpy(dtype=np.int64)
    xi = pairs.xenium_pos.to_numpy(dtype=np.int64)
    if np.any(ci<0) or np.any(ci>=len(cv)) or np.any(xi<0) or np.any(xi>=len(xe)):
        raise ValueError("Saved polygon indices out of range.")
    if not np.array_equal(cv.cellvit_id.to_numpy()[ci],pairs.cellvit_id.to_numpy()):
        raise ValueError("CellViT polygon ordering changed; refusing to draw invalid pairs.")
    if not np.array_equal(xe.xenium_id.to_numpy()[xi],pairs.xenium_id.to_numpy()):
        raise ValueError("Xenium polygon ordering changed; refusing to draw invalid pairs.")
    if not np.allclose(cvxy[ci],pairs[["x","y"]].to_numpy(float),rtol=0,atol=1e-7):
        raise ValueError("Saved and current CellViT centroids differ.")
    for k,n in [("n_matched_pairs",len(pairs)),("n_cellvit_nuclei",len(cv)),("n_xenium_nuclei",len(xe))]:
        if int(audit[k]) != n:
            raise ValueError(f"Saved audit differs from current input: {k}")
    return ci,xi


def pick_rois(cvxy, xexy, cm, xm, pairs, roi_px, W, H, n_rois, manual):
    if manual:
        return [(f"manual_{i+1:02d}", np.asarray(c,dtype=float)) for i,c in enumerate(manual)]
    # Select a high-density matched region, regions rich in either unmatched
    # population, and a region with many relatively low-IoU accepted pairs.
    low = pairs.match_iou.to_numpy() <= pairs.match_iou.quantile(.25)
    sources = [
        ("matched_dense", cvxy[cm]),
        ("cellvit_unmatched_dense",cvxy[~cm]),
        ("xenium_unmatched_dense",xexy[~xm]),
        ("lower_iou_matches",pairs.loc[low,["x","y"]].to_numpy(float)),
    ]
    pools = []
    for name,xy in sources:
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy)==0:
            continue
        tiles,counts = np.unique(np.floor(xy/roi_px).astype(np.int64),axis=0,return_counts=True)
        order = np.argsort(-counts,kind="stable")
        centers = (tiles[order]+.5)*roi_px
        centers[:,0] = np.clip(centers[:,0], min(roi_px/2,W/2),max(W-roi_px/2,W/2))
        centers[:,1] = np.clip(centers[:,1], min(roi_px/2,H/2),max(H-roi_px/2,H/2))
        pools.append((name,centers))
    chosen=[]
    for rank in range(max((len(c) for _,c in pools),default=0)):
        for name,centers in pools:
            if rank>=len(centers):
                continue
            center=centers[rank]
            if any(np.max(np.abs(center-c))<.8*roi_px for _,c in chosen):
                continue
            chosen.append((name,center))
            if len(chosen)>=n_rois:
                return chosen
    return chosen


def overview(slide, cvxy, xexy, cm, xm, has_ref, pairs, rois, roi_px, out):
    W,H=slide.dimensions
    thumb=slide.get_thumbnail((1500,2000)).convert("RGB")
    fig,axes=plt.subplots(2,3,figsize=(16,14))
    for ax in axes.flat:
        ax.imshow(thumb,extent=(0,W,H,0),alpha=.88)
        ax.set_xlim(0,W); ax.set_ylim(H,0); ax.set_aspect("equal"); ax.axis("off")
    ax=axes[0,0]
    for i,(_,c) in enumerate(rois,1):
        ax.add_patch(Rectangle(c-roi_px/2,roi_px,roi_px,facecolor="none",edgecolor="#FF9500",lw=1.7))
        ax.text(*c,str(i),color="black",fontsize=9,bbox=dict(facecolor="#FF9500",pad=1,edgecolor="none"))
    ax.set_title("H&E | selected ROIs")
    def dots(ax,xy,mask,color,label,s=.5):
        ax.scatter(xy[mask,0],xy[mask,1],s=s,c=color,alpha=.75,linewidths=0,rasterized=True,label=label)
    dots(axes[0,1],cvxy,cm&has_ref,"#00A6B7","Matched + reference")
    dots(axes[0,1],cvxy,cm&~has_ref,NO_REF,"Matched, no reference")
    dots(axes[0,1],cvxy,~cm,CV_UNMATCH,"Unmatched")
    axes[0,1].set_title(f"CellViT | {cm.sum():,}/{len(cm):,} matched")
    axes[0,1].legend(loc="lower center",fontsize=7,markerscale=4,framealpha=.9)
    dots(axes[0,2],xexy,xm,"#079A80","Matched")
    dots(axes[0,2],xexy,~xm,XE_UNMATCH,"Unmatched")
    axes[0,2].set_title(f"Xenium nuclei | {xm.sum():,}/{len(xm):,} matched")
    axes[0,2].legend(loc="lower center",fontsize=7,markerscale=4,framealpha=.9)
    dots(axes[1,0],cvxy,~cm,CV_UNMATCH,"Unmatched",s=1.0)
    axes[1,0].set_title(f"Unmatched CellViT | {int((~cm).sum()):,}")
    dots(axes[1,1],xexy,~xm,XE_UNMATCH,"Unmatched",s=1.0)
    axes[1,1].set_title(f"Unmatched Xenium | {int((~xm).sum()):,}")
    im=axes[1,2].scatter(pairs.x,pairs.y,c=pairs.match_iou,cmap="viridis",vmin=0,vmax=1,s=.8,linewidths=0,rasterized=True)
    axes[1,2].set_title("Accepted pairs | polygon IoU")
    fig.colorbar(im,ax=axes[1,2],fraction=.036,pad=.02)
    fig.suptitle("Whole-slide nucleus matching | H&E coordinates",fontsize=15)
    fig.tight_layout()
    savefig(fig,out/"wsi_matching_overview.png")


def roi_panel(slide,cv,xe,cvxy,xexy,cm,xm,ci,xi,ctree,xtree,center,roi_px,mpp,name,index,out):
    W,H=slide.dimensions
    x0=max(0,int(np.floor(center[0]-roi_px/2)))
    y0=max(0,int(np.floor(center[1]-roi_px/2)))
    x1=min(W,int(np.ceil(center[0]+roi_px/2)))
    y1=min(H,int(np.ceil(center[1]+roi_px/2)))
    if x1<=x0 or y1<=y0:
        raise ValueError("ROI is outside WSI.")
    region=box(x0,y0,x1,y1)
    cidx=np.sort(ctree.query(region,predicate="intersects"))
    xidx=np.sort(xtree.query(region,predicate="intersects"))
    cgeo=cv.geometry.to_numpy(); xgeo=xe.geometry.to_numpy()
    img=read_rgb(slide,x0,y0,x1-x0,y1-y0)
    stem=f"roi_{index:02d}_{name}"
    img.save(out/f"{stem}_he.png")
    fig,axes=plt.subplots(2,3,figsize=(15,10))
    for ax in axes.flat:
        ax.imshow(img,extent=(x0,x1,y1,y0))
        ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.set_aspect("equal");ax.axis("off")
    axes[0,0].set_title("H&E")
    add_lines(axes[0,1],cgeo[cidx[cm[cidx]]],CV_MATCH)
    add_lines(axes[0,1],cgeo[cidx[~cm[cidx]]],CV_UNMATCH,1.)
    axes[0,1].set_title(f"CellViT | {cm[cidx].sum()} matched / {len(cidx)}")
    add_lines(axes[0,2],xgeo[xidx[xm[xidx]]],XE_MATCH)
    add_lines(axes[0,2],xgeo[xidx[~xm[xidx]]],XE_UNMATCH,1.)
    axes[0,2].set_title(f"Xenium | {xm[xidx].sum()} matched / {len(xidx)}")
    # Overlay both polygons for accepted pairs; lines connect their centroids.
    add_lines(axes[1,0],cgeo[cidx[cm[cidx]]],CV_MATCH)
    add_lines(axes[1,0],xgeo[xidx[xm[xidx]]],XE_MATCH)
    local=np.isin(ci,cidx)&np.isin(xi,xidx)
    if local.any():
        seg=np.stack([cvxy[ci[local]],xexy[xi[local]]],axis=1)
        axes[1,0].add_collection(LineCollection(seg,colors="white",linewidths=.45,alpha=.7))
    axes[1,0].set_title("Accepted pairs | both contours + center links")
    add_lines(axes[1,1],cgeo[cidx[~cm[cidx]]],CV_UNMATCH,1.2)
    axes[1,1].set_title(f"Unmatched CellViT | {int((~cm[cidx]).sum())}")
    add_lines(axes[1,2],xgeo[xidx[~xm[xidx]]],XE_UNMATCH,1.2)
    axes[1,2].set_title(f"Unmatched Xenium | {int((~xm[xidx]).sum())}")
    # Calibrated physical scale bar.
    sx=x0+.05*(x1-x0);sy=y1-.05*(y1-y0)
    bar_um=min(50.,(x1-x0)*mpp*.25)
    axes[0,0].plot([sx,sx+bar_um/mpp],[sy,sy],c="black",lw=4,solid_capstyle="butt")
    axes[0,0].text(sx,sy-.025*(y1-y0),f"{bar_um:g} µm",fontsize=8,color="white",
                   bbox=dict(facecolor="black",alpha=.65,pad=1))
    fig.legend(handles=[legend_item(CV_MATCH,"Matched CellViT"),legend_item(XE_MATCH,"Matched Xenium"),
                        legend_item(CV_UNMATCH,"Unmatched CellViT"),legend_item(XE_UNMATCH,"Unmatched Xenium")],
               loc="lower center",ncol=4,frameon=False)
    fig.suptitle(f"ROI {index:02d} | {name.replace('_',' ')} | level-0 polygons",fontsize=14)
    fig.tight_layout(rect=(0,.045,1,.96))
    savefig(fig,out/f"{stem}_comparison.png")
    return dict(roi=index,selection=name,left=x0,top=y0,right=x1,bottom=y1,
                n_cellvit=len(cidx),n_cellvit_matched=int(cm[cidx].sum()),
                n_xenium=len(xidx),n_xenium_matched=int(xm[xidx].sum()),
                n_complete_pairs_in_roi=int(local.sum()))


def quality(pairs,audit,out):
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].hist(pairs.match_iou,bins=np.linspace(0,1,41),color="#4086AF")
    axes[0].axvline(audit["thresholds"]["min_iou"],c="#C64732",ls="--",label="Acceptance threshold")
    axes[0].set(xlabel="Polygon IoU",ylabel="Accepted pairs",title=f"Median IoU = {pairs.match_iou.median():.3f}")
    axes[0].legend(fontsize=7)
    axes[1].hist(pairs.match_distance_um,bins=40,color="#159A83")
    axes[1].axvline(audit["thresholds"]["max_dist_um"],c="#C64732",ls="--")
    axes[1].set(xlabel="Centroid distance (µm)",ylabel="Accepted pairs",title=f"Median distance = {pairs.match_distance_um.median():.2f} µm")
    counts=pd.Series(audit["status_counts"],dtype=int).sort_values()
    axes[2].barh(counts.index,counts.values,color=["#159A83" if k=="Matched" else "#D27850" for k in counts.index])
    axes[2].set(xlabel="CellViT nuclei",title="Matching status (first rejection reason)")
    for i,v in enumerate(counts.values):
        axes[2].text(v,i,f" {v:,}",va="center",fontsize=8)
    axes[2].set_xlim(0,max(counts.values)*1.22)
    fig.tight_layout()
    savefig(fig,out/"matching_quality.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hest-root",required=True)
    p.add_argument("--slide-id",default="TENX191")
    p.add_argument("--match-dir",required=True,help="Existing cellvit_nucleus crop-center output")
    p.add_argument("--out",required=True)
    p.add_argument("--reference-cells",help="Override original reference manifest path")
    p.add_argument("--slide")
    p.add_argument("--cellvit-seg")
    p.add_argument("--xenium-seg")
    p.add_argument("--n-rois",type=int,default=4)
    p.add_argument("--roi-um",type=float,default=250.)
    p.add_argument("--roi-center",type=float,nargs=2,action="append",metavar=("X","Y"))
    p.add_argument("--recompute-status",action="store_true",help="Re-run matching with saved thresholds; verify pairs and export individual CellViT rejection reasons.")
    a=p.parse_args()
    if a.n_rois<1 or not np.isfinite(a.roi_um) or a.roi_um<=0:
        p.error("Positive ROI count and size required.")
    root,md,out=Path(a.hest_root),Path(a.match_dir),Path(a.out)
    meta=json.loads((md/"metadata.json").read_text())
    audit=json.loads((md/"audit.json").read_text())
    if meta.get("center_source")!="cellvit_nucleus" or str(meta.get("slide_id"))!=a.slide_id:
        raise ValueError("Expected matching output for the requested CellViT-centered slide.")
    ref=load_cells(a.reference_cells or meta["reference_cells"])
    selected=load_cells(md/"cells.parquet")
    if set(ref.slide_id.astype(str))!={a.slide_id} or set(selected.slide_id.astype(str))!={a.slide_id}:
        raise ValueError("Reference/crop manifest slide mismatch.")
    ref_ids=set(ref.cell_id.map(_norm_id)); selected_ids=set(selected.cell_id.map(_norm_id))
    if len(ref_ids)!=len(ref) or len(selected_ids)!=len(selected):
        raise ValueError("Duplicate normalized reference IDs.")
    pairs=pd.read_parquet(md/"matched_nuclei.parquet")
    pairs["xenium_id"]=pairs.xenium_id.map(_norm_id)
    cv=load_cellvit(Path(a.cellvit_seg or meta["cellvit_seg"]))
    xe,_,_=load_xenium(Path(a.xenium_seg or meta["xenium_seg"]),ref_ids)
    cvxy,xexy=xy_centroids(cv),xy_centroids(xe)
    ci,xi=validate_pairs(pairs,cv,xe,cvxy,audit)
    cm=np.zeros(len(cv),bool);xm=np.zeros(len(xe),bool)
    cm[ci]=True;xm[xi]=True
    pair_ref=pairs.xenium_id.isin(ref_ids).to_numpy()
    if set(pairs.loc[pair_ref,"xenium_id"])!=selected_ids:
        raise ValueError("Saved crop manifest does not equal matched reference IDs.")
    has_ref=np.zeros(len(cv),bool);has_ref[ci]=pair_ref
    cv_status=np.where(cm,"Matched","Unmatched").astype(object)
    slide_path=a.slide or meta["slide"]
    slide,_,_=open_slide(slide_path,1.)
    try:
        mx,my,_=resolve_slide_mpp(slide,slide_path,a.slide_id,root)
        if not np.allclose([mx,my],[meta["mpp_x"],meta["mpp_y"]],rtol=1e-8,atol=0):
            raise ValueError("MPP differs from saved matching calibration.")
        if a.recompute_status:
            again,_,status,_=match_nuclei(cv,xe,mx,**audit["thresholds"])
            keys=["cellvit_id","xenium_id"]
            if not again[keys].sort_values(keys).reset_index(drop=True).equals(pairs[keys].sort_values(keys).reset_index(drop=True)):
                raise ValueError("Recomputed pairs differ from saved matching; check inputs.")
            cv_status=status
        out.mkdir(parents=True,exist_ok=True)
        ctable=pd.DataFrame(dict(cellvit_id=cv.cellvit_id,cellvit_original=cv.cellvit_original,
                       x=cvxy[:,0],y=cvxy[:,1],matched=cm,status=cv_status,matched_reference=has_ref))
        ctable=ctable.merge(pairs[["cellvit_id","xenium_id","match_iou","match_distance_um"]],
                            on="cellvit_id",how="left",validate="one_to_one")
        xtable=pd.DataFrame(dict(xenium_id=xe.xenium_id,x=xexy[:,0],y=xexy[:,1],
                       matched=xm,has_reference=xe.xenium_id.isin(ref_ids)))
        xtable=xtable.merge(pairs[["xenium_id","cellvit_id","match_iou","match_distance_um"]],
                            on="xenium_id",how="left",validate="one_to_one")
        ctable.to_parquet(out/"cellvit_matching_status.parquet",index=False)
        xtable.to_parquet(out/"xenium_matching_status.parquet",index=False)
        ctable.loc[~cm].to_csv(out/"unmatched_cellvit.csv",index=False)
        xtable.loc[~xm].to_csv(out/"unmatched_xenium.csv",index=False)
        pairs.assign(has_reference=pair_ref).to_csv(out/"accepted_pairs.csv",index=False)
        refcheck=ref[["cell_id","x","y"]].copy()
        refcheck["cell_id"]=refcheck.cell_id.map(_norm_id)
        refcheck["has_valid_nucleus"]=refcheck.cell_id.isin(set(xe.xenium_id))
        refcheck["matched_reference"]=refcheck.cell_id.isin(selected_ids)
        refcheck.loc[~refcheck.matched_reference].to_csv(out/"reference_not_selected.csv",index=False)
        bytype=ctable.groupby("cellvit_original").agg(n_total=("matched","size"),
                    n_matched=("matched","sum"),n_matched_reference=("matched_reference","sum"))
        bytype["n_unmatched"]=bytype.n_total-bytype.n_matched
        bytype["match_rate"]=bytype.n_matched/bytype.n_total
        bytype.to_csv(out/"cellvit_match_rate_by_class.csv")
        summary=dict(n_cellvit=len(cv),n_xenium_nuclei=len(xe),n_reference_cells=len(ref),
                     n_accepted_pairs=len(pairs),n_matched_reference=len(selected),
                     n_matched_without_reference=int((~pair_ref).sum()),
                     n_unmatched_cellvit=int((~cm).sum()),n_unmatched_xenium=int((~xm).sum()),
                     n_reference_without_valid_nucleus=int((~refcheck.has_valid_nucleus).sum()),
                     n_reference_with_nucleus_but_unmatched=int((refcheck.has_valid_nucleus&~refcheck.matched_reference).sum()),
                     cellvit_match_rate=float(cm.mean()),xenium_match_rate=float(xm.mean()),
                     reference_retention=float(len(selected)/len(ref)),median_iou=float(pairs.match_iou.median()),
                     median_distance_um=float(pairs.match_distance_um.median()),
                     cellvit_status_counts=audit["status_counts"],individual_reasons_recomputed=a.recompute_status,
                     note="Unmatched means no accepted one-to-one polygon pair; it does not establish a false positive or false negative.")
        (out/"matching_summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))
        roi_px=a.roi_um/mx
        W,H=slide.dimensions
        if roi_px>10000:
            raise ValueError("ROI too large for native-resolution plotting; reduce --roi-um.")
        rois=pick_rois(cvxy,xexy,cm,xm,pairs,roi_px,W,H,a.n_rois,a.roi_center)
        overview(slide,cvxy,xexy,cm,xm,has_ref,pairs,rois,roi_px,out)
        quality(pairs,audit,out)
        ctree=STRtree(cv.geometry.to_numpy());xtree=STRtree(xe.geometry.to_numpy())
        records=[]
        for i,(name,center) in enumerate(rois,1):
            row=roi_panel(slide,cv,xe,cvxy,xexy,cm,xm,ci,xi,ctree,xtree,center,roi_px,mx,name,i,out)
            records.append(row)
            print(f"[ROI {i:02d}] {name} | CellViT {row['n_cellvit_matched']}/{row['n_cellvit']} | Xenium {row['n_xenium_matched']}/{row['n_xenium']}")
        pd.DataFrame(records).to_csv(out/"roi_summary.csv",index=False)
        print(f"[DONE] {out}")
    finally:
        slide.close()


if __name__=="__main__":
    main()
