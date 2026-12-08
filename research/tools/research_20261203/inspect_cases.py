"""Check the controlled lighting information and illustrate the two changed real strip decisions."""
from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evidence import ROOT,OUT,PILOTS,read,save,table
from appearance_cues import relief,XX,YY
from depthfm_structure import SRC,STD,R33,DEST,affine,anchors,profiles,binoc_edges
from stereo_thin_structure import SECTION_FOOT


def lighting():
    rows=[]
    for seed in range(32):
        for sign in (1,-1):
            for mode in ("correct_light","swapped_light"):
                rgb,_,_,gt,local=relief(seed,sign,mode)
                gray=rgb[...,1].astype(float)
                def moment(x,y,mask):
                    weights=gray[mask]-gray[mask].mean()
                    return np.array([np.mean(weights*x[mask]),np.mean(weights*y[mask])])
                y,x=np.nonzero(local)
                u,v=XX-x.mean(),YY-y.mean()
                cx=95 if seed%2 else 540
                a,b=(XX-cx)/43,(YY-117)/43
                disk=a*a+b*b<.8
                vec=moment(u,v,local)
                light=moment(a,b,disk)
                score=float(vec@light/(np.linalg.norm(vec)*np.linalg.norm(light)))
                rows.append(dict(seed=seed,true_sign=sign,mode=mode,dot=score,estimated_sign=int(np.sign(score))))
    dest=OUT/"appearance-cues-001"
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/"lighting-observer.csv",rows)
    v={m:sum(r["estimated_sign"]==r["true_sign"] for r in rows if r["mode"]==m) for m in ("correct_light","swapped_light")}
    save(dest/"lighting-observer.json",dict(cases_per_arm=64,correct=v,assumptions="Known convex calibration sphere and target ROI. Uses only intensity moments in the two regions."))


def structure():
    cases=[("octogons1","rod"),("traproom1","print")]
    roster=read(SRC/"sites.json")
    fig,ax=plt.subplots(2,2,figsize=(8.6,5.6),layout="constrained",width_ratios=[1,1.9])
    with np.load(SRC/"profiles.npz") as saved:
        for i,(name,kind) in enumerate(cases):
            site=roster[name]["original"][0]
            assert site["kind"]==kind
            ident=f"{name}-original-00"
            with np.load(R33/"freeze-002"/(name+".npz")) as f:
                rgb=f["rgb"]
            hp=R33/"inference-001"/(name+".npz")
            if hp.exists():
                with np.load(hp) as p:
                    base=p["high"]
            else:
                base=np.load(DEST/"stereo-unidepth-replayed"/(name+".npy"))
            ds=cv2.resize(np.load(STD/"stereo"/(name+".npy")),(rgb.shape[1],rgb.shape[0]))
            a,b=affine(ds,base,anchors(base.shape))
            prof=profiles(np.maximum(.05,ds*a+b),site)
            lo,hi,line=[np.array(site[k]) for k in ("lo","hi","line")]
            y,x=(line,(lo+hi)//2) if site["axis"]=="x" else ((lo+hi)//2,line)
            cx,cy=int(np.median(x)),int(np.median(y))
            yy,xx=max(0,cy-29),max(0,cx-42)
            view=rgb[yy:cy+30,xx:cx+43]
            ax[i,0].imshow(view,interpolation="nearest")
            ax[i,0].plot(x-xx,y-yy,color="#ffcc20",alpha=.7,lw=1)
            ax[i,0].set_title(f"{name} | {kind}",fontsize=10)
            ax[i,0].axis("off")
            for label,q,color in (("Measured disparity (relative)",saved[ident+"/ref"],"#373d43"),("High-resolution UniDepth",saved[ident+"/direct_high"],"#bb583d"),("DepthFM",prof,"#197b6e")):
                width=hi-lo+1
                left=np.median(q[:,1:6],axis=1)
                rr=np.arange(len(width))[:,None]
                right=np.median(q[rr,SECTION_FOOT-1+width[:,None]+np.arange(3,8)],axis=1)
                strength=100*np.median(q-np.maximum(left,right)[:,None],axis=0)
                ax[i,1].plot(np.arange(q.shape[-1])-SECTION_FOOT,strength,label=label,color=color,lw=1.9)
            ax[i,1].axvspan(-.5,np.median(hi-lo)+.5,color="#9bb1ad",alpha=.18)
            ax[i,1].axhline(100*np.log1p(.03),color="#81878c",ls=":",lw=1)
            ax[i,1].set_ylabel("Foreground contrast\n(100 × log ratio)")
            ax[i,1].set_xlabel("Offset across strip (working pixels)")
            ax[i,1].spines[["top","right"]].set_visible(False)
    ax[0,1].legend(fontsize=8,frameon=False)
    fig.savefig(DEST/"two-real-structures.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    lighting()
    structure()

