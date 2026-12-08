"""Test corroborated DepthFM detail against sharpening on identical and independently chosen pixels."""
import sys
from pathlib import Path
import cv2
import numpy as np

from evidence import ROOT,PILOTS,OUT,read,save,table,by_group,interval,digest
from depthfm_score import CI,CFG,DETAIL,DEST,anchors,aligned,datasets,checked_map,edge_ledger,field,flat_rgb_pixels

SAVE=OUT/"depthfm-guard-001"


def select(mask,weights,budget):
    pool=np.flatnonzero(mask)
    keep=pool[np.argsort(-weights.ravel()[pool],kind="stable")[:budget]]
    return keep


def shifted(base,high,ix):
    delta=np.zeros(base.shape,dtype="float32")
    delta.flat[ix]=np.clip(high.ravel()[ix],-np.log(1.2),np.log(1.2))
    return base*np.exp(delta)


def methods(base,donor):
    region=np.zeros(base.shape,bool)
    region[CI]=True
    budget=int(region.sum()*.02)
    hipass=lambda d:np.log(d)-cv2.GaussianBlur(np.log(d),(0,0),3)
    hb,hd=hipass(base),hipass(donor)
    difference=hd-hb
    # Only strengthen a structure already supported by the base. The update
    # must agree in sign and be larger in the donor. No RGB or depth labels.
    eligible=region & (np.abs(hb)>=np.log1p(.015)) & (difference*hb>0)
    ix=select(eligible,abs(difference),budget)
    cheap=select(region,abs(hb),len(ix))
    return dict(strict=base,guarded=shifted(base,difference,ix),
                exact_pixels_base_detail=shifted(base,hb,ix),base_only=shifted(base,hb,cheap)),len(ix)


def main():
    SAVE.mkdir(parents=True,exist_ok=True)
    plan=dict(development="the two existing 60-scene model comparisons from NYU were used to design this gate",
              external="apply single frozen rule on 100 iBims images; measure all 11 scene types and also image-weighted scores",
              uptake="Against base-only sharpening at equal edge count: positive paired 95% lower bound for measured-edge recall; precision loss no larger than 1 pp and increase of false edges on flat texture no larger than 0.05 pp at 95% CI bounds.",
              budget=.02,support_ratio=1.015,sigma=3,clip_ratio=1.2,code=digest(Path(__file__)))
    save(SAVE/"design.json",plan)
    use={i for p in PILOTS.glob("nyu-model-complement*-001") for i in read(p/"result.json")["ids"]}
    led=[]
    for ds in ("nyu","ibims"):
        for case in datasets(ds):
            _,name,group,rgb,raw,strict,g,s,_=case
            if ds=="nyu" and int(name) not in use:
                continue
            fm,_=checked_map(ds,name,rgb)
            grid=np.zeros(raw.shape,bool)
            grid[CI]=anchors(raw[CI].shape)
            donor,_=aligned(fm,raw,grid)
            options,k=methods(strict,donor)
            g,s=g[CI],s[CI]
            lo=.5 if ds=="ibims" else .001
            valid=np.isfinite(g)&(g>=lo)&(g<=10)
            com=valid&np.isfinite(s)&(s>=lo)&(s<=10)
            flat=flat_rgb_pixels(rgb[CI],s,com,CFG)
            fixed,equal=edge_ledger(options,field(g,valid),field(s,com),flat,valid)
            for m,z in options.items():
                for mode,stats in (("fixed",fixed[m]),("equal",equal[m])):
                    led.append(dict(dataset=ds,image=name,group=group,method=m,mode=mode,pixels=k,
                       sensor_absrel=float(np.mean(abs(z[CI][com]/s[com]-1))),**stats))
    table(SAVE/"by-image.csv",led)
    summary={}
    for ds in ("nyu","ibims"):
        for mode in ("fixed","equal"):
            slice_=[r for r in led if r["dataset"]==ds and r["mode"]==mode]
            ref={r["image"]:r for r in slice_ if r["method"]=="base_only"}
            for m in ("strict","guarded","base_only","exact_pixels_base_detail"):
                v=[r for r in slice_ if r["method"]==m]
                stats={}
                for k,a,b in (("recall","hit_confirm","confirmed"),("precision","hit_pred","pred"),("flat_false","flat_false","flat_chances"),("absrel","sensor_absrel",None)):
                    def series(row):
                        return row[a]/row[b] if b else row[a]
                    items=[r for r in v if b is None or (r[b] and ref[r["image"]][b])]
                    g=[r["group"] for r in items]
                    values=[series(r) for r in items]
                    d=[series(r)-series(ref[r["image"]]) for r in items]
                    stats[k]=dict(group=float(by_group(values,g).mean()),image=float(np.mean(values)),count=len(items),
                                  vs_base_sharpen=interval(by_group(d,g)))
                summary[f"{ds}/{mode}/{m}"]=stats
    save(SAVE/"result.json",summary)


if __name__=="__main__":
    main()

