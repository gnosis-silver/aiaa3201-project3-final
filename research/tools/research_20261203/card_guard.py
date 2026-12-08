"""Preserve unsupported foreground during sparse-depth propagation on iBims-1 and ETH3D."""
from collections import defaultdict
from pathlib import Path
import re
import sys

import cv2
import numpy as np

from evidence import ROOT,OUT,read,save,digest,csvrows,table,by_group,interval
sys.path[:0]=[str(ROOT/"tools/research_20261202"),str(ROOT/"tools/research_pilots_20261127")]
from card import FIXED_DISTANCES,REFERENCE_TIE,CROP,OPT,clicks_from_rgb,placement,query_grid,interpolate
from mono import ibims_images
from pilot_io import FORMAL
from protocol import calibration
from nyu import CHECKPOINT,inference
from tum_shared_frames import boot
from stereo_choice import parse_middlebury_calibration,read_pfm,legacy

DEST=OUT/"card-foreground-001"
PREV=ROOT/"outputs/part3/independent-evaluation-20261202"
cv2.setNumThreads(2)


def inputs(ds):
    entry=next(m for m in read(FORMAL/"FROZEN_PLAN.json")["methods"] if m["id"]=="strict003")
    assert digest(ROOT/entry["source"])==entry["sha256"]
    correction=read(ROOT/entry["source"])["model"]
    if ds=="ibims":
        for name,d,truth in ibims_images():
            k=np.asarray(d["calib"]).T
            rgb=d["rgb"]
            raw=np.load(PREV/"raw-ibims"/(name+".npy"))
            yield name,name.rsplit("_",1)[0],rgb,calibration.apply(raw,correction,rgb),truth,truth,dict(fx=k[0,0],fy=k[1,1])
        return
    net,_=boot(CHECKPOINT)
    for path in sorted(p.parent for p in (ROOT/"sources/datasets/eth3d-two-view").glob("*/calib.txt")):
        c=parse_middlebury_calibration(path/"calib.txt")
        left,right=[cv2.imread(str(path/f"im{i}.png"),0) for i in (0,1)]
        h,w=left.shape
        fb=c["focal_px"]*c["baseline"]/1000.
        n=max(16,16*int(np.ceil(max(0,fb/.4-c["doffs"])/16)))
        _,_,(_,disp),_=legacy(left,right,dict(c,ndisp=n),"reflect101",1.,2)
        ix=np.ix_(np.minimum(((np.arange(480)+.5)*h/480).astype(int),h-1),np.minimum(((np.arange(640)+.5)*w/640).astype(int),w-1))
        readings=np.where(disp>0,fb/np.maximum(disp+c["doffs"],1e-6),0)[ix]
        gt=read_pfm(path/"disp0GT.pfm").squeeze()
        mask=cv2.imread(str(path/"mask0nocc.png"),0)
        good=(mask==255)&np.isfinite(gt)&(gt>0)&(np.arange(w)-gt>=0)
        truth=np.where(good,fb/np.maximum(gt+c["doffs"],1e-6),0)[ix]
        rgb=cv2.cvtColor(cv2.resize(left,(640,480)),cv2.COLOR_GRAY2RGB)
        raw,_=inference(net,rgb)
        yield path.name,re.sub(r"_\d+[ls]$","",path.name),rgb,calibration.apply(raw,correction,rgb),truth,readings,dict(fx=c["focal_px"]*640/w,fy=c["focal_px"]*480/h)


def guards(rgb,p,at,readings):
    basic,_=interpolate(rgb,p,at,readings,"guided_idw")
    residual,_=interpolate(rgb,p,at,readings,"residual_idw")
    known=np.isfinite(readings)
    y,x=np.unravel_index(at[known],p.shape)
    yy,xx=np.indices(p.shape)
    near_mask=np.zeros_like(p,bool)
    if len(x):
        nearest=np.argsort((xx[...,None]-x)**2+(yy[...,None]-y)**2,axis=-1,kind="stable")[...,:4]
        near_mask=p*1.05 < np.min(p[y,x][nearest],axis=-1)
    closed=cv2.morphologyEx(p.astype("float32"),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    out=dict(base=p,residual=residual,guided=basic)
    for name,mask in (("keep_all",np.ones_like(p,bool)),("local_shape",closed>p*1.05),("query_support",near_mask),
                      ("both_cues",(closed>p*1.05)&near_mask)):
        result=np.where(mask & (basic>p),p,basic)
        result[y,x]=readings[known]
        out[name]=result
    return out


def main(ds):
    DEST.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(OPT["seed"])
    old=csvrows(PREV/f"card-{ds}-placements.csv")
    first=lambda r:r.get("image",r.get("scene"))
    old={(first(r),r["click"],float(r["z"])):r for r in old if r["method"]=="guided_idw" and r.get("policy","grid")=="grid"}
    rows=[]
    for name,group,rgb,prior,truth,supply,camera in inputs(ds):
        for click,point in clicks_from_rgb(rgb).items():
            for z in (1.5,2.,3.):
                op=next(k for k,v in FIXED_DISTANCES.items() if v==z)
                _,_,(x0,y0,x1,y1)=placement(prior,point,op,camera)
                roi=np.s_[max(y0,CROP[1]):min(y1,CROP[3]),max(x0,CROP[0]):min(x1,CROP[2])]
                ref,p,st=truth[roi],prior[roi],supply[roi]
                ok=(ref>=.5)&(ref<=10)&(abs(ref-z)>REFERENCE_TIE)
                if not ok.any():
                    continue
                at=query_grid(p.shape)
                if ds=="ibims":
                    rng.permutation(ref.size)
                    noise=rng.normal(size=ref.size)[at]*OPT["sigma_m"]
                else:
                    noise=0.
                values=st.ravel()[at]
                values=np.where((values>=.5)&(values<=10),values+noise,np.nan)
                for m,d in guards(rgb[roi],p,at,values).items():
                    actual=ref<z
                    miss=int((ok&actual&(d>=z)).sum())
                    over=int((ok&~actual&(d<z)).sum())
                    if m=="guided":
                        prior_row=old[name,click,z]
                        assert [miss,over]==[int(prior_row[k]) for k in ("miss","over")],(name,click,z,miss,over)
                    rows.append(dict(name=name,group=group,click=click,z=z,method=m,points=int(ok.sum()),
                        foreground=int((ok&actual).sum()),miss=miss,over=over))
    table(DEST/(ds+"-placements.csv"),rows)
    by={}
    for filt in ("all","2m","mixed"):
        sample=[r for r in rows if filt=="all" or (filt=="2m" and r["z"]==2.) or (filt=="mixed" and 0<r["foreground"]<r["points"])]
        for m in sorted({r["method"] for r in sample}):
            a=[r for r in sample if r["method"]==m]
            b=[r for r in sample if r["method"]=="guided"]
            tot={k:sum(r[k] for r in a) for k in ("miss","over","points","foreground")}
            def effect(weight):
                groups=defaultdict(lambda:[0,0])
                for i,j in zip(a,b,strict=True):
                    assert (i["name"],i["click"],i["z"])==(j["name"],j["click"],j["z"])
                    q=groups[i["group"]]
                    q[0]+=weight*(i["miss"]-j["miss"])+i["over"]-j["over"]
                    q[1]+=i["points"]
                return interval([v/q for v,q in groups.values()])
            by[filt+"/"+m]=dict(**tot,placements=len(a),groups=len({r["group"] for r in a}),error=(tot["miss"]+tot["over"])/tot["points"],
                                 delta_vs_guided={str(w):effect(w) for w in (1,2,4)})
    save(DEST/(ds+"-result.json"),by)


if __name__=="__main__":
    main(sys.argv[1])

