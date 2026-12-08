"""Rank supplied image-coordinate pairs before reading reference availability; replay practical coverage."""
import argparse
from pathlib import Path
import sys
import zlib

import h5py
import numpy as np

from evidence import DEV,OUT,read,save,csvrows,table,by_group,interval
from pair_risk import DEST,SOURCE,CI,DATA,ibims_images,FEATURES

COV=.5


def score_queries(raw,conf,fl,xy,params):
    y0,x0,y1,x1=xy.T
    p=np.log(raw[y0,x0]/raw[y1,x1])
    q=np.log(fl[y0,x0]/fl[y1,x1])
    x=np.stack((abs(p),np.maximum(conf[y0,x0],conf[y1,x1]),abs(p-q)),axis=1).astype(float)
    scores={"distance":x[:,0],"uncertainty":-x[:,1],"flip":-x[:,2]}
    for label,columns in FEATURES.items():
        mu,sd,b=(np.asarray(v) for v in params[label])
        scores[label]=((x[:,columns]-mu)/sd)@b[1:]+b[0]
    return p,scores


def image_points(shape,key,mode):
    h,w=shape
    rng=np.random.default_rng(zlib.crc32(("prospective/"+key+mode).encode()))
    n=4096
    y,x=rng.integers(h,size=n*2),rng.integers(w,size=n*2)
    if mode=="whole":
        yy,xx=rng.integers(h,size=len(y)),rng.integers(w,size=len(y))
    else:
        yy,xx=y+rng.integers(-24,25,len(y)),x+rng.integers(-24,25,len(y))
    ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)&((y!=yy)|(x!=xx))
    assert int(ok.sum())>=n
    return np.column_stack((y[ok],x[ok],yy[ok],xx[ok]))[:n]


def cases(ds):
    if ds=="nyu":
        manifest=read(DEV/"input_manifest.json")
        with h5py.File(DATA) as h:
            for p in sorted(SOURCE.glob("*.npz")):
                i=int(p.stem)
                assert i in manifest["development_ids"]
                yield p.stem,manifest["group_by_id"][str(i)],int(manifest["fold_by_id"][str(i)]),p,h["rawDepths"][i].T
    else:
        for name,d,gt in ibims_images():
            yield name,name.rsplit("_",1)[0],-1,OUT/"ibims-flip"/(name+".npz"),gt


def main(ds):
    params=read(DEST/"models.json")
    rows=[]
    for key,group,fold,p,sensor in cases(ds):
        with np.load(p) as data:
            z,c,fl=(data[k][CI] for k in ("depth","confidence","flip"))
        ref=sensor[CI]
        for mode in ("whole","nearby"):
            xy=image_points(z.shape,key,mode)
            pred,scores=score_queries(z,c,fl,xy,{k:params[f"{fold}/{mode}/{k}"] for k in FEATURES})
            for label,score in scores.items():
                # All 4096 queries compete. Their references are consulted only after selection.
                indices=np.argsort(-score,kind="stable")[:int(len(xy)*COV)]
                y,x,yy,xx=xy[indices].T
                a,b=ref[y,x],ref[yy,xx]
                available=np.isfinite(a)&np.isfinite(b)&(a>=.5)&(b>=.5)&(a<=10)&(b<=10)
                tie=available & (abs(a-b)<.05)
                judged=available&~tie
                wrong=judged & (np.sign(pred[indices])!=np.sign(a-b))
                rows.append(dict(image=key,group=group,domain=mode,method=label,candidates=len(xy),answered=len(indices),
                                 judged=int(judged.sum()),no_reference=int((~available).sum()),tie=int(tie.sum()),wrong=int(wrong.sum())))
    table(DEST/(ds+"-query-replay.csv"),rows)
    summary={}
    for mode in ("whole","nearby"):
        for m in ("distance","combined","margin_flip","margin_uncertainty","flip","uncertainty"):
            v=[r for r in rows if r["domain"]==mode and r["method"]==m]
            b=[r for r in rows if r["domain"]==mode and r["method"]=="distance"]
            p=[(i,j) for i,j in zip(v,b) if i["judged"] and j["judged"]]
            gain=[i["wrong"]/i["judged"]-j["wrong"]/j["judged"] for i,j in p]
            tot={k:sum(r[k] for r in v) for k in ("answered","judged","no_reference","tie","wrong")}
            scored=[r for r in v if r["judged"]]
            summary[mode+"/"+m]=dict(**tot,images_with_reference=len(scored),risk=float(by_group([r["wrong"]/r["judged"] for r in scored],[r["group"] for r in scored]).mean()),
                    pooled_risk=tot["wrong"]/tot["judged"],judgeable=tot["judged"]/tot["answered"],
                    minus_distance=interval(by_group(gain,[i["group"] for i,j in p])))
    save(DEST/(ds+"-query-result.json"),summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("nyu","ibims"))
    main(p.parse_args().dataset)

