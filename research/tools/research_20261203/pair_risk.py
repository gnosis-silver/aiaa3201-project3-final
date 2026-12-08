"""Equal-coverage ordinal decisions on identical pairs of real sensor measurements."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="2"
from pathlib import Path
import sys
import zlib

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from evidence import ROOT, OUT, DEV, read, save, digest, table, by_group, interval
sys.path[:0]=[str(ROOT/"tools/research_pilots_20261127"),str(ROOT/"tools/research_20261202")]
import pilot_io
from protocol import CI,DATA
from mono import ibims_images

DEST=OUT/"pair-risk-001"
SOURCE=ROOT/"outputs/part3/pilots-20261110/gpu-002/arrays"


def ranking_pairs(key,raw,conf,flip,sensor,domain):
    z,c,fl,g=[p[CI] for p in (raw,conf,flip,sensor)]
    rng=np.random.default_rng(zlib.crc32((key+domain).encode()))
    valid=np.isfinite(g)&(g>=.5)&(g<=10)
    where=np.flatnonzero(valid)
    n=4096
    if domain=="whole":
        a,b=rng.choice(where,(2,n),replace=True)
    else:
        a=rng.choice(where,4*n)
        y,x=np.unravel_index(a,g.shape)
        yy=y+rng.integers(-24,25,len(a))
        xx=x+rng.integers(-24,25,len(a))
        inside=(yy>=0)&(xx>=0)&(yy<g.shape[0])&(xx<g.shape[1])
        a=a[inside]
        b=np.ravel_multi_index((yy[inside],xx[inside]),g.shape)
        take=valid.ravel()[b]
        a,b=a[take][:n],b[take][:n]
    arr=lambda v,i: v.ravel()[i].astype(float)
    ga,gb,za,zb,fa,fb=[arr(v,i) for v,i in ((g,a),(g,b),(z,a),(z,b),(fl,a),(fl,b))]
    valid=(a!=b)&(np.abs(ga-gb)>=.05)
    # Report the measurement tie coverage separately. Ranking features use predictions only.
    ca,cb=arr(c,a),arr(c,b)
    rel=np.log(za/zb)
    flipped=np.log(fa/fb)
    x=np.column_stack((abs(rel),np.maximum(ca,cb),abs(flipped-rel)))
    correct=(np.sign(za-zb)==np.sign(ga-gb)).astype(float)
    return x[valid],correct[valid],len(ga),np.flatnonzero(valid),a[valid],b[valid]


FEATURES={"combined":[0,1,2],"margin_uncertainty":[0,1],"margin_flip":[0,2]}


def fit(items, columns):
    x=np.concatenate([a["x"][:,columns] for a in items])
    y=np.concatenate([a["y"] for a in items])
    # Each image and cohort of pairs contributes equal total weight.
    w=np.concatenate([np.full(len(a["y"]),1/len(a["y"])/len(items)) for a in items])
    mu=w@x
    sd=np.sqrt(w@(x-mu)**2).clip(1e-6)
    h=np.column_stack((np.ones(len(x)),(x-mu)/sd))
    def fn(b):
        p=h@b
        obj=np.dot(w,np.logaddexp(0,p)-y*p)+.001*np.dot(b[1:],b[1:])/2
        grad=(w*(expit(p)-y))@h
        grad[1:]+=.001*b[1:]
        return obj,grad
    opt=minimize(fn,np.zeros(h.shape[1]),jac=True,method="L-BFGS-B")
    assert opt.success
    return mu,sd,opt.x


def evaluate(data,models):
    rows=[]
    for r in data:
        x,y=r["x"],r["y"]
        scores=dict(distance=x[:,0],uncertainty=-x[:,1],flip=-x[:,2])
        for label,columns in FEATURES.items():
            mu,sd,b=models[r["fold"],r["domain"],label]
            scores[label]=((x[:,columns]-mu)/sd)@b[1:]
        for cov in (.25,.5,.75,1.):
            n=int(np.floor(cov*len(y)))
            for method,s in scores.items():
                ix=np.argsort(-s,kind="stable")[:n]
                rows.append(dict(image=r["image"],scene=r["scene"],domain=r["domain"],coverage=cov,
                          method=method,drawn=r["drawn"],eligible=len(y),accepted=n,wrong=int((1-y[ix]).sum()),risk=float(1-y[ix].mean()) if n else None,
                          baseline_random=float(1-y.mean()) if len(y) else None))
    return rows


def summarize(rows):
    result={}
    for domain in ("whole","nearby"):
        for cov in (.25,.5,.75,1.):
            for m in ("distance","uncertainty","flip",*FEATURES):
                v=[r for r in rows if (r["domain"],r["coverage"],r["method"])==(domain,cov,m)]
                b=[r for r in rows if (r["domain"],r["coverage"],r["method"])==(domain,cov,"distance")]
                total_images=len(v)
                v=[r for r in v if r["accepted"]>0]
                b=[r for r in b if r["accepted"]>0]
                assert [r["image"] for r in v]==[r["image"] for r in b]
                gs=[r["scene"] for r in v]
                result[f"{domain}/{cov}/{m}"]=dict(images=len(v),images_in_cohort=total_images,zero_answer_images=total_images-len(v), groups=len(set(gs)),eligible=sum(r["eligible"] for r in v),
                            accepted=sum(r["accepted"] for r in v),wrong=sum(r["wrong"] for r in v),
                            risk=float(by_group([r["risk"] for r in v],gs).mean()),
                            random=float(by_group([r["baseline_random"] for r in v],gs).mean()),
                            minus_distance=interval(by_group([r["risk"]-s["risk"] for r,s in zip(v,b,strict=True)],gs)))
    return result


def main(external):
    DEST.mkdir(parents=True,exist_ok=True)
    manifest=read(DEV/"input_manifest.json")
    data=[]
    def add(key,group,fold,raw,c,flip,g):
        for domain in ("whole","nearby"):
            x,y,n,*_=ranking_pairs(key,raw,c,flip,g,domain)
            data.append(dict(image=key,scene=group,fold=fold,domain=domain,x=x,y=y,drawn=n))
    paths=sorted(SOURCE.glob("*.npz"))
    if not external:
        with h5py.File(DATA) as h:
            for p in paths:
                i=int(p.stem)
                assert i in manifest["development_ids"]
                with np.load(p) as v:
                    add(p.stem,manifest["group_by_id"][str(i)],int(manifest["fold_by_id"][str(i)]),
                        v["depth"],v["confidence"],v["flip"],h["rawDepths"][i].T)
        models={}
        for f in (-1,0,1,2,3,4):
            for d in ("whole","nearby"):
                subset=[r for r in data if r["fold"]!=f and r["domain"]==d]
                for label,columns in FEATURES.items():
                    models[f,d,label]=fit(subset,columns)
        save(DEST/"models.json",{f"{f}/{d}/{label}":[a.tolist() for a in v] for (f,d,label),v in models.items()})
        save(DEST/"source-hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in paths})
        dataset="nyu"
    else:
        for name,meta,gt in ibims_images():
            with np.load(OUT/"ibims-flip"/(name+".npz")) as v:
                add(name,name.rsplit("_",1)[0],-1,v["depth"],v["confidence"],v["flip"],gt)
        m=read(DEST/"models.json")
        models={(-1,d,label):[np.array(i) for i in m["-1/"+d+"/"+label]] for d in ("whole","nearby") for label in FEATURES}
        dataset="ibims"
    rows=evaluate(data,models)
    table(DEST/(dataset+"-scores.csv"),rows)
    save(DEST/(dataset+"-result.json"),summarize(rows))


if __name__=="__main__":
    main("--external" in sys.argv)

