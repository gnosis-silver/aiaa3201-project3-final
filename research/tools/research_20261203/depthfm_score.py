"""Test deployable detail transfer and common-budget shape on NYUv2 and iBims-1."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import argparse
import hashlib
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from evidence import ROOT, PILOTS, OUT, read, save, digest, table, by_group, interval
sys.path[:0]=[str(ROOT/"tools/research_pilots_20261127"), str(ROOT/"tools/research_20261202")]
from pilot_io import FORMAL
from protocol import CI, DATA, cv_tables, calibration
from nyu_boundary_audit import load_maps, field, confirmed_links, flat_rgb_pixels, dilate, adjacent
from nyu_model_complement import bounded_detail
from mono import ibims_images

CFG=read(ROOT/"tools/research_pilots_20261127/nyu_boundary_spec.json")["nyu-boundary-audit"]
DETAIL=read(ROOT/"tools/research_pilots_20261127/nyu_model_complement_spec.json")["nyu-model-complement"]
MAPS=OUT/"depthfm/sdpa640-seed0"
DEST=OUT/"depthfm-evaluation-001"
LARGE=PILOTS/"nyu-resolution-scale-001"
PREV=ROOT/"outputs/part3/independent-evaluation-20261202"
JUMP=np.log1p(.10)
cv2.setNumThreads(2)


def affine(source, target, valid):
    # Two fixed fits to paired anchors, each with a positive slope. A single
    # Huber reweighting pass limits the effect of isolated depth discontinuities.
    x,y=source[valid].astype(float),target[valid].astype(float)
    assert len(x)>=12
    w=np.ones(len(x))
    for i in range(2):
        mx,my=np.average(x,weights=w),np.average(y,weights=w)
        gain=max(1e-6,float(np.sum(w*(x-mx)*(y-my))/max(1e-12,np.sum(w*(x-mx)**2))))
        offset=my-gain*mx
        res=y-(gain*x+offset)
        sigma=max(.01,1.4826*np.median(abs(res-np.median(res))))
        w=np.minimum(1,1.345*sigma/np.maximum(abs(res),1e-9))
    return gain,offset


def anchors(shape):
    mask=np.zeros(shape,bool)
    mask[::16,::16]=True
    return mask


def aligned(source,target,mask):
    a,b=affine(source,target,mask)
    return np.clip(a*source+b,.05,10.).astype("float32"), [a,b]


def signed_top(v, sign, n):
    v=(v*sign).ravel()
    ids=np.flatnonzero(v>0)
    if len(ids)>n>0:
        # Stable tie handling at the cutoff, without sorting every pixel.
        t=np.partition(v[ids], len(ids)-n)[len(ids)-n]
        ids=np.r_[ids[v[ids]>t], ids[v[ids]==t][:n-int((v[ids]>t).sum())]]
    if n==0:
        ids=ids[:0]
    m=np.zeros(len(v),bool)
    m[ids]=True
    return m


def edge_ledger(options,ref,meas,flat,valid):
    direct=confirmed_links(ref,meas,JUMP,2)
    fields={k:field(v[CI],valid) for k,v in options.items()}
    keys=("reference","confirmed","pred","hit_pred","hit_confirm","flat_chances","flat_false","donor_only","base_only")
    out={m:{k:0 for k in keys} for m in fields}
    equal={m:{k:0 for k in keys} for m in fields}
    for axis,(gt,back,(a,b)) in enumerate(zip(ref,direct,adjacent(flat),strict=True)):
        flat_area=a&b&~dilate(abs(gt)>=JUMP,2)
        for sign in (-1,1):
            truth=sign*gt>=JUMP
            nearby=dilate(truth,2)
            backed=truth&back
            sel={m:sign*values[axis]>=JUMP for m,values in fields.items()}
            budget=int(sel["strict"].sum())
            ranks={m:(sel[m] if m=="strict" else signed_top(v[axis],sign,budget).reshape(gt.shape)) for m,v in fields.items()}
            for mode,bank in ((sel,out),(ranks,equal)):
                base=dilate(mode["strict"],2)
                for method,obs in mode.items():
                    hit=dilate(obs,2)
                    total=bank[method]
                    for k,n in (("reference",truth.sum()),("confirmed",backed.sum()),("pred",obs.sum()),
                                ("hit_pred",(obs&nearby).sum()),("hit_confirm",(hit&backed).sum()),("flat_chances",flat_area.sum()),
                                ("flat_false",(obs&flat_area).sum()),("donor_only",(backed&~base&hit).sum()),("base_only",(backed&base&~hit).sum())):
                        total[k]+=int(n)
    for bank in (out,equal):
        # A flat link counts as one opportunity, either sign constitutes a false alarm.
        for v in bank.values():
            v["flat_chances"]//=2
    return out,equal


def checked_map(dataset,name,rgb):
    path=MAPS/dataset/(name+".npy")
    receipt=path.with_suffix(".json")
    until=time.monotonic()+360
    while not receipt.exists() and time.monotonic()<until:
        time.sleep(2)
    r=read(receipt)
    assert r["sha256"]==digest(path) and r["input_rgb_sha256"]==hashlib.sha256(rgb.tobytes()).hexdigest()
    small=np.load(path)
    return cv2.resize(small,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR),r


def save_example(path,rgb,truth,strict,donor,detail):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,5,figsize=(13,2.6),layout="constrained")
    vs=(rgb,truth,strict,donor,detail-strict)
    limits=np.quantile(truth[truth>0],[.02,.98])
    for i,(ax,v,title) in enumerate(zip(axes,vs,("RGB","Reference (m)","UniDepth calibrated (m)","DepthFM aligned to UniDepth (m)","2% detail change (m)"))):
        if i==0:
            ax.imshow(v)
        elif i==4:
            ax.imshow(v,cmap="coolwarm",vmin=-.15,vmax=.15)
        else:
            ax.imshow(np.ma.masked_where(v<=0,v),vmin=limits[0],vmax=limits[1],cmap="viridis")
        ax.set_title(title,fontsize=8)
        ax.axis("off")
    fig.savefig(path,dpi=150)
    plt.close(fig)


def one(dataset,name,group,rgb,raw,strict,filled,sensor,extra,example=False):
    fm,timing=checked_map(dataset,name,rgb)
    g,s=filled[CI],sensor[CI]
    mask=(np.isfinite(g)&(g>=.5)&(g<=10)) if dataset=="ibims" else (np.isfinite(g)&(g>.001)&(g<=10))
    sensor_valid=mask&np.isfinite(s)&(s>=(.5 if dataset=="ibims" else .001))&(s<=10)
    grid=anchors(mask.shape)
    crop_anchor=np.zeros(raw.shape,bool)
    crop_anchor[CI]=grid
    dfm,borrowed=aligned(fm,raw,crop_anchor)
    detail=bounded_detail(np.ascontiguousarray(strict),dfm,DETAIL)
    options=dict(raw=raw,strict=strict,depthfm=dfm,depthfm_detail=detail)
    for k,other in extra.items():
        options[k]=other
        options[k+"_detail"]=bounded_detail(np.ascontiguousarray(strict),other,DETAIL)
    reference,measured=field(g,mask),field(s,sensor_valid)
    flat=flat_rgb_pixels(rgb[CI],s,sensor_valid,CFG)
    fixed,equal=edge_ledger(options,reference,measured,flat,mask)
    rows=[]
    fit=grid&sensor_valid
    score=sensor_valid&~grid
    for m,p in options.items():
        v=p[CI]
        z=v if m!="depthfm" else fm[CI]
        shape,pars=aligned(z,s,fit)
        pure=np.clip(v,.001,10.)
        rows.append(dict(dataset=dataset,image=name,group=group,method=m,
                         points=int(score.sum()),anchors=int(fit.sum()),sensor_absrel=float(np.mean(abs(pure[score]/s[score]-1))),
                         aligned_absrel=float(np.mean(abs(shape[score]/s[score]-1))),
                         filled_absrel=float(np.mean(abs(pure[mask]/g[mask]-1))),fit_slope=pars[0],fit_offset=pars[1],
                         fixed=fixed[m],equal=equal[m]))
    if example:
        save_example(DEST/(dataset+"-"+name+".png"),rgb[CI],g,strict[CI],dfm[CI],detail[CI])
    return dict(rows=rows,seconds=timing["seconds"],peak_bytes=timing["peak_bytes"],borrowed=borrowed,
                source_rgb_sha256=timing["input_rgb_sha256"],prediction_sha256=timing["sha256"])


def datasets(kind):
    if kind=="nyu":
        ids,groups,folds,models,_=cv_tables()
        assert len(ids)==795 and len(set(groups.values()))==249 and 0 not in ids
        packs=[np.load(p/"depth-pro-maps.npz") for p in sorted(PILOTS.glob("nyu-model-complement*-001"))]
        seen=set()
        for p in packs:
            assert seen.isdisjoint(p.files)
            seen.update(p.files)
        with h5py.File(DATA) as h:
            for i in ids:
                name=f"{i:04d}"
                rgb,raw,strict,g,s=load_maps(h,i,models[str(folds[i])]["risk_strict"])
                more={}
                large=LARGE/(name+".npz")
                if large.exists():
                    with np.load(large) as f:
                        more["large"]=f["larger"]
                for p in packs:
                    if str(i) in p.files:
                        more["pro"]=p[str(i)]
                yield (kind,name,groups[i],rgb,raw,strict,g,s,more)
        for p in packs:
            p.close()
    else:
        entry=next(m for m in read(FORMAL/"FROZEN_PLAN.json")["methods"] if m["id"]=="strict003")
        path=ROOT/entry["source"]
        assert digest(path)==entry["sha256"]
        model=read(path)["model"]
        for name,data,s in ibims_images():
            rgb=data["rgb"]
            raw=np.load(PREV/"raw-ibims"/(name+".npy"))
            yield (kind,name,name.rsplit("_",1)[0],rgb,raw,calibration.apply(raw,model,rgb),s,s,{})


def ratio(row,k,mode):
    if k in ("sensor_absrel","aligned_absrel","filled_absrel"):
        return row[k]
    a,b={"recall":("hit_confirm","confirmed"),"precision":("hit_pred","pred"),"flat_false":("flat_false","flat_chances")}[k]
    c=row[mode]
    return c[a]/c[b] if c[b] else None


def summarize(dataset,n):
    files=sorted((DEST/dataset).glob("*.json"))
    assert len(files)==n
    packets=[read(p) for p in files]
    rows=[v for p in packets for v in p["rows"]]
    subsets={"full":set(r["image"] for r in rows)}
    if dataset=="nyu":
        subsets.update(large=set(r["image"] for r in rows if r["method"]=="large"), pro=set(r["image"] for r in rows if r["method"]=="pro"))
    result={}
    for split,allow in subsets.items():
        data=[r for r in rows if r["image"] in allow]
        methods=sorted(m for m in {v["method"] for v in data} if sum(r["method"]==m for r in data)==len(allow))
        lookup={(r["image"],r["method"]):r for r in data}
        scores,paired={},{}
        for m in methods:
            sample=[r for r in data if r["method"]==m]
            scores[m]={}
            for mode in ("fixed","equal"):
                scores[m][mode]={}
                for metric in ("sensor_absrel","aligned_absrel","filled_absrel","recall","precision","flat_false"):
                    v=[r for r in sample if ratio(r,metric,mode) is not None]
                    if not v:
                        continue
                    vals=[ratio(r,metric,mode) for r in v]
                    scores[m][mode][metric]=dict(equal_group=float(by_group(vals,[r["group"] for r in v]).mean()),equal_image=float(np.mean(vals)),images=len(v))
                    for b in ("strict","raw","large","pro","large_detail","pro_detail"):
                        if b not in methods or b==m:
                            continue
                        p=[(r,lookup[r["image"],b]) for r in v if ratio(lookup[r["image"],b],metric,mode) is not None]
                        if p:
                            a=[ratio(r,metric,mode)-ratio(other,metric,mode) for r,other in p]
                            paired["/".join((m,b,mode,metric))]=dict(**interval(by_group(a,[r["group"] for r,_ in p])),images=len(p))
                scores[m][mode]["counts"]={k:sum(r[mode][k] for r in sample) for k in sample[0][mode]}
        result[split]=dict(images=len(allow),groups=len({r["group"] for r in data}),scores=scores,paired=paired)
    save(DEST/(dataset+"-result.json"),dict(cohorts=result,median_s=float(np.median([p["seconds"] for p in packets])),
                                          peak_gib=max(p["peak_bytes"] for p in packets)/(2**30), code=digest(Path(__file__))))
    print(dataset,"complete",len(files),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("dataset",choices=("nyu","ibims"),nargs="+")
    args=ap.parse_args()
    for ds in args.dataset:
        folder=DEST/ds
        folder.mkdir(parents=True,exist_ok=True)
        for i,case in enumerate(datasets(ds),1):
            dest=folder/(case[1]+".json")
            if not dest.exists():
                save(dest,one(*case,example=i==1))
            if i%100==0:
                print(ds,i,flush=True)
        summarize(ds,795 if ds=="nyu" else 100)

