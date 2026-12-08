"""Replay fixed sparse measurements and test their reach on entire card footprints."""
import argparse
from collections import defaultdict
from time import perf_counter

import cv2
import h5py
import numpy as np
from study_io import OUT, PREVIOUS, CFG, document, interval, save, table
from application_budget_followup import ROSTER, SPEC, STAGE
from nyu_boundary_audit import load_maps
from nyu_boundary_card import CROP, FIXED_DISTANCES, REFERENCE_TIE, intrinsics, placement
from protocol import DATA, cv_tables, dev_core, scene_sample, calibration
from nyu_experiments import clicks_from_rgb
from mono import ibims_images
from card_demo import interpolate, query_grid
from tum_shared_frames import SPEC as TUM_SPEC, STAGE as TUM_STAGE, inputs

OPT=CFG["card"]
MODES=("point","disk","surface","reference_patch")
SUM=("area","scored","base_wrong","fixed","harmed","miss","over","asked_scored","query_fixed","query_harmed","unasked_fixed","unasked_harmed","reachable_wrong","unasked_reachable_wrong","proxy_wrong","changed","readable")


def spaced(order,shape):
    allowed=np.ones(shape,bool)
    selected=[]
    for index in order:
        y,x=np.unravel_index(index,shape)
        if allowed[y,x]:
            selected.append(index)
            if len(selected)==OPT["budget"]:
                break
            yy,xx=np.ogrid[:shape[0],:shape[1]]
            allowed[(yy-y)**2+(xx-x)**2<36]=False
    if len(selected)<OPT["budget"]:
        selected.extend(np.setdiff1d(order,selected)[:OPT["budget"]-len(selected)])
    return np.array(selected)


def component(mask,seed):
    tile=mask.astype(np.uint8)
    if tile[seed]:
        cv2.floodFill(tile,None,(seed[1],seed[0]),2,flags=4)
    return tile==2


def propagate(rgb, pred, at, readings, mode, reference=None):
    shape=pred.shape
    if mode in ("depth_idw","residual_idw","guided_idw","global_residual"):
        return interpolate(rgb, pred, at, readings, mode)
    best=np.full(shape,np.inf)
    depth=pred.copy()
    radius=OPT["radius"]
    for idx,value in zip(at,readings,strict=True):
        if not np.isfinite(value):
            continue
        y,x=np.unravel_index(idx,shape)
        if mode=="point":
            depth[y,x]=value
            best[y,x]=0
            continue
        y0,x0=max(0,y-radius),max(0,x-radius)
        roi=np.s_[y0:y+radius+1,x0:x+radius+1]
        yy,xx=np.ogrid[y0:min(y+radius+1,shape[0]),x0:min(x+radius+1,shape[1])]
        cost=(yy-y)**2+(xx-x)**2
        eligible=cost<=radius**2
        if mode=="surface":
            color=rgb[roi].astype(np.int16)-rgb[y,x].astype(np.int16)
            eligible &= (np.abs(color).max(axis=2)<=OPT["rgb_max_channel"])
            eligible &= np.abs(np.log(pred[roi]/pred[y,x]))<=OPT["log_depth_span"]
            eligible=component(eligible,(y-y0,x-x0))
        if mode=="reference_patch":
            eligible &= (reference[roi]>0) & (np.abs(np.log(np.maximum(reference[roi],1e-5)/reference[y,x]))<=OPT["oracle_log_depth_span"])
            eligible=component(eligible,(y-y0,x-x0))
        use=eligible & (cost<best[roi])
        best[roi][use]=cost[use]
        depth[roi][use]=pred[roi][use]+value-pred[y,x]
    return depth,np.isfinite(best)




def collect_example(examples, delta, meta, rgb, raw, strict, truth, valid, after, at, disk):
    for name,sgn in (("gain",1),("loss",-1)):
        if delta*sgn<=0 or (name in examples and examples[name][0]*sgn>=delta*sgn):
            continue
        examples[name]=(delta,dict(meta),[v.copy() for v in (rgb,raw,strict,truth,valid,after,at,disk)])


def plot_cases(dataset,examples):
    import matplotlib.pyplot as plt
    for name,(delta,meta,arrays) in examples.items():
        rgb,raw,strict,truth,valid,after,at,disk=arrays
        fig,axes=plt.subplots(1,5,figsize=(12,3),layout="constrained")
        axes[0].imshow(rgb)
        y,x=np.unravel_index(at,valid.shape)
        axes[0].scatter(x,y,s=7,c="#fc9d24",edgecolors="black",linewidths=.3)
        for ax,p,title in zip(axes[1:],(truth,strict,disk,after),("Sensor reference","No readings","Plain disk","Guided interpolation"),strict=True):
            ax.imshow(np.ma.masked_where(~valid,p),vmin=0,vmax=1,cmap="coolwarm",interpolation="nearest")
            ax.set_title(title,fontsize=9)
        axes[0].set_title("RGB + 16 queries",fontsize=9)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{dataset} | {meta['image']} | {meta['click']} | 2 m | guided net {delta:+d} vs no readings")
        fig.savefig(OUT / f"card-{dataset}-{name}.png",dpi=150)
        plt.close(fig)


def score_image(label, group, rgb, raw, depth, sensor, camera, rng, dataset, rows, absent, examples):
    left,top,right,bottom=CROP
    lp=np.log(depth.clip(.001,10.))
    gradient=np.hypot(cv2.Sobel(lp,cv2.CV_32F,1,0),cv2.Sobel(lp,cv2.CV_32F,0,1))
    for click,pos in clicks_from_rgb(rgb).items():
        for z in (1.5,2.,3.):
            op=next(k for k,v in FIXED_DISTANCES.items() if v==z)
            _,_,(x0,y0,x1,y1)=placement(depth,pos,op,camera)
            roi=np.s_[max(y0,top):min(y1,bottom),max(x0,left):min(x1,right)]
            pred,ref=depth[roi],sensor[roi]
            supported=dev_core.valid_gt(ref) if dataset=="nyu" else np.isfinite(ref)&(ref>=.5)&(ref<=10)
            valid=supported & (abs(ref-z)>REFERENCE_TIE)
            meta=dict(image=label,group=group,click=click,z=z)
            if not valid.any():
                absent.append(dict(**meta,area=pred.size))
                continue
            truth=ref<z
            before=pred<z
            wrong=valid & (before!=truth)
            uniform=rng.permutation(ref.size)
            order=np.argsort(abs(lp[roi].ravel()-np.log(z)),kind="stable")
            edge=np.argsort(-gradient[roi].ravel(),kind="stable")
            noise=rng.normal(size=ref.size)
            policies=dict(threshold=order[:16],uniform=uniform[:16],edge=edge[:16],spaced=spaced(order,ref.shape))
            policies["grid"]=query_grid(ref.shape)
            for policy,at in policies.items():
                query=np.zeros(ref.shape,bool)
                query.flat[at]=True
                readings=np.where(supported.ravel()[at],ref.ravel()[at]+OPT["sigma_m"]*noise[at],np.nan)
                tests=(*MODES,"raw","base") if policy=="threshold" else MODES
                if policy in ("uniform","grid"):
                    tests=(*tests,"depth_idw","residual_idw","guided_idw","global_residual")
                if policy=="grid":
                    tests=(*tests,"raw_guided_idw")
                cache={}
                for method in tests:
                    t=perf_counter()
                    if method in ("raw","base"):
                        updated,reach=(raw[roi] if method=="raw" else pred),np.zeros_like(valid)
                    elif method=="raw_guided_idw":
                        updated,reach=interpolate(rgb[roi],raw[roi],at,readings,"guided_idw")
                    else:
                        updated,reach=propagate(rgb[roi],pred,at,readings,method,ref if method=="reference_patch" else None)
                    elapsed=(perf_counter()-t)*1000
                    after=updated<z
                    missed=valid & truth & ~after
                    over=valid & ~truth & after
                    fixed=wrong & ~(missed|over)
                    harmed=~wrong & (missed|over)
                    stats=dict(area=pred.size,scored=int(valid.sum()),base_wrong=int(wrong.sum()),fixed=int(fixed.sum()),harmed=int(harmed.sum()),
                               miss=int(missed.sum()),over=int(over.sum()),asked_scored=int((query&valid).sum()),
                               query_fixed=int((fixed&query).sum()),query_harmed=int((harmed&query).sum()),
                               unasked_fixed=int((fixed&~query).sum()),unasked_harmed=int((harmed&~query).sum()),
                               reachable_wrong=int((reach&wrong).sum()),unasked_reachable_wrong=int((reach&wrong&~query).sum()),
                               proxy_wrong=int((reach&wrong).sum()) if method=="reference_patch" else 0,
                               changed=int((valid&(before!=after)).sum()),readable=int(np.isfinite(readings).sum()))
                    assert stats["base_wrong"]-stats["fixed"]+stats["harmed"]==stats["miss"]+stats["over"]
                    rows.append(dict(**meta,policy=policy,method=method,**stats,ms=elapsed))
                    cache[method]=after
                    if method=="guided_idw" and policy=="grid" and z==2:
                        collect_example(examples,stats["fixed"]-stats["harmed"],meta,rgb[roi],raw[roi]<z,before,truth,valid,after,at,cache["disk"])


def summarize(dataset,rows,absent,examples):
    table("card-"+dataset+"-placements",rows)
    save("card-"+dataset+"-unscorable",absent)
    groups=defaultdict(list)
    for r in rows:
        for band in ("all",str(r["z"])):
            groups[band,r["policy"],r["method"]].append(r)
    summary=[]
    scene_rows=[]
    for (band,policy,method),part in groups.items():
        grouped=defaultdict(list)
        for r in part:
            grouped[r["group"]].append(r)
        scene_net=[]
        for group,data in grouped.items():
            total={k:sum(r[k] for r in data) for k in SUM}
            net=(total["fixed"]-total["harmed"])/total["scored"]
            scene_net.append(net)
            scene_rows.append(dict(band=band,group=group,policy=policy,method=method,**total,net_rate=net))
        s={k:sum(row[k] for row in part) for k in SUM}
        summary.append(dict(band=band,policy=policy,method=method,placements=len(part),initially_wrong=sum(r["base_wrong"]>0 for r in part),
                   groups=len(grouped),**s,net_of_base_errors=(s["fixed"]-s["harmed"])/max(1,s["base_wrong"]),
                   scene_mean_net_rate=float(np.mean(scene_net)),ci=interval(scene_net),ms_median=float(np.median([r["ms"] for r in part]))))
    table("card-"+dataset+"-groups",scene_rows)
    save("card-"+dataset,summary)
    plot_cases(dataset,examples)


def run(dataset):
    rows,absent,examples=[],[],{}
    rng=np.random.default_rng(OPT["seed"])
    if dataset=="nyu":
        ids,groups,folds,models,_=cv_tables()
        subset=scene_sample(ids,groups,folds,60,[r["id"] for r in document(ROSTER)])
        with h5py.File(DATA) as store:
            for i in subset:
                rgb,raw,depth,_,ref=load_maps(store,i,models[str(folds[i])]["risk_strict"])
                score_image(i,groups[i],rgb,raw,depth,ref,intrinsics(),rng,dataset,rows,absent,examples)
        check=[r for r in rows if r["policy"]=="threshold" and r["method"]=="point"]
        assert (len(check),*(sum(r[k] for r in check) for k in ("scored","base_wrong","fixed","harmed")))==(535,1216076,59076,836,17)
    else:
        *_,frozen,_=inputs(document(TUM_SPEC)[TUM_STAGE])
        correction=document(frozen)["model"]
        for name,d,ref in ibims_images():
            rgb=d["rgb"]
            p=np.load(OUT/"raw-ibims"/(name+".npy"),allow_pickle=False)
            depth=calibration.apply(p,correction,rgb)
            k=np.asarray(d["calib"]).ravel()
            if k.size==4:
                fx,fy,cx,cy=k
            else:
                K=np.asarray(d["calib"]).T
                fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
            assert 300<fx<1000 and 300<fy<1000
            score_image(name,name.rsplit("_",1)[0],rgb,p,depth,ref,dict(fx=fx,fy=fy,cx=cx,cy=cy),rng,dataset,rows,absent,examples)
    summarize(dataset,rows,absent,examples)
    print(dataset,len(rows),len(absent),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("nyu","ibims"))
    run(p.parse_args().dataset)
