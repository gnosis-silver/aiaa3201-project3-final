"""Compare two existing stereo estimates at fixed points, with a held-out collection."""
import argparse
from collections import defaultdict
import re
from time import perf_counter
import cv2
import numpy as np

from study_io import ROOT, PREVIOUS, CFG, document, interval, save, table
from stereo_local import crop_sizes, match_strip
from stereo_border_support import MOBILE, legacy, parse_middlebury_calibration, read_pfm

OPT=CFG["stereo"]
S=4
CFG_MATCH=dict(mobile_scale=S,native_window_px=21)
cv2.setNumThreads(2)


def costs(left,right,disparity,eligible):
    y,x=np.nonzero(eligible)
    indices=np.where(eligible.ravel())[0]
    out=np.full(disparity.shape,np.inf)
    for start in range(0,len(x),4096):
        p=slice(start,start+4096)
        xx=(S*x[p]+1)[:,None]
        yy=(S*y[p]+1)[:,None]
        dy,dx=np.mgrid[-2:3,-2:3]
        xx=xx+dx.ravel()
        yy=yy+dy.ravel()
        u=xx-S*disparity.ravel()[indices[p],None]
        ok=(yy>=0)&(yy<left.shape[0])&(xx>=0)&(xx<left.shape[1])&(u>=0)&(u<=right.shape[1]-1)
        first=np.clip(np.floor(u).astype(int),0,right.shape[1]-1)
        frac=u-np.floor(u)
        yy=yy.clip(0,left.shape[0]-1)
        l=left[yy,xx.clip(0,left.shape[1]-1)].astype(float)
        r=(1-frac)*right[yy,first]+frac*right[yy,(first+1).clip(0,right.shape[1]-1)]
        err=l-r
        mean=np.sum(err*ok,axis=1)/np.maximum(1,ok.sum(axis=1))
        score=np.sum(abs(err-mean[:,None])*ok,axis=1)/np.maximum(1,ok.sum(axis=1))
        out.ravel()[indices[p]]=np.where(ok.all(axis=1),score,np.inf)
    return out


def estimate(left,right,camera,width,color=None):
    h,w=left.shape
    h4,w4=h//4*4,w//4*4
    left,right=np.ascontiguousarray(left[:h4,:w4]),np.ascontiguousarray(right[:h4,:w4])
    start=perf_counter()
    small=[cv2.resize(im,(w4//4,h4//4),interpolation=cv2.INTER_AREA) for im in ((left,right) if color is None else color)]
    if color is not None:
        small=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in small]
    lowcam=dict(camera,ndisp=width,doffs=camera["doffs"]/4)
    _,_,(_,before),_=legacy(*small,lowcam,"reflect101",1.,2)
    coarse=before[:,:width]
    elapsed_coarse=(perf_counter()-start)*1000
    start=perf_counter()
    sizes=crop_sizes(w4,width*4,width*4,10,32)
    fine=match_strip(left,right,camera,width,sizes["shared_crop"],CFG_MATCH)
    elapsed_fine=(perf_counter()-start)*1000
    return coarse,fine,elapsed_coarse,elapsed_fine


def decision(left,right,coarse,fine):
    both=(coarse>0)&(fine>0)
    old,new=(costs(left,right,p,both) for p in (coarse,fine))
    cf=np.ascontiguousarray(coarse)
    k=np.ones((5,5),np.uint8)
    span=cv2.dilate(cf,k)-cv2.erode(np.where(cf>0,cf,np.float32(1e4)),k)
    trust=both & np.isfinite(new) & (new<=old+OPT["cost_slack"])
    return trust,span,old,new


def audit(name,grp,split,coarse,fine,gt,valid,visible,left,right,fb,shift,tco,tfine,rows,inventory,matched):
    pos=(coarse>0)&(coarse+shift>0)
    ava=(fine>0)&(fine+shift>0)
    keep=visible&pos
    z=lambda d:fb/np.maximum(d.astype(float)+shift,1e-8)
    reference=z(gt)
    begin=perf_counter()
    rule,span,cold,cnew=decision(left,right,coarse,fine)
    tsel=(perf_counter()-begin)*1000
    aerr,berr=(np.abs(z(d)-reference) for d in (coarse,fine))
    newok=berr<=.05
    newhole=~pos&ava
    inventory.append(dict(scene=name,group=grp,split=split,total=pos.size,all_valid=int(valid.sum()),co_visible=int(visible.sum()),
                          published=int(pos.sum()),visible_published=int(keep.sum()),all_valid_published=int((valid&pos).sum()),
                          fine_only=int(newhole.sum()),hole_good5=int((newhole&visible&newok).sum()),
                          hole_bad5=int((newhole&visible&~newok).sum()),hole_no_covis=int((newhole&~visible).sum()),
                          coarse_ms=tco,fine_ms=tfine,select_ms=tsel,full_ms=tco+tfine+tsel))
    choose=dict(coarse=np.zeros_like(keep),always=ava,photo=rule,span=ava&(span<1),oracle=ava&(berr<aerr))
    regimes=dict(all=np.ones_like(visible),near=reference<4,mid=(reference>=4)&(reference<8),far=(reference>=8)&(reference<16),long=reference>=16)
    for n,select in choose.items():
        pred=np.where(select,fine,coarse)
        cm=np.abs(z(pred)-reference)*100.
        ed=S*np.abs(pred.astype(float)-gt)
        for domain,universe in (("visible",visible),("all_valid",valid)):
            for band,mask in regimes.items():
                q=pos & universe & mask
                if not q.any():
                    continue
                better=(cm<=5)&(aerr>.05)&q
                worse=(cm>5)&(aerr<=.05)&q
                rows.append(dict(scene=name,group=grp,split=split,domain=domain,band=band,method=n,count=int(q.sum()),
                                 adopted=int((q&select).sum()),good=int((q&(cm<=5)).sum()),fixed=int(better.sum()),harmed=int(worse.sum()),
                                 sum_cm=float(cm[q].sum()),sum_px=float(ed[q].sum()),p90_cm=float(np.quantile(cm[q],.9))))
    for band,mask in regimes.items():
        if band=="all":
            continue
        for terrain,stable in (("interior",span<1),("disparity_spread",span>=1)):
            q=keep&ava&mask&stable
            for case,group in (("rescued",(aerr>.05)&newok),("harmed",(aerr<=.05)&~newok)):
                idx=q&group
                if idx.any():
                    matched.append(dict(scene=name,band=band,support=terrain,transition=case,points=int(idx.sum()),photo_accept=int((idx&rule).sum()),
                                  gap_native_median=float(np.median(4*abs(fine[idx]-coarse[idx]))),
                                  old_patch_cost=float(np.median(cold[idx])),new_patch_cost=float(np.median(cnew[idx]))))


def run(dataset):
    rows,inventory,matched=[],[],[]
    if dataset=="middlebury":
        prior=PREVIOUS/"stereo-local-resolution-002"
        with np.load(prior/"matches.npz",allow_pickle=False) as data:
            for i,info in enumerate(sorted(document(prior/"scenes.json")["scenes"],key=lambda s:s["scene"])):
                name=info["scene"]
                path=MOBILE/name
                # Same grayscale conversion as the archived team matcher.
                color=[cv2.cvtColor(cv2.imread(str(path/f"im{j}.png")),cv2.COLOR_BGR2RGB) for j in (0,1)]
                left,right=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in color]
                camera=parse_middlebury_calibration(path/"calib.txt")
                co,fi,gt,vis,out,unres=(data[name+"__"+k] for k in ("quarter","shared_crop","reference","visible","outside","inside_unconfirmed"))
                q,f,tq,tf=estimate(left,right,camera,co.shape[1],color)
                np.testing.assert_array_equal(q,co)
                np.testing.assert_array_equal(f,fi)
                audit(name,name,"AB"[i%2],co,fi,gt,vis|out|unres,vis,left,right,info["focal_baseline_quarter_m_px"],
                      info["doffs_quarter_px"],tq,tf,rows,inventory,matched)
    else:
        base=ROOT/"sources/datasets/eth3d-two-view"
        for folder in sorted(p.parent for p in base.glob("*/calib.txt")):
            name=folder.name
            cam=parse_middlebury_calibration(folder/"calib.txt")
            fb=cam["focal_px"]*cam["baseline"]/1000
            width=max(16,16*int(np.ceil(max(0,fb/OPT["min_working_z_m"]-cam["doffs"])/64)))
            left,right=[cv2.imread(str(folder/f"im{j}.png"),cv2.IMREAD_GRAYSCALE) for j in (0,1)]
            co,fi,tq,tf=estimate(left,right,cam,width)
            sample=np.s_[1:4*co.shape[0]:4,1:4*width:4]
            raw_gt=read_pfm(folder/"disp0GT.pfm").squeeze()[sample]
            x=np.arange(width)*4+1
            valid=np.isfinite(raw_gt)&(raw_gt>0)
            occ=cv2.imread(str(folder/"mask0nocc.png"),cv2.IMREAD_GRAYSCALE)[sample]
            vis=valid & (occ==255) & (x-raw_gt>=0)
            gt=np.where(valid,raw_gt,0)/4
            audit(name,re.sub(r"_\d+[ls]$","",name),"external",co,fi,gt,valid,vis,left,right,fb/4,cam["doffs"]/4,tq,tf,rows,inventory,matched)
    table("stereo-"+dataset+"-scenes",rows)
    table("stereo-"+dataset+"-support",inventory)
    table("stereo-"+dataset+"-matched",matched)
    if dataset=="middlebury":
        assert sum(r["published"] for r in inventory)==65706
        assert sum(r["visible_published"] for r in inventory)==54258
    stats=[]
    for split in ["all",*sorted({r["split"] for r in rows})]:
        for name in ("coarse","always","photo","span","oracle"):
            part=[r for r in rows if r["method"]==name and r["band"]=="all" and r["domain"]=="visible" and (split=="all" or r["split"]==split)]
            base={r["scene"]:r for r in rows if r["method"]=="always" and r["band"]=="all" and r["domain"]=="visible"}
            agg=defaultdict(lambda:[0,0])
            for row in part:
                g=agg[row["group"]]
                g[0]+=row["good"]-base[row["scene"]]["good"]
                g[1]+=row["count"]
            delta=[a/b for a,b in agg.values()]
            cnt=sum(r["count"] for r in part)
            stats.append(dict(split=split,method=name,sites=len(agg),scenes=len(part),points=cnt,
                       **{key:sum(r[key] for r in part) for key in ("good","fixed","harmed")},
                       mean_cm=sum(r["sum_cm"] for r in part)/cnt,mean_native_px=sum(r["sum_px"] for r in part)/cnt,
                       mean_group_delta_vs_always=float(np.mean(delta)),ci=interval(delta)))
    save("stereo-"+dataset,stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("dataset",choices=("middlebury","eth3d"))
    run(ap.parse_args().dataset)
