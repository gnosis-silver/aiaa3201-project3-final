"""Dense same-rod donor diagnosis, RGB-only causal transfer and real sensor profiles."""
import argparse
import csv
from collections import defaultdict
from time import perf_counter
import cv2
import numpy as np
from study_io import OUT, PREVIOUS, CFG, document, save, table
from video_thin_recovery import SPEC, STAGE, render_hard, maps, profile, prepare, original_models, geometry, profile_coordinates
from video_thin_scores import read_profile, section_values, longest

OPT=CFG["video"]
ARMS=("ordered","previous","multi","surface")
cv2.setNumThreads(2)


def normalized(seq):
    region=seq[:,24:-24,24:-24].reshape(len(seq),-1)
    low,high=np.quantile(region,[.05,.95],axis=1)
    spread=high-low
    assert (spread>1e-5).all()
    clip_low,clip_high=np.quantile(region,[.05,.95])
    clip_span=clip_high-clip_low
    return ((seq-clip_low)/clip_span).astype("float32"),spread/clip_span


def migrate(rgb, depth, target, gray):
    h,w=depth.shape[1:]
    yy,xx=np.indices((h,w),dtype=np.float32)
    target_depth=depth[target]
    target_smooth=cv2.GaussianBlur(target_depth,(0,0),3.)
    def warp(img,mx,my):
        return cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    def flow(a,b):
        return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
    current=rgb[target].astype(np.float32)
    unfiltered=np.zeros_like(target_depth)
    guarded=np.zeros_like(target_depth)
    first=None
    for t in range(max(0,target-4),target):
        src=rgb[t].astype(np.float32)
        back=flow(gray[target],gray[t])
        forward=flow(gray[t],gray[target])
        mx,my=xx+back[...,0],yy+back[...,1]
        prev=warp(depth[t],mx,my)
        if t==target-1:
            first=prev
        residual=depth[t]-cv2.GaussianBlur(depth[t],(0,0),3.)
        warped=warp(residual,mx,my)
        unfiltered=np.maximum(unfiltered,warped)
        loop=back+warp(forward,mx,my)
        match=np.abs(current-warp(src,mx,my)).mean(axis=2)
        eligible=(match<=12)&((loop**2).sum(axis=2)<=1)&(mx>=0)&(mx<=w-1)&(my>=0)&(my<=h-1)
        guarded=np.maximum(guarded,np.where(eligible,warped,0))
    # Carry scores a maximum of two pixels along similar target pixels; no object coordinates enter this step.
    grown=guarded.copy()
    for _ in range(2):
        padded=cv2.copyMakeBorder(grown,1,1,1,1,cv2.BORDER_REPLICATE)
        smooth=cv2.copyMakeBorder(target_smooth,1,1,1,1,cv2.BORDER_REPLICATE)
        colors=cv2.copyMakeBorder(current,1,1,1,1,cv2.BORDER_REPLICATE)
        for dy,dx in ((0,1),(2,1),(1,0),(1,2)):
            sl=np.s_[dy:dy+h,dx:dx+w]
            similar=(abs(colors[sl]-current).max(axis=2)<=9)&(abs(smooth[sl]-target_smooth)<=.03)
            grown=np.maximum(grown,np.where(similar,.8*padded[sl],0))
    def transfer(evidence):
        # A rejected or empty donor must preserve the current depth, even in a local valley.
        return np.where(evidence>0,np.maximum(target_depth,target_smooth+evidence),target_depth)
    return dict(ordered=target_depth,previous=first,multi=transfer(unfiltered),surface=transfer(grown))


def sections(d,spread,positions,offsets,y,width,cfg):
    sampled=d[y[:,None],positions]
    center,left,right=section_values(sampled,spread,offsets,width,cfg["edge_radius_px"])
    valid=(center>=.03)&(left>=cfg["edge_minimum"])&(right>=cfg["edge_minimum"])
    required=int(np.ceil(len(valid)*cfg["section_fraction"]))
    return valid,int(longest(valid)>=required)


def synthetic():
    import torch
    cfg=document(SPEC)[STAGE]
    _,vda,transform=original_models()
    with (PREVIOUS/"video-thin-recovery-002/scores.csv").open() as f:
        old={(r["layout"],r["arm"],int(r["frame"]),int(r["strip"]),r["method"]):int(r["joint_03"]) for r in csv.DictReader(f) if r["size"]=="280"}
    rows,delays=[],[]
    with torch.inference_mode():
        for index in [*range(8,20),*OPT["holdout_indices"]]:
            test=index>=20
            local=dict(cfg)
            if test:
                local.update(rod_widths_px=OPT["holdout_widths"],camera_step_m=OPT["holdout_steps"][(index-20)%4])
            scene=geometry(index,local)
            if test:
                # Keep the whole sampling profile in-frame and clear of adjacent strips.
                scene["centers_px"]=[76.,138.,200.,260.]
            contrast=OPT["holdout_contrast"][(index-20)%4] if test else cfg["contrasts"][(index-8)%3]
            y,x,offset=profile_coordinates(scene,local)
            clear,covered=render_hard(scene,local,contrast)
            widths=scene["strip_width_px"]
            for arm,images,targets in (("thin",clear,OPT["targets"]),("reveal",covered,OPT["reveal_targets"])):
                gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
                frames=prepare(images,transform)
                pred,runtime=maps(vda,frames,range(len(frames)),range(len(frames)),images.shape[1:3])
                depth,spread=normalized(pred)
                scored={}
                for t in range(len(depth)):
                    for j in range(4):
                        scored[t,j]=sections(depth[t],spread[t],x[t,j],offset[t,j],y,widths[j],local)
                group_rows=[]
                for t in targets:
                    start=perf_counter()
                    variants=migrate(images,depth,t,gray)
                    elapsed=(perf_counter()-start)*1000
                    for j in (range(4) if arm=="thin" else [scene["switch"]]):
                        hidden=arm=="reveal" and t in cfg["covered_frames"]
                        ids=[k for k in range(max(0,t-4),t) if not(arm=="reveal" and k in cfg["covered_frames"])]
                        required=int(np.ceil(len(y)*local["section_fraction"]))
                        donor=any(scored[k,j][1] for k in ids)
                        source_union=np.logical_or.reduce([scored[k,j][0] for k in ids]) if ids else np.zeros(len(y),bool)
                        union=longest(source_union|scored[t,j][0])>=required
                        key=(scene["layout"],arm,t,j)
                        common_miss=None if test else int(not old[(*key,"repeat")] and not old[(*key,"dav2")])
                        for method,field in variants.items():
                            _,joint=sections(field,spread[t],x[t,j],offset[t,j],y,widths[j],local)
                            if method=="ordered" and not test:
                                assert joint==old[(*key,"ordered")],key
                            group_rows.append(dict(split="new" if test else "previous",layout=scene["layout"],arm=arm,frame=t,strip=j,
                                     kind=scene["labels"][j],hidden=int(hidden),width=widths[j],contrast=contrast,method=method,joint=joint,
                                     current=scored[t,j][1],common_single_miss=common_miss,available_visible_donors=len(ids),
                                     whole_donor=int(donor and not hidden),section_union=int(union and not hidden),
                                     ms_forward32=runtime["forward_ms"],ms_transfer4=elapsed))
                rows.extend(group_rows)
                if arm=="reveal":
                    for method in ARMS:
                        seq={r["frame"]:r["joint"] for r in group_rows if r["method"]==method}
                        latency=next((t-18 for t in range(18,23) if seq[t] and seq[t+1]),None)
                        delays.append(dict(split="new" if test else "previous",layout=scene["layout"],method=method,delay=latency,
                                           false_covered=seq[16]+seq[17]))
            print(scene["layout"],flush=True)
    table("video-synthetic-frames",rows)
    table("video-reveal-delay",delays)
    result=[]
    for (split,arm,kind,method,hidden),s in regroup(rows,("split","arm","kind","method","hidden")).items():
        misses=[r for r in s if not r["current"]]
        both=[r for r in s if r["common_single_miss"]==1]
        result.append(dict(split=split,arm=arm,kind=kind,method=method,hidden=hidden,n=len(s),joint=sum(r["joint"] for r in s),
                 current_miss=len(misses),fixed_misses=sum(r["joint"] for r in misses),
                 lost=sum(r["current"] and not r["joint"] for r in s),miss_with_whole_donor=sum(r["whole_donor"] for r in misses),
                 miss_with_section_union=sum(r["section_union"] for r in misses),both_single_miss=len(both),
                 both_single_with_past_donor=sum(r["whole_donor"] for r in both),both_single_rescued=sum(r["joint"] for r in both)))
    save("video-synthetic",result)


def regroup(rows,keys):
    result=defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def measured_sites(z):
    # Short horizontal foreground cross-sections. Require support across five similar rows.
    # Select entirely from measured geometry. Unmeasured flanks cannot define a control.
    valid=(z>=.5)&(z<=6)
    groups=[]
    occupied=np.zeros_like(valid)
    for y in range(5,z.shape[0]-5,4):
        used=np.zeros(z.shape[1],bool)
        for w in (1,2,3,4):
            for x in range(8,z.shape[1]-8-w):
                if occupied[y,x] or used[x]:
                    continue
                a=z[y,x:x+w]
                l,r=z[y,x-4:x-1],z[y,x+w+1:x+w+4]
                if not (.5<=a[0]<=6 and .5<=l[-1]<=6 and .5<=r[0]<=6):
                    continue
                if a[0]+max(.10,.07*a[0])>=min(l[-1],r[0]):
                    continue
                sl=np.s_[y-2:y+3,x-4:x+w+4]
                if not valid[sl].all():
                    continue
                patch=z[sl]
                c=patch[:,4:4+w]
                left,right=patch[:,:3],patch[:,-3:]
                margin=np.maximum(.10,.07*c.max(axis=1))
                if np.all(c.max(axis=1)+margin<np.minimum(left.min(axis=1),right.min(axis=1))):
                    groups.append((y,x,w))
                    occupied[max(0,y-5):y+6,max(0,x-4):x+w+5]=True
                    used[max(0,x-4):x+w+5]=True
    return groups


def real():
    inputs=PREVIOUS/"tum-video-inputs-001"
    models=PREVIOUS/"tum-video-models-001"
    rows,inventory=[],[]
    for p in sorted(inputs.glob("*.npz")):
        with np.load(p) as source,np.load(models/p.name) as model:
            rgb,sensor,times=source["rgb"],source["sensor"],source["sensor_times"]
            depth,_=normalized(model["280_VDA"])
        gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
        seq=p.stem.split("-")[0]
        for t in (9,14,18,23):
            z=sensor[t].astype(float)/5000
            sites=measured_sites(z)
            if sites:
                variants=migrate(rgb,depth,t,gray)
                for y,x,w in sites:
                    for method,d in variants.items():
                        tile=d[y-2:y+3,x-4:x+w+4]
                        mid=np.median(tile[:,4:4+w],axis=1)
                        gap=mid-np.maximum(np.median(tile[:,:3],axis=1),np.median(tile[:,-3:],axis=1))
                        rows.append(dict(sequence=seq,clip=p.stem,frame=t,sensor_time=float(times[t]),y=y,x=x,width=w,
                                         method=method,detected=int(np.count_nonzero(gap>=.03)>=4),signed=float(np.median(gap))))
            inventory.append(dict(sequence=seq,clip=p.stem,frame=t,sensor_time=float(times[t]) if np.isfinite(times[t]) else None,
                                  covered=int(np.count_nonzero((z>=.5)&(z<=6))),sites=len(sites)))
    table("video-tum-support",inventory)
    if rows:
        table("video-tum-profiles",rows)
    result=[dict(sequence=seq,method=m,profiles=len(s),passed=sum(r["detected"] for r in s),clips=len({r["clip"] for r in s}))
            for (seq,m),s in regroup(rows,("sequence","method")).items()]
    save("video-tum",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("dataset",choices=("synthetic","tum"))
    (synthetic if ap.parse_args().dataset=="synthetic" else real)()
