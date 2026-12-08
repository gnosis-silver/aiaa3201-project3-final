"""Dense depth-pro to VDA transfer with past-only donors, two controls and fixed real profiles."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from evidence import ROOT,PILOTS,OUT,read,save,digest,table,csvrows
sys.path[:0]=[str(ROOT/"tools/research_20261202"),str(ROOT/"tools/research_pilots_20261127")]
from video_transfer import OPT,normalized,migrate,sections
from video_thin_recovery import SPEC,STAGE,geometry,render_hard,profile_coordinates,original_models,prepare,maps
from video_depth_pro_continuous import predict_inverse,MODEL

DEST=OUT/"dense-video-donors-001"
PREV=ROOT/"outputs/part3/independent-evaluation-20261202"
CFG=read(SPEC)[STAGE]
cv2.setNumThreads(2)


def clips():
    for index in OPT["holdout_indices"]:
        cfg=dict(CFG,rod_widths_px=OPT["holdout_widths"],camera_step_m=OPT["holdout_steps"][(index-20)%4])
        scene=geometry(index,cfg)
        scene["centers_px"]=[76.,138.,200.,260.]
        y,x,offset=profile_coordinates(scene,cfg)
        ims=render_hard(scene,cfg,OPT["holdout_contrast"][(index-20)%4])
        for arm,rgb,targets in zip(("thin","reveal"),ims,(OPT["targets"],OPT["reveal_targets"])):
            yield dict(name=scene["layout"]+"-"+arm,layout=scene["layout"],arm=arm,rgb=rgb,targets=targets,
                       y=y,x=x,offset=offset,scene=scene,cfg=cfg)
    roster=defaultdict(list)
    for r in csvrows(PREV/"video-tum-profiles.csv"):
        if r["method"]=="ordered":
            roster[r["clip"]].append(r)
    for clip,rows in sorted(roster.items()):
        with np.load(PILOTS/"tum-video-inputs-001"/(clip+".npz")) as p:
            rgb=p["rgb"]
        yield dict(name=clip,layout=clip.split("-")[0],arm="tum",rgb=rgb,sites=rows,targets=sorted({int(r["frame"]) for r in rows}))


def infer(which):
    import torch
    torch.set_num_threads(2)
    if which=="vda":
        da,net,transform=original_models()
        del da
    else:
        from transformers import DepthProForDepthEstimation,DepthProImageProcessor
        proc=DepthProImageProcessor.from_pretrained(MODEL,local_files_only=True)
        net=DepthProForDepthEstimation.from_pretrained(MODEL,torch_dtype=torch.float16,attn_implementation="sdpa",local_files_only=True).cuda().eval()
    folder=DEST/which
    folder.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for c in clips():
            name=c["name"]
            if which=="vda" and c["arm"]=="tum":
                continue
            rgb=c["rgb"]
            path=folder/(name+".npz")
            meta=path.with_suffix(".json")
            rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest()
            if meta.exists():
                r=read(meta)
                assert r["sha256"]==digest(path) and rgb_hash==r["rgb_sha256"]
                continue
            indices=sorted({i for t in c["targets"] for i in range(t-4,t+1)})
            start=perf_counter()
            if which=="vda":
                frames=prepare(rgb,transform)
                pred,_=maps(net,frames,range(len(frames)),range(len(frames)),rgb.shape[1:3])
                indices=list(range(len(frames)))
            else:
                pred=np.stack([predict_inverse(rgb[i],proc,net) for i in indices])
            torch.cuda.synchronize()
            elapsed=perf_counter()-start
            np.savez_compressed(path,indices=indices,depth=pred)
            save(meta,dict(sha256=digest(path),rgb_sha256=rgb_hash,seconds=elapsed,frames=len(indices)))
            print(which,name,len(indices),round(elapsed,2),flush=True)


def variants(c,base,pro,ids):
    rgb=c["rgb"]
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
    vda,sp=normalized(base)
    aligned={}
    for i,d in zip(ids,pro,strict=True):
        lo,hi=np.quantile(d[24:-24,24:-24],[.05,.95])
        a,b=np.quantile(vda[i,24:-24,24:-24],[.05,.95])
        aligned[i]=((d-lo)*((b-a)/max(hi-lo,1e-6))+a).astype("float32")
    for t in c["targets"]:
        window=slice(t-4,t+1)
        single=vda[t]
        stack=np.stack([aligned[k] for k in range(t-4,t)]+[single])
        peer=migrate(rgb[window],stack,4,gray[window])
        own=migrate(rgb[window],vda[window],4,gray[window])
        blur=lambda d:cv2.GaussianBlur(d,(0,0),3)
        high=aligned[t]-blur(aligned[t])
        current=np.where(high>0,np.maximum(single,blur(single)+high),single)
        # Relative motion gate. Test a local-flow cue independent of donor depth.
        flow=cv2.calcOpticalFlowFarneback(gray[t],gray[t-4],None,.5,3,15,3,5,1.2,0)
        local=flow-cv2.GaussianBlur(flow,(0,0),6)
        parallax=np.linalg.norm(local,axis=-1)>=.5
        fields=dict(vda=single,vda_history=own["surface"],pro_current=aligned[t],current_detail=current,
                    past_unfiltered=peer["multi"],past_guarded=peer["surface"],
                    past_motion=np.where(parallax,peer["surface"],single))
        yield t,fields,sp[t]


def main_score():
    rows=[]
    expected={(r["layout"],r["arm"],int(r["frame"]),int(r["strip"]),m):int(r["joint"]) for r in csvrows(PREV/"video-synthetic-frames.csv")
              if r["split"]=="new" for m in [{"ordered":"vda","surface":"vda_history"}.get(r["method"],"unused")]}
    for c in clips():
        name,arm=c["name"],c["arm"]
        if arm=="tum":
            with np.load(PILOTS/"tum-video-models-001"/(name+".npz")) as p:
                base=p["280_VDA"]
        else:
            with np.load(DEST/"vda"/(name+".npz")) as p:
                base=p["depth"]
        with np.load(DEST/"pro"/(name+".npz")) as p:
            pro,ids=p["depth"],p["indices"]
        for t,fs,scale in variants(c,base,pro,ids):
            for method,d in fs.items():
                common=dict(clip=name,layout=c["layout"],arm=arm,frame=t,method=method)
                if arm=="tum":
                    for r in c["sites"]:
                        if int(r["frame"])!=t:
                            continue
                        y,x,w=[int(r[k]) for k in ("y","x","width")]
                        tile=d[y-2:y+3,x-4:x+w+4]
                        mid=np.median(tile[:,4:4+w],axis=1)
                        gap=mid-np.maximum(np.median(tile[:,:3],axis=1),np.median(tile[:,-3:],axis=1))
                        joint=int(np.count_nonzero(gap>=.03)>=4)
                        if method=="vda":
                            assert joint==int(r["detected"])
                        rows.append(dict(**common,site=f"{y}-{x}-{w}",kind="rod",hidden=False,joint=joint))
                else:
                    scene=c["scene"]
                    for j in (range(4) if arm=="thin" else [scene["switch"]]):
                        _,good=sections(d,scale,c["x"][t,j],c["offset"][t,j],c["y"],scene["strip_width_px"][j],c["cfg"])
                        if method in ("vda","vda_history"):
                            assert good==expected[c["layout"],arm,t,j,method],(name,t,j,method,good)
                        rows.append(dict(**common,site=str(j),kind=scene["labels"][j],hidden=arm=="reveal" and t in CFG["covered_frames"],joint=int(good)))
    table(DEST/"events.csv",rows)
    base={(r["clip"],r["frame"],r["site"]):r["joint"] for r in rows if r["method"]=="vda"}
    summary={}
    for r in rows:
        key="/".join([r["arm"],r["kind"],"hidden" if r["hidden"] else "visible",r["method"]])
        d=summary.setdefault(key,dict(events=0,detected=0,fixed_vs_vda=0,lost_vs_vda=0))
        before=base[r["clip"],r["frame"],r["site"]]
        d["events"]+=1
        d["detected"]+=r["joint"]
        d["fixed_vs_vda"]+=int(not before and r["joint"])
        d["lost_vs_vda"]+=int(before and not r["joint"])
    recovery=[]
    for m in sorted({r["method"] for r in rows}):
        groups=defaultdict(dict)
        for r in rows:
            if (r["method"],r["arm"],r["kind"],r["hidden"])==(m,"reveal","rod",False):
                groups[r["clip"]][r["frame"]]=r["joint"]
        for clip,series in groups.items():
            delays=[i-18 for i in series if i>=18 and series[i] and series.get(i+1)]
            recovery.append(dict(method=m,clip=clip,delay=min(delays) if delays else None))
    time_s={k:sum(read(f)["seconds"] for f in (DEST/k).glob("*.json")) for k in ("vda","pro")}
    save(DEST/"result.json",dict(synthetic_layouts=8,real_profiles=sum(r["method"]=="vda" and r["arm"]=="tum" for r in rows),
              real_recordings=sorted({r["layout"] for r in rows if r["arm"]=="tum"}),counts=summary,recovery=recovery,inference_total_s=time_s))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("vda","pro","score"))
    mode=ap.parse_args().mode
    main_score() if mode=="score" else infer(mode)

