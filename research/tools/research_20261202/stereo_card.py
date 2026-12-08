"""Supply real left/right-image stereo readings to the frozen physical card, scored by independent laser disparity."""
import re
from time import perf_counter
import cv2
import numpy as np
import torch

from study_io import OUT, ROOT, document, interval, save, table
from card import CFG, propagate, placement, FIXED_DISTANCES, CROP, REFERENCE_TIE, clicks_from_rgb
from nyu import CHECKPOINT, inference
from tum_shared_frames import SPEC, STAGE, inputs, boot
from protocol import calibration
from stereo_choice import parse_middlebury_calibration, read_pfm, legacy

METHODS=("base","raw","dense_stereo","point","depth_idw","residual_idw","guided_idw","raw_guided_idw","laser_guided_idw")


def run():
    folder=ROOT/"sources/datasets/eth3d-two-view"
    model,_=boot(CHECKPOINT)
    *_,frozen,_=inputs(document(SPEC)[STAGE])
    correction=document(frozen)["model"]
    rows,coverage=[],[]
    for path in sorted(f.parent for f in folder.glob("*/calib.txt")):
        scene=path.name
        group=re.sub(r"_\d+[ls]$","",scene)
        camera=parse_middlebury_calibration(path/"calib.txt")
        l,r=[cv2.imread(str(path/f"im{i}.png"),cv2.IMREAD_GRAYSCALE) for i in (0,1)]
        h,w=l.shape
        fb=camera["focal_px"]*camera["baseline"]/1000
        n=max(16,16*int(np.ceil(max(0,fb/.4-camera["doffs"])/16)))
        begin=perf_counter()
        _,_,(_,sgbm),_=legacy(l,r,dict(camera,ndisp=n),"reflect101",1.,2)
        stereo_ms=(perf_counter()-begin)*1000
        # Nearest-neighbour resampling preserves the exact origin of each physical disparity reading.
        xx=np.clip(np.floor((np.arange(640)+.5)*w/640).astype(int),0,w-1)
        yy=np.clip(np.floor((np.arange(480)+.5)*h/480).astype(int),0,h-1)
        lookup=np.ix_(yy,xx)
        live=np.where(sgbm>0,fb/np.maximum(sgbm+camera["doffs"],1e-6),0)[lookup]
        gt=read_pfm(path/"disp0GT.pfm").squeeze()
        mask=cv2.imread(str(path/"mask0nocc.png"),cv2.IMREAD_GRAYSCALE)
        usable=(mask==255)&np.isfinite(gt)&(gt>0)&(np.arange(w)-gt>=0)
        truth=np.where(usable,fb/np.maximum(gt+camera["doffs"],1e-6),0)[lookup]
        img=cv2.cvtColor(cv2.resize(l,(640,480),interpolation=cv2.INTER_LINEAR),cv2.COLOR_GRAY2RGB)
        raw,_=inference(model,img)
        strict=calibration.apply(raw,correction,img)
        cam=dict(fx=camera["focal_px"]*640/w,fy=camera["focal_px"]*480/h)
        coverage.append(dict(scene=scene,group=group,native_height=h,native_width=w,sgbm_ms=stereo_ms,ndisp=n))
        for name,click in clicks_from_rgb(img).items():
            for op,z in FIXED_DISTANCES.items():
                _,_,(x0,y0,x1,y1)=placement(strict,click,op,cam)
                roi=np.s_[max(y0,CROP[1]):min(y1,CROP[3]),max(x0,CROP[0]):min(x1,CROP[2])]
                ref,st,p=truth[roi],live[roi],strict[roi]
                valid=(ref>=.5)&(ref<=10)&(abs(ref-z)>REFERENCE_TIE)
                gy,gx=[np.floor((np.arange(4)+.5)*dim/4).astype(int) for dim in ref.shape]
                at=(gy[:,None]*ref.shape[1]+gx).ravel()
                ask=st.ravel()[at]
                ask=np.where((ask>=.5)&(ask<=10),ask,np.nan)
                known=ref.ravel()[at]
                valid_query=(known>=.5)&(known<=10)&np.isfinite(ask)
                laser=np.where((known>=.5)&(known<=10),known,np.nan)
                both=valid & (st>=.5)&(st<=10)
                prior=p<z
                correct=ref<z
                wrong=valid&(prior!=correct)
                for method in METHODS:
                    if method=="base":
                        pred=p
                    elif method=="raw":
                        pred=raw[roi]
                    elif method=="dense_stereo":
                        pred=np.where((st>=.5)&(st<=10),st,p)
                    else:
                        guide=raw[roi] if method=="raw_guided_idw" else p
                        readings=laser if method=="laser_guided_idw" else ask
                        key="guided_idw" if method.endswith("guided_idw") else method
                        pred,_=propagate(img[roi],guide,at,readings,key)
                    front=pred<z
                    after=valid&(front!=correct)
                    fixed=wrong&~after
                    harmed=~wrong&after
                    query=np.zeros(ref.shape,bool)
                    query.flat[at]=True
                    rows.append(dict(scene=scene,group=group,click=name,z=z,method=method,area=ref.size,scored=int(valid.sum()),
                       base_wrong=int(wrong.sum()),fixed=int(fixed.sum()),harmed=int(harmed.sum()),miss=int((after&correct).sum()),over=int((after&~correct).sum()),
                       unasked_fixed=int((fixed&~query).sum()),unasked_harmed=int((harmed&~query).sum()),queries=len(at),read=int(np.isfinite(ask).sum()),
                       verified_queries=int(valid_query.sum()),query_sum_cm=float(100*abs(ask[valid_query]-known[valid_query]).sum()),
                       query_bad_10cm=int((abs(ask[valid_query]-known[valid_query])>.10).sum()),dense_scored=int(both.sum())))
    table("card-eth3d-placements",rows)
    table("card-eth3d-runtime",coverage)
    result=[]
    for method in METHODS:
        for z in ("all",1.5,2.,3.):
            part=[r for r in rows if r["method"]==method and (z=="all" or r["z"]==z)]
            counts={k:sum(r[k] for r in part) for k in ("area","scored","base_wrong","fixed","harmed","miss","over","unasked_fixed","unasked_harmed","queries","read","verified_queries","query_bad_10cm","query_sum_cm","dense_scored")}
            diffs=[]
            for g in sorted({r["group"] for r in part}):
                values=[r for r in part if r["group"]==g]
                size=sum(r["scored"] for r in values)
                if size:
                    diffs.append(sum(r["fixed"]-r["harmed"] for r in values)/size)
            result.append(dict(method=method,z=z,n=len(part),scoreable=sum(r["scored"]>0 for r in part),groups=len(diffs),**counts,
                          net=(counts["fixed"]-counts["harmed"])/max(1,counts["base_wrong"]),equal_group_change=float(np.mean(diffs)),ci=interval(diffs)))
    save("card-eth3d",result)


if __name__=="__main__":
    run()
