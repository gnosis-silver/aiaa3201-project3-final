"""Native-output causal stabilization; independent LK tracks and response checks."""
from core import *
import cv2
import argparse
from video_runtime import fuse

SOURCE=ROOT/'sources/repositories/video-depth-anything/assets/example_videos/davis_rollercoaster.mp4'
INPUTS={'dav2':ROOT/'outputs/part2/part2b_video/raw_predictions/dav2/part1b-001/predictions.npz',
        'vda':ROOT/'outputs/part2/part2b_video/baseline-001/raw_depths.npz'}

def flow_pair(previous,current):
    h,w=current.shape;yy,xx=np.indices((h,w),dtype=np.float32)
    back=cv2.calcOpticalFlowFarneback(current,previous,None,.5,4,21,3,7,1.5,0)
    forward=cv2.calcOpticalFlowFarneback(previous,current,None,.5,4,21,3,7,1.5,0)
    mx,my=xx+back[...,0],yy+back[...,1]
    warp=lambda a:cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    fb=np.linalg.norm(back+warp(forward),axis=2)
    photo=np.abs(current.astype(np.float32)-warp(previous).astype(np.float32))
    inside=(mx>=1)&(mx<w-2)&(my>=1)&(my<h-2)
    allowed=inside&(fb<1.5)&(photo<20)
    confidence=np.exp(-(fb/1.)**2-(photo/15.)**2)*allowed
    return mx,my,allowed,confidence

def independent_tracks(previous,current):
    pt=cv2.goodFeaturesToTrack(previous,600,.015,8,blockSize=7)
    if pt is None:return np.empty((0,2)),np.empty((0,2))
    nextpt,status,error=cv2.calcOpticalFlowPyrLK(previous,current,pt,None,winSize=(21,21),maxLevel=3)
    ret,st2,_=cv2.calcOpticalFlowPyrLK(current,previous,nextpt,None,winSize=(21,21),maxLevel=3)
    use=(status[:,0]>0)&(st2[:,0]>0)&(error[:,0]<15)&(np.linalg.norm(ret[:,0]-pt[:,0],axis=1)<.75)
    h,w=current.shape;xy=nextpt[:,0];use&=(xy[:,0]>2)&(xy[:,0]<w-3)&(xy[:,1]>2)&(xy[:,1]<h-3)
    return pt[use,0],xy[use]

def sample(image,xy):
    if not len(xy):return np.empty(0,np.float32)
    return cv2.remap(image,xy[:,0,None].astype(np.float32),xy[:,1,None].astype(np.float32),cv2.INTER_LINEAR).ravel()

def tile(img,label):
    f=cv2.resize(img,(480,270));z=np.zeros((300,480,3),np.uint8);z[30:]=f
    cv2.putText(z,label,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA);return z

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='video-001');args=ap.parse_args()
    folder,meta=start(args.name,'video',dict(frames=70,source_sha256=sha(SOURCE),
        inputs={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in INPUTS.items()},
        resolution='native depth-output resolution per model (dav2 960x540; vda640x360)',
        independent_diagnostic='sparse Lucas-Kanade tracks, different estimator from dense Farneback used by method',
        no_GT=True,normalization='whole original clip1st-99th percentiles, fixed all variants',
        claim_limit='stability, response and structure diagnostics only; no temporal correctness claim withoutGT'))
    try:
        cap=cv2.VideoCapture(str(SOURCE));frames=[]
        while True:
            ok,bgr=cap.read()
            if not ok:break
            frames.append(bgr)
        cap.release();assert len(frames)==70
        summary={};allrows=[];decodes={}
        for model,path in INPUTS.items():
            with np.load(path) as a:raw=a['depths'].copy()
            assert len(raw)==70 and np.isfinite(raw).all()
            lo,hi=np.quantile(raw[::2,::2,::2],[.01,.99]);raw-=lo;raw/=max(hi-lo,1e-6)
            h,w=raw.shape[1:];gray=[cv2.cvtColor(cv2.resize(f,(w,h)),cv2.COLOR_BGR2GRAY) for f in frames]
            specs={'raw':{},'fixed005':dict(weight=.05),'fixed01':dict(weight=.1),'fixed015':dict(weight=.15),'fixed025':dict(weight=.25),'fixed05':dict(weight=.5),'fixed075':dict(weight=.75),
                   'adaptive02':dict(weight=.75,threshold=.02),'adaptive05':dict(weight=.75,threshold=.05),
                   'adaptive10':dict(weight=.75,threshold=.10),'adaptive05_edges':dict(weight=.75,threshold=.05,edges=True),
                   'adaptive10_edges':dict(weight=.75,threshold=.1,edges=True),
                   'capped01_edges':dict(weight=.75,cap=.01,edges=True),
                   'capped02_edges':dict(weight=.75,cap=.02,edges=True),
                   'capped04_edges':dict(weight=.75,cap=.04,edges=True)}
            specs.update(bounded_edge001=dict(weight=.75,cap=.02,edge_cap=.001,edges=True),
                         bounded_edge003=dict(weight=.75,cap=.02,edge_cap=.003,edges=True),
                         bounded_edge006=dict(weight=.75,cap=.02,edge_cap=.006,edges=True))
            previous_images={k:raw[0].copy() for k in specs};values={k:[] for k in specs}
            sample_changes={k:[] for k in specs};track_res={k:[] for k in specs};flow_res={k:[] for k in specs}
            appres={k:[] for k in specs};rows=[]
            writer=cv2.VideoWriter(str(folder/f'{model}_native_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(1920,300));assert writer.isOpened()
            output_arrays={k:np.lib.format.open_memmap(folder/f'{model}_{k}.npy',mode='w+',dtype=np.float32,shape=raw.shape) for k in ['raw','fixed05','adaptive05_edges','bounded_edge003']}
            response={k:[] for k in specs};edgechange={k:[] for k in specs}
            for t in range(70):
                if t:
                    mx,my,allowed,confidence=flow_pair(gray[t-1],gray[t]);warp=lambda a:cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
                    pt,npt=independent_tracks(gray[t-1],gray[t])
                    current=raw[t];gx=cv2.Sobel(current,cv2.CV_32F,1,0)/8;gy=cv2.Sobel(current,cv2.CV_32F,0,1)/8
                    edges=np.hypot(gx,gy);edgeweight=np.exp(-np.square(edges/.03))
                    outputs={}
                    for name,conf in specs.items():
                        prev=warp(previous_images[name]);q=fuse(current,prev,allowed,confidence,conf);outputs[name]=q
                        error=np.abs(q-prev);change=np.abs(q-current)
                        flow_res[name].extend(error[allowed][::64].tolist());sample_changes[name].extend(change[::8,::8].ravel().tolist())
                        response[name].extend(change[~allowed][::64].tolist())
                        edgechange[name].append(float(np.mean(change[edges>.03])) if np.any(edges>.03) else 0.)
                        if len(pt):
                            a,b=sample(previous_images[name],pt),sample(q,npt);track_res[name].extend(np.abs(a-b).tolist())
                            ma=1/(1+np.exp(np.clip((.55-a)/.03,-30,30)));mb=1/(1+np.exp(np.clip((.55-b)/.03,-30,30)))
                            appres[name].extend(np.abs(ma-mb).tolist())
                        rows.append(dict(model=model,frame=t,variant=name,valid_flow_fraction=float(allowed.mean()),
                            mean_change=float(change.mean()),p99_change=float(np.quantile(change,.99)),
                            independent_track_count=len(pt),independent_track_L1=float(np.mean(np.abs(sample(previous_images[name],pt)-sample(q,npt)))) if len(pt) else None))
                else:outputs={k:raw[0].copy() for k in specs}
                for k,a in output_arrays.items():a[t]=outputs[k]
                sheet=np.hstack([tile(cv2.resize(frames[t],(w,h)),f'{model} RGB frame{t:02d}'),
                    *[tile(cv2.applyColorMap(np.uint8(np.clip(outputs[k],0,1)*255),cv2.COLORMAP_INFERNO),k) for k in ['raw','fixed05','bounded_edge003']]])
                writer.write(sheet)
                if t in [0,20,40,69]:cv2.imwrite(str(folder/f'{model}_frame{t:02d}.jpg'),sheet)
                previous_images=outputs
                if t%10==0:print(json.dumps(dict(model=model,done=t+1,total=70)),flush=True)
            writer.release()
            for a in output_arrays.values():a.flush()
            summary[model]={}
            for name in specs:
                summary[model][name]=dict(independent_LK_track_L1=float(np.mean(track_res[name])),
                    independent_LK_track_p95=float(np.quantile(track_res[name],.95)),
                    application_matte_LK_change=float(np.mean(appres[name])),
                    shared_dense_flow_L1=float(np.mean(flow_res[name])),mean_change_from_raw=float(np.mean(sample_changes[name])),
                    p99_change_from_raw=float(np.quantile(sample_changes[name],.99)),
                    disocclusion_change_from_raw=float(np.mean(response[name])) if response[name] else None,
                    raw_edge_change=float(np.mean(edgechange[name])),number_of_independent_tracks=len(track_res[name]))
            cap=cv2.VideoCapture(str(folder/f'{model}_native_comparison.mp4'));count=0
            while cap.read()[0]:count+=1
            cap.release();assert count==70;decodes[model]=count;allrows.extend(rows)
            del raw,output_arrays,previous_images,outputs
        csvout(folder/'per_frame.csv',allrows)
        finish(folder,meta,dict(summary=summary,decoded_output_frames=decodes,
            interpretation='Native resolution causal method rejects disocclusions. Independent LK checks still do not provide true depthGT. No observed raw flicker from user; assess practical value conservatively.'))
        print(json.dumps(summary,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
