"""Application demonstration at one fixed relative-depth focus, not a metric-depth claim."""
from core import *
import cv2
from video_continue import SOURCE,INPUTS,tile

def render(image,relative,focus=.55,sigma=12.):
    alpha=(1/(1+np.exp(np.clip((focus-relative)/.03,-30,30)))).astype(np.float32)
    image=image.astype(np.float32)/255;bg=1-alpha;weight=bg*bg
    blur=lambda a:cv2.GaussianBlur(a,(0,0),sigma)
    den=blur(weight);background=blur(image*weight[...,None])/np.maximum(den[...,None],1e-5)
    background=np.where((den>.02)[...,None],background,blur(image))
    q=alpha[...,None]*image+(1-alpha[...,None])*background
    return np.uint8(np.clip(q,0,1)*255),alpha

def main():
    folder,meta=start('video-application-001','video',dict(source='video003 raw and bounded_edge003',
        focus='one normalized relative inverse-depth threshold .55, held fixed across entire clip and all methods',
        compositor='same normalized-background sampler and opacity, sigma12 pixels at each native output size',
        interpretation='application demo only; relative coordinate is not meters, no opticalGT'))
    try:
        cap=cv2.VideoCapture(str(SOURCE));frames=[]
        while True:
            ok,f=cap.read()
            if not ok:break
            frames.append(f)
        cap.release();assert len(frames)==70
        counts={};changes=[]
        for model in INPUTS:
            raw=np.load(OUT/'video-003'/f'{model}_raw.npy',mmap_mode='r');bounded=np.load(OUT/'video-003'/f'{model}_bounded_edge003.npy',mmap_mode='r')
            h,w=raw.shape[1:];writer=cv2.VideoWriter(str(folder/f'{model}_bokeh.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(1920,300));assert writer.isOpened()
            for t,frame in enumerate(frames):
                rgb=cv2.resize(frame,(w,h));old,ma=render(rgb,raw[t]);new,mb=render(rgb,bounded[t]);diff=cv2.absdiff(old,new)
                sheet=np.hstack([tile(rgb,'RGB'),tile(old,'same bokeh, original depth'),tile(new,'same bokeh, bounded fusion'),tile(np.minimum(diff.astype(np.uint16)*8,255).astype(np.uint8),'difference x8, NOT output')])
                writer.write(sheet);changes.append(dict(model=model,frame=t,RGB_change=float(np.mean(diff)/255),matte_change=float(np.mean(np.abs(mb-ma)))))
                if t in [20,40,69]:cv2.imwrite(str(folder/f'{model}_{t:02d}.jpg'),sheet)
            writer.release();cap=cv2.VideoCapture(str(folder/f'{model}_bokeh.mp4'));n=0
            while cap.read()[0]:n+=1
            cap.release();assert n==70;counts[model]=n
        csvout(folder/'per_frame.csv',changes)
        finish(folder,meta,dict(decoded_frames=counts,summary={m:{k:float(np.mean([r[k] for r in changes if r['model']==m])) for k in ['RGB_change','matte_change']} for m in INPUTS},
            limits='The rightmost diagnostic amplifies differences8x; normal-size effects may be subtle. Human preference and visible raw flicker not established.'))
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
