"""Controlled support-height, convexity/lighting and ambiguous transparent-layer renderings."""
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

from evidence import ROOT,OUT,save,read,table,digest,interval
sys.path[:0]=[str(ROOT/"tools/research_pilots_20261127"),str(ROOT/"tools/research_20261202")]
from nyu import CHECKPOINT, inference
from tum_shared_frames import boot
from mono import ibims_images

DEST=OUT/"appearance-cues-001"
H,W=480,640
YY,XX=np.indices((H,W),dtype="float32")
cv2.setNumThreads(2)


def support(seed):
    rng=np.random.default_rng(2305+seed)
    cx=int(rng.integers(268,374))
    cy=int(rng.integers(172,218))
    foot=int(rng.integers(310,363))
    width=int(rng.integers(56,83))
    height=int(rng.integers(65,107))
    focal=440.
    cam_height=float(rng.uniform(1.35,1.65))
    platform_height=float(rng.uniform(.40,.62))
    floor_z=cam_height*focal/(foot-cy)
    raised_z=(cam_height-platform_height)*focal/(foot-cy)
    # Ground texture is projected through the same pinhole in every arm.
    zr=cam_height*focal/np.maximum(YY-cy,1)
    ground_x=(XX-W/2)*zr/focal
    checker=((np.floor(zr/.54)+np.floor(ground_x/.54))%2)*15
    wall=115.+12*np.sin(XX/120+seed)+9*np.cos(YY/80)
    floor=148.+checker+8*np.sin(zr*.7)
    gray=np.where(YY>cy+4,floor,wall)+rng.normal(0,1.8,(H,W))
    bg=np.stack((gray*1.04,gray*.99,gray*.90),-1).clip(0,255).astype("uint8")
    bare=bg.copy()
    roi=np.s_[foot-height:foot,cx-width//2:cx-width//2+width]
    color=rng.integers(42,170,3)
    pattern=(np.sin(XX[roi]/6+seed)*4+np.cos(YY[roi]/17)*5)[...,None]
    target=(color+pattern).clip(0,255).astype("uint8")
    target[:2]=np.clip(color+18,0,255)
    target[:,-3:]=np.clip(color-18,0,255)
    def insert(shift):
        image=bg.copy()
        a=cx+shift
        yf=int(cy+cam_height*focal/raised_z)
        # Front & back projected boundaries of a rectangular physical support.
        near=raised_z*.91
        far=raised_z*1.35
        px=lambda X,Z: int(W/2+focal*X/Z)
        py=lambda Y,Z: int(cy+focal*Y/Z)
        xm=(a-W/2)*raised_z/focal
        span=width*raised_z/focal*.94
        corners=[(xm-span,near),(xm+span,near),(xm+span,far),(xm-span,far)]
        top=np.array([(px(x,z),py(cam_height-platform_height,z)) for x,z in corners],np.int32)
        bottom=[(px(x,z),py(cam_height,z)) for x,z in corners]
        cv2.fillConvexPoly(image,np.array([top[0],top[1],bottom[1],bottom[0]]),(117,99,79))
        side=1 if xm<0 else 0
        back=2 if side==1 else 3
        cv2.fillConvexPoly(image,np.array([top[side],top[back],bottom[back],bottom[side]]),(105,89,70))
        cv2.fillConvexPoly(image,top,(166,144,116))
        image[roi]=target
        return image
    bare[roi]=target
    images=dict(floor=bare,platform=insert(0),adjacent_platform=insert(-170 if cx>=320 else 170))
    assert all(np.array_equal(v[roi],target) for v in images.values())
    return images,roi,dict(foot_y=foot,cy=cy,focal=focal,camera_height=cam_height,height=platform_height,
                           floor_z=floor_z,platform_z=raised_z)


def relief(seed,sign,arm):
    rng=np.random.default_rng(2306+seed)
    cx=int(rng.integers(284,362))
    cy=int(rng.integers(204,274))
    radius=float(rng.uniform(51,72))
    u,v=(XX-cx)/radius,(YY-cy)/radius
    amplitude=float(rng.uniform(.26,.39))
    azimuth=float(rng.uniform(-np.pi,np.pi))
    lx,ly=.78*np.cos(azimuth),.78*np.sin(azimuth)
    theta=.57 if arm=="tilted_grid" else 0.
    co,si=np.cos(theta),np.sin(theta)
    def height(x,y):
        rr=x*x+y*y
        return amplitude*np.maximum(1-rr,0)**2
    tangent=u/co
    # Invert the orthographic projection of this single-valued tilted surface.
    for _ in range(9):
        tangent=(u-sign*si*height(tangent,v))/co
    b=height(tangent,v)
    mask=tangent*tangent+v*v<=1
    du=-4*amplitude*tangent*np.maximum(1-tangent*tangent-v*v,0)
    dv=-4*amplitude*v*np.maximum(1-tangent*tangent-v*v,0)
    # Opposite lateral light and opposite relief yield the same local Lambertian shading.
    radiance=(.87-lx*du-ly*dv)/np.sqrt(1+du*du+dv*dv)
    paint=120.+53*(radiance-.87)
    if arm=="tilted_grid":
        paint+=21*np.cos(tangent*21)*np.cos(v*21)
    shade=112.+6*np.sin(XX/140+seed)+4*np.cos(YY/150)
    shade[mask]=paint[mask]
    refx=95 if seed%2 else 540
    xi,yi=(XX-refx)/43,(YY-117)/43
    r2=xi*xi+yi*yi
    disk=r2<=1
    light=sign if arm!="swapped_light" else -sign
    if arm!="no_reference":
        sphere=90+92*np.maximum(0,light*(lx*xi+ly*yi)+.62*np.sqrt(np.maximum(1-r2,0)))
        shade[disk]=sphere[disk]
    image=np.stack((shade*1.04,shade,shade*.95),-1).clip(0,255).astype("uint8")
    rr=np.hypot(u/co,v)
    center=rr<.19
    rim=(rr>.85)&(rr<.99)
    # Plane has a linear depth slope. Symmetric center/rim cancel it when viewed obliquely.
    gt=3.+.65*(si*tangent-co*sign*b)
    return image,center,rim,gt,mask


def glass(seed):
    rng=np.random.default_rng(2321+seed)
    near,far=float(rng.uniform(.85,1.65)),float(rng.uniform(2.7,4.8))
    pat=(128+28*np.sin(XX/25+seed)+22*np.cos(YY/31))
    bg=np.stack([pat*.91,pat,pat*1.07],-1).clip(0,255).astype("uint8")
    # Same central ray intersects a front pane and a textured background.
    pad=bg.copy()
    pad[76:391,114:521]=(pad[76:391,114:521].astype(float)*.87+np.array([19,26,28])).clip(0,255)
    cv2.rectangle(pad,(114,76),(520,390),(94,103,101),5)
    return pad,(H//2,W//2),near,far


def study(model):
    DEST.mkdir(parents=True,exist_ok=True)
    rows,checks,examples=[],[],{}
    for n in range(32):
        ims,roi,info=support(n)
        out={}
        for key,im in ims.items():
            z,_=inference(model,im)
            out[key]=float(np.median(z[roi][6:-6,6:-6]))
            if n==0:
                examples["box_"+key]=im
        checks.append(dict(seed=n,**info,target_sha256=hashlib.sha256(ims["floor"][roi].tobytes()).hexdigest(),**out))
        for order in (-1,1):
            pixels={}
            for arm in ("no_reference","correct_light","swapped_light","tilted_grid"):
                image,center,rim,gt,local=relief(n,order,arm)
                if n==0 and order==1:
                    examples["relief_"+arm]=image
                pixels[arm]=image[local]
                z,_=inference(model,image)
                contrast=lambda a:float(np.median(a[rim])-np.median(a[center]))
                target=contrast(gt)
                assert np.sign(target)==order
                rows.append(dict(seed=n,sign=order,arm=arm,estimate=contrast(z),reference=target,
                                 image_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
            assert np.array_equal(pixels["no_reference"],pixels["correct_light"])
            assert np.array_equal(pixels["correct_light"],pixels["swapped_light"])
        a,_,_,_,_=relief(n,1,"no_reference")
        b,_,_,_,_=relief(n,-1,"no_reference")
        assert np.array_equal(a,b)
    glass_rows=[]
    for n in range(32):
        image,point,near,far=glass(n)
        z,_=inference(model,image)
        pred=float(z[point])
        distance=min(abs(pred-near),abs(pred-far))
        glass_rows.append(dict(seed=n,near=near,far=far,pred=pred,near_error=abs(pred-near),far_error=abs(pred-far),
                     either_layer_error=distance,balanced_l1_lower_bound=(far-near)/2))
        if n==0:
            examples["pane"]=image
    table(DEST/"support.csv",checks)
    table(DEST/"relief.csv",rows)
    table(DEST/"glass.csv",glass_rows)
    contrasts={a:np.array([r[a]-r["floor"] for r in checks]) for a in ("platform","adjacent_platform")}
    rsum={}
    for arm in ("no_reference","correct_light","swapped_light","tilted_grid"):
        a=[r for r in rows if r["arm"]==arm]
        pairs=np.array([[next(r["estimate"] for r in a if r["seed"]==n and r["sign"]==s) for s in (1,-1)] for n in range(32)])
        margin=.02
        rsum[arm]=dict(frames=len(a),sign_correct=sum(np.sign(r["estimate"])==r["sign"] for r in a).item(),
                 both_signs=int(((pairs[:,0]>0)&(pairs[:,1]<0)).sum()),
                 both_over_2cm=int(((pairs[:,0]>margin)&(pairs[:,1]<-margin)).sum()),
                 relative_order=int((pairs[:,0]>pairs[:,1]).sum()),effect_m=interval(pairs[:,0]-pairs[:,1]))
    save(DEST/"result.json",dict(layouts=32,support={a:dict(closer=int((v<0).sum()),closer_5cm=int((v<-.05).sum()),change_m=interval(v)) for a,v in contrasts.items()},
                   support_minus_distractor_m=interval(contrasts["platform"]-contrasts["adjacent_platform"]),
                   support_true_change_m=float(np.mean([r["platform_z"]-r["floor_z"] for r in checks])),
                   relief=rsum,glass={k:float(np.mean([r[k] for r in glass_rows])) for k in glass_rows[0] if k!="seed"},
                   checkpoint_sha256=digest(CHECKPOINT/"model.safetensors"),code_sha256=digest(Path(__file__))))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(11,4.6),layout="constrained")
    for ax,(label,im) in zip(axes.flat,examples.items()):
        ax.imshow(im)
        ax.set_title(label.replace("_"," "),fontsize=9)
        ax.axis("off")
    fig.savefig(DEST/"geometry-examples.png",dpi=145)
    plt.close(fig)


def external(model):
    import torch
    dest=OUT/"ibims-flip"
    dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for name,meta,_ in ibims_images():
            path=dest/(name+".npz")
            rgb=meta["rgb"]
            x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)
            old=np.load(ROOT/"outputs/part3/independent-evaluation-20261202/raw-ibims"/(name+".npy"))
            a=model.infer(x)
            b=model.infer(x.flip(-1))
            arr=lambda v:v[0,0].float().cpu().numpy()
            depth,conf,fl=arr(a["depth"]),arr(a["confidence"]),arr(b["depth"])[:,::-1].copy()
            np.testing.assert_allclose(depth,old,rtol=.001,atol=.001)
            np.savez_compressed(path,depth=depth,confidence=conf,flip=fl)
    print("External image maps saved",flush=True)


if __name__=="__main__":
    import torch
    torch.set_num_threads(2)
    model,_=boot(CHECKPOINT)
    if "--ibims" in sys.argv:
        external(model)
    if "--cues" in sys.argv:
        study(model)

