"""Can a small disparity residual learned on two-window pseudo labels transfer to unsupported holes?"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
from pathlib import Path
import sys
import zlib

import cv2
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

from evidence import ROOT,OUT,read,save,digest,table,by_group,interval
sys.path.insert(0,str(ROOT/"tools/research_pilots_20261127"))
from stereo_candidate_ledger import MONO,EPIPOLAR_SPEC,PHOTO_SPEC
from stereo_photometry import train_scene
from stereo_border_support import mobile_scene
from stereo_epipolar import scoring_regions
from stereo import family

DEST=OUT/"stereo-pseudo-001"
cv2.setNumThreads(2)
torch.set_num_threads(2)


def packet(ds,path):
    scene=path.stem
    rgb,_,truth,visible,cam,_=train_scene(scene) if ds=="trainQ" else mobile_scene(scene,read(PHOTO_SPEC)["stereo-photometry"])
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    limit=int(cam["ndisp"])
    regions=scoring_regions(truth,visible,gray,limit,read(EPIPOLAR_SPEC)["stereo-epipolar"])
    with np.load(path) as f:
        base=f["fill_current"]
        simple,local=f["fill_simple"],f["fill_residual"]
        holes=f["whole_labels"]>0
        trusted=f["window_agree"]
        label=f["match"]
        away=cv2.dilate(f["anchors"].astype("uint8"),np.ones((11,11),"uint8"))==0
        observed=f["initial"]
    valid=regions["common"]
    hard=valid & holes & away
    assert np.array_equal(base[~holes],observed[~holes])
    anchor=trusted & holes & np.isfinite(label) & (label>0)
    shade=gray.astype("float32")/255
    detail=shade-cv2.GaussianBlur(shade,(0,0),2)
    y,x=np.indices(base.shape,dtype=np.float32)
    dist=cv2.distanceTransform(holes.astype("uint8"),cv2.DIST_L2,3)
    features=np.stack([base/limit,(simple-base)/limit,(local-base)/limit,x/base.shape[1]-.5,y/base.shape[0]-.5,
                       *[rgb[...,i].astype("float32")/255 for i in range(3)],detail,
                       (base-cv2.GaussianBlur(base,(0,0),3))/limit,np.log1p(dist)/5],-1)
    assert np.isfinite(features).all()
    rng=np.random.default_rng(zlib.crc32((ds+scene).encode()))
    count=min(1024,int(anchor.sum()),int(hard.sum()))
    assert count>=16,(ds,scene,count)
    def sample(mask,target):
        pick=rng.choice(np.flatnonzero(mask),count,replace=False)
        return features.reshape(-1,features.shape[-1])[pick], ((target-base).ravel()[pick]/limit).astype("float32"),pick
    train=sample(anchor,label)
    real=sample(hard,truth)
    # The same image's label offsets are available at inference without truth.
    residual=np.zeros_like(base)
    residual.flat[train[2]]=train[1]*limit
    support=np.zeros_like(base)
    support.flat[train[2]]=1
    kernel=lambda a:cv2.GaussianBlur(a,(0,0),16)
    weight=kernel(support)
    global_shift=float(np.median(train[1]))
    spatial=np.divide(kernel(residual),weight,out=np.full_like(base,global_shift*limit),where=weight>1e-6)
    selected=valid & holes
    anchor_valid=valid&anchor
    return dict(ds=ds,scene=scene,family=family(scene) if ds=="trainQ" else scene,limit=limit,
            train=train,real=real,anc=int(anchor.sum()),verified=int(anchor_valid.sum()),
            label_correct=int((anchor_valid & (abs(label-truth)<=1)).sum()),observed=int((valid&~holes).sum()),
            orig_abs_observed=float(abs(base[valid&~holes]-truth[valid&~holes]).mean()),x=features[selected],
            base=base[selected],truth=truth[selected],simple=simple[selected],spatial=spatial[selected],own_global=global_shift,
            hard=hard[selected],near=~away[selected],edge=regions["depth_edge"][selected],repeat=regions["repeat_texture"][selected],
            checksum=digest(path))


def train(roster,which):
    torch.manual_seed(32011203)
    rng=np.random.default_rng(32011203)
    x=np.concatenate([r[which][0] for r in roster])
    mean=x.mean(axis=0)
    std=x.std(axis=0).clip(.015)
    x=torch.from_numpy((x-mean)/std)
    y=torch.from_numpy(np.concatenate([r[which][1] for r in roster]))
    net=nn.Sequential(nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,32),nn.GELU(),nn.Linear(32,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for _ in range(24):
        for ix in np.array_split(rng.permutation(len(x)),max(1,(len(x)+511)//512)):
            opt.zero_grad(set_to_none=True)
            d=net(x[ix]).squeeze(-1).clamp(-.10,.10)
            loss=torch.nn.functional.smooth_l1_loss(d,y[ix],beta=.01)
            loss.backward()
            opt.step()
    return net.eval(),mean,std,float(np.median(y.numpy()))


def evaluate(r,models,fold):
    limit=r["limit"]
    base=r["base"]
    opts=dict(existing=base,simple=r["simple"],pseudo_train_offset=base+models["train"][3]*limit,
              within_image_offset=base+r["own_global"]*limit,within_image_local=base+r["spatial"])
    with torch.inference_mode():
        for key,method in (("train","pseudo_mlp"),("real","hard_gt_mlp")):
            net,mu,sd,_=models[key]
            d=net(torch.from_numpy((r["x"]-mu)/sd)).squeeze(-1).numpy().clip(-.10,.10)
            opts[method]=base+d*limit
    rows=[]
    for name,z in opts.items():
        for region,mask in (("holes",np.ones(len(z),bool)),("away",r["hard"]),("near",r["near"]),
                            ("edges_away",r["hard"]&r["edge"]),("repeat_away",r["hard"]&r["repeat"])):
            if not mask.any():
                continue
            err=abs(np.maximum(z[mask],.01)-r["truth"][mask])
            was=abs(base[mask]-r["truth"][mask])
            rows.append(dict(cohort=r["ds"],scene=r["scene"],family=r["family"],fold=fold,region=region,method=name,
                             n=len(err),mae_px=float(err.mean()),p90_px=float(np.quantile(err,.9)),
                             bad1=float((err>1).mean()),fixed=int(((was>1)&(err<=1)).sum()),lost=int(((was<=1)&(err>1)).sum())))
    return rows


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    packets=[packet(ds,p) for ds,d in MONO.items() for p in sorted(d.glob("*.npz"))]
    trainset=[r for r in packets if r["ds"]=="trainQ"]
    families=sorted({r["family"] for r in trainset})
    rows,folds=[],{}
    for fold in [*families,"all_trainQ"]:
        tr=[r for r in trainset if r["family"]!=fold]
        te=[r for r in packets if (r["ds"]=="mobile2021" if fold=="all_trainQ" else r["ds"]=="trainQ" and r["family"]==fold)]
        assert {r["scene"] for r in tr}.isdisjoint(r["scene"] for r in te)
        models={k:train(tr,k) for k in ("train","real")}
        for key,(net,mu,sd,_) in models.items():
            save_file(net.state_dict(),str(DEST/(fold+"-"+key+".safetensors")))
            np.savez(DEST/(fold+"-"+key+".npz"),mu=mu,std=sd)
        folds[fold]=dict(training=[r["scene"] for r in tr],evaluation=[r["scene"] for r in te],labels=sum(len(r["train"][1]) for r in tr))
        for r in te:
            rows.extend(evaluate(r,models,fold))
    table(DEST/"scene-scores.csv",rows)
    out={}
    for ds in MONO:
        for region in ("holes","away","near","edges_away","repeat_away"):
            control=[r for r in rows if (r["cohort"],r["region"],r["method"])==(ds,region,"existing")]
            for m in sorted({r["method"] for r in rows}):
                v=[r for r in rows if (r["cohort"],r["region"],r["method"])==(ds,region,m)]
                groups=[r["family"] for r in v]
                assert [r["scene"] for r in v]==[r["scene"] for r in control]
                if not v:
                    continue
                d=[r["mae_px"]-b["mae_px"] for r,b in zip(v,control)]
                out["/".join((ds,region,m))]=dict(n=sum(r["n"] for r in v),mae_px=float(by_group([r["mae_px"] for r in v],groups).mean()),
                          bad1=float(by_group([r["bad1"] for r in v],groups).mean()),p90=float(by_group([r["p90_px"] for r in v],groups).mean()),
                          fixed=sum(r["fixed"] for r in v),lost=sum(r["lost"] for r in v),delta=interval(by_group(d,groups)))
    save(DEST/"result.json",dict(folds=folds,by_region=out,
        sources=[{k:r[k] for k in ("ds","scene","family","anc","verified","label_correct","observed","orig_abs_observed","checksum")} for r in packets]))


if __name__=="__main__":
    main()

