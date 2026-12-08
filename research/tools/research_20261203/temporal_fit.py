"""Leave a TUM recording out. Compare identical residual adapters with and without pose-supervised changes."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
from collections import defaultdict
from pathlib import Path
import zlib

import cv2
import numpy as np

from evidence import ROOT, PILOTS, OUT, read, save, table, by_group, digest
from sys import path
path.insert(0, str(ROOT / "tools/research_pilots_20261127"))
from tum_video_geometry import bilinear
from tum_video_calibration import native_coordinates

SOURCE = PILOTS / "tum-video-inputs-001"
MAPS = PILOTS / "tum-video-calibration-inputs-003"
TRACKS = PILOTS / "tum-video-truth-002/tracks.npz"
DEST = OUT / "temporal-adapter-001"
N = 7
cv2.setNumThreads(2)


def feature(z, x, y, local, median):
    return np.stack([z, z*np.log(np.clip(z, .1, 10)/2), z*x, z*y, z*(median-2)/2,
                     z*np.abs(local), z*local], axis=-1)


def context(image):
    logz = np.log(np.maximum(image,.05))
    return logz - cv2.GaussianBlur(logz,(0,0),3), float(np.median(image[::16,::16]))


def at(data, uv, mat, ctx):
    xy = native_coordinates(uv, mat)
    detail, median = ctx
    z = bilinear(data, xy)
    return z, feature(z, xy[:,0]/319.5-1, xy[:,1]/239.5-1, bilinear(detail,xy), median)


def gram(x, y):
    return x.T @ x / len(x), x.T @ y / len(x)


def summaries(examples, key):
    # Each clip gets equal weight within its recording. Each training recording gets one vote.
    seqs = defaultdict(lambda: defaultdict(list))
    for e in examples:
        seqs[e["sequence"]][e["clip"]].append(e[key])
    return {s:[np.mean([np.mean([m[i] for m in v], axis=0) for v in clips.values()],axis=0) for i in (0,1)]
            for s, clips in seqs.items()}


def constrained_prediction(z, x, beta):
    return np.clip(z + x @ beta, .1, 10.)


def average(rows, keys):
    v = [r for r in rows if all(np.isfinite(r[k]) for k in keys)]
    if not v:
        return None
    return dict(zip(keys, by_group([[r[k] for k in keys] for r in v], [r["clip"] for r in v]).mean(0).tolist()))


def collect(roster):
    examples = []
    with np.load(TRACKS) as tracks:
        for r in roster:
            clip = r["clip"]
            with np.load(MAPS / (clip+".npz")) as pack:
                data, mat = pack["auto"], pack["native_to_track"]
            ctx = [context(im) for im in data]
            for key in tracks:
                name, pair = key.split("__")
                if name != clip:
                    continue
                f,t = map(int,pair.split("-"))
                a = tracks[key]
                assert len(a) > 0
                z0,x0 = at(data[f],a[:,:2],mat,ctx[f])
                z1,x1 = at(data[t],a[:,2:4],mat,ctx[t])
                g0,g1,observed = a[:,4:7].T
                pose = g1 - g0
                rng = np.random.default_rng(zlib.crc32(key.encode()))
                j = rng.permutation(len(a))
                dx, dz = x1-x0, z1-z0
                # Both objectives see exactly the same measured endpoint labels.
                frame = gram(np.vstack((x0,x1)), np.r_[g0-z0, observed-z1])
                aligned = gram(dx, pose-dz)
                wrong = gram(x1[j]-x0, pose-(z1[j]-z0))
                zero = gram(dx, -dz)
                examples.append(dict(clip=clip,sequence=r["sequence"],kind=r["kind"],first=f,last=t,
                        z0=z0,z1=z1,x0=x0,x1=x1,gt0=g0,gt1=observed,pose=pose,frame=frame,
                        aligned=aligned, shuffled=wrong, zero=zero))
    return examples


def fit(examples):
    stats = {k:summaries(examples,k) for k in ("frame","aligned","shuffled","zero")}
    betas = {}
    for held in sorted(stats["frame"]):
        train = sorted(set(stats["frame"])-{held})
        assert len(train)==3 and all(e["sequence"] in train for e in examples if e["sequence"]!=held)
        base, y = np.mean([stats["frame"][s][0] for s in train],axis=0), np.mean([stats["frame"][s][1] for s in train],axis=0)
        out = {"raw":np.zeros(N), "scale":np.r_[y[0]/(base[0,0]+.01), np.zeros(N-1)]}
        for k,w,name in (("aligned",0.,"frame"), ("aligned",4.,"time4"), ("aligned",16.,"time16"),
                         ("aligned",64.,"time64"),("shuffled",16.,"shuffled16"),("zero",16.,"zero16")):
            b = np.mean([stats[k][s][0] for s in train],axis=0)
            h = np.mean([stats[k][s][1] for s in train],axis=0)
            out[name] = np.linalg.solve(base+w*b+.01*np.eye(N), y+w*h)
        betas[held] = out
    return betas


def edges(depth, reference, valid):
    jump = np.log1p(.1)
    found = matched = predicted = possible = 0
    for axis in (0,1):
        v = np.diff(np.log(np.maximum(depth,.05)),axis=axis)
        g = np.diff(np.log(np.maximum(reference,.05)),axis=axis)
        ok = valid[:-1]&valid[1:] if axis==0 else valid[:,:-1]&valid[:,1:]
        for sign in (1,-1):
            ref = (sign*g>=jump)&ok
            obs = (sign*v>=jump)&ok
            dil = lambda m: cv2.dilate(m.astype("uint8"),np.ones((5,5),"uint8")).astype(bool)
            found += int((ref & dil(obs)).sum())
            matched += int((obs & dil(ref)).sum())
            predicted += int(obs.sum())
            possible += int(ref.sum())
    return found, possible, matched, predicted


def frame_eval(roster, betas):
    rows = []
    for r in roster:
        name = r["clip"]
        with np.load(SOURCE/(name+".npz")) as p:
            sensor, times = p["sensor"].astype("float32")/5000,p["sensor_times"]
        with np.load(MAPS/(name+".npz")) as p:
            images, mat = p["auto"],p["native_to_track"]
        h,w=sensor.shape[1:]
        # Apply the residual on the native grid before resizing for edge evaluation.
        y,x=np.indices(images[0].shape,dtype="float32")
        seen=set()
        for i in range(0,len(images),4):
            if not np.isfinite(times[i]) or times[i] in seen:
                continue
            seen.add(times[i])
            gt=sensor[i]
            ok=(gt>=.5)&(gt<=6)
            z=images[i]
            detail,mid=context(z)
            inputs=feature(z,x/319.5-1,y/239.5-1,detail,mid)
            for method,b in betas[r["sequence"]].items():
                v=cv2.resize(constrained_prediction(z,inputs,b.astype("float32")),(w,h),interpolation=cv2.INTER_LINEAR)
                f,den,m,n=edges(v,gt,ok)
                rows.append(dict(clip=name,sequence=r["sequence"],frame=i,method=method,points=int(ok.sum()),
                                 absrel=float(np.mean(np.abs(v[ok]/gt[ok]-1))),matched=m,predicted=n,found=f,reference=den))
    return rows


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    roster=read(SOURCE/"roster.json")
    ex=collect(roster)
    assert len(ex)==423 and len({e["clip"] for e in ex})==21
    betas=fit(ex)
    save(DEST/"weights.json",{s:{k:v.tolist() for k,v in d.items()} for s,d in betas.items()})
    rows=[]
    for e in ex:
        for method,b in betas[e["sequence"]].items():
            z0=constrained_prediction(e["z0"],e["x0"],b)
            z1=constrained_prediction(e["z1"],e["x1"],b)
            change=z1-z0
            ref=e["pose"]
            measured=e["gt1"]-e["gt0"]
            visible=(np.abs(ref)>=.02)&(ref*measured>0)
            rows.append(dict(**{k:e[k] for k in ("clip","sequence","kind","first","last")},method=method,
                        points=len(change),lag=e["last"]-e["first"],absrel=float(np.mean(np.r_[abs(z0/e["gt0"]-1),abs(z1/e["gt1"]-1)])),
                        change_mae_m=float(np.mean(abs(change-ref))),measured_change_mae_m=float(np.mean(abs(change-measured))),
                        signed_points=int(visible.sum()),signed_correct=int((visible & (change*ref>0)).sum())))
    frames=frame_eval(roster,betas)
    table(DEST/"pairs.csv",rows)
    table(DEST/"frames.csv",frames)
    methods=list(betas[next(iter(betas))])
    report={}
    for s in betas:
        report[s]={}
        for method in methods:
            v=[r for r in rows if r["sequence"]==s and r["method"]==method]
            fw=[r for r in frames if r["sequence"]==s and r["method"]==method]
            rates={k:sum(r[a] for r in fw)/max(1,sum(r[b] for r in fw)) for k,a,b in
                   (("edge_recall","found","reference"),("edge_precision","matched","predicted"))}
            sub={"all":v,"lag1":[r for r in v if r["lag"]==1],"lag5":[r for r in v if r["lag"]==5],
                 "forward_long":[r for r in v if r["kind"]=="push" and r["lag"]>=5]}
            report[s][method]=dict(frame_absrel=average(fw,["absrel"])["absrel"], **rates,
                   **{k:average(items,["change_mae_m","measured_change_mae_m","absrel"]) for k,items in sub.items()})
    eq={}
    for method in methods:
        eq[method]={k:float(np.mean([v[method][k] for v in report.values()])) for k in ("frame_absrel","edge_recall","edge_precision")}
        for k in ("all","lag1","lag5","forward_long"):
            vs=[v[method][k] for v in report.values() if v[method][k]]
            eq[method][k]={a:float(np.mean([j[a] for j in vs])) for a in vs[0]} if vs else None
    sources=[TRACKS,SOURCE/"roster.json",Path(__file__).resolve(),*[folder/(r["clip"]+".npz") for folder in (MAPS,SOURCE) for r in roster]]
    save(DEST/"result.json",dict(recordings=4,clips=len(roster),frames_in_source=32*len(roster),scored_dense_frames=len(frames)//len(methods),
              pairs=len(ex),track_rows=sum(len(e["pose"]) for e in ex),beta_dimension=N,ridge=.01,
              primary_weight=16,by_recording=report,equal_recording=eq,inputs={p.relative_to(ROOT).as_posix():digest(p) for p in sources}))
    print("Temporal held-recording evaluation complete", len(ex), flush=True)


if __name__=="__main__":
    main()

