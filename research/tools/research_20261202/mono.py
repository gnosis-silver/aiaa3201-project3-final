"""Fixed image-scale / relative-shape decomposition with untouched external inputs."""
import argparse
import io
import zipfile
from collections import defaultdict

import h5py
import numpy as np
from scipy.io import loadmat

from study_io import ROOT, OUT, CFG, document, interval, save, table
from nyu_boundary_audit import load_maps
from protocol import CI, DATA, cv_tables, calibration, raw_mapping, dev_core
from tum_shared_frames import SPEC as TUM_SPEC, STAGE as TUM_STAGE, inputs, boot, selected_images
from nyu import CHECKPOINT, inference

IBIMS = ROOT / "sources/datasets/ibims1-vga"
SCALES = OUT / "nyu-scales.json"


def ibims_images():
    names = [s.strip() for s in (IBIMS / "imagelist.txt").read_text().splitlines() if s.strip()]
    with zipfile.ZipFile(IBIMS / "ibims1_core_mat.zip") as archive:
        paths = {p.split("/")[-1]: p for p in archive.namelist() if p.endswith(".mat")}
        assert len(names) == len(set(names)) == len(paths) == 100
        for name in names:
            data = loadmat(io.BytesIO(archive.read(paths[name + ".mat"])), simplify_cells=True)["data"]
            ref = np.asarray(data["depth"], np.float32)
            usable = (data["mask_invalid"] > 0) & (data["mask_transp"] > 0) & np.isfinite(ref) & (ref > 0)
            assert ref.shape == (480, 640) and data["rgb"].shape == (480, 640, 3)
            yield name, data, np.where(usable, ref, 0)


def simple_scales():
    ids, _, folds, _, _ = cv_tables()
    ratios = {}
    with h5py.File(DATA) as store:
        for i in ids:
            gt = store["rawDepths"][i].T[CI][::8, ::8]
            pred = dev_core.legacy.pred(i)[CI][::8, ::8]
            keep = np.isfinite(gt) & (gt >= .5) & (gt <= 10.)
            if keep.any():
                ratios[i] = float(np.median(gt[keep] / pred[keep]))
    scales = {str(f):float(np.median([v for i,v in ratios.items() if folds[i] != f])) for f in set(folds.values())}
    scales["external"] = float(np.median(list(ratios.values())))
    save("nyu-scales", scales)
    return scales


def methods(raw, rgb, model, simple):
    p = np.maximum(raw.astype(np.float64), .001)
    features = calibration.features(raw, rgb if model.get("requires_rgb") else None)
    unbounded = np.maximum(.001, raw_mapping(raw, model, features).astype(np.float64))
    scale = float(np.median((unbounded / p)[CI]))
    shape = unbounded / scale
    np.testing.assert_allclose(shape * scale, unbounded, rtol=1e-12)
    scores = dict(raw=p, scale_only=p*scale, shape_only=shape, strict=unbounded, half=np.sqrt(p*unbounded), fixed=p*simple)
    capped = {key:np.clip(v,.001,10.) for key,v in scores.items()}
    np.testing.assert_allclose(capped["strict"],calibration.apply(raw, model, rgb), atol=2e-6)
    return capped, scale


def score(label, group, rgb, raw, truth, model, simple, native=False, planes=None, course=False):
    variants, scale = methods(raw,rgb,model,simple)
    gt = truth[CI].astype(float)
    available = np.isfinite(gt) & (gt > 0)
    low = .001 if course else .5
    valid = available & (gt >= low) & (gt <= 10)
    bands = dict(all=valid, near=valid & (gt < 2), mid=valid & (gt >= 2) & (gt < 4), far=valid & (gt >= 4))
    if native:
        bands["native"] = available
    if planes is not None:
        bands.update({k:valid & v[CI] for k,v in planes.items()})
    rows = []
    for key, mask in bands.items():
        if not mask.any():
            continue
        ref = gt[mask]
        for name, depth in variants.items():
            fraction = depth[CI][mask] / ref - 1.
            rows.append(dict(image=label, group=group, band=key, method=name, pixels=len(ref), absrel=float(np.abs(fraction).mean()),
                             signed=float(fraction.mean()), abs_m=float((np.abs(fraction)*ref).mean()),scale=scale))
    audit = dict(image=label, group=group, crop=gt.size, usable=int(available.sum()), main=int(valid.sum()),
                 below=int((available & (gt<low)).sum()), above=int((available & (gt>10)).sum()), scale=scale)
    return rows, audit


def summarize(dataset, rows, coverage):
    table("mono-"+dataset+"-images",rows)
    table("mono-"+dataset+"-coverage",coverage)
    bank=defaultdict(list)
    for r in rows:
        bank[r["band"],r["method"],r["group"]].append(r)
    by_group=[]
    for (band,method,group), data in bank.items():
        by_group.append(dict(band=band,method=method,group=group,images=len(data),
                             **{k:float(np.mean([r[k] for r in data])) for k in ("absrel","signed","abs_m")}))
    table("mono-"+dataset+"-groups",by_group)
    raw = {(r["band"],r["group"]):r["absrel"] for r in by_group if r["method"]=="raw"}
    report=[]
    for band,method in sorted({(r["band"],r["method"]) for r in by_group}):
        g=[r for r in by_group if (r["band"],r["method"])==(band,method)]
        delta=np.array([r["absrel"]-raw[band,r["group"]] for r in g])
        images=[r for r in rows if (r["band"],r["method"])==(band,method)]
        report.append(dict(band=band,method=method,images=len(images),groups=len(g),equal_image_absrel=float(np.mean([r["absrel"] for r in images])),
                           equal_group_absrel=float(np.mean([r["absrel"] for r in g])), group_signed=float(np.mean([r["signed"] for r in g])),
                           change=float(delta.mean()),ci=interval(delta),improved=int((delta<0).sum()),regressed_2pp=int((delta>.02).sum()),
                           worst_change=float(delta.max()),worst_group=g[int(delta.argmax())]["group"]))
    save("mono-"+dataset,report)


def run(dataset):
    sc=simple_scales() if dataset=="nyu" or not SCALES.exists() else document(SCALES)
    rows, cover=[],[]
    def add(*args,**kwargs):
        batch,audit=score(*args,**kwargs)
        rows.extend(batch)
        cover.append(audit)
    if dataset in ("nyu","nyu-filled"):
        ids,groups,folds,models,_=cv_tables()
        with h5py.File(DATA) as store:
            for i in ids:
                model=models[str(folds[i])]["risk_strict"]
                rgb=store["images"][i].transpose(2,1,0)
                course=dataset=="nyu-filled"
                add(i,groups[i],rgb,dev_core.legacy.pred(i),store["depths" if course else "rawDepths"][i].T,model,sc[str(folds[i])],course=course)
    else:
        from hashlib import file_digest
        cfg=document(TUM_SPEC)[TUM_STAGE]
        archives,roster,_,_,frozen,expected=inputs(cfg)
        with frozen.open("rb") as f:
            assert file_digest(f,"sha256").hexdigest()==expected
        correction=document(frozen)["model"]
        model,_=boot(CHECKPOINT)
        cache=OUT / ("raw-"+dataset)
        cache.mkdir(exist_ok=True)
        def predict(name,rgb):
            path=cache/(name+".npy")
            if path.exists():
                return np.load(path,allow_pickle=False)
            depth,_=inference(model,rgb)
            np.save(path,depth)
            return depth
        if dataset=="tum":
            for group,archive in archives.items():
                imgs,gt,_=selected_images(archive,group,roster[group])
                for row,rgb,sensor in zip(roster[group],imgs,gt,strict=True):
                    name=group+"_"+str(row["frame"])
                    add(name,group,rgb,predict(name,rgb),sensor.astype(float)/5000,correction,sc["external"])
        else:
            import cv2
            for name,d,gt in ibims_images():
                edge=cv2.dilate((d["edges"]>0).astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
                planes={"edge_2px":edge}
                for key in ("mask_wall","mask_table","mask_floor"):
                    if key in d:
                        planes[key]=d[key]>0
                add(name,name.rsplit("_",1)[0],d["rgb"],predict(name,d["rgb"]),gt,correction,sc["external"],True,planes)
    summarize(dataset,rows,cover)
    print(dataset,len(cover),"images scored",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("nyu","nyu-filled","tum","ibims"))
    run(p.parse_args().dataset)
