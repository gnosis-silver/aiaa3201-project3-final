"""Re-score complete Middlebury structures; quantify inference-seed and kernel sensitivity."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from evidence import ROOT,OUT,PILOTS,read,save,table,csvrows,digest,by_group,interval
from donor_guard import SAVE as GUARD, methods as guarded_methods
from depthfm_score import affine,aligned,anchors,edge_ledger,field,flat_rgb_pixels,CFG,CI,DATA,cv_tables,load_maps,ibims_images,PREV,FORMAL,calibration
sys.path.insert(0,str(ROOT/"tools/research_pilots_20261127"))
from stereo_thin_structure import profiles,binoc_edges,scene_files,read_rgb,prepare_runner

DEST=OUT/"depthfm-evaluation-001"
FM=OUT/"depthfm"
STD=FM/"sdpa640-seed0"
SRC=PILOTS/"stereo-thin-structure-001"
R33=ROOT/"outputs/part3/round33-20261120"


def structures():
    roster=read(SRC/"sites.json")
    original={(r["site"],r["method"]):r for r in csvrows(SRC/"site-scores.csv")}
    rows,files=[],{}
    runner=None
    cache=DEST/"stereo-unidepth-replayed"
    cache.mkdir(exist_ok=True)
    with np.load(SRC/"profiles.npz") as histories:
        for name,sets in roster.items():
            freeze=R33/"freeze-002"/(name+".npz")
            high=R33/"inference-001"/(name+".npz")
            path=STD/"stereo"/(name+".npy")
            receipt=read(path.with_suffix(".json"))
            rgb=read_rgb(scene_files(name)["im0.png"])
            assert hashlib.sha256(rgb.tobytes()).hexdigest()==receipt["input_rgb_sha256"] and digest(path)==receipt["sha256"]
            with np.load(freeze) as f:
                reference,working,k=f["disparity"],f["rgb"],f["k"]
            if high.exists():
                with np.load(high) as p:
                    large=p["high"]
            else:
                high=cache/(name+".npy")
                if high.exists():
                    large=np.load(high)
                else:
                    if runner is None:
                        runner=prepare_runner(read(SRC/"run.json")["input_sha256"])
                    large,*_=runner(working,k,0,0,"reflect","given",high=True)
                    np.save(high,large)
            h,w=reference.shape
            np.testing.assert_array_equal(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA),working)
            assert large.shape==working.shape[:2]
            fm=cv2.resize(np.load(path),(w,h),interpolation=cv2.INTER_LINEAR)
            params=affine(fm,large,anchors(large.shape))
            cam=np.maximum(.05,params[0]*fm+params[1])
            for group,sites in sets.items():
                for j,site in enumerate(sites):
                    identifier=f"{name}-{group}-{j:02d}"
                    # Later archive labels the second roster "left_only", exactly as in sites.json.
                    for method,prof in (("depthfm",profiles(cam,site)),("legacy_high",profiles(large,site)),
                                        ("direct_high",histories[identifier+"/direct_high"])):
                        score=binoc_edges(prof,site)
                        if method=="legacy_high":
                            np.testing.assert_allclose(prof,histories[identifier+"/legacy_high"],rtol=0,atol=1.e-4)
                        if method!="depthfm":
                            assert bool(score["detected03"])==(original[identifier,method]["detected"]=="True")
                        rows.append(dict(scene=name,site=identifier,roster=group,kind=site["kind"],method=method,
                              width=site["width_px"],p02=int(score["detected02"]),p03=int(score["detected03"]),
                              p05=int(score["detected05"]),continuity=float(score["continuity03"]),
                              strength=float(score["strength"]),alignment_slope=params[0],alignment_offset=params[1]))
            for p in (path,freeze,high,scene_files(name)["im0.png"]):
                files[p.relative_to(ROOT).as_posix()]=digest(p)
    table(DEST/"stereo-structures.csv",rows)
    by={}
    for group in ("all","original","left_only"):
        for kind in ("rod","print"):
            pool=[r for r in rows if (r["roster"]==group or group=="all") and r["kind"]==kind]
            for m in ("depthfm","legacy_high","direct_high"):
                v=[r for r in pool if r["method"]==m]
                old={r["site"]:r["p03"] for r in pool if r["method"]=="direct_high"}
                by[group+"/"+kind+"/"+m]=dict(n=len(v),scenes=len({r["scene"] for r in v}),**{k:sum(r[k] for r in v) for k in ("p02","p03","p05")},
                     gained=[r["site"] for r in v if r["p03"] and not old[r["site"]]],lost=[r["site"] for r in v if old[r["site"]] and not r["p03"]])
    assert by["all/rod/depthfm"]["n"]==16 and by["all/print/depthfm"]["n"]==37
    for p in (SRC/"sites.json",SRC/"profiles.npz",SRC/"site-scores.csv"):
        files[p.relative_to(ROOT).as_posix()]=digest(p)
    save(DEST/"stereo-result.json",dict(scenes=len(roster),scores=by,inputs=files))


def paired_guard_scores(rows):
    methods = defaultdict(dict)
    for row in rows:
        methods[row["method"]][row["image"]] = row
    chosen = methods["guarded"]
    scores = {"images":len(chosen), "groups":len({r["group"] for r in chosen.values()})}
    metrics = {"recall":("hit_confirm","confirmed"), "precision":("hit_pred","pred"),
               "flat_false":("flat_false","flat_chances")}
    for control in ("strict","base_only","exact_pixels_base_detail"):
        reference = methods[control]
        assert chosen.keys() == reference.keys()
        comparison = {}
        for metric,(hit,denominator) in metrics.items():
            differences, groups = [], []
            for name,row in chosen.items():
                base = reference[name]
                assert row["group"] == base["group"] and int(row["pred"]) == int(base["pred"])
                assert int(row["pixels"]) == int(base["pixels"])
                assert int(row[denominator]) == int(base[denominator])
                total = int(row[denominator])
                if total:
                    differences.append((int(row[hit])-int(base[hit])) / total)
                    groups.append(row["group"])
            comparison[metric] = interval(by_group(differences,groups))
        scores["minus_"+control] = comparison
    return scores


def sensitive():
    import h5py
    ids,groups,folds,models,_=cv_tables()
    ib={}
    needed={}
    for ds in ("nyu","ibims"):
        needed[ds]={p.stem for d in ("edge640-seed0","sdpa640-seed19","sdpa384-seed0") for p in (FM/d/ds).glob("*.npy")}
    frozen=next(m for m in read(FORMAL/"FROZEN_PLAN.json")["methods"] if m["id"]=="strict003")
    ext=read(ROOT/frozen["source"])["model"]
    for name,data,s in ibims_images():
        if name in needed["ibims"]:
            raw=np.load(PREV/"raw-ibims"/(name+".npy"))
            rgb=data["rgb"]
            ib[name]=rgb,raw,calibration.apply(raw,ext,rgb),s,s
    rows=[]
    guard_rows=[]
    with h5py.File(DATA) as h:
        for ds,names in needed.items():
            for name in sorted(names):
                if ds=="nyu":
                    i=int(name)
                    assert i in ids
                    rgb,raw,strict,g,s=load_maps(h,i,models[str(folds[i])]["risk_strict"])
                else:
                    rgb,raw,strict,g,s=ib[name]
                g,s=g[CI],s[CI]
                low=.5 if ds=="ibims" else .001
                valid=np.isfinite(g)&(g>=low)&(g<=10)
                measured=valid&np.isfinite(s)&(s>=low)&(s<=10)
                anchor=np.zeros(raw.shape,bool)
                anchor[CI]=anchors(g.shape)
                truth=measured&~anchor[CI]
                flat=flat_rgb_pixels(rgb[CI],s,measured,CFG)
                reference,sensor=field(g,valid),field(s,measured)
                previous=None
                for d in ("sdpa640-seed0","edge640-seed0","sdpa640-seed19","sdpa384-seed0"):
                    path=FM/d/ds/(name+".npy")
                    if not path.exists():
                        continue
                    meta=read(path.with_suffix(".json"))
                    assert meta["sha256"]==digest(path) and meta["input_rgb_sha256"]==hashlib.sha256(rgb.tobytes()).hexdigest()
                    v=cv2.resize(np.load(path),(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_LINEAR)
                    if previous is None:
                        previous=v
                    borrowed,_=aligned(v,raw,anchor)
                    shape,_=aligned(v[CI],s,measured&anchor[CI])
                    fixed,equal=edge_ledger(dict(strict=strict,depthfm=borrowed),reference,sensor,flat,valid)
                    f=fixed["depthfm"]
                    options,pixels=guarded_methods(strict,borrowed)
                    _,guarded=edge_ledger(options,reference,sensor,flat,valid)
                    group=groups[int(name)] if ds=="nyu" else name.rsplit("_",1)[0]
                    for method,counts in guarded.items():
                        guard_rows.append(dict(dataset=ds,image=name,group=group,mode=d,method=method,pixels=pixels,**counts))
                    rows.append(dict(dataset=ds,name=name,mode=d,max_abs=float(abs(v-previous).max()),mean_abs=float(abs(v-previous).mean()),
                                     corr=float(np.corrcoef(v.ravel(),previous.ravel())[0,1]),sensor_absrel=float(np.mean(abs(borrowed[CI][truth]/s[truth]-1))),
                                     aligned_absrel=float(np.mean(abs(shape[truth]/s[truth]-1))),hit=f["hit_confirm"],den=f["confirmed"],false_flat=f["flat_false"],
                                     input_s=meta["seconds"]))
    table(DEST/"sensitivity.csv",rows)
    out={}
    for ds in needed:
        baseline={r["name"]:r for r in rows if r["dataset"]==ds and r["mode"]=="sdpa640-seed0"}
        for d in ("edge640-seed0","sdpa640-seed19","sdpa384-seed0"):
            rr=[r for r in rows if r["dataset"]==ds and r["mode"]==d]
            if rr:
                n=sum(r["den"] for r in rr)
                out[ds+"/"+d]=dict(images=len(rr),max_abs=max(r["max_abs"] for r in rr),min_correlation=min(r["corr"] for r in rr),
                         mean_abs=float(np.mean([r["mean_abs"] for r in rr])),mean_shape_delta=float(np.mean([r["aligned_absrel"]-baseline[r["name"]]["aligned_absrel"] for r in rr])),
                         pooled_recall_delta=sum(r["hit"]-baseline[r["name"]]["hit"] for r in rr)/n,median_s=float(np.median([r["input_s"] for r in rr])))
    save(DEST/"sensitivity.json",out)
    full = [r for r in csvrows(GUARD/"by-image.csv") if r["mode"]=="equal"]
    originals = {(r["dataset"],r["image"],r["method"]):r for r in full}
    seed_ids = {(r["dataset"],r["image"]) for r in guard_rows if r["mode"]=="sdpa640-seed19"}
    size_ids = {(r["dataset"],r["image"]) for r in guard_rows if r["mode"]=="sdpa384-seed0"}
    kernel_ids = {(r["dataset"],r["image"]) for r in guard_rows if r["mode"]=="edge640-seed0"}
    assert seed_ids == size_ids
    replays = set()
    cases = defaultdict(list)
    for r in guard_rows:
        key = (r["dataset"],r["image"],r["method"])
        if r["mode"]=="sdpa640-seed0" and key in originals:
            for field_name in ("confirmed","pred","hit_confirm","hit_pred","flat_false","flat_chances","pixels"):
                assert r[field_name] == int(originals[key][field_name]), (key,field_name)
            replays.add(key[:2])
        pair_id = key[:2]
        if r["mode"]=="sdpa640-seed0" and pair_id in kernel_ids:
            cases[r["dataset"]+"/sdpa640-seed0-kernel-matched"].append(r)
        if r["mode"]!="sdpa640-seed0" or pair_id in seed_ids:
            cases[r["dataset"]+"/"+r["mode"]].append(r)
    table(GUARD/"sensitivity-by-image.csv",guard_rows)
    save(GUARD/"controls.json",dict(
        full={ds:paired_guard_scores([r for r in full if r["dataset"]==ds]) for ds in needed},
        sensitivity={key:paired_guard_scores(v) for key,v in sorted(cases.items())},
        baseline_replayed_images={ds:sum(k[0]==ds for k in replays) for ds in needed}
    ))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("stereo","sensitivity"))
    structures() if p.parse_args().task=="stereo" else sensitive()

