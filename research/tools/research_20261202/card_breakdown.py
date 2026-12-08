"""Audit a physical card's actual foreground occupancy and paired gains by scene, including zero-error placements."""
import csv
from collections import defaultdict
import h5py
import numpy as np
from study_io import OUT, document, interval, save, table
from card import DATA, ROSTER, CROP, FIXED_DISTANCES, dev_core, cv_tables, scene_sample, clicks_from_rgb, intrinsics, placement, ibims_images


def truth_split(dataset):
    def images():
        if dataset=="nyu":
            ids,g,f,_,_=cv_tables()
            roster=scene_sample(ids,g,f,60,[r["id"] for r in document(ROSTER)])
            cam=intrinsics()
            with h5py.File(DATA) as h5:
                for key in roster:
                    yield str(key),h5["images"][key].transpose(2,1,0),h5["rawDepths"][key].T,cam
        else:
            for name,d,ref in ibims_images():
                K=d["calib"].T
                yield name,d["rgb"],ref,dict(fx=K[0,0],fy=K[1,1])
    types={}
    for name,rgb,ref,cam in images():
        for click,point in clicks_from_rgb(rgb).items():
            for op,z in FIXED_DISTANCES.items():
                _,_,(x0,y0,x1,y1)=placement(ref,point,op,cam)
                tile=ref[max(CROP[1],y0):min(CROP[3],y1),max(CROP[0],x0):min(CROP[2],x1)]
                valid=(dev_core.valid_gt(tile) if dataset=="nyu" else (tile>=.5)&(tile<=10)) & (abs(tile-z)>.03)
                n=int(valid.sum())
                front=int((valid&(tile<z)).sum())
                if n:
                    types[name,click,z]=(n,front)
    return types


def audit(dataset):
    types=truth_split(dataset)
    with (OUT/f"card-{dataset}-placements.csv").open() as stream:
        raw=list(csv.DictReader(stream))
    cases={}
    for row in raw:
        if row["policy"]!="grid":
            continue
        key=(row["image"],row["click"],float(row["z"]))
        scored,front=types[key]
        assert scored==int(row["scored"])
        data=cases.setdefault(key,dict(image=key[0],click=key[1],z=key[2],group=row["group"],scored=scored,front=front,
                     base_wrong=int(row["base_wrong"]),geometry="mixed" if 0<front<scored else ("foreground" if front else "background")))
        name=row["method"]
        for k in ("fixed","harmed","unasked_fixed","unasked_harmed","miss","over"):
            data[name+"_"+k]=int(row[k])
    assert len(cases)==len(types)
    part=list(cases.values())
    table("card-"+dataset+"-geometry",part)
    summary=[]
    ledgers=[]
    for z in ("all",2.):
        for kind in ("all","mixed","mixed_10_to_90","single_side","initially_wrong","initially_correct"):
            s=[r for r in part if (z=="all" or r["z"]==z) and (kind=="all" or
                  (kind=="mixed" and r["geometry"]=="mixed") or (kind=="single_side" and r["geometry"]!="mixed") or
                  (kind=="mixed_10_to_90" and .1<=r["front"]/r["scored"]<=.9) or
                  (kind=="initially_wrong" and r["base_wrong"]>0) or (kind=="initially_correct" and r["base_wrong"]==0))]
            if not s:
                continue
            n=sum(r["scored"] for r in s)
            b=sum(r["base_wrong"] for r in s)
            for method in ("point","disk","surface","reference_patch","global_residual","depth_idw","residual_idw","guided_idw","raw_guided_idw"):
                totals={k:sum(r[method+"_"+k] for r in s) for k in ("fixed","harmed","unasked_fixed","unasked_harmed","miss","over")}
                net=totals["fixed"]-totals["harmed"]
                summary.append(dict(z=z,geometry=kind,method=method,placements=len(s),groups=len({r["group"] for r in s}),scored=n,
                                    base_wrong=b,**totals,net_fraction=(net/b if b else None),net_rate=net/n))
            for control in ("point","disk","global_residual","depth_idw","residual_idw","raw_guided_idw"):
                by=defaultdict(lambda:[0,0])
                for r in s:
                    delta=r[control+"_miss"]+r[control+"_over"]-r["guided_idw_miss"]-r["guided_idw_over"]
                    by[r["group"]][0]+=delta
                    by[r["group"]][1]+=r["scored"]
                net=sum(x[0] for x in by.values())
                gain=[g/n for g,n in by.values()]
                ledgers.append(dict(z=z,geometry=kind,control=control,paired_groups=len(gain),pooled_gain=net,pooled_rate=net/n,
                                mean_group_gain=float(np.mean(gain)),ci=interval(gain),better=sum(v>0 for v in gain),
                                worse=sum(v<0 for v in gain),tied=sum(v==0 for v in gain)))
    save("card-"+dataset+"-geometry",summary)
    save("card-"+dataset+"-paired",ledgers)


if __name__=="__main__":
    for data in ("nyu","ibims"):
        audit(data)
