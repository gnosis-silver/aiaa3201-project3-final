"""Select three documented external cases, replay exact simulator draws, and check the public CLI inputs."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from study_io import OUT, document, save
from card import CROP, FIXED_DISTANCES, REFERENCE_TIE, clicks_from_rgb, placement, ibims_images, inputs, TUM_SPEC, TUM_STAGE, calibration
from card_demo import query_grid, apply_case, render


def run():
    with (OUT/"card-ibims-placements.csv").open() as stream:
        rows=[r for r in csv.DictReader(stream) if r["method"]=="guided_idw" and r["policy"]=="grid" and float(r["z"])==2.]
    change=lambda r:int(r["fixed"])-int(r["harmed"])
    gain=max(rows,key=change)
    loss=min(rows,key=change)
    positive=sorted([r for r in rows if change(r)>0],key=change)
    typical=positive[len(positive)//2]
    targets={(r["image"],r["click"]):(tag,r) for tag,r in (("gain",gain),("middle",typical),("loss",loss))}
    assert len(targets)==3
    *_,frozen,_=inputs(document(TUM_SPEC)[TUM_STAGE])
    correction=document(frozen)["model"]
    rng=np.random.default_rng(32011207)
    ledger=[]
    for name,d,ref in ibims_images():
        rgb=d["rgb"]
        raw=np.load(OUT/"raw-ibims"/(name+".npy"))
        strict=calibration.apply(raw,correction,rgb)
        K=np.asarray(d["calib"]).T
        for click,point in clicks_from_rgb(rgb).items():
            for z in (1.5,2.,3.):
                op=next(k for k,v in FIXED_DISTANCES.items() if v==z)
                _,_,(x0,y0,x1,y1)=placement(strict,point,op,dict(fx=K[0,0],fy=K[1,1]))
                box=[max(x0,CROP[0]),max(y0,CROP[1]),min(x1,CROP[2]),min(y1,CROP[3])]
                roi=np.s_[box[1]:box[3],box[0]:box[2]]
                sensor=ref[roi]
                supported=(sensor>=.5)&(sensor<=10)
                valid=supported & (abs(sensor-z)>REFERENCE_TIE)
                if not valid.any():
                    continue
                rng.permutation(sensor.size)
                noise=rng.normal(size=sensor.size)
                if z!=2 or (name,click) not in targets:
                    continue
                tag,row=targets[name,click]
                at=query_grid(sensor.shape)
                readings=np.where(supported.ravel()[at],sensor.ravel()[at]+.03*noise[at],np.nan)
                folder=OUT/"card-examples"/tag
                folder.mkdir(exist_ok=True,parents=True)
                case=dict(rgb="rgb.png",depth="strict.npy",image=name,click=click,box_xyxy=box,meters=z,
                          readings_m=[float(v) if np.isfinite(v) else None for v in readings])
                (folder/"case.json").write_text(json.dumps(case,indent=2)+"\n",encoding="utf-8")
                assert cv2.imwrite(str(folder/"rgb.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                np.save(folder/"strict.npy",strict)
                _,_,a,b=apply_case(rgb,strict,case)
                truth=sensor<z
                fixed=int((valid&(a!=truth)&(b==truth)).sum())
                harmed=int((valid&(a==truth)&(b!=truth)).sum())
                assert (fixed,harmed)==(int(row["fixed"]),int(row["harmed"]))
                assert cv2.imwrite(str(folder/"comparison.png"),render(rgb,strict,case))
                ledger.append(dict(selection=tag,image=name,click=click,box=box,scored=int(valid.sum()),base_wrong=int(row["base_wrong"]),fixed=fixed,harmed=harmed,
                                   input=str((folder/"case.json").relative_to(OUT)),comparison=str((folder/"comparison.png").relative_to(OUT))))
        if len(ledger)==3:
            break
    assert len(ledger)==3 and change(loss)<0
    save("card-examples",ledger)


if __name__=="__main__":
    run()
