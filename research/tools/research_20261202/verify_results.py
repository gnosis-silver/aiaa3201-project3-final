"""Cross-check critical denominators, archive provenance, and the standalone example entry point."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from study_io import ROOT, OUT, PREVIOUS, document, save
from nyu import CHECKPOINT, MANIFEST
from tum_video_models import model_receipts
from pilot_io import fingerprints


def digest(path,kind="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,kind).hexdigest()


def read(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream))


def verify():
    result={}
    for name,n in (("nyu",795),("nyu-filled",795),("tum",72),("ibims",100)):
        rows=read(f"mono-{name}-images.csv")
        primary=[r for r in rows if r["band"]=="all"]
        assert len(primary)==6*n and len({r["image"] for r in primary})==n
        assert all(np.isfinite(float(r["absrel"])) for r in rows)
    with (ROOT/"outputs/part3/continuation-20261112/calibration-risk-003/risk_strict.csv").open() as stream:
        prior={r["id"]:float(r["AbsRel"]) for r in csv.DictReader(stream)}
    now={r["image"]:float(r["absrel"]) for r in read("mono-nyu-filled-images.csv") if r["method"]=="strict" and r["band"]=="all"}
    assert set(prior)==set(now)
    result["nyu_filled_max_error_vs_original_per_image"]=max(abs(a-now[i]) for i,a in prior.items())
    assert result["nyu_filled_max_error_vs_original_per_image"]<1e-6
    for data,views,correct in (("middlebury",11,25315),("eth3d",27,7495)):
        counts=read(f"stereo-{data}-support.csv")
        assert len(counts)==views
        published=sum(int(r["visible_published"]) for r in counts)
        for r in document(OUT/f"stereo-{data}.json"):
            if r["split"]=="all":
                assert r["points"]==published and r["good"]==correct+r["fixed"]-r["harmed"]
        assert all(int(r["hole_good5"])+int(r["hole_bad5"])+int(r["hole_no_covis"])==int(r["fine_only"]) for r in counts)
    for data,placements in (("nyu",535),("ibims",872)):
        rows=read(f"card-{data}-placements.csv")
        assert len([r for r in rows if r["method"]=="guided_idw" and r["policy"]=="grid"])==placements
        assert all(int(r["base_wrong"])-int(r["fixed"])+int(r["harmed"])==int(r["miss"])+int(r["over"]) for r in rows)
    assert len(read("card-eth3d-placements.csv"))==27*9*9
    assert len(read("video-tum-support.csv"))==84
    video=read("video-synthetic-frames.csv")
    assert len({r["layout"] for r in video})==20
    assert all(int(r["whole_donor"])==0 for r in video if r["hidden"]=="1")
    for row in document(OUT/"video-synthetic.json"):
        assert row["joint"]==row["n"]-row["current_miss"]+row["fixed_misses"]-row["lost"]
    with tempfile.TemporaryDirectory() as directory:
        for record in document(OUT/"card-examples.json"):
            file=OUT/record["input"]
            out=Path(directory)/(record["selection"]+".png")
            subprocess.run([sys.executable,str(Path(__file__).with_name("card_demo.py")),str(file),"--output",str(out)],check=True)
            np.testing.assert_array_equal(cv2.imread(str(out)),cv2.imread(str(OUT/record["comparison"])))
    examples=OUT/"card-examples"
    package=OUT/"card-demo.zip"
    staged=package.with_suffix(".partial")
    with zipfile.ZipFile(staged,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(Path(__file__).with_name("card_demo.py"),"card_demo.py")
        for path in sorted(p for p in examples.rglob("*") if p.is_file()):
            archive.write(path,path.relative_to(examples).as_posix())
    with tempfile.TemporaryDirectory() as directory,zipfile.ZipFile(staged) as archive:
        assert archive.testzip() is None
        archive.extractall(directory)
        local=Path(directory)
        for case in sorted(local.glob("*/case.json")):
            replay=local/"replayed.png"
            subprocess.run([sys.executable,str(local/"card_demo.py"),str(case),"--output",str(replay)],check=True)
            np.testing.assert_array_equal(cv2.imread(str(replay)),cv2.imread(str(case.parent/"comparison.png")))
    staged.replace(package)
    ibims=ROOT/"sources/datasets/ibims1-vga"
    published={s.split()[1]:s.split()[0] for s in (ibims/"Ibims_Dataset.sha512").read_text().splitlines()}
    hashes={p:digest(ibims/p,"sha512") for p in ("imagelist.txt","evaluation_scripts.zip","ibims1_core_mat.zip")}
    assert all(published[p]==v for p,v in hashes.items())
    eth=ROOT/"sources/datasets/eth3d-two-view"
    models=model_receipts(fingerprints)[0]
    model_path=CHECKPOINT/"model.safetensors"
    formal=document(ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001/FROZEN_PLAN.json")
    uni=digest(model_path)
    assert uni==formal["inputs"]["checkpoint"]["sha256"]
    result.update(python=sys.version,hardware=platform.processor(),opencv=cv2.__version__,torch=torch.__version__,
                  cuda=torch.cuda.get_device_name(0),replayed_examples=3,eth3d_sha256={p.name:digest(p) for p in eth.glob("*.7z")},
                  ibims_publisher_sha512=hashes,relative_depth_model_records=models,
                  unidepth_sha256=uni,splits={"nyu_dev":795,"nyu_official_historical":654,"tum_monocular":72,
                  "ibims":100,"eth3d_pairs":27,"video_old_layouts":12,"video_new_layouts":8,"tum_video_clips":21})
    source=Path(__file__).parent
    result["code_sha256"]={p.name:digest(p) for p in sorted(source.iterdir()) if p.suffix in (".py",".json")}
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="verified.json" and p.suffix!=".md")
    result["result_sha256"]={p.relative_to(OUT).as_posix():digest(p) for p in files}
    save("verified",result)
    print("Verified all requested families, both external archives and three standalone CLI cases.")


if __name__=="__main__":
    verify()
