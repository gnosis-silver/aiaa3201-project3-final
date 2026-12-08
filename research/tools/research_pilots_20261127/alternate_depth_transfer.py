"""Probe transfer of the alternate single-image model to stereo gaps and difficult video strips."""

from collections import defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from nyu_model_complement import MODEL
from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from stereo_candidate_ledger import DENSE, MONO, PILOTS, PHOTO_SPEC, EPIPOLAR_SPEC, aggregate
from stereo_border_support import MOBILE, mobile_scene
from stereo_epipolar import scoring_regions
from video_thin import profile
from video_thin_recovery import SPEC as THIN_SPEC, geometry, profile_coordinates, render_hard, read_profile


STAGE = "alternate-depth-transfer"
SPEC = Path(__file__).with_name("alternate_depth_transfer_spec.json")
THIN = PILOTS / "video-thin-recovery-002"


def predict(rgb, processor, model):
    import torch

    with torch.inference_mode():
        inputs = processor(images=np.ascontiguousarray(rgb), return_tensors="pt")
        raw = model(inputs.pixel_values.cuda().half())
        output = processor.post_process_depth_estimation(raw, target_sizes=[rgb.shape[:2]])[0]
        inverse = 1./output["predicted_depth"].float().cpu().numpy()
    assert np.isfinite(inverse).all() and (inverse > 0).all()
    return inverse


def stereo_rows(scene, conf, photo, inverse, raw_pred):
    left, _, reference, observed, calib, _ = raw_pred
    with np.load(DENSE/f"disparity-mobile2021__{scene}.npz",allow_pickle=False) as source:
        original, alternative_a, alternative_b = (source[name] for name in ("sgbm_native","full7","rgb_all"))
    with np.load(MONO["mobile2021"]/f"{scene}.npz",allow_pickle=False) as source:
        initial, continuous = source["initial"], source["fill_current"]
    np.testing.assert_array_equal(original>0,initial>0)
    groups = scoring_regions(reference,observed,cv2.cvtColor(left,cv2.COLOR_RGB2GRAY),int(calib["ndisp"]),photo)
    yy,xx = np.indices(reference.shape)
    common = groups["common"]
    sample = (yy%conf["anchor_stride"] == 0) & (xx%conf["anchor_stride"] == 0)
    consistent = (original>0) & (alternative_a>0) & (alternative_b>0)
    consistent &= (abs(original-alternative_a)<=1) & (abs(original-alternative_b)<=1)
    train = sample & consistent
    a = calib["focal_px"]*calib["baseline"]/1000
    raw = a*inverse - calib["doffs"]
    rows, labels = [], []
    methods = {"raw_depth_pro":raw}
    if train.sum() >= conf["min_anchors"]:
        center = np.median(raw[train])
        candidates = {"stereo_label":original,"reference_label":reference}
        # The same positions and one fitted offset for a noisy-label control.
        labelled = train & common
        for label, values in candidates.items():
            offset = float(np.median(values[labelled] - raw[labelled]))
            methods[label] = raw + offset
        use = consistent & common
        for name, mask in (("edge",groups["depth_edge"]),("interior",groups["interior"]),("all",common)):
            valid = use & mask
            labels.append(dict(scene=scene, region=name, points=int(mask.sum()), labels=int(valid.sum()),
                               correct=int((valid & (abs(original-reference)<=1)).sum()), matched_anchors=int(labelled.sum())))
    mono = np.where(initial>0,-1,continuous)
    for name, mask in (("all",common),("edge",groups["depth_edge"]),("interior",groups["interior"])):
        for action, domain in (("gaps",mask & (initial <= 0)),
                               ("heldout_matches",mask & (initial > 0) & ~sample)):
            correct_other = (alternative_a>0) & (abs(alternative_a-reference)<=1)
            correct_other |= (alternative_b>0) & (abs(alternative_b-reference)<=1)
            correct_other |= (mono>0) & (abs(mono-reference)<=1)
            for method, prediction in {"mono_fill":mono, **methods}.items():
                output = domain & (prediction>0) & (prediction<int(calib["ndisp"]))
                correct = output & (abs(prediction-reference)<=1)
                rows.append(dict(scene=scene, region=name, action=action, method=method, points=int(domain.sum()),
                                 output=int(output.sum()), correct=int(correct.sum()),
                                 unique_over_matching_windows_and_mono=int((correct&~correct_other).sum()),
                                 error_sum=float(abs(prediction[output]-reference[output]).sum())))
    return rows,labels


def thin_rows(processor, model, cfg):
    thin = document(THIN_SPEC)["video-thin-recovery"]
    ledger = {(r["layout"],int(r["frame"]),int(r["strip"]),r["kind"],r["method"]):int(r["joint_03"])
              for r in read_tables(THIN/"scores.csv") if r["size"]=="518" and r["arm"]=="thin"}
    cases = {(s["layout"],s["arm"]):s for s in document(THIN/"cases.json")}
    rows = []
    for i in range(thin["large_size_layouts"]):
        layout = geometry(8+i,thin)
        y, positions, offsets = profile_coordinates(layout,thin)
        clear, _ = render_hard(layout,thin,thin["contrasts"][i%len(thin["contrasts"])])
        tag = layout["layout"]
        assert array_digest(clear)==cases[tag,"thin"]["sha256"]
        for frame in thin["simple_targets"]:
            inv = predict(clear[frame],processor,model)
            data, scale = profile(inv,positions[frame],y,thin["scale_quantiles"])
            for index, kind in enumerate(layout["labels"]):
                width = layout["strip_width_px"][index]
                found = read_profile(data[index],scale,offsets[frame,index],width,thin)["joint_03"]
                controls = {m:ledger[tag,frame,index,kind,m] for m in ("ordered","repeat","dav2")}
                rows.append(dict(layout=tag,frame=frame,strip=index,kind=kind,width_px=width,depth_pro=found,
                                 newly_found=int(found and not any(controls.values())),**controls))
    return rows


def read_tables(source):
    with source.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def main():
    import torch
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor
    import sys

    scenes = sorted(p.stem.split("__")[1] for p in DENSE.glob("disparity-mobile2021__*.npz"))
    paths = [PHOTO_SPEC,EPIPOLAR_SPEC,THIN_SPEC,THIN/"scores.csv",THIN/"cases.json",THIN/"run.json",
             *(MODEL/name for name in ("config.json","preprocessor_config.json","model.safetensors","source.json"))]
    for name in scenes:
        paths += [DENSE/f"disparity-mobile2021__{name}.npz",MONO["mobile2021"]/f"{name}.npz"]
        paths += [MOBILE/name/file for file in ("im0.png","im1.png","disp0.pfm","disp1.pfm","calib.txt")]
    modules = ("nyu_model_complement","protocol","stereo_candidate_ledger","stereo_border_support","stereo_epipolar",
               "video_thin","video_thin_scene","video_thin_recovery","video_thin_scores")
    with run(STAGE,Path(__file__),paths,[Path(sys.modules[m].__file__) for m in modules],SPEC) as (out,cfg):
        input_hashes = document(out/"run.json")["input_sha256"]
        assert input_hashes[(MODEL/"model.safetensors").relative_to(ROOT).as_posix()] == document(MODEL/"source.json")["sha256"]
        processor = DepthProImageProcessor.from_pretrained(MODEL,local_files_only=True)
        model = DepthProForDepthEstimation.from_pretrained(MODEL,torch_dtype=torch.float16,
                    attn_implementation="sdpa",local_files_only=True).cuda().eval()
        photo = document(PHOTO_SPEC)["stereo-photometry"]
        epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
        scored, labels = [], []
        for name in scenes:
            inputs = mobile_scene(name,photo)
            inverse = predict(inputs[0],processor,model)
            a,b = stereo_rows(name,cfg,epipolar,inverse,inputs)
            scored.extend(a)
            labels.extend(b)
            print(f"Completed stereo probe for {name}",flush=True)
        strips = thin_rows(processor,model,cfg)
        for name,rows in (("stereo-edges",scored),("stereo-labels",labels),("thin-strips",strips)):
            dev_core.csvout(out/f"{name}.csv",rows)
        dev_core.dump(out/"result.json",dict(stereo=aggregate(scored,("region","action","method"),
                      ("points","output","correct","unique_over_matching_windows_and_mono","error_sum")),
                      labels=aggregate(labels,("region",),("points","labels","correct","matched_anchors")),
                      strips=aggregate(strips,("kind",),("ordered","repeat","dav2","depth_pro","newly_found")),
                      scope="Separate Middlebury 2021 scenes and six synthetic low-contrast layouts. "
                            "Stereo reference anchors are a diagnostic upper-bound arm using common fitting positions; no label training or temporal estimator is fitted."))


if __name__=="__main__":
    main()
