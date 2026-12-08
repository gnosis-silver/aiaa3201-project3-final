"""Check VDA alignment and history blending on independent supports."""

from collections import defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo_candidate_ledger import aggregate
from video import FILES, SOURCE, read_video_frames
from video_continue import sample

STAGE = "video-alignment-gates"
SPEC = Path(__file__).with_name("video_alignment_gates_spec.json")
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
WINDOWS = PILOTS / "vda-windows-001/windows.npz"
TRUTH = PILOTS / "tum-video-truth-002"
MODELS = PILOTS / "tum-video-models-001"
RGB = PILOTS / "tum-video-inputs-001"


def relative_zero_counts(rgb, depth, blue):
    counts = []
    for model, source in depth.items():
        if source.shape[1:3] != rgb.shape[1:3]:
            source = np.stack([cv2.resize(f, (rgb.shape[2], rgb.shape[1]), interpolation=cv2.INTER_NEAREST) for f in source])
        for name, mask in (("sky_color",blue),("other",~blue)):
            d = source[mask]
            low, high = np.quantile(source,(.01,.99))
            counts.append(dict(model=model, region=name, pixels=len(d), raw_exact_zero=int((d==0).sum()),
                          percent_display_floor=int((d<=low).sum()), fixed_low=float(low), fixed_high=float(high)))
    return counts


def align_windows(rgb, blue, cfg):
    rows = []
    with np.load(WINDOWS,allow_pickle=False) as source:
        outputs = source["origin_0_raw"]
        ids = source["origin_0_ids"]
    shape = outputs.shape[-2:]
    yy, xx = np.indices(shape)
    spatial = np.stack([np.ones(shape),xx/(shape[1]-1)-.5,yy/(shape[0]-1)-.5,
                        (xx/(shape[1]-1)-.5)*(yy/(shape[0]-1)-.5)],axis=-1)
    for j in range(1,len(ids)):
        a, b = ids[j-1], ids[j]
        both, first, second = np.intersect1d(a,b,return_indices=True)
        earlier, later = outputs[j-1,first], outputs[j,second]
        native = float(np.ptp(np.quantile(earlier,(.01,.99))))
        assert native>0 and len(both)>=4
        sky = blue[both]
        coords = spatial.reshape(-1,4)
        raw_a, raw_b = [d.reshape(len(both),-1).astype(float)/native for d in (earlier,later)]
        training = np.arange(0,len(both),2)
        evaluation = np.arange(1,len(both),2)
        selection = np.flatnonzero((yy%5==0)&(xx%5==0))
        data = raw_b[training][:,selection].ravel()
        target = raw_a[training][:,selection].ravel()
        low = data > cfg["minimum_range_fraction"]
        sky_train = sky[training].reshape(len(training),-1)[:,selection].ravel()
        locations = np.tile(coords[selection],(len(training),1))
        candidates = {}
        for method, use in (("gain_only",np.ones(len(data),bool)),("affine",np.ones(len(data),bool)),
                            ("affine_above_floor",low),("affine_nonblue",~sky_train),("bilinear_grid",~sky_train)):
            if method=="bilinear_grid":
                features = np.hstack([locations[use]*data[use,None],locations[use]])
                solutions = np.linalg.solve(features.T@features + cfg["ridge"]*len(features)*np.diag([0,1,1,1,0,1,1,1]),
                                            features.T@target[use])
                result = raw_b[evaluation]*(coords@solutions[:4])+(coords@solutions[4:])
            else:
                features = data[use,None] if method=="gain_only" else np.column_stack([data[use],np.ones(use.sum())])
                fit = np.linalg.lstsq(features,target[use],rcond=None)[0]
                result = raw_b[evaluation]*fit[0]+(fit[1] if len(fit)>1 else 0.)
            candidates[method] = result
        for method, result in candidates.items():
            eval_sky = sky[evaluation].reshape(len(evaluation),-1)
            ground = raw_a[evaluation]
            for name, mask in (("sky_color",eval_sky),("other",~eval_sky)):
                for clamp in (False,True):
                    pred = result.clip(0) if clamp else result
                    scores = np.abs(pred[mask]-ground[mask])
                    rows.append(dict(pair=j, method=method, region=name, clamp=clamp,
                                     shared_frames=len(both), held_frames=len(evaluation), pixels=len(scores),
                                     absolute_error=float(scores.sum()), zeros=int((pred[mask]==0).sum())))
    return rows


def temporal_gates(cfg, calibrations):
    rows = []
    groups = defaultdict(list)
    with np.load(TRUTH / "tracks.npz",allow_pickle=False) as tracks:
        for tag in tracks.files:
            clip, ij = tag.split("__")
            i,j = map(int,ij.split("-"))
            if j-i in cfg["lags"]:
                groups[clip].append((tag,i,j))
        for clip, groups_for_clip in groups.items():
            fit = calibrations[clip]
            with np.load(MODELS/f"{clip}.npz",allow_pickle=False) as archive:
                pred = archive["518_VDA"]*float(fit["gain"])+float(fit["offset"])
            with np.load(RGB/f"{clip}.npz",allow_pickle=False) as archive:
                gray = np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in archive["rgb"]]).astype(np.float32)/255
            for tag,i,j in groups_for_clip:
                a = tracks[tag]
                keep = (a[:,10] > 0) & np.isfinite(a[:,11])
                a = a[keep]
                if len(a)<4:
                    continue
                x, y = a[:,:2].astype(int).T
                base = sample(pred[j],a[:,2:4])
                history = pred[i,y,x]
                depth_old = 1./a[:,4]
                depth_now = 1./a[:,6]
                photo = abs(gray[i,y,x]-sample(gray[j],a[:,8:10]))
                change = abs(history - sample(pred[j],a[:,8:10]))
                reference_close = a[:,11] <= cfg["flow_tolerance_px"]
                delta = (1-cfg["history_weight"])*base+cfg["history_weight"]*history
                err_before = abs(base-depth_now)
                err_after = abs(delta-depth_now)
                true_change = abs(depth_now - depth_old)
                idx = np.arange(len(a))
                budget = max(1,int(round(cfg["gating_fraction"]*len(idx))))
                search = dict(uniform=np.random.default_rng(cfg["seed"]+i+j).permutation(idx), rgb=photo,
                              depth_agreement=change, rgb_and_depth=photo+change,
                              reference_geometry=np.where(reference_close,photo,2+photo))
                for method, score in search.items():
                    chosen = np.argsort(score,kind="stable")[:budget]
                    diff = err_after[chosen]-err_before[chosen]
                    rows.append(dict(clip=clip, sequence=fit["sequence"],kind=fit["kind"],lag=j-i,first=i,
                                     method=method, eligible=len(a), updated=budget, flow_close=int(reference_close[chosen].sum()),
                                     improved=int((diff<0).sum()), worsened=int((diff>0).sum()),
                                     delta_abs_error=float(diff.sum()), true_change=float(true_change[chosen].sum())))
    return rows


def main():
    with (TRUTH / "calibration.csv").open(newline="",encoding="utf-8") as source:
        calibrated = {r["clip"]:r for r in csv.DictReader(source) if r["model"]=="VDA" and r["input_size"]=="518"}
    paths = [SOURCE, WINDOWS, TRUTH/"tracks.npz", TRUTH/"calibration.csv", *(FILES[n]["raw"] for n in FILES)]
    for clip in calibrated:
        paths.extend([MODELS/f"{clip}.npz",RGB/f"{clip}.npz"])
    with run(STAGE,Path(__file__),paths,[],SPEC) as (out,cfg):
        rgb = np.stack([cv2.cvtColor(cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                        for f in read_video_frames(SOURCE,70)]).astype(np.int16)
        blue = (rgb[...,2]-rgb[...,0] >= 25) & (rgb[...,2]-rgb[...,1] >= 7)
        zeros = relative_zero_counts(rgb,{n:np.load(FILES[n]["raw"],allow_pickle=False) for n in FILES},blue)
        align = align_windows(rgb, blue, cfg)
        gates = temporal_gates(cfg,calibrated)
        dev_core.csvout(out/"course-zeros.csv",zeros)
        dev_core.csvout(out/"window-alignment.csv",align)
        dev_core.csvout(out/"history-gates.csv",gates)
        strength = aggregate(align,("method","region","clamp"),("pixels","absolute_error","zeros"))
        for row in strength:
            row["mean_error"]=row["absolute_error"]/row["pixels"]
        updates = aggregate(gates,("kind","lag","method"),("eligible","updated","flow_close","improved","worsened","delta_abs_error","true_change"))
        for row in updates:
            row["mean_error_change_updated"]=row["delta_abs_error"]/row["updated"]
        dev_core.dump(out/"result.json",dict(course_zeros=zeros,overlap=strength,history=updates,
                     scope="Course fits use alternate overlap frames and score the other frames at identical pixels. "
                           "TUM assigns an equal update budget from RGB and prediction cues. The prior value is applied at the known projection "
                           "for all options to separate update selection from readout location. Geometry is a reference-only selection arm."))


if __name__=="__main__":
    main()
