"""Measure whether hole-local anchor evidence transfers to other pixels in the same stereo gap."""

import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from pilot_io import ROOT, dev_core, document, run
from stereo import family
from stereo_border_support import MOBILE, mobile_scene
from stereo_candidate_ledger import MONO, PHOTO_SPEC, EPIPOLAR_SPEC, aggregate, DENSE
from stereo_epipolar import scoring_regions
from stereo_photometry import train_paths, train_scene

STAGE = "stereo-hole-transfer"
SPEC = Path(__file__).with_name("stereo_hole_transfer_spec.json")
FILLS = ("continuous","simple","residual")
METHODS = ("baseline","random_local","spatial_local","rgb_local","same_surface_reference","oracle_fill")


def evaluate(cohort, scene, rgb, truth, valid, arrays, cfg):
    anchors = arrays["window_agree"] & valid
    fills = np.stack([arrays[key] for key in ("fill_current","fill_simple","fill_residual")])
    match = arrays["match"]
    label = arrays["whole_labels"]
    color = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float)
    # Keep scoring coordinates outside each vote's original 11x11 support.
    test = valid & (label>0) & ~maximum_filter(arrays["anchors"], size=11)
    ids = set(np.unique(label[anchors])) & set(np.unique(label[test]))
    sums = []
    rng = np.random.default_rng(cfg["seed"])
    for ident in sorted(ids):
        y,x = np.nonzero((label==ident)&test)
        ay,ax = np.nonzero((label==ident)&anchors)
        if len(ay) < cfg["neighbors"]:
            continue
        n = min(cfg["max_targets_per_hole"],len(y))
        indices = rng.choice(len(y),n,replace=False)
        y,x = y[indices],x[indices]
        mark, ix = cKDTree(np.column_stack([ay,ax])).query(np.column_stack([y,x]),k=cfg["neighbors"])
        iy, xx = ay[ix],ax[ix]
        reference = truth[y,x]
        valid_distance = mark <= cfg["max_radius_px"]
        same_layer = (abs(truth[iy,xx]-reference[:,None]) <= cfg["same_depth_px"]) & valid_distance
        target = fills[:,y,x].T
        votes = abs(fills[:,iy,xx] - match[iy,xx][None])
        error = abs(target-reference[:,None])
        color_gap = np.linalg.norm(color[iy,xx]-color[y,x,None],axis=-1)
        choice = np.zeros(n,int)
        random = np.argmin(np.where(valid_distance,rng.random(mark.shape),np.inf),axis=1)
        rgb_based = np.argmin(np.where(valid_distance,color_gap+.30*mark,np.inf),axis=1)
        same = np.argmin(np.where(same_layer,mark,np.inf),axis=1)
        placement = [choice]
        for selected, supported in ((random,valid_distance.any(axis=1)),
                                    (np.zeros(n,int),valid_distance.any(axis=1)),
                                    (rgb_based,valid_distance.any(axis=1)),(same,same_layer.any(axis=1))):
            rows = np.arange(n)
            chosen = np.argmin(votes[:,rows,selected],axis=0)
            placement.append(np.where(supported,chosen,0))
        placement.append(np.argmin(error,axis=1))
        mixed = (abs(truth[iy,xx]-reference[:,None]) > cfg["same_depth_px"]) & valid_distance
        fragments = (("all",np.ones(n,bool)),("both_layers_in_range",same_layer.any(axis=1)&mixed.any(axis=1)),
                     ("without_same_layer",~same_layer.any(axis=1)))
        for region, use in fragments:
            if use.any():
                for name, chosen in zip(METHODS,placement,strict=True):
                    actual = error[np.arange(n),chosen][use]
                    old = error[use,0]
                    sums.append(dict(cohort=cohort,scene=scene,hole=int(ident),region=region,method=name,
                                     points=int(use.sum()),correct=int((actual<=1).sum()),error_sum=float(actual.sum()),
                                     updated=int((chosen[use]!=0).sum()),fixed=int(((actual<=1)&(old>1)).sum()),
                                     harmed=int(((actual>1)&(old<=1)).sum())))
    return sums


def main():
    scenes = [(f.stem.split("__")[0].removeprefix("disparity-"),f.stem.split("__")[1]) for f in DENSE.glob("disparity-*.npz")]
    paths = [PHOTO_SPEC,EPIPOLAR_SPEC,*[MONO[c]/f"{s}.npz" for c,s in scenes]]
    for cohort,scene in scenes:
        if cohort=="trainQ":
            paths.extend(train_paths(scene))
        else:
            paths.extend(MOBILE/scene/file for file in ("im0.png","im1.png","disp0.pfm","disp1.pfm","calib.txt"))
    modules = ("stereo","stereo_candidate_ledger","stereo_photometry","stereo_border_support","stereo_epipolar")
    with run(STAGE,Path(__file__),paths,[Path(sys.modules[m].__file__) for m in modules],SPEC) as (out,cfg):
        photo = document(PHOTO_SPEC)["stereo-photometry"]
        epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
        records = []
        for cohort,scene in sorted(scenes):
            rgb,_,truth,visible,calib,_ = train_scene(scene) if cohort=="trainQ" else mobile_scene(scene,photo)
            common = scoring_regions(truth,visible,cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),int(calib["ndisp"]),epipolar)["common"]
            with np.load(MONO[cohort]/f"{scene}.npz",allow_pickle=False) as saved:
                records.extend(evaluate(cohort,scene,rgb,truth,common,saved,cfg))
        fields = ("points","correct","error_sum","updated","fixed","harmed")
        summary=aggregate(records,("cohort","region","method"),fields)
        dev_core.csvout(out/"holes.csv",records)
        scene_rows=aggregate(records,("cohort","scene","region","method"),fields)
        dev_core.csvout(out/"scenes.csv",scene_rows)
        dev_core.dump(out/"result.json",dict(rows=len(records),scene_summaries=len(scene_rows),results=summary,
            scope="Saved co-visible holes with at least six two-window anchors. Scores exclude all original 11x11 vote supports. "
                  "All voters pick among the existing three monocular fills. Reference-surface and best-fill arms use GT. "
                  "Targets were spatially subsampled in large holes."))


if __name__=="__main__":
    main()
