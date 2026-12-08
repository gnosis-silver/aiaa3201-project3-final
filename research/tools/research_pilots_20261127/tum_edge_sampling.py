"""Compare fixed TUM depth samples on the previous tracks and measured mixed footprints."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from tum_video_geometry import (backproject, continuous, grid_points, in_camera, in_reference,
                                partition_at_first, screen_projection, world_points)
from tum_video_inputs import OUT, SPEC as REFERENCE_SPEC
from video_region_motion import verify_output
from tum_edge_sampling_scores import FIELDS, MODELS, SPEC, STAGE, describe_support, sample_methods, write_scores


def taps(image, uv):
    ix, iy = np.floor(uv).astype(np.intp).T
    assert np.all((ix >= 0) & (iy >= 0) & (ix + 1 < image.shape[1]) & (iy + 1 < image.shape[0]))
    return image[iy[:,None] + np.array([0,0,1,1]), ix[:,None] + np.array([0,1,0,1])]


def observations(first, last, start, target, pose, near, close, sensor, prediction):
    x, y = start.T
    start_depth = sensor[first,y,x]
    sensor_taps = taps(sensor[last],target)
    first_model = [stack[first,y,x] for stack in prediction]
    last_model = [taps(stack[last],target) for stack in prediction]
    table = np.column_stack((near, close, target, start_depth, pose, sensor_taps, *first_model, *last_model))
    assert table.shape == (len(start),len(FIELDS))
    return table


def check_legacy(table, prior, mode, cfg, policy):
    support = describe_support(table[:,2:4], table[:,6:10], table[:,5], cfg, policy)
    for m in range(2):
        calculated = sample_methods(table[:,12+4*m:16+4*m], support)[:,0] - table[:,10+m]
        np.testing.assert_allclose(calculated, prior[:,5+2*m+mode], rtol=0, atol=1e-11)
    np.testing.assert_allclose(1./table[:,5]-1./table[:,4], prior[:,3], rtol=0, atol=1e-12)


def denser_seeds(sensor, frames, camera, rotations, centers, cfg, ref):
    seeds = {}
    for first in sorted(frames):
        good = continuous(sensor[first], ref)
        uv = grid_points(good, cfg["cross_edge_stride"])
        depth, world = world_points(first, uv, sensor, camera, rotations, centers)
        split = partition_at_first(world, camera, rotations, centers, sensor.shape[1:], ref)
        use = split == 1
        seeds[first] = uv[use], depth[use], world[use]
    return seeds


def confirm_mixed(first, last, seed, sensor, camera, rotations, centers, cfg, ref):
    start, before_z, world = seed
    h,w = sensor.shape[1:]
    target_xyz = in_camera(world, rotations[last], centers[last])
    new_uv, eligible = screen_projection(target_xyz,camera,w,h,2.)
    candidates = np.flatnonzero(eligible)
    target = new_uv[candidates]
    depth = target_xyz[candidates,2]
    values = taps(sensor[last],target).astype(np.float64)
    info = describe_support(target,values,depth,cfg,ref)
    mixed = info["cross"] | info["gap"]
    chosen = np.flatnonzero(mixed & info["adjacent"] & (info["coverage"] >= cfg["minimum_same_side_weight"]))

    # The median of independently measured compatible taps checks the return
    # projection. The reference change itself is supplied by source depth and pose.
    compatible = np.where(info["agrees"][chosen],values[chosen],np.nan)
    sensed = np.nanmedian(compatible,axis=1)
    back_world = in_reference(backproject(target[chosen],sensed,camera),rotations[last],centers[last])
    back = in_camera(back_world,rotations[first],centers[first])
    back_uv,in_bounds = screen_projection(back,camera,w,h,1.)
    a,b = ref["pair_depth_absolute_tolerance_m"],ref["pair_depth_relative_tolerance"]
    raw_z = before_z[candidates[chosen]]
    geometric = (in_bounds & (np.linalg.norm(back_uv-start[candidates[chosen]],axis=1) <= ref["backprojection_tolerance_px"])
                 & (np.abs(sensed - depth[chosen]) <= np.maximum(a,b*depth[chosen]))
                 & (np.abs(back[:,2]-raw_z) <= np.maximum(a,b*raw_z)))
    accepted = chosen[geometric]
    return start[candidates[accepted]], target[accepted], depth[accepted], dict(
        source_candidates=len(start), projected_inside=len(candidates), mixed_candidates=int(mixed.sum()),
        cross_candidates=int(info["cross"].sum()), gap_candidates=int(info["gap"].sum()),
        majority_candidates=len(chosen), accepted=len(accepted),
        accepted_cross=int(info["cross"][accepted].sum()), accepted_gap=int(info["gap"][accepted].sum()))


def sample_clip(items, native, prediction, tracks, past_points, cfg, ref, tolerance):
    with np.load(native,allow_pickle=False) as original:
        sensor = original["sensor"].astype(np.float32)/5000.
        camera, rotations, centers = (original[k] for k in ("camera","camera_to_world","position"))
    with np.load(prediction,allow_pickle=False) as all_models:
        models = [all_models[f"{cfg['input_size']}_{name}"] for name in MODELS]
    assert models[0].shape == models[1].shape == sensor.shape
    source_indices = {r["first"] for r in items}
    seeds = denser_seeds(sensor, source_indices, camera, rotations, centers, cfg, ref)
    result, coverage = {}, []
    for row in items:
        key, first, last = row["key"], row["first"], row["last"]
        previous, earlier = tracks[key], past_points[key]
        start = previous[:,:2].astype(np.intp)
        pose_depth = previous[:,5]
        near = earlier[:,0]
        close = (earlier[:,1] > 0.) & (earlier[:,2] <= tolerance)
        assert len(earlier) == len(previous) and np.array_equal(close,(previous[:,10] > 0.) & (previous[:,11] <= tolerance))
        pose = observations(first,last,start,previous[:,2:4],pose_depth,near,close,sensor,models)
        flow = observations(first,last,start[close],previous[close,8:10],pose_depth[close],near[close],close[close],sensor,models)
        check_legacy(pose, earlier, 0, cfg, ref)
        check_legacy(flow, earlier[close], 1, cfg, ref)
        start, target, depth, count = confirm_mixed(first,last,seeds[first],sensor,camera,rotations,centers,cfg,ref)
        edge = observations(first,last,start,target,depth,np.ones(len(start),bool),np.zeros(len(start),bool),sensor,models)
        result.update({key+"__screened_pose":pose,key+"__screened_flow":flow,key+"__edge_check":edge})
        coverage.append(dict(clip=row["clip"],sequence=row["sequence"],lag=row["lag"],first=first,last=last,
                             previous_pose=len(pose),previous_flow=len(flow),**count))
    return result, coverage


def main():
    cv2.setNumThreads(2)
    cfg = document(SPEC)[STAGE]
    regional = OUT / f"video-region-motion-{cfg['regional_attempt']:03d}"
    truth = OUT / f"tum-video-truth-{cfg['truth_attempt']:03d}"
    prepared = OUT / f"tum-video-inputs-{cfg['input_attempt']:03d}"
    cached = OUT / f"tum-video-models-{cfg['model_attempt']:03d}"
    previous_files = [regional / n for n in ("inputs.json","tum-regional-points.npz")]
    previous = document(previous_files[0])
    reference = document(REFERENCE_SPEC)["tum-video-truth"]
    ref = {k: reference[k] for k in ("sensor_range_m","support_window_px","support_absolute_span_m","support_relative_span",
                                    "checker_cell_px","checker_margin_px","pair_depth_absolute_tolerance_m",
                                    "pair_depth_relative_tolerance","backprojection_tolerance_px")}
    ref_tolerance = previous["retained_tum_point_tolerance_px"]
    assert ref_tolerance == reference["flow_agreement_px"] and previous["tum_sensor_range_m"] == ref["sensor_range_m"]
    groups = defaultdict(list)
    for item in previous["tum"]:
        groups[item["clip"]].append(item)
    frames = [prepared / (name+".npz") for name in groups]
    model_files = [cached / (name+".npz") for name in groups]
    paths = ((regional,previous_files),(truth,[truth/"tracks.npz"]),(prepared,frames),(cached,model_files))
    inputs = [REFERENCE_SPEC, *(file for root, files in paths for file in (root/"run.json",*files))]
    code = [Path(sys.modules[n].__file__) for n in ("tum_video_inputs","tum_video_geometry","camera_math","video_region_motion",
                                                   "tum_edge_sampling_scores","video_region_motion_scores")]
    with run(STAGE,Path(__file__),inputs,code,SPEC) as (folder,cfg):
        bound = document(folder/"run.json")["input_sha256"]
        previous_receipt = document(regional/"run.json")
        reference_key = REFERENCE_SPEC.relative_to(ROOT).as_posix()
        assert bound[reference_key] == previous_receipt["input_sha256"][reference_key]
        packed, coverage = {}, []
        for root, files in paths:
            verify_output(bound,root,files)
            if root != regional:
                assert all(bound[p.relative_to(ROOT).as_posix()] == previous_receipt["input_sha256"][p.relative_to(ROOT).as_posix()]
                           for p in files)
        with np.load(truth/"tracks.npz",allow_pickle=False) as tracks, np.load(previous_files[1],allow_pickle=False) as past:
            for (clip,items), native, raw in zip(groups.items(),frames,model_files,strict=True):
                evidence, summary = sample_clip(items,native,raw,tracks,past,cfg,ref,ref_tolerance)
                packed.update(evidence)
                coverage.extend(summary)
                print(f"{clip}: {sum(r['previous_pose'] for r in summary):,} screened pose tracks, "
                      f"{sum(r['accepted_cross'] for r in summary):,} confirmed cross-edge tracks",flush=True)
        np.savez_compressed(folder/"four-taps.npz",**packed)
        dev_core.csvout(folder/"geometry-coverage.csv",coverage)
        dev_core.dump(folder/"inputs.json",dict(pairs=previous["tum"],fields=FIELDS,reference=ref,
                      physical_scope="Same frame pairs, fixed model arrays and calibration; depth-confirmed sampling footprint",
                      legacy_pose_points=sum(r["previous_pose"] for r in coverage),
                      legacy_close_flow_points=sum(r["previous_flow"] for r in coverage),
                      current_mixed_points=sum(r["accepted"] for r in coverage)))
        write_scores(folder,folder,cfg)


if __name__ == "__main__":
    main()
