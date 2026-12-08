"""Independently verify right-view asset receipts, frozen poses, and ray evidence."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from functools import cache
from hashlib import file_digest
from importlib.util import module_from_spec,spec_from_file_location
from math import isclose
from pathlib import Path
from dataclasses import replace
import sys

import cv2
import numpy as np
from scipy.io import loadmat

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/"research_20261118"),str(HERE.parent/"research_round10_20261119")]
from protocol import ROOT,dev_core,document,fingerprints
from geometry import Box,Camera,footprint


def load_owned(name):
    spec=spec_from_file_location(name,HERE/f"{name}.py")
    module=module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


asset_module=load_owned("assets")
load_owned("queries")
stereo_module=load_owned("stereo")
analysis_module=load_owned("analyze")
ASSETS=asset_module.ASSETS
SCENES=asset_module.SCENES
OFFICIAL_PAGE=asset_module.OFFICIAL_PAGE
TOLERANCES=(.02,.05)
parse_header=asset_module.parse_header
calibration=stereo_module.calibration
depth_from_disparity=stereo_module.depth_from_disparity
camera_box=stereo_module.camera_box
map_right_hits_back=stereo_module.map_right_hits_back
mapped_right_surface=stereo_module.mapped_right_surface
OUTPUT=analysis_module.OUTPUT
group_rows=analysis_module.group_rows


def csv(path):
    import csv as csv_module
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv_module.DictReader(stream))


@cache
def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def pfm(path):
    payload=path.read_bytes()
    width,height,scale,data=parse_header(payload)
    values=np.frombuffer(data,dtype=np.dtype("<f4" if scale<0 else ">f4")).reshape(height,width)
    return np.flipud(values).astype(np.float32),(width,height,scale,len(data))


def assert_fields(observed, expected):
    for key,value in expected.items():
        if isinstance(value,bool) or isinstance(value,str):
            assert observed[key]==str(value),(key,observed[key],value)
        elif isinstance(value,(float,np.floating)):
            assert isclose(float(observed[key]),float(value),rel_tol=1e-12,abs_tol=1e-12),(key,observed[key],value)
        else:
            assert int(observed[key])==int(value),(key,observed[key],value)


def check_receipts(query,assets,synthetic,score,analysis):
    input_hashes={}
    output_hashes={}
    for stage,path in (("queries",query),("assets",assets),("synthetic",synthetic),("score",score)):
        record=document(path/"run.json")
        assert record["status"]=="completed"
        for rel,digest in record["source_sha256"].items():
            snap=path/"source_snapshot"/rel
            assert sha(snap)==digest,(stage,rel)
        for rel,digest in record.get("output_sha256",{}).items():
            assert sha(ROOT/rel)==digest,(stage,rel)
            output_hashes[rel]=digest
        result=document(path/"result.json")
        for rel,digest in result.get("input_sha256",{}).items():
            assert sha(ROOT/rel)==digest,(stage,rel)
            input_hashes[rel]=digest
    result=document(analysis/"result.json")
    assert result["status"]=="completed"
    assert sha(HERE/"analyze.py")==result["source_sha256"]["tools/research_round11_20261119/analyze.py"]
    for rel,digest in result["input_sha256"].items():
        assert sha(ROOT/rel)==digest,rel
        input_hashes[rel]=digest
    for rel,digest in result["output_sha256"].items():
        assert sha(ROOT/rel)==digest,rel
        output_hashes[rel]=digest
    qa=ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    receipt=document(qa/"QA.json")
    assert receipt["sample_count"]==654
    assert sha(qa/"FROZEN_PLAN.json")==receipt["plan_sha256"]
    assert sha(qa/"RESULTS.json")==receipt["result_sha256"]
    return input_hashes,output_hashes


def check_source_assets(query,assets_run,score_run):
    record={r["scene"]:r for r in document(assets_run/"assets.json")}
    assert set(record)==set(SCENES)
    result=document(assets_run/"result.json")
    assert result["official_page"]==OFFICIAL_PAGE
    actual={}
    for scene in SCENES:
        folder=ASSETS/scene
        entry=record[scene]
        path=folder/"disp1.pfm"
        assert path.relative_to(ROOT).as_posix()==entry["path"]
        assert sha(path)==entry["sha256"]==result["right_pfm_sha256"][scene]
        disparity,(width,height,scale,payload_bytes)=pfm(path)
        left,(left_width,left_height,left_scale,left_bytes)=pfm(folder/"disp0.pfm")
        left_image=cv2.imread(str(folder/"im0.png"),cv2.IMREAD_UNCHANGED)
        right_image=cv2.imread(str(folder/"im1.png"),cv2.IMREAD_UNCHANGED)
        assert left_image is not None and right_image is not None and left_image.shape==right_image.shape
        image_h,image_w=left_image.shape[:2]
        assert disparity.shape==left.shape==(image_h,image_w)
        assert width==left_width==image_w and height==left_height==image_h
        assert payload_bytes==width*height*4 and entry["bytes"]==path.stat().st_size
        assert abs(scale)<1. and abs(left_scale)<1. and np.isfinite(disparity).any()
        assert int((np.isfinite(disparity)&(disparity>0)).sum())==entry["pfm"]["positive_finite"]
        cal=calibration(folder/"calib.txt")
        if (cal["left"].width,cal["left"].height)!=(image_w,image_h):
            assert sorted((cal["left"].width,cal["left"].height))==sorted((image_w,image_h))
            cal["left"]=replace(cal["left"],width=image_w,height=image_h)
            cal["right"]=replace(cal["right"],width=image_w,height=image_h)
        actual[scene]=cal
    query_doc=document(query/"queries.json")
    assert query_doc["counts"]==dict(scenes=11,common_poses=len(query_doc["common_world_pose_keys"]),paired_queries=891)
    scenes_rows={r["scene"]:r for r in query_doc["images"]}
    poses=defaultdict(dict)
    for item in query_doc["boxes"]:
        poses[item["scene"]][item["query_id"]]=item
    ids={tuple(key) for key in query_doc["common_world_pose_keys"]}
    assert len(ids)==81
    for scene in SCENES:
        assert len(poses[scene])==81
        cal=actual[scene]
        expected_doc=scenes_rows[scene]
        assert isclose(cal["baseline_m"],expected_doc["baseline_m"],abs_tol=1e-12)
        assert (cal["left"].width,cal["left"].height)==tuple(expected_doc["raster"][k] for k in ("width","height"))
        for query_id,item in poses[scene].items():
            assert query_id<81 and tuple(item["original_pose_key"])==tuple(query_doc["common_world_pose_keys"][query_id])
            left_box=Box(**item["box"])
            right_box=Box(**item["right_box"])
            assert np.allclose(np.asarray(right_box.low),np.asarray(left_box.low)-[cal["baseline_m"],0.,0.])
            for cam,box,n,side in ((cal["left"],left_box,item["left_rays"],"left"),
                                   (cal["right"],right_box,item["right_rays"],"right")):
                area=footprint(cam,box)
                assert area.fully_visible and int(area.inside.sum())==n,(scene,query_id,side)
    return record,actual,query_doc


def expected_ray(depth, area, eps):
    z=depth[area.region]
    inside=area.inside
    valid=inside&np.isfinite(z)&(z>=.001)&(z<=10.)
    hit=valid&(z>area.enter+eps)&(z<area.leave-eps)
    clear=valid&(z>area.leave+eps)
    blocked=valid&(z<area.enter-eps)
    boundary=valid&~(hit|clear|blocked)
    invalid=inside&~valid
    state="hit" if hit.any() else "clear" if int(clear.sum())==int(inside.sum()) else "unknown"
    cy,cx=area.center
    center="hit" if 0<=cy<hit.shape[0] and 0<=cx<hit.shape[1] and hit[cy,cx] else (
        "clear" if 0<=cy<clear.shape[0] and 0<=cx<clear.shape[1] and clear[cy,cx] else "unknown")
    block=bool(np.any(hit[1:,1:]&hit[:-1,1:]&hit[1:,:-1]&hit[:-1,:-1]))
    supported="hit" if block else "clear" if int(clear.sum())==int(inside.sum()) else "unknown"
    return dict(state=state,center=center,rays=int(inside.sum()),hit_pixels=int(hit.sum()),clear_pixels=int(clear.sum()),
                blocked_pixels=int(blocked.sum()),boundary_pixels=int(boundary.sum()),invalid_pixels=int(invalid.sum()),
                hit_block_2x2=block,supported_state=supported,supported_center=center,supported_rays=int(inside.sum()),
                supported_hit_pixels=int(hit.sum()),supported_clear_pixels=int(clear.sum()),supported_blocked_pixels=int(blocked.sum()),
                supported_boundary_pixels=int(boundary.sum()),supported_invalid_pixels=int(invalid.sum()),supported_hit_block_2x2=block)


def check_all_views(query_doc,score,calibrations,per,paired):
    assert len(per)==891*2*2==3564 and len(paired)==891*2==1782
    pose_map={scene:{q["query_id"]:q for q in query_doc["boxes"] if q["scene"]==scene} for scene in SCENES}
    sensor_summary=Counter()
    counts=defaultdict(Counter)
    for scene in SCENES:
        folder=ASSETS/scene
        cal=calibrations[scene]
        left_disp,_=pfm(folder/"disp0.pfm")
        right_disp,_=pfm(folder/"disp1.pfm")
        left_depth=depth_from_disparity(left_disp,cal)
        right_depth=depth_from_disparity(right_disp,cal)
        for query_id,pose in pose_map[scene].items():
            left_box=Box(**pose["box"])
            right_box=Box(**pose["right_box"])
            left_area=footprint(cal["left"],left_box)
            right_area=footprint(cal["right"],right_box)
            for tolerance in TOLERANCES:
                lrow=per[scene,query_id,tolerance,"left"]
                rrow=per[scene,query_id,tolerance,"right"]
                left=expected_ray(left_depth,left_area,tolerance)
                right=expected_ray(right_depth,right_area,tolerance)
                assert_fields(lrow,left)
                assert_fields(rrow,right)
                left_supported,right_supported=left["supported_state"],right["supported_state"]
                observed=("hit" if "hit" in (left_supported,right_supported) else
                          "clear" if "clear" in (left_supported,right_supported) else "unknown")
                pair=paired[scene,query_id,tolerance]
                assert_fields(pair,dict(scene=scene,query_id=query_id,tolerance_m=tolerance,
                                       left_state=left_supported,right_state=right_supported,two_view_state=observed,
                                       left_unknown_right_resolved=left_supported=="unknown" and right_supported!="unknown",
                                       left_unknown_right_hit=left_supported=="unknown" and right_supported=="hit",
                                       left_unknown_right_clear=left_supported=="unknown" and right_supported=="clear",
                                       view_conflict={left_supported,right_supported}=={"hit","clear"}))
                right_extra=map_right_hits_back(dict(right_area=right_area),left_depth,right_depth,cal,tolerance)
                for key,value in right_extra.items():
                    field="right_hits_"+key
                    if value is None: assert pair[field]==""
                    elif isinstance(value,float): assert isclose(float(pair[field]),value,rel_tol=1e-12,abs_tol=1e-12)
                    else: assert int(pair[field])==value
                left_extra=mapped_right_surface(dict(left_area=left_area),left_disp,right_disp,left_depth,right_depth,cal,tolerance)
                for key,value in left_extra.items():
                    field="right_surface_"+key
                    if value is None: assert pair[field]==""
                    elif isinstance(value,float): assert isclose(float(pair[field]),value,rel_tol=1e-12,abs_tol=1e-12)
                    else: assert int(pair[field])==value
                counts[tolerance]["paired"]+=1
                counts[tolerance][f"left_{left_supported}"]+=1
                counts[tolerance][f"right_{right_supported}"]+=1
                counts[tolerance]["left_unknown_right_hit"]+=left_supported=="unknown" and right_supported=="hit"
                counts[tolerance]["left_unknown_right_clear"]+=left_supported=="unknown" and right_supported=="clear"
                counts[tolerance]["view_conflict"]+=pair["view_conflict"]=="True"
    return counts


def check_analysis(analysis,per,paired):
    metrics=document(analysis/"result.json")["counts"]
    per_scenes=csv(analysis/"per_scene.csv")
    transitions=csv(analysis/"two_view_transitions.csv")
    observed=defaultdict(Counter)
    for key,pair in paired.items():
        scene,qid,tol=key
        left,right=(per[scene,qid,tol,side] for side in ("left","right"))
        observed[tol,"scene",scene]["poses"]+=1
        for view,state in (("left",pair["left_state"]),("right",pair["right_state"])):
            observed[tol,"scene",scene][f"{view}_{state}"]+=1
        for field in ("left_unknown_right_hit","left_unknown_right_clear"):
            observed[tol,"scene",scene][field]+=pair[field]=="True"
        observed[tol,"scene",scene]["left_hit_right_unknown"]+=pair["left_state"]=="hit" and pair["right_state"]=="unknown"
        observed[tol,"scene",scene]["left_clear_right_unknown"]+=pair["left_state"]=="clear" and pair["right_state"]=="unknown"
        observed[tol,"scene",scene]["both_known_conflict"]+=pair["view_conflict"]=="True"
        for field in ("right_hits_left_occluded_surface","right_hits_left_same_surface","right_hits_left_unmatched",
                      "right_surface_left_box_ray_samples","right_surface_right_projection_in_frame",
                      "right_surface_right_depth_valid","right_surface_depth_agreement","right_surface_disparity_agreement_1px"):
            observed[tol,"scene",scene][field]+=int(pair[field])
        observed[tol,"transition",pair["left_state"],pair["right_state"]]["boxes"]+=1
        observed[tol,"transition",pair["left_state"],pair["right_state"]][scene]+=1
    assert len(per_scenes)==22 and len(transitions)==14
    for row in per_scenes:
        eps=float(row["tolerance_m"]);scene=row["scene"]
        counts=observed[eps,"scene",scene]
        rename={"right_hits_left_occluded_surface":"right_hits_on_left_occluded_surfaces",
                "right_hits_left_same_surface":"right_hits_on_left_same_surfaces",
                "right_hits_left_unmatched":"right_hits_unmatched_in_left"}
        for key,val in counts.items():
            destination=rename.get(key,key)
            if destination in row:
                assert int(row[destination])==val,(eps,scene,key,row[destination],val)
        box_rays=counts["right_surface_left_box_ray_samples"]
        depth_valid=counts["right_surface_right_depth_valid"]
        rate_checks=(("right_box_in_frame_pct",counts["right_surface_right_projection_in_frame"],box_rays),
                     ("right_surface_valid_pct",depth_valid,box_rays),
                     ("left_to_right_depth_agreement_pct",counts["right_surface_depth_agreement"],depth_valid),
                     ("left_to_right_disparity_agreement_1px_pct",counts["right_surface_disparity_agreement_1px"],depth_valid))
        for label,numer,denom in rate_checks:
            expected=100*numer/denom if denom else None
            assert expected is None and row[label]=="" or isclose(float(row[label]),expected,abs_tol=1e-10)
    for row in transitions:
        eps=float(row["tolerance_m"])
        value=observed[eps,"transition",row["left_state"],row["right_state"]]
        assert int(row["boxes"])==value["boxes"]
        assert int(row["scenes"])==sum(value[scene]>0 for scene in SCENES)
    expected_totals={}
    for eps in TOLERANCES:
        rows=[(key,pair) for key,pair in paired.items() if key[2]==eps]
        total=len(rows)
        sums=Counter()
        resolving=set()
        for (scene,qid,_),pair in rows:
            sums["left_unknown"]+=pair["left_state"]=="unknown"
            for key in ("left_unknown_right_hit","left_unknown_right_clear","right_surface_left_box_ray_samples",
                        "right_surface_right_projection_in_frame","right_surface_right_depth_valid",
                        "right_surface_depth_agreement","right_surface_disparity_agreement_1px",
                        "right_hits_left_occluded_surface","right_hits_left_same_surface","right_hits_left_unmatched"):
                sums[key]+=pair[key]=="True" if key.startswith("left_unknown_right_") else int(pair[key])
            if pair["left_unknown_right_hit"]=="True" or pair["left_unknown_right_clear"]=="True":resolving.add(scene)
        resolved=sums["left_unknown_right_hit"]+sums["left_unknown_right_clear"]
        expected=dict(paired_poses=total,left_unknown=sums["left_unknown"],right_resolves_left_unknown=resolved,
                      extra_collision=sums["left_unknown_right_hit"],extra_clear_ray_coverage=sums["left_unknown_right_clear"],
                      resolved_scenes=len(resolving),
                      reverse_projected_right_hits=sums["right_hits_left_occluded_surface"]+sums["right_hits_left_same_surface"]+sums["right_hits_left_unmatched"],
                      right_hits_on_left_occluded_surfaces=sums["right_hits_left_occluded_surface"],
                      right_hits_on_left_same_surfaces=sums["right_hits_left_same_surface"],
                      right_hits_without_left_depth=sums["right_hits_left_unmatched"],
                      left_box_ray_samples=sums["right_surface_left_box_ray_samples"],
                      right_projection_in_frame=sums["right_surface_right_projection_in_frame"],
                      right_depth_valid=sums["right_surface_right_depth_valid"],
                      right_projection_coverage=sums["right_surface_right_projection_in_frame"]/sums["right_surface_left_box_ray_samples"],
                      right_reference_coverage=sums["right_surface_right_depth_valid"]/sums["right_surface_left_box_ray_samples"],
                      disparity_cross_consistency_px1=sums["right_surface_disparity_agreement_1px"],
                      disparity_cross_consistency_given_depth=sums["right_surface_disparity_agreement_1px"]/sums["right_surface_right_depth_valid"],
                      depth_cross_consistency=sums["right_surface_depth_agreement"],
                      depth_cross_consistency_given_valid=sums["right_surface_depth_agreement"]/sums["right_surface_right_depth_valid"])
        expected_totals[str(eps)]=expected
        assert set(metrics[str(eps)])==set(expected)
        for key,value in expected.items(): assert isclose(float(metrics[str(eps)][key]),float(value),abs_tol=1e-12)
    assert expected_totals["0.02"]["paired_poses"]==891
    assert expected_totals["0.02"]["extra_collision"]==5 and expected_totals["0.02"]["extra_clear_ray_coverage"]==6
    assert expected_totals["0.05"]["extra_collision"]==6 and expected_totals["0.05"]["extra_clear_ray_coverage"]==6
    return expected_totals


def check_synthetic(folder):
    rows=csv(folder/"synthetic.csv")
    assert len(rows)==10
    for baseline in (.2,.4,.68,1.,1.5):
        empty=next(r for r in rows if r["baseline_m"]==str(baseline) and r["scene"]=="occluded_empty")
        collision=next(r for r in rows if r["baseline_m"]==str(baseline) and r["scene"]=="occluded_collision")
        assert empty["left_rgb_sha256"]==collision["left_rgb_sha256"] and empty["left_state"]==collision["left_state"]=="unknown"
        assert collision["right_state"]=="hit"
        if baseline==1.5:
            assert empty["right_state"]=="clear"
        else:
            assert empty["right_state"]=="unknown"
    qa=ROOT/"outputs/part3/round10-20261119/DELIVERY_QA.json"
    assert document(qa)["status"]=="passed"
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries-attempt",type=int,default=4)
    parser.add_argument("--assets-attempt",type=int,default=2)
    parser.add_argument("--synthetic-attempt",type=int,default=5)
    parser.add_argument("--score-attempt",type=int,default=6)
    parser.add_argument("--analysis-attempt",type=int,default=5)
    args=parser.parse_args()
    stages=("queries","assets","synthetic","score","analysis")
    attempts=[getattr(args,f"{x}_attempt") for x in stages]
    if min(attempts)<1:parser.error("attempt numbers must be positive")
    folders={name:ROOT/f"outputs/part3/round11-20261119/{name}-{getattr(args,f'{name}_attempt'):03}" for name in stages}
    inputs,outputs=check_receipts(folders["queries"],folders["assets"],folders["synthetic"],folders["score"],folders["analysis"])
    assets,calibrations,query_doc=check_source_assets(folders["queries"],folders["assets"],folders["score"])
    per,paired=group_rows(folders["score"])
    results=check_all_views(query_doc,folders["score"],calibrations,per,paired)
    metrics=check_analysis(folders["analysis"],per,paired)
    synth=check_synthetic(folders["synthetic"])
    all_outputs={}
    for name,path in folders.items():
        record=document(path/"run.json") if name!="analysis" else document(path/"result.json")
        for relative,expected in record.get("output_sha256",{}).items():
            all_outputs[relative]=expected
    qa=ROOT/"outputs/part3/round11-20261119/DELIVERY_QA.json"
    dev_core.dump(qa,dict(status="passed",checked_utc=dev_core.stamp(),selected_runs={k:v.name for k,v in folders.items()},
                  scenes=len(SCENES),common_poses=len(query_doc["common_world_pose_keys"]),paired_poses=len(paired),
                  per_view_rows=len(per),synthetic_cases=len(synth),summary=metrics,verified_right_pfm_count=len(assets),
                  official_654_receipt_verified=True,checksummed_files=len(inputs),
                  verifier_sha256=sha(Path(__file__)),published_sha256=all_outputs))
    print(f"Verified {len(per)} individual view judgments, {len(paired)} paired poses, and {len(assets)} right-map receipts.")


if __name__=="__main__":
    main()
