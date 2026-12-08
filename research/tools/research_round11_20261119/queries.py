"""Freeze same-world box poses for both registered stereo cameras."""
from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
import re
import sys
import cv2

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"research_20261118"),str(HERE.parent/"research_round10_20261119")]

from protocol import ROOT, dev_core, document, fingerprints
from geometry import Box, Camera, footprint
from assets import SCENES

ASSETS=ROOT/"sources/datasets/middlebury-mobile-2021"
ROUND10=ROOT/"outputs/part3/round10-20261119/queries-001/queries.json"
SIZES={"small":(.28,.22,.24),"large":(.48,.36,.36)}
DEPTHS=(1.8,2.8,4.0)
MID_U=(.30,.40,.50,.60,.70)
MID_V=(.32,.50,.68)
TOLERANCES=(.02,.05)


def calibration(path,raster_size):
    values={}
    for line in path.read_text(encoding="ascii").splitlines():
        if "=" not in line:
            continue
        name,value=line.split("=",1)
        if value.startswith("["):
            numbers=[float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?",value)]
            assert len(numbers)==9,name
            values[name]=[numbers[i:i+3] for i in range(0,9,3)]
        else:
            try:
                values[name]=float(value)
            except ValueError:
                continue
    declared_width,declared_height=int(values["width"]),int(values["height"])
    width,height=raster_size
    assert sorted((width,height))==sorted((declared_width,declared_height)),path
    cameras=[]
    for key in ("cam0","cam1"):
        k=values[key]
        assert k[0][1]==k[1][0]==0. and k[2]==[0.,0.,1.]
        cameras.append(Camera(k[0][0],k[1][1],k[0][2],k[1][2],width,height))
    return dict(cameras=[c.__dict__ for c in cameras],baseline_m=values["baseline"]/1000.,
                doffs_px=values["doffs"],original_calibration=dict(width=declared_width,height=declared_height),
                raster=dict(width=width,height=height),
                raster_dimension_override=(width!=declared_width or height!=declared_height))


def plan_scene(scene, calib):
    left,right=(Camera(**value) for value in calib["cameras"])
    baseline=calib["baseline_m"]
    doffs=calib["doffs_px"]
    poses=[]
    for size_name,z,mu,mv in product(SIZES,DEPTHS,MID_U,MID_V):
        middle_u=mu*left.width
        mid_v=mv*left.height
        disparity=left.fx*baseline/z-doffs
        u=middle_u+disparity/2.
        center=(left.at_depth(u,mid_v,z))
        box=Box.centered(center,SIZES[size_name])
        right_box=Box((box.low[0]-baseline,box.low[1],box.low[2]),
                      (box.high[0]-baseline,box.high[1],box.high[2]))
        left_view=footprint(left,box)
        right_view=footprint(right,right_box)
        if not(left_view.fully_visible and right_view.fully_visible and left_view.inside.any() and right_view.inside.any()):
            continue
        item=dict(size_name=size_name,size_m=list(SIZES[size_name]),center_depth_m=z,
                  center_world_m=list(box.center),box={"low":list(box.low),"high":list(box.high)},
                  right_box={"low":list(right_box.low),"high":list(right_box.high)},
                  shared_image_center_u=middle_u,shared_image_center_v=mid_v,
                  center_u_left=u,center_u_right=right.cx+right.fx*(center[0]-baseline)/center[2],
                  left_rays=int(left_view.inside.sum()),right_rays=int(right_view.inside.sum()),
                  original_pose_key=[size_name,z,mu,mv])
        poses.append(item)
    return poses


def freeze(folder):
    previous=document(ROUND10)
    source_ids={scene:ASSETS/scene for scene in SCENES}
    calibrations={}
    for scene,source in source_ids.items():
        image=cv2.imread(str(source/"im0.png"),cv2.IMREAD_UNCHANGED)
        assert image is not None
        height,width=image.shape[:2]
        item=calibration(source/"calib.txt",(width,height))
        assert (item["cameras"][0]["width"],item["cameras"][0]["height"])==(width,height)
        calibrations[scene]=item
    rgb_paths=[p for scene,source in source_ids.items() for p in (source/"im0.png",source/"im1.png",source/"calib.txt")]
    mobile_reg=ROOT/"sources/web-evidence/2026-11-19-middlebury-mobile-2021.md"
    prior_result=ROOT/"outputs/part3/round7-20261119/mobile-score-003/result.json"
    prior_score=ROOT/"outputs/part3/round10-20261119/DELIVERY_QA.json"
    right_view_source=ROOT/"sources/web-evidence/2026-11-19-middlebury-mobile-right-disparity.md"
    receipt=fingerprints([ROUND10,mobile_reg,right_view_source,prior_result,prior_score,*rgb_paths])
    roster={}
    for scene in SCENES:
        poses=plan_scene(scene,calibrations[scene])
        assert poses
        roster[scene]=dict(calibration=calibrations[scene],poses=poses)
    pose_sets={s:{tuple(q["original_pose_key"]) for q in roster[s]["poses"]} for s in SCENES}
    kept=set.intersection(*(pose_sets[s] for s in SCENES))
    per_scene={scene:len(value["poses"]) for scene,value in roster.items()}
    queries=[]
    ordered=sorted(kept)
    by_scene={scene:{tuple(p["original_pose_key"]):p for p in roster[scene]["poses"]} for scene in SCENES}
    for pose_id,pose_key in enumerate(ordered):
        for scene in SCENES:
            queries.append(dict(scene=scene,query_id=pose_id,**by_scene[scene][pose_key]))
    assert len(kept)>0
    frozen=dict(protocol_version=1,previous_round10_queries_sha256=dev_core.legacy.sha(ROUND10),
                declared_development_source="Middlebury 2021 official first views; 11 scenes established in round 7",
                source_sha256=receipt,source_scene_counts=per_scene,
                common_world_pose_keys=[list(key) for key in sorted(kept)],
                images=[dict(scene=s,**roster[s]["calibration"]) for s in SCENES],
                boxes=queries,counts=dict(scenes=len(SCENES),common_poses=len(kept),paired_queries=len(queries)))
    dev_core.dump(folder/"queries.json",frozen)
    return dict(input_sha256=receipt,scenes=len(SCENES),common_poses=len(kept),source_pose_counts=per_scene,
                paired_queries=len(queries),queries_sha256=dev_core.legacy.sha(folder/"queries.json"))
