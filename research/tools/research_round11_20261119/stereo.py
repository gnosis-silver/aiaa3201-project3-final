"""Score frozen boxes from left and right Middlebury disparity maps."""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"research_20261118"),str(HERE.parent/"research_round10_20261119")]
from protocol import ROOT,dev_core,document,event,fingerprints
from geometry import Box,Camera,evidence,footprint
from assets import ASSETS,OFFICIAL_PAGE,decode_pfm,SCENES

TOLERANCES=(.02,.05)


def calibration(path):
    values={}
    for line in path.read_text(encoding="ascii").splitlines():
        if "=" not in line: continue
        name,text=line.split("=",1)
        if text.startswith("["):
            numbers=[float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?",text)]
            assert len(numbers)==9,name
            values[name]=np.array(numbers).reshape(3,3)
        else:
            try: values[name]=float(text)
            except ValueError: pass
    fx=float(values["cam0"][0,0])
    return dict(left=Camera(fx,float(values["cam0"][1,1]),float(values["cam0"][0,2]),float(values["cam0"][1,2]),
                            int(values["width"]),int(values["height"])),
                right=Camera(float(values["cam1"][0,0]),float(values["cam1"][1,1]),float(values["cam1"][0,2]),
                             float(values["cam1"][1,2]),int(values["width"]),int(values["height"])),
                baseline_m=float(values["baseline"])/1000.,doffs_px=float(values["doffs"]))


def depth_from_disparity(disparity,calib):
    denominator=disparity.astype(np.float64)+calib["doffs_px"]
    z=np.full(disparity.shape,np.nan,dtype=np.float64)
    valid=np.isfinite(disparity)&(denominator>0.)&(disparity>0.)
    z[valid]=calib["baseline_m"]*calib["left"].fx/denominator[valid]
    z[~np.isfinite(z)|(z<.001)|(z>10.)]=np.nan
    return z


def camera_box(box,baseline,right=False):
    delta=-baseline if right else 0.
    return Box((box["low"][0]+delta,box["low"][1],box["low"][2]),
               (box["high"][0]+delta,box["high"][1],box["high"][2]))


def mapped_right_surface(query,disp_left,disp_right,depth_left,depth_right,calib,tolerance):
    area=query["left_area"]
    yy,xx=np.nonzero(area.inside)
    x0,y0=area.region[1].start,area.region[0].start
    ul=xx+x0
    vl=yy+y0
    d0=disp_left[vl,ul].astype(np.float64)
    z0=depth_left[vl,ul]
    xl=ul-calib["left"].cx
    finite=np.isfinite(z0)&(z0>0)
    safe_z=np.where(finite,z0,1.)
    world_x=xl*safe_z/calib["left"].fx
    world_y=(vl-calib["left"].cy)*safe_z/calib["left"].fy
    ur=np.rint(calib["right"].cx+calib["right"].fx*(world_x-calib["baseline_m"])/safe_z).astype(np.int64)
    vr=np.rint(calib["right"].cy+calib["right"].fy*world_y/safe_z).astype(np.int64)
    inside=(ur>=0)&(ur<disp_right.shape[1])&(vr>=0)&(vr<disp_right.shape[0])&finite
    predicted_depth=np.full(z0.shape,np.nan,dtype=np.float64)
    sampled_disp=np.full(d0.shape,np.nan,dtype=np.float64)
    predicted_depth[inside]=depth_right[vr[inside],ur[inside]]
    sampled_disp[inside]=disp_right[vr[inside],ur[inside]]
    valid=np.isfinite(predicted_depth)
    same=valid&(abs(predicted_depth-z0)<=tolerance)
    difference=np.abs(sampled_disp-d0)
    disp_same=valid&np.isfinite(difference)&(difference<=1.)
    return dict(left_box_ray_samples=len(yy),right_projection_in_frame=int(inside.sum()),
                right_depth_valid=int(valid.sum()),depth_agreement=int(same.sum()),
                disparity_agreement_1px=int(disp_same.sum()),median_depth_abs_error_m=float(np.median(abs(predicted_depth[valid]-z0[valid]))) if valid.any() else None,
                left_observed_before_right_surface=int(np.count_nonzero(valid&(depth_left[vl,ul]<predicted_depth-tolerance))),
                right_surface_projects_to_left=int(valid.sum()))


def map_right_hits_back(query,depth_left,depth_right,calib,tolerance):
    area=query["right_area"]
    yy,xx=np.nonzero(area.inside)
    x0,y0=area.region[1].start,area.region[0].start
    ur,vr=xx+x0,yy+y0
    values=depth_right[vr,ur]
    front=np.isfinite(values)&(values>area.enter[yy,xx]+tolerance)&(values<area.leave[yy,xx]-tolerance)
    z=values[front]
    u=ur[front]
    v=vr[front]
    xr=(u-calib["right"].cx)*z/calib["right"].fx
    yr=(v-calib["right"].cy)*z/calib["right"].fy
    ul=np.rint(calib["left"].cx+calib["left"].fx*(xr+calib["baseline_m"])/z).astype(np.int64)
    vl=np.rint(calib["left"].cy+calib["left"].fy*yr/z).astype(np.int64)
    inside=(ul>=0)&(ul<depth_left.shape[1])&(vl>=0)&(vl<depth_left.shape[0])
    left_z=np.full(z.shape,np.nan)
    left_z[inside]=depth_left[vl[inside],ul[inside]]
    known=np.isfinite(left_z)&(left_z>=.001)&(left_z<=10.)
    same=known&(abs(left_z-z)<=tolerance)
    occluded=known&(left_z<z-tolerance)
    farther=known&(left_z>z+tolerance)
    return dict(right_hit_pixels=len(z),right_hits_projecting_to_left=int(inside.sum()),
                left_same_surface=int(same.sum()),left_occluded_surface=int(occluded.sum()),
                left_farther_surface=int(farther.sum()),left_unmatched=int((~known).sum()),
                left_depth_median_abs_error_m=float(np.median(abs(left_z[known]-z[known]))) if known.any() else None)


def score(run,queries_run,assets_run,synthetic_run):
    assert all(document(folder/"run.json")["status"]=="completed" for folder in (queries_run,assets_run,synthetic_run))
    frozen=document(queries_run/"queries.json")
    frozen_result=document(queries_run/"result.json")
    query_receipt=fingerprints([queries_run/"queries.json",queries_run/"result.json",queries_run/"run.json"])
    assert dev_core.legacy.sha(queries_run/"queries.json")==frozen_result["queries_sha256"]
    right_receipt=document(assets_run/"result.json")
    assets=document(assets_run/"assets.json")
    asset_map={row["scene"]:row for row in assets}
    assert set(asset_map)==set(SCENES)==set(right_receipt["right_pfm_sha256"])
    input_paths=[queries_run/"queries.json",queries_run/"result.json",queries_run/"run.json",assets_run/"assets.json",assets_run/"result.json",assets_run/"run.json",
                 synthetic_run/"result.json",synthetic_run/"run.json"]
    input_paths += [ASSETS/scene/file for scene in SCENES for file in ("im0.png","im1.png","calib.txt","disp0.pfm","disp1.pfm")]
    input_paths += [ROOT/"sources/web-evidence/2026-11-19-middlebury-mobile-right-disparity.md"]
    input_hashes=fingerprints(input_paths)
    prior_results=ROOT/"outputs/part3/round7-20261119/mobile-score-003/result.json"
    results=[]
    cross=[]
    query_by_scene={scene:[] for scene in SCENES}
    for item in frozen["boxes"]:query_by_scene[item["scene"]].append(item)
    for scene in SCENES:
        source=ASSETS/scene
        calib=calibration(source/"calib.txt")
        left_disp,_=decode_pfm((source/"disp0.pfm").read_bytes())
        right_path=source/"disp1.pfm"
        right_disp,right_header=decode_pfm(right_path.read_bytes())
        image=cv2.imread(str(source/"im0.png"),cv2.IMREAD_UNCHANGED)
        assert image is not None
        image_height,image_width=image.shape[:2]
        assert left_disp.shape==right_disp.shape==(image_height,image_width)
        if (calib["left"].width,calib["left"].height)!=(image_width,image_height):
            assert sorted((calib["left"].width,calib["left"].height))==sorted((image_width,image_height))
            calib["left"]=replace(calib["left"],width=image_width,height=image_height)
            calib["right"]=replace(calib["right"],width=image_width,height=image_height)
        assert right_header["width"]==calib["left"].width and right_header["height"]==calib["left"].height
        left_depth=depth_from_disparity(left_disp,calib)
        right_depth=depth_from_disparity(right_disp,calib)
        images={}
        for view,path in (("left",source/"im0.png"),("right",source/"im1.png")):
            images[view]=dict(path=path.relative_to(ROOT).as_posix(),sha256=dev_core.legacy.sha(path))
        for pose in query_by_scene[scene]:
            box=pose["box"]
            left_area=footprint(calib["left"],camera_box(box,calib["baseline_m"]))
            right_area=footprint(calib["right"],camera_box(box,calib["baseline_m"],right=True))
            assert left_area.fully_visible and right_area.fully_visible
            query=dict(left_area=left_area,right_area=right_area,right_box=pose["right_box"])
            identity=dict(scene=scene,query_id=pose["query_id"],size_name=pose["size_name"],center_depth_m=pose["center_depth_m"],
                          u_left=pose["center_u_left"],u_right=pose["center_u_right"],v=pose["center_u_left"]*0+pose["shared_image_center_v"])
            for tolerance in TOLERANCES:
                per_view={}
                for name,disp,depth,area in (("left",left_disp,left_depth,left_area),("right",right_disp,right_depth,right_area)):
                    reference,_,_=evidence(depth,area,tolerance,sensor_support=False)
                    supported,hit,clear=evidence(depth,area,tolerance,sensor_support=True)
                    per_view[name]=dict(reference=reference,supported=supported,hit=hit,clear=clear)
                    results.append(dict(**identity,tolerance_m=tolerance,view=name,depth_source=f"disp{'0' if name=='left' else '1'}",
                                         **reference,**{f"supported_{k}":v for k,v in supported.items()}))
                states=(per_view["left"]["supported"]["state"],per_view["right"]["supported"]["state"])
                union="hit" if "hit" in states else "clear" if "clear" in states else "unknown"
                conflict=set(states)=={"hit","clear"}
                right_surface=mapped_right_surface(query,left_disp,right_disp,left_depth,right_depth,calib,tolerance)
                right_hits_back=map_right_hits_back(query,left_depth,right_depth,calib,tolerance)
                cross.append(dict(**identity,tolerance_m=tolerance,left_state=states[0],right_state=states[1],
                                  two_view_state=union,left_unknown_right_resolved=states[0]=="unknown" and states[1]!="unknown",
                                  left_unknown_right_hit=states[0]=="unknown" and states[1]=="hit",
                                  left_unknown_right_clear=states[0]=="unknown" and states[1]=="clear",
                                  view_conflict=conflict,**{f"right_surface_{k}":v for k,v in right_surface.items()}))
                cross[-1].update({f"right_hits_{k}":v for k,v in right_hits_back.items()})
        event("stereo_boxes_scored",scene=scene,queries=len(query_by_scene[scene]))
    dev_core.csvout(run/"per_view.csv",results)
    dev_core.csvout(run/"paired_views.csv",cross)
    result=dict(input_sha256=input_hashes,scenes=len(SCENES),poses_per_scene={k:len(v) for k,v in query_by_scene.items()},
                pose_count=len(frozen["boxes"]),per_view_rows=len(results),paired_view_rows=len(cross),
                official_page=OFFICIAL_PAGE,asset_sha256=right_receipt["right_pfm_sha256"],two_view_policy="any supported collision; otherwise any fully clear view; otherwise unknown")
    return result
