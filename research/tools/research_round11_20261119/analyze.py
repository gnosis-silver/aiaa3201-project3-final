"""Summarize paired-view decisions and render two measured examples."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/"research_20261118"),str(HERE.parent/"research_round10_20261119")]
from protocol import ROOT,dev_core,document,fingerprints
from geometry import Box,Camera,evidence,footprint
from assets import ASSETS,decode_pfm,SCENES
from stereo import calibration,depth_from_disparity,camera_box

OUTPUT=ROOT/"outputs/part3/round11-20261119"
TOLERANCES=(.02,.05)
PALETTE={"hit":(204,75,43),"clear":(42,174,147),"unknown":(107,116,142)}


def csv(path):
    import csv
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def group_rows(score):
    per={}
    for row in csv(score/"per_view.csv"):
        per[row["scene"],int(row["query_id"]),float(row["tolerance_m"]),row["view"]]=row
    paired={(r["scene"],int(r["query_id"]),float(r["tolerance_m"])):r for r in csv(score/"paired_views.csv")}
    assert len(paired)==len(per)//2 and set(paired)=={(scene,qid,tolerance) for scene,qid,tolerance,_ in per}
    return per,paired


def summarize(per,paired):
    transitions=defaultdict(Counter)
    scene=defaultdict(Counter)
    for key,pair in paired.items():
        scene_name,qid,e=key
        left,right=(per[scene_name,qid,e,view] for view in ("left","right"))
        s=scene[e,left["scene"]]
        ls,rs=pair["left_state"],pair["right_state"]
        s["poses"]+=1
        for view,state in (("left",ls),("right",rs)):
            s[f"{view}_{state}"]+=1
        s["left_unknown_right_hit"]+=ls=="unknown" and rs=="hit"
        s["left_unknown_right_clear"]+=ls=="unknown" and rs=="clear"
        s["left_hit_right_unknown"]+=ls=="hit" and rs=="unknown"
        s["left_clear_right_unknown"]+=ls=="clear" and rs=="unknown"
        s["both_known_conflict"]+=set((ls,rs))=={"hit","clear"}
        t=transitions[e,ls,rs]
        t["boxes"]+=1
        t[left["scene"]]+=1
        for view,row in (("left",left),("right",right)):
            for measure in ("hit_pixels","clear_pixels","blocked_pixels","boundary_pixels","invalid_pixels"):
                s[f"{view}_{measure}"]+=int(row[measure])
        s["right_hits_on_left_occluded_surfaces"]+=int(pair["right_hits_left_occluded_surface"])
        s["right_hits_on_left_same_surfaces"]+=int(pair["right_hits_left_same_surface"])
        s["right_hits_unmatched_in_left"]+=int(pair["right_hits_left_unmatched"])
        s["left_box_ray_samples"]+=int(pair["right_surface_left_box_ray_samples"])
        s["right_box_projection_samples"]+=int(pair["right_surface_right_projection_in_frame"])
        s["right_depth_valid_samples"]+=int(pair["right_surface_right_depth_valid"])
        s["matched_depth_samples"]+=int(pair["right_surface_depth_agreement"])
        s["matched_disp_samples"]+=int(pair["right_surface_disparity_agreement_1px"])
    counts=[]
    for (eps,left,right),d in sorted(transitions.items()):
        scenes=sum(1 for scene_name in SCENES if d[scene_name])
        counts.append(dict(tolerance_m=eps,left_state=left,right_state=right,boxes=d["boxes"],scenes=scenes))
    scene_rows=[]
    for (eps,name),values in sorted(scene.items()):
        row=dict(tolerance_m=eps,scene=name,**values)
        box_rays=row.pop("left_box_ray_samples",0)
        projected=row.pop("right_box_projection_samples",0)
        denominator=row.pop("right_depth_valid_samples",0)
        matched=row.pop("matched_depth_samples",0)
        matched_disp=row.pop("matched_disp_samples",0)
        row["right_box_in_frame_pct"]=100*projected/box_rays if box_rays else None
        row["right_surface_valid_pct"]=100*denominator/box_rays if box_rays else None
        row["left_to_right_depth_agreement_pct"]=100*matched/denominator if denominator else None
        row["left_to_right_disparity_agreement_1px_pct"]=100*matched_disp/denominator if denominator else None
        scene_rows.append(row)
    metrics={}
    for eps in TOLERANCES:
        blocks=[(name,c) for (e,name),c in scene.items() if e==eps]
        total=sum(c["poses"] for _,c in blocks)
        unknown=sum(c["left_unknown_right_hit"]+c["left_unknown_right_clear"] for _,c in blocks)
        hits=sum(c["left_unknown_right_hit"] for _,c in blocks)
        clears=sum(c["left_unknown_right_clear"] for _,c in blocks)
        ocl=sum(c["right_hits_on_left_occluded_surfaces"] for _,c in blocks)
        same=sum(c["right_hits_on_left_same_surfaces"] for _,c in blocks)
        unmatched=sum(c["right_hits_unmatched_in_left"] for _,c in blocks)
        box_rays=sum(c["left_box_ray_samples"] for _,c in blocks)
        projected=sum(c["right_box_projection_samples"] for _,c in blocks)
        valid_depth=sum(c["right_depth_valid_samples"] for _,c in blocks)
        depth_agreement=sum(c["matched_depth_samples"] for _,c in blocks)
        valid_disp=sum(c["matched_disp_samples"] for _,c in blocks)
        metrics[str(eps)]=dict(paired_poses=total,left_unknown=total-sum(c["left_hit"]+c["left_clear"] for _,c in blocks),
                               right_resolves_left_unknown=unknown,extra_collision=hits,extra_clear_ray_coverage=clears,
                               resolved_scenes=sum(bool(c["left_unknown_right_hit"]+c["left_unknown_right_clear"]) for _,c in blocks),
                               reverse_projected_right_hits=ocl+same+unmatched,
                               right_hits_on_left_occluded_surfaces=ocl,right_hits_on_left_same_surfaces=same,
                               right_hits_without_left_depth=unmatched,
                               left_box_ray_samples=box_rays,right_projection_in_frame=projected,right_depth_valid=valid_depth,
                               right_projection_coverage=projected/box_rays if box_rays else None,
                               right_reference_coverage=valid_depth/box_rays if box_rays else None,
                               disparity_cross_consistency_px1=valid_disp,
                               disparity_cross_consistency_given_depth=valid_disp/valid_depth if valid_depth else None,
                               depth_cross_consistency=depth_agreement,
                               depth_cross_consistency_given_valid=depth_agreement/valid_depth if valid_depth else None)
    return counts,scene_rows,metrics


def find_examples(paired,per):
    picks={}
    for key,row in paired.items():
        if key[2]!=.02 or row["left_state"]!="unknown" or row["right_state"] not in ("hit","clear"):
            continue
        right=per[*key,"right"]
        if row["right_state"]=="hit" and int(row["right_hits_left_occluded_surface"])>0:
            rank=(int(row["right_hits_left_occluded_surface"]),int(row["right_surface_disparity_agreement_1px"]))
            if "collision" not in picks or rank>picks["collision"][0]:picks["collision"]=(rank,key)
        elif row["right_state"]=="clear":
            rank=(int(right["clear_pixels"]),int(row["right_surface_disparity_agreement_1px"]))
            if "clear" not in picks or rank>picks["clear"][0]:picks["clear"]=(rank,key)
    return {name:value[1] for name,value in picks.items()}


def make_examples(path,queries,keys):
    camera_by_scene={row["scene"]:[Camera(**x) for x in row["cameras"]] for row in queries["images"]}
    pose_by_scene={scene:{int(q["query_id"]):q for q in queries["boxes"] if q["scene"]==scene} for scene in SCENES}
    fig,axes=plt.subplots(len(keys),2,figsize=(8.8,3.5*len(keys)),squeeze=False,layout="constrained")
    lookup={}
    for r,(label,key) in enumerate(keys.items()):
        scene,qid,eps=key
        root=ASSETS/scene
        calib=calibration(root/"calib.txt")
        width,height=calib["left"].width,calib["left"].height
        if (width,height)!=(cv2.imread(str(root/"im0.png")).shape[1],cv2.imread(str(root/"im0.png")).shape[0]):
            width,height=cv2.imread(str(root/"im0.png")).shape[1],cv2.imread(str(root/"im0.png")).shape[0]
            from dataclasses import replace
            calib["left"]=replace(calib["left"],width=width,height=height)
            calib["right"]=replace(calib["right"],width=width,height=height)
        pose=pose_by_scene[scene][qid]
        d0,_=decode_pfm((root/"disp0.pfm").read_bytes());d1,_=decode_pfm((root/"disp1.pfm").read_bytes())
        z0=depth_from_disparity(d0,calib);z1=depth_from_disparity(d1,calib)
        images=[]
        for view,cam,depth in (("left",calib["left"],z0),("right",calib["right"],z1)):
            box=Box(**(pose["box"] if view=="left" else pose["right_box"]))
            area=footprint(cam,box)
            state,hits,through=evidence(depth,area,eps,sensor_support=True)
            bgr=cv2.imread(str(root/f"im{0 if view=='left' else 1}.png"))
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            image=rgb[area.region].copy()
            unresolved=area.inside&~hits&~through
            for mask,color,alpha in ((hits,(204,75,43),.7),(through,(42,174,147),.34),(unresolved,(107,116,142),.46)):
                image[mask]=((1-alpha)*image[mask]+alpha*np.asarray(color)).astype(np.uint8)
            poly=cv2.convexHull(cam.project(box.corners).astype(np.float32)).reshape(-1,2)
            x0,y0=area.region[1].start,area.region[0].start
            poly[:,0]-=x0;poly[:,1]-=y0
            image=cv2.polylines(image,[poly.astype(np.int32)],True,(245,248,245),1,cv2.LINE_AA)
            images.append((image,state))
            lookup.setdefault(label,[]).append(dict(scene=scene,query_id=qid,tolerance_m=eps,view=view,
                                                    state=state["state"],hit_pixels=state["hit_pixels"],
                                                    clear_pixels=state["clear_pixels"],filename=f"{scene}/im{0 if view=='left' else 1}.png"))
        for c,(image,state) in enumerate(images):
            axes[r,c].imshow(image)
            axes[r,c].set_title(f"{scene} · q{qid} · {label} · {['left','right'][c]} {state['state']}",loc="left",fontsize=10)
            axes[r,c].set_axis_off()
    fig.savefig(path,dpi=175,facecolor="white")
    plt.close(fig)
    return lookup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt",type=int,required=True)
    parser.add_argument("--queries-attempt",type=int,default=4)
    parser.add_argument("--score-attempt",type=int,default=4)
    args=parser.parse_args()
    score=OUTPUT/f"score-{args.score_attempt:03}"
    run=document(score/"run.json")
    assert run["status"]=="completed"
    input_hashes=fingerprints([ROOT/p for p in run["output_sha256"]])
    assert input_hashes==run["output_sha256"]
    query_folder=OUTPUT/f"queries-{args.queries_attempt:03}"
    frozen=document(query_folder/"queries.json")
    per,paired=group_rows(score)
    matrix,scenes,metrics=summarize(per,paired)
    folder=OUTPUT/f"analysis-{args.attempt:03}"
    folder.mkdir()
    dev_core.csvout(folder/"two_view_transitions.csv",matrix)
    dev_core.csvout(folder/"per_scene.csv",scenes)
    examples=find_examples(paired,per)
    assert set(examples)=={"collision","clear"}
    rendered=make_examples(folder/"real_examples.png",frozen,examples)
    dev_core.dump(folder/"examples.json",rendered)
    source=Path(__file__).resolve()
    dev_core.dump(folder/"result.json",dict(status="completed",counts=metrics,
                  transition_rows=len(matrix),scene_rows=len(scenes),examples={k:list(v) for k,v in examples.items()},
                  input_sha256=input_hashes,source_sha256=fingerprints([source]),
                  output_sha256=fingerprints(sorted(p for p in folder.iterdir() if p.is_file()))))
    print(f"Analyzed {len(paired)} paired-view placements across {len(SCENES)} physical scenes.")


if __name__=="__main__":
    main()
