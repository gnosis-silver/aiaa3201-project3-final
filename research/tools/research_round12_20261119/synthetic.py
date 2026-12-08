"""Test first-view-only parallax planning against hidden obstacles."""
from __future__ import annotations

from hashlib import sha256

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import dev_core
from geometry import Box,View,candidates,evidence,first_faces,fixed_right,footprint,plan_score

WIDTH,HEIGHT=640,360
FX,FY,CX,CY=420.,420.,319.5,179.5
TARGET=np.array((0.,0.,2.5))
QUERY=Box((-.40,-.30,2.25),(.40,.30,2.75))
BACKDROP=4.0
SCALES=(.9,1.,1.1)

PATTERNS={
    "left_panel": (Box((-.63,-.42,1.34),(.045,.42,1.42)),Box((-.285,-.045,2.33),(-.105,.135,2.53))),
    "right_panel":(Box((-.045,-.42,1.34),(.63,.42,1.42)),Box((.105,-.045,2.33),(.285,.135,2.53))),
    "upper_panel":(Box((-.54,-.48,1.34),(.54,.015,1.42)),Box((-.09,-.265,2.33),(.09,-.085,2.53))),
    "lower_panel":(Box((-.54,-.015,1.34),(.54,.48,1.42)),Box((-.09,.085,2.33),(.09,.265,2.53))),
    "vertical_slot":(Box((-.67,-.43,1.34),(-.10,.43,1.42)),Box((-.39,-.09,2.33),(-.22,.09,2.53))),
    "horizontal_slot":(Box((-.58,-.45,1.34),(.58,.12,1.42)),Box((-.10,-.24,2.33),(.10,-.06,2.53))),
    "upper_left":(Box((-.62,-.43,1.34),(-.04,.08,1.42)),Box((-.31,-.24,2.33),(-.13,-.06,2.53))),
    "lower_right":(Box((.04,-.08,1.34),(.62,.43,1.42)),Box((.13,.06,2.33),(.31,.24,2.53))),
}


def origin_view():
    return View(np.zeros(3),np.eye(3),FX,FY,CX,CY,WIDTH,HEIGHT,"first",0.,0.)


def render(objects):
    view=origin_view()
    background=np.full((HEIGHT,WIDTH),BACKDROP,dtype=np.float64)
    y,x=np.indices(background.shape)
    checker=((x//28+y//22)%2)*7
    rgb=np.stack((236-checker,239-checker,235-checker),axis=-1).astype(np.uint8)
    depth,labels=first_faces(view,objects,BACKDROP)
    colors=((54,79,93),(205,76,43))
    for index,color in enumerate(colors[:len(objects)]):
        mask=labels==index
        rgb[mask]=np.asarray(color,dtype=np.uint8)+(checker[mask,None]//2).astype(np.uint8)
    return rgb,depth,labels


def candidate_views():
    return candidates(TARGET)


def state_for_view(objects,view):
    depth,_=first_faces(view,objects,BACKDROP)
    area,stats,_,_=evidence(depth,view,QUERY,.02)
    assert area.fully_visible
    return stats


def answer(state,collision):
    return state["state"]==("hit" if collision else "clear")


def select_view(depth,scale,view_candidates):
    predictions=[]
    estimated=depth*scale
    for candidate in view_candidates:
        score=plan_score(origin_view(),estimated,QUERY,candidate,margin=.02,splat_radius=3)
        predictions.append((score,candidate))
    score,camera=min(predictions,key=lambda item:(-item[0]["score"],item[1].radius_m,item[1].azimuth_deg))
    return score,camera,predictions


def draw_case(folder,name,objects,fixed,selected,empty):
    cameras=(origin_view(),fixed,selected,origin_view())
    scenes=(objects,objects,objects,empty)
    titles=("Current left view",f"Fixed parallel {fixed.radius_m:.2f} m",
            f"Left-only planner {selected.label}","Same first view, empty behind occluder")
    fig,axes=plt.subplots(1,4,figsize=(12.2,3.2),layout="constrained")
    for index,(ax,view,scene,title) in enumerate(zip(axes,cameras,scenes,titles,strict=True)):
        rgb,depth,_=render_from_view(view,scene)
        area,_,hit,clear=evidence(depth,view,QUERY,.02)
        patch=rgb[area.region].copy()
        for mask,color,alpha in ((hit,(205,76,43),.7),(clear,(42,174,147),.36),(area.inside&~hit&~clear,(108,117,143),.44)):
            patch[mask]=((1-alpha)*patch[mask]+alpha*np.asarray(color)).astype(np.uint8)
        corners=QUERY.corners
        uv,_=view.project(corners)
        poly=cv2.convexHull(uv.astype(np.float32)).reshape(-1,2)
        poly-=np.asarray((area.region[1].start,area.region[0].start),np.float32)
        patch=cv2.polylines(patch,[poly.astype(np.int32)],True,(250,250,245),1,cv2.LINE_AA)
        ax.imshow(patch)
        ax.set_title(f"{title}\n{evidence(depth,view,QUERY,.02)[1]['state']}",loc="left",fontsize=9)
        ax.set_axis_off()
    fig.savefig(folder/f"{name}.png",dpi=155,facecolor="white")
    plt.close(fig)


def render_from_view(view,objects):
    y,x=np.indices((view.height,view.width))
    depth,labels=first_faces(view,objects,BACKDROP)
    checker=((x//28+y//22)%2)*7
    rgb=np.stack((236-checker,239-checker,235-checker),axis=-1).astype(np.uint8)
    for index,color in enumerate(((54,79,93),(205,76,43))[:len(objects)]):
        visible=labels==index
        rgb[visible]=np.asarray(color,dtype=np.uint8)+(checker[visible,None]//2).astype(np.uint8)
    return rgb,depth,labels


def evaluate(folder):
    candidates_all=candidate_views()
    fixed=fixed_right(TARGET)
    cases=[]
    candidate_table=[]
    example_candidates=[]
    for pattern,(foreground,hidden) in PATTERNS.items():
        for occupied in (False,True):
            objects=(foreground,hidden) if occupied else (foreground,)
            empty=(foreground,)
            left,depth,labels=render(objects)
            left_empty,depth_empty,_=render(empty)
            assert np.array_equal(left,left_empty) and np.array_equal(depth,depth_empty)
            left_hash=sha256(left.tobytes()).hexdigest()
            first_state=state_for_view(objects,origin_view())
            first_empty_state=state_for_view(empty,origin_view())
            assert first_state["state"]=="unknown" and first_empty_state["state"]=="unknown"
            statuses={"fixed":state_for_view(objects,fixed),"fixed_empty":state_for_view(empty,fixed)}
            truth=occupied
            first_depth_hash=sha256(np.ascontiguousarray(depth).tobytes()).hexdigest()
            for scale in SCALES:
                plan,camera,all_candidates=select_view(depth,scale,candidates_all)
                result=state_for_view(objects,camera)
                paired_empty=state_for_view(empty,camera)
                cases.append(dict(pattern=pattern,occupied=truth,first_rgb_sha256=left_hash,
                                  first_depth_sha256=first_depth_hash,depth_scale=scale,
                                  selected_view=camera.label,selected_radius_m=camera.radius_m,selected_azimuth_deg=camera.azimuth_deg,
                                  selected_movement_m=float(np.linalg.norm(camera.center-origin_view().center)),
                                  predicted_unoccluded_fraction=plan["score"],predicted_blocked_rays=plan["predicted_blocked"],
                                  first_state=first_state["state"],fixed_state=statuses["fixed"]["state"],
                                  fixed_empty_pair_state=statuses["fixed_empty"]["state"],
                                  planner_state=result["state"],planner_correct=answer(result,truth),
                                  fixed_correct=answer(statuses["fixed"],truth),
                                  planner_gain_over_fixed=answer(result,truth)-answer(statuses["fixed"],truth),
                                  fixed_to_planner=f'{statuses["fixed"]["state"]}->{result["state"]}',
                                  planner_empty_pair_state=paired_empty["state"]))
                if scale==1.:
                    for score,candidate in all_candidates:
                        observed=state_for_view(objects,candidate)
                        empty_state=state_for_view(empty,candidate)
                        candidate_table.append(dict(pattern=pattern,occupied=truth,candidate=candidate.label,radius_m=candidate.radius_m,
                                                    movement_m=float(np.linalg.norm(candidate.center-origin_view().center)),
                                                    azimuth_deg=candidate.azimuth_deg,predicted_unoccluded_fraction=score["score"],
                                                    observed_state=observed["state"],empty_pair_state=empty_state["state"],
                                                    correct=answer(observed,truth)))
                    example_candidates.append((pattern,occupied,camera,foreground,hidden,empty))
    dev_core.csvout(folder/"per_case.csv",cases)
    dev_core.csvout(folder/"all_candidates.csv",candidate_table)
    static_scores={}
    for row in candidate_table:
        score=static_scores.setdefault(row["candidate"],dict(candidate=row["candidate"],radius_m=row["radius_m"],
                                                               azimuth_deg=row["azimuth_deg"],correct_cases=0,
                                                               collision_hits=0,clear_answers=0))
        if row["correct"]:
            score["correct_cases"]+=1
            score["collision_hits"]+=int(row["occupied"])
            score["clear_answers"]+=int(not row["occupied"])
    best_static=max(static_scores.values(),key=lambda row:(row["correct_cases"],-row["radius_m"],-row["azimuth_deg"]))
    by_scale=[]
    for scale in SCALES:
        part=[row for row in cases if row["depth_scale"]==scale]
        pairs={row["pattern"]:{} for row in part}
        for row in part:pairs[row["pattern"]][row["occupied"]]=row
        pair_gains=[]
        for pair in pairs.values():
            assert set(pair)=={False,True}
            pair_gains.append(sum(row["planner_correct"] for row in pair.values())-
                              sum(row["fixed_correct"] for row in pair.values()))
        oracle_rows=[row for row in candidate_table] if scale==1. else []
        oracle_cases={(row["pattern"],row["occupied"]):[] for row in oracle_rows}
        for row in oracle_rows:
            oracle_cases[(row["pattern"],row["occupied"])].append(row["correct"])
        state_counts={state:sum(row["planner_state"]==state for row in part) for state in ("hit","clear","unknown")}
        fixed_counts={state:sum(row["fixed_state"]==state for row in part) for state in ("hit","clear","unknown")}
        by_scale.append(dict(depth_scale=scale,cases=len(part),left_images_identical_pairs=len(pairs),
                             planner_hit_cases=state_counts["hit"],planner_clear_cases=state_counts["clear"],
                             planner_unknown_cases=state_counts["unknown"],
                             planner_collision_hits=sum(row["planner_state"]=="hit" for row in part if row["occupied"]),
                             planner_clear_answers=sum(row["planner_state"]=="clear" for row in part if not row["occupied"]),
                             planner_false_collision_cases=sum(row["planner_state"]=="hit" for row in part if not row["occupied"]),
                             planner_false_clear_cases=sum(row["planner_state"]=="clear" for row in part if row["occupied"]),
                             planner_correct_cases=sum(row["planner_correct"] for row in part),
                             fixed_hit_cases=fixed_counts["hit"],fixed_clear_cases=fixed_counts["clear"],
                             fixed_unknown_cases=fixed_counts["unknown"],
                             fixed_collision_hits=sum(row["fixed_state"]=="hit" for row in part if row["occupied"]),
                             fixed_clear_answers=sum(row["fixed_state"]=="clear" for row in part if not row["occupied"]),
                             fixed_false_collision_cases=sum(row["fixed_state"]=="hit" for row in part if not row["occupied"]),
                             fixed_false_clear_cases=sum(row["fixed_state"]=="clear" for row in part if row["occupied"]),
                             fixed_correct_cases=sum(row["fixed_correct"] for row in part),
                             planner_minus_fixed_correct_cases=sum(pair_gains),
                             planner_helped_pairs=sum(gain>0 for gain in pair_gains),
                             planner_hurt_pairs=sum(gain<0 for gain in pair_gains),
                             planner_unchanged_pairs=sum(gain==0 for gain in pair_gains),
                             planner_mean_movement_m=float(np.mean([row["selected_movement_m"] for row in part])),
                             fixed_movement_m=float(np.linalg.norm(fixed.center-origin_view().center)),
                             best_static_candidate=best_static["candidate"] if scale==1. else None,
                             best_static_correct_cases=best_static["correct_cases"] if scale==1. else None,
                             best_static_collision_hits=best_static["collision_hits"] if scale==1. else None,
                             best_static_clear_answers=best_static["clear_answers"] if scale==1. else None,
                             candidate_oracle_correct_cases=sum(any(values) for values in oracle_cases.values()) if scale==1. else None,
                             candidate_oracle_collision_hits=sum(any(values) for (pattern,occupied),values in oracle_cases.items() if occupied) if scale==1. else None,
                             candidate_oracle_clear_answers=sum(any(values) for (pattern,occupied),values in oracle_cases.items() if not occupied) if scale==1. else None))
    dev_core.csvout(folder/"summary.csv",by_scale)
    for name,occupied,camera,foreground,hidden,empty in example_candidates:
        if name=="left_panel" and occupied:
            draw_case(folder,"planner_example",(foreground,hidden),fixed_right(TARGET),camera,empty)
            break
    return dict(patterns=len(PATTERNS),scene_pairs=len(PATTERNS),candidate_views=len(candidates_all),
                depth_scales=list(SCALES),per_case_rows=len(cases),candidate_rows=len(candidate_table),
                fixed_view="parallel baseline 0.40 m",planner="max first-view-point-cloud-predicted unblocked box rays")
