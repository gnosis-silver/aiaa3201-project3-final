"""RGB-only review of automatically proposed reference plane patches."""
from __future__ import annotations

import csv

import cv2
import numpy as np

from protocol import OUTPUT, current_depth, cv_tables, dev_core, document, mean_by, save_rgb
from nyu_experiments import affine_apply, plane_measure


def prepare_review(path, prepared):
    samples=document(prepared/'samples.json')
    planes=samples['plane_initial']+samples['plane_expansion']
    by_id={row['id']:row for row in planes}
    tiles=[]
    for image_id,rgb,_,_ in dev_core.nyu_rows(sorted(by_id),rgb=True):
        meta=by_id[image_id]
        x,y,w,h=meta['box']
        full=cv2.rectangle(rgb.copy(),(x,y),(x+w,y+h),(255,195,25),3)
        left=cv2.resize(full,(200,150),interpolation=cv2.INTER_AREA)
        crop=rgb[y:y+h,x:x+w]
        right=cv2.resize(crop,(155,143),interpolation=cv2.INTER_LINEAR)
        right=cv2.copyMakeBorder(right,4,3,0,0,cv2.BORDER_CONSTANT)
        tile=np.hstack((left,right))
        tile=cv2.copyMakeBorder(tile,21,0,0,0,cv2.BORDER_CONSTANT,value=(28,28,28))
        text=f'{image_id:04}   {meta["category"]}'
        cv2.putText(tile,text,(9,15),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    for index in range(0,len(tiles),16):
        subset=tiles[index:index+16]
        while len(subset)%4:
            subset.append(np.zeros_like(tiles[0]))
        save_rgb(path/f'plane_review_{index//16+1:02}.png',
                 np.vstack([np.hstack(subset[j:j+4]) for j in range(0,len(subset),4)]))
    return dict(candidate_regions=len(tiles),review_images=(len(tiles)+15)//16)


def evaluate_review(path, prepared):
    samples=document(prepared/'samples.json')
    reviewfile=OUTPUT/'plane-audit-001'/ 'rgb_review.json'
    decisions=document(reviewfile)
    initial={row['id']:row for row in samples['plane_initial']}
    second={row['id']:row for row in samples['plane_expansion']}
    rejected={int(i):x for i,x in decisions['excluded'].items()}
    recorded=set(initial)|set(second)
    assert set(rejected)<=recorded and decisions['reviewed']==len(recorded)
    blocks={'initial':initial,'expansion':second}
    rows=[]
    _,groups,folds,models,_=cv_tables()
    settings=document(OUTPUT/'nyu-expand-001/affine_outer_models.json')
    for block,regions in blocks.items():
        active=sorted(set(regions)-set(rejected))
        for image_id,rgb,gt,depth in dev_core.nyu_rows(active,rgb=True):
            wanted=regions[image_id]
            strict,_=current_depth(depth,image_id,folds,models,rgb)
            corrected=affine_apply(depth,settings[str(folds[image_id])])
            for method,estimate in [('raw',depth),('strict',strict),('inverse_affine',corrected)]:
                rows.append(dict(block=block,id=image_id,scene=groups[image_id],method=method,category=wanted['category'],
                                 **plane_measure(estimate,gt,wanted['box'])))
    dev_core.csvout(path/'checked_plane_regions.csv',rows)
    outputs={}
    fields=['curvature','intrinsic_curvature','plane_offset','patch_AbsRel']
    for block in blocks:
        rr=[row for row in rows if row['block']==block]
        slanted=[row for row in rr if row['category']=='slanted']
        paired={}
        for row in slanted:
            paired.setdefault(row['id'],{})[row['method']]=row
        increased=[key for key,vals in paired.items()
                   if vals['strict']['intrinsic_curvature']>vals['raw']['intrinsic_curvature']]
        both=[key for key in increased if paired[key]['strict']['patch_AbsRel']<paired[key]['raw']['patch_AbsRel']]
        outputs[block]=dict(all_regions=mean_by(rr,'method',fields),
                            slanted=mean_by(slanted,'method',fields),
                            slanted_curvature_up=len(increased),slanted_curvature_up_and_depth_better=len(both),
                            kept=len({r['id'] for r in rr}),slanted_ids=sorted(paired))
    return dict(reviewed=len(recorded),excluded=len(rejected),results=outputs,
                review_sha256=dev_core.legacy.sha(reviewfile))
