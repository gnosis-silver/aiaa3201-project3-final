"""Publish deterministic evidence images for the finished experiment runs."""
from __future__ import annotations

import csv

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from protocol import OUTPUT, current_depth, cv_tables, dev_core, document, save_rgb
from nyu_experiments import affine_apply, card_image

PALETTE = {'raw':'#49556b','strict':'#cf6038','inverse_affine':'#17756f','uniform':'#7865a1',
           'reference':'#222831','endpoint_matched_inverse_affine':'#17756f','current':'#cf6038',
           'original':'#49556b'}
LABELS = {'raw':'Original','strict':'Existing calibration','inverse_affine':'Inverse-depth affine',
          'uniform':'Global multiplier','reference':'Reference','current':'Existing calibration',
          'original':'Original','endpoint_matched_inverse_affine':'Endpoint-matched inverse affine'}


def read_csv(path):
    with path.open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def plot_planes(path, samples, folds, models, affine, reviewed=False):
    in_run = OUTPUT/'nyu-expand-001'
    entries = read_csv(in_run/'planes.csv')
    best = {}
    for row in entries:
        if row['clip']=='preclip' and row['category']=='slanted':
            best.setdefault(int(row['id']),{})[row['method']] = row
    if reviewed:
        allowed = set(document(OUTPUT/'plane-reviewed-001/result.json')['results']['expansion']['slanted_ids'])
        best = {i: row for i,row in best.items() if i in allowed}
    both = [(i,r) for i,r in best.items() if float(r['strict']['patch_AbsRel']) < float(r['raw']['patch_AbsRel'])]
    differences = lambda v: float(v[1]['strict']['intrinsic_curvature']) - float(v[1]['raw']['intrinsic_curvature'])
    strong = max(both,key=differences)[0]
    counter = min(both,key=differences)[0]
    sample = {row['id']:row for row in samples['plane_expansion']}
    synthetic = document(OUTPUT/'nyu-001/synthetic_profiles.json')['wide_slant']
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for method in ('original','current','endpoint_matched_inverse_affine'):
        prof = 1/np.asarray(synthetic[method])
        axes[0].plot(np.arange(len(prof))*4,prof,label=LABELS[method],color=PALETTE[method])
    axes[0].set(xlabel='Horizontal pixel',ylabel='Inverse axial depth (1/m)',title='Known tilted plane')
    axes[0].legend(frameon=False,fontsize=8)
    details=[]
    for ax,(image_id,rgb,gt,raw) in zip(axes[1:],dev_core.nyu_rows([strong,counter],rgb=True),strict=True):
        x,y,w,h = sample[image_id]['box']
        origin = y + h//2
        strict,_ = current_depth(raw,image_id,folds,models,rgb)
        corrected = affine_apply(raw,affine[str(folds[image_id])])
        patch = {'reference':gt,'raw':raw,'strict':strict,'inverse_affine':corrected}
        for name,depth in patch.items():
            z = np.median(depth[origin-2:origin+3,x:x+w],axis=0)
            ax.plot(np.arange(x,x+w),1/z,label=LABELS[name],color=PALETTE[name])
        ax.set(xlabel='Horizontal pixel',title=f'NYU development {image_id}')
        rgb = cv2.rectangle(rgb.copy(),(x,y),(x+w,y+h),(250,191,42),3)
        rgb = cv2.line(rgb,(x,origin),(x+w,origin),(76,232,250),2)
        save_rgb(path/f'plane_region_{image_id:04}.png',rgb)
        ax.legend(frameon=False,fontsize=8)
        details.append(dict(id=image_id,box=sample[image_id]['box'],row=origin,measures=best[image_id]))
    fig.savefig(path/'plane_profiles.png',dpi=170)
    plt.close(fig)
    return details


def highlighted(image, point):
    x,y = point
    img = image.copy()
    cv2.drawMarker(img,(x,y),(244,244,244),cv2.MARKER_CROSS,11,2,cv2.LINE_AA)
    return img[y-65:y+66,x-88:x+89]


def plot_cards(path, folds, models, affine):
    evidence = read_csv(OUTPUT/'nyu-expand-001/cards.csv')
    options = [r for r in evidence if r['operation']=='offset' and r['method']=='strict'
               and r['click']=='near_rgb_edge']
    bad = max(options,key=lambda r:int(r['created'])-int(r['fixed']))
    good = max(options,key=lambda r:int(r['fixed'])-int(r['created']))
    rows=[]
    for candidate,(image_id,rgb,gt,raw) in zip((good,bad),
            dev_core.nyu_rows([int(good['id']),int(bad['id'])],rgb=True),strict=True):
        strict,_ = current_depth(raw,image_id,folds,models,rgb)
        alternative = affine_apply(raw,affine[str(folds[image_id])])
        point = (int(candidate['x']),int(candidate['y']))
        outputs = [rgb]+[card_image(rgb,d,point,.5) for d in (raw,strict,alternative,gt)]
        rows.append([highlighted(d,point) for d in outputs])
    fig,axs=plt.subplots(2,5,figsize=(11.8,4),layout='constrained')
    for rr,items in enumerate(rows):
        for cc,img in enumerate(items):
            ax=axs[rr,cc]
            ax.imshow(img)
            ax.axis('off')
            if rr==0:
                ax.set_title(['Input','Original','Existing','Inverse affine','Reference'][cc],fontsize=10)
            if cc==0:
                ax.text(2,13,f'ID {(good,bad)[rr]["id"]}',fontsize=9,color='white',
                        bbox=dict(facecolor='#232b32',edgecolor='none',alpha=.8))
    fig.savefig(path/'card_offset_examples.png',dpi=160)
    plt.close(fig)
    return [good,bad]


def plot_summary(path, reviewed=False):
    data = document(OUTPUT/'nyu-expand-001/result.json')
    crop = document(OUTPUT/'crop-expand-001/result.json')
    stereo = document(OUTPUT/'stereo-expand-001/result.json')
    fig,axes=plt.subplots(1,3,figsize=(13,3.75),layout='constrained')
    names=list(PALETTE)[:4]
    if reviewed:
        planes = document(OUTPUT/'plane-reviewed-001/result.json')['results']['expansion']['slanted']
        names = [name for name in names if name in planes]
    else:
        planes = data['slanted']
    for name in names:
        x=data['full_development'][name]['AbsRel']
        y=100*planes[name]['intrinsic_curvature']
        axes[0].scatter(x,y,s=45,color=PALETTE[name],label=LABELS[name])
    axes[0].set(xlabel='NYU development AbsRel',ylabel='Tilted-plane residual (%)',
                title='Metric error and reviewed planes' if reviewed else 'Metric error and planarity')
    axes[0].xaxis.set_major_locator(MaxNLocator(5))
    axes[0].legend(frameon=False,fontsize=8)
    keys=['original','same_view_resampled','crop','crop_anchored']
    axes[1].bar(['Full','Resample','Crop','Anchored'],[crop['summary'][k]['AbsRel'] for k in keys],
                color=['#49556b','#54718a','#cf6038','#17756f'])
    axes[1].set(ylabel='Common-region AbsRel',title='Crop comparison on 50 additional images')
    keys=['propagated','existing_continuous','anchor_choice','right_verified']
    axes[2].bar(['Residual','Existing','Choice','Right cue'],[stereo['methods'][k]['hole_mae_px'] for k in keys],
                color=['#49556b','#17756f','#7f86a0','#cf6038'])
    axes[2].set(ylabel='Hole disparity MAE (px)',title='15 trainQ scenes, same coverage')
    for item in axes[1:]:
        item.set_ylim(bottom=0)
    fig.savefig(path/'research_summary.png',dpi=170)
    plt.close(fig)


def main(path, prepared):
    samples = document(prepared/'samples.json')
    _,_,folds,models,_ = cv_tables()
    affine = document(OUTPUT/'nyu-expand-001/affine_outer_models.json')
    planes = plot_planes(path,samples,folds,models,affine)
    cards = plot_cards(path,folds,models,affine)
    plot_summary(path)
    return dict(planes=planes,card_counterexamples=cards)


def reviewed_figures(path, prepared):
    samples = document(prepared/'samples.json')
    _,_,folds,models,_ = cv_tables()
    affine = document(OUTPUT/'nyu-expand-001/affine_outer_models.json')
    planes = plot_planes(path,samples,folds,models,affine,reviewed=True)
    plot_summary(path,reviewed=True)
    return dict(planes=planes,review='RGB-screened expansion subset',sample_count=20)
