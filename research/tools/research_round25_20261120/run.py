"""Score equal-area local edits and directional decisions on RGB-D defocus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import combinations, repeat
from pathlib import Path
import shutil
import sys
import traceback

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PROJECT = TOOLS.parent
sys.path[:0] = [str(TOOLS/'research_round24_20261120'),str(TOOLS)]

from assets import DATA, sha, write_json
from datasets import R23, R24, load, real_examples, synthetic_inputs, synthetic_roster
from fusion import (FRACTIONS, METHODS, MIN_CHANGE, MIN_EXPOSURE, coverage_gates, depth_radius, geometry_score,
                    measured_aperture, side_back, single_kernel, synthetic_aperture, updated_color)
from light_field import rect, translate
from research_round22_20261120.run import save_csv
from research_round23_20261120.aperture import offset_pairs

OUT = PROJECT/'outputs/part3/round25-20261120'
PREVIEWS = ('rod-w2-high-weave-curved','gate-weave-1.1-+1')
MAIN = .35


def fingerprints(paths):
    return {p.relative_to(PROJECT).as_posix():sha(p) for p in paths}


def freeze(folder):
    old = load(R23/'roster.json')
    config = {**old, 'layouts':synthetic_roster(old['layouts']), 'methods':METHODS, 'fractions':FRACTIONS,
              'primary_fraction':MAIN, 'min_rgb_edit':MIN_CHANGE, 'min_exposure':MIN_EXPOSURE}
    sources = [HERE/x for x in ('PROTOCOL.md','datasets.py','fusion.py','run.py')]
    sources += [TOOLS/x for x in ('research_round24_20261120/assets.py','research_round24_20261120/light_field.py',
            'research_round24_20261120/ebb.py','research_round22_20261120/run.py','research_round22_20261120/scenes.py',
            'research_round22_20261120/estimate.py','research_round21_20261120/optics.py',
            'research_round23_20261120/aperture.py','research_round23_20261120/side_view.py')]
    asset_paths = [R23/'run.json',R23/'roster.json',R24/'DELIVERY_QA-001.json',R24/'light-field-001/run.json',
                   R24/'light-field-001/geometry.json',R24/'light-field-001/cds.npz',R24/'mono-001/run.json',
                   R24/'mono-001/depth_diagnostics.json',R24/'mono-001/cds-mono.npz',
                   DATA/'stanford/cds.zip',DATA/'stanford/cds_without_plant.zip']
    for parent, paths in ((R23/'run.json',[R23/'roster.json']), (R24/'light-field-001/run.json',asset_paths[4:6]+asset_paths[-2:]),
                          (R24/'mono-001/run.json',asset_paths[7:9])):
        run = load(parent)
        receipts = {**run['input_sha256'],**run['output_sha256']}
        assert run['status']=='completed' and all(receipts[k]==v for k,v in fingerprints(paths).items())
    folder.mkdir(parents=True)
    for src in sources:
        backup = folder/'source_snapshot'/src.relative_to(PROJECT)
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,backup)
    write_json(folder/'roster.json',config)
    write_json(folder/'run.json',dict(status='frozen',created_utc=datetime.now(timezone.utc).isoformat(),
              source_sha256=fingerprints(sources),input_sha256=fingerprints([*asset_paths,folder/'roster.json'])))


def mean(array, mask):
    return float(np.mean(array[mask],dtype=np.float64)) if mask.any() else None


def core(example, focus, props, backgrounds):
    h,w = example.rgb.shape[:2]
    radius = depth_radius(*example.near_far,example.inv_depth,focus)
    if example.crop is None:
        pupil = example.pupil
        sub = example.subsample
        def offsets(scale):
            pairs = list(offset_pairs(pupil,(0.,5.*scale),sub))
            return [(value[2],value[3]) for value,_ in pairs],[weight for _,weight in pairs]
        continuum = single_kernel(example.rgb,radius,None,None,offsets)
        colors, fields = synthetic_aperture(example.layers,backgrounds,props,pupil,example.shifts[focus],sub)
    else:
        shifts = np.asarray([example.shifts[i] for i in example.pupil])
        weights = np.full(len(shifts),1./len(shifts))
        continuum = single_kernel(example.rgb,radius,shifts,weights)
        colors,fields = measured_aperture(example.layers,backgrounds,props,shifts,focus)
        crop = rect(example.crop)
        continuum = continuum[crop]
        colors = {key:value[crop] for key,value in colors.items()}
        fields = {key:value[crop] for key,value in fields.items()}
    assert continuum.shape == example.refs[focus]['full'].shape
    return continuum,colors,fields


def alternate_color(example, view, maps):
    alt = view.withheld
    if alt is None:
        incoming = translate(example.layers.back,-view.back_shift)
        alt = np.where(view.source_new[...,None]>0.,incoming,view.rgb)
    confidence, far, _, _ = coverage_gates(example.layers.coverage,view.front_shift,view.back_shift)
    withheld, _, _ = updated_color(alt,example.layers.back,confidence,far,maps.hidden_probability,view.back_shift)
    return withheld


def all_views(example):
    sides, backgrounds, props = {}, {'center':example.layers.back}, {}
    for pair, first, second in example.pairs:
        for view in (first,second):
            key = pair,view.name
            maps = side_back(example.rgb,view.rgb,example.layers.coverage,example.layers.back,view.back_shift,
                             view.front_shift,example.area)
            sides[key] = maps
            backgrounds[key] = maps.back
            backgrounds[key+('withheld',)] = alternate_color(example,view,maps)
            props[key+('v',)] = maps.hidden_probability
            props[key+('vr',)] = maps.hidden_probability*maps.reliability
            props[key+('vrs',)] = maps.hidden_probability*maps.reliability*maps.stability
    return sides,backgrounds,props


def nominal_geometry(example, pair, first, second):
    # Derive the signed direction from the camera positions only. Reprojection sensitivity
    # rows inherit the same symmetric nominal decision as the calibrated rows.
    if pair=='offset':
        b = np.asarray((-3.,0.))
        f = np.asarray((-6.,0.))
    elif pair.endswith('-offset'):
        _,fr,sc = next(p for p in example.pairs if p[0]==pair.removesuffix('-offset'))
        b,f = symmetrical(fr,sc)
    else:
        b,f = symmetrical(first,second)
    value = [geometry_score(example.layers.coverage,s*f,s*b,example.area) for s in (1.,-1.)]
    return value


def symmetrical(first,second):
    assert np.allclose(first.motion,-second.motion,atol=.02,rtol=.001)
    return (first.back_shift-second.back_shift)/2.,(first.front_shift-second.front_shift)/2.


def rgb_error(a,b):
    return np.abs(a-b).mean(axis=2)


def rank_fields(case, pair, view, shape, change, fields, key, base, proposal, ref):
    seed = int.from_bytes(hashlib.sha256(f'{case}/{pair}/{view}'.encode()).digest()[:4], 'little')
    return dict(random=np.random.default_rng(seed).random(shape), magnitude=change,
                visibility=fields[key+('v',)],local_residual=fields[key+('vr',)],perturbation=fields[key+('vrs',)],
                oracle=rgb_error(base,ref)-rgb_error(proposal,ref))


def top_mask(value, candidate, k):
    positions = np.flatnonzero(candidate)
    assert 0<=k<=positions.size
    if k:
        positions = positions[np.argsort(-value.ravel()[positions],kind='stable')[:k]]
    else:
        positions = positions[:0]
    mask = np.zeros(value.shape,bool)
    mask.ravel()[positions] = True
    return mask


def scoring(score_rows, output, refs, masks, fusion_mask, base_errors, meta):
    for ref, target in refs.items():
        base = base_errors[ref]
        err = rgb_error(output,target)
        delta = base-err
        increased = delta<=-.01
        for region, select in masks.items():
            if not select.any():
                continue
            local = select&fusion_mask
            score_rows.append(dict(**meta,reference=ref,region=region,pixels=int(select.sum()),written_region=int(local.sum()),
                                   mae_pp=100*mean(err,select),gain_pp=100*mean(delta,select),damage=mean(increased,select),
                                   written_damage=mean(increased,local),improved_written=mean(delta>0.,local)))


def evaluate(example, folder):
    all_score, all_side, selection = [],[],[]
    maps, backgrounds, props = all_views(example)
    meta = dict(case=example.case,kind=example.kind,noise=example.noise)
    keep = example.kind.startswith('real') or (example.case in PREVIEWS and example.noise=='stress')
    valid = example.regions['valid']
    if keep:
        payload = {f'mask__{k}':v for k,v in example.regions.items()}
        crop = rect(example.crop) if example.crop else np.s_[:,:]
        payload.update(rgb=example.rgb[crop], coverage=example.layers.coverage[crop])
    alpha = example.layers.coverage
    hidden = example.hidden
    choices = {}
    for tag,left,right in example.pairs:
        sides = (left,right)
        taken = [maps[tag,v.name].preview_score for v in sides]
        geometry = nominal_geometry(example,tag,*sides)
        for i,view in enumerate(sides):
            key = tag,view.name
            data = maps[key]
            exposed = int(view.newly_visible.sum())
            all_side.append(dict(**meta,pair=tag,side=view.name,center_score=geometry[i],preview_score=taken[i],
                                 hidden_pixels=int(hidden.sum()),truly_visible=exposed,
                                 true_visible_fraction=exposed/int(hidden.sum()) if hidden.any() else None,
                                 hidden_color_mae_before=None if not exposed else 100*mean(rgb_error(example.layers.back,example.hidden_color),view.newly_visible),
                                 hidden_color_mae_after=None if not exposed else 100*mean(rgb_error(data.back,example.hidden_color),view.newly_visible)))
        choices[tag] = (geometry,taken,[int(v.newly_visible.sum()) for v in sides])

    for focus,refs in example.refs.items():
        base,layers,fields = core(example,focus,props,backgrounds)
        errors = {k:rgb_error(base,im) for k,im in refs.items()}
        indicator = np.zeros(valid.shape,bool)
        for method,result in (('single_kernel',base),('whole_layers',layers['center'])):
            written = (rgb_error(base,result)>=MIN_CHANGE)&valid if method=='whole_layers' else indicator
            scoring(all_score,result,refs,example.regions,written,errors,dict(**meta,focus=focus,pair='none',side='none',
                        method=method,area=0.,controls='show',written=int(written.sum()),candidate_count=None,common_pool=None))
        if keep:
            for name,image in (('base',base),('center_layers',layers['center']),('ref',refs['full'])):
                payload[f'{focus}__{name}'] = image

        for tag,left,right in example.pairs:
            sides = (left,right)
            keys = [(tag,s.name) for s in sides]
            deltas = [layers[k]-layers['center'] for k in keys]
            proposals = [np.clip(base+d,0.,1.) for d in deltas]
            magnitudes = [rgb_error(base,m) for m in proposals]
            contenders = [valid & (fields[k+('v',)]>=MIN_EXPOSURE)&(d>=MIN_CHANGE) for k,d in zip(keys,magnitudes)]
            pool = min(int(m.sum()) for m in contenders)
            for idx, (key,proposal,change,candidate) in enumerate(zip(keys,proposals,magnitudes,contenders)):
                side = key[1]
                ranks = rank_fields(example.case,tag,side,valid.shape,change,fields,key,base,proposal,refs['full'])
                summary = dict(**meta,focus=focus,pair=tag,side=side,candidate_count=int(candidate.sum()),common_pool=pool)
                scoring(all_score,np.where(candidate[...,None],proposal,base),refs,example.regions,candidate,errors,
                        dict(**summary,method='all_eligible',area=1.,controls='full',written=int(candidate.sum())))
                for area in FRACTIONS:
                    count = int(np.floor(area*pool+.5))
                    for method, rank in ranks.items():
                        mask = top_mask(rank,candidate,count)
                        frame = np.where(mask[...,None],proposal,base)
                        detail = dict(**summary,method=method,area=area,written=count)
                        scoring(all_score,frame,refs,example.regions,mask,errors,dict(**detail,controls='delta'))
                        if area==MAIN and method=='local_residual':
                            control = np.clip(base+layers[key+('withheld',)]-layers['center'],0.,1.)
                            withheld = np.where(mask[...,None],control,base)
                            patch = np.where(mask[...,None],layers[key],base)
                            scoring(all_score,withheld,refs,example.regions,mask,errors,dict(**detail,controls='withheld'))
                            scoring(all_score,patch,refs,example.regions,mask,errors,dict(**detail,controls='replace'))
                            primary = 'near_background' if focus=='foreground' else 'mixed'
                            region = example.regions[primary]
                            if region.any():
                                stat = dict(**meta,focus=focus,pair=tag,which=idx,side=side,region=primary,pixels=int(region.sum()),
                                            budget=count,mae_pp=100*mean(rgb_error(frame,refs['full']),region),
                                            damage=mean((rgb_error(frame,refs['full'])-errors['full'])>=.01,region))
                                record = example.true_exposure.get(focus,{}).get(side)
                                if record is not None:
                                    need, seen = record
                                    total = float(need[region].sum())
                                    stat['true_aperture'] = float(seen[region].sum()/total) if total else None
                                else:
                                    stat['true_aperture'] = None
                                selection.append(stat)
                            if keep:
                                label = f'{focus}__{tag}__{side}'
                                payload[f'{label}__frame'] = frame
                                payload[f'{label}__withheld'] = withheld
                                payload[f'{label}__mask'] = mask
                                payload[f'{label}__proposal'] = proposal
                                payload[f'{label}__exposure'] = fields[key+('v',)]
                                payload[f'{label}__reliability'] = fields[key+('vr',)]/np.maximum(fields[key+('v',)],1.e-6)
    view_rows = compare_views(selection,choices)
    if keep:
        np.savez_compressed(folder/f'{example.case}-{example.noise}.npz',**payload)
    return all_score,all_side,view_rows


def compare_views(selection,choices):
    groups = {}
    for s in selection:
        groups.setdefault((s['focus'],s['pair']),[]).append(s)
    result = []
    for (focus,pair), values in groups.items():
        first, second = sorted(values,key=lambda row:row['which'])
        direct = (first,second)
        g,p,t = choices[pair]
        error = [d['mae_pp'] for d in direct]
        photo = [d['true_aperture'] for d in direct]
        for policy,pick in (('first',0),('second',1),('center_geometry',int(np.argmax(g))),
                            ('two_previews',int(np.argmax(p))),('oracle_visibility',int(np.argmax(t))),
                            ('oracle_error',int(np.argmin(error)))):
            d = direct[pick]
            alternative = direct[1-pick]
            result.append(dict(**{k:v for k,v in d.items() if k!='which'},policy=policy,
                               other_side=alternative['side'],center_score=g[pick],other_center_score=g[1-pick],
                               preview_score=p[pick],other_preview_score=p[1-pick],true_visible=t[pick],other_true_visible=t[1-pick],
                               total_error_gap=abs(error[0]-error[1]),error_regret=error[pick]-min(error),
                               exposure_regret=None if photo[pick] is None or photo[1-pick] is None else max(photo)-photo[pick]))
    return result


def synthetic(spec,config,folder):
    arrays = [evaluate(case,folder) for case in synthetic_inputs(spec,config)]
    return tuple([row for group in arrays for row in group[i]] for i in range(3))


def aggregate(rows,keys,names):
    buckets = {}
    for row in rows:
        buckets.setdefault(tuple(row[n] for n in keys),[]).append(row)
    output=[]
    for key, values in buckets.items():
        merged = dict(zip(keys,key), cases=len(values))
        for name in names:
            array = [r[name] for r in values if r[name] is not None]
            merged[name] = float(np.mean(array)) if array else None
        output.append(merged)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--freeze-only',action='store_true')
    args = parser.parse_args()
    assert args.attempt>0 and args.workers>0
    folder = OUT/f'local-{args.attempt:03}'
    if not folder.exists():
        freeze(folder)
    record = load(folder/'run.json')
    assert record['status']=='frozen'
    for source in ('input_sha256','source_sha256'):
        assert all(sha(PROJECT/key)==v for key,v in record[source].items())
    if args.freeze_only:
        print(f'Frozen {folder.name}.',flush=True)
        return
    config = load(folder/'roster.json')
    record['status'] = 'running'
    write_json(folder/'run.json',record)
    scores, sides, views = [],[],[]
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for item,(a,b,c) in zip(config['layouts'],pool.map(synthetic,config['layouts'],repeat(config),repeat(folder))):
                scores.extend(a)
                sides.extend(b)
                views.extend(c)
                print(item['case'],flush=True)
        for example in real_examples():
            a,b,c = evaluate(example,folder)
            scores.extend(a)
            sides.extend(b)
            views.extend(c)
            print(example.case,flush=True)
        for path,rows in (('scores',scores),('visibility',sides),('view_choice',views)):
            save_csv(folder/f'{path}.csv',rows)
        axes = ('kind','noise','focus','pair','side','method','area','controls','reference','region')
        summary = dict(scores=aggregate(scores,axes,('mae_pp','gain_pp','damage','written','written_damage','improved_written')),
                      views=aggregate(views,('kind','noise','focus','pair','policy'),
                                      ('mae_pp','error_regret','damage','total_error_gap','exposure_regret','true_aperture')))
        write_json(folder/'summary.json',summary)
        record.update(status='completed',output_sha256=fingerprints(p for p in folder.iterdir() if p.is_file() and p.name!='run.json'))
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        write_json(folder/'run.json',record)


if __name__ == '__main__':
    main()
