"""Plan a single side capture using the rays of the selected focal plane."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import mean
import traceback

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from common import (DATA, OUT, PROJECT, R24, R25, TOOLS, average, dump, finish, freeze, largest, load,
                    mae, start, verify_hashes, write_csv)
from layouts import roster, synthetic_examples
from light_field import CENTER, plant_mask, radiometry, rect, translate, unpack
from ebb import linear
from research_round25_20261120.datasets import real_examples
from research_round25_20261120.fusion import coverage_gates, side_back
from research_round25_20261120.run import MIN_CHANGE, MIN_EXPOSURE, core

POLICIES = ('first', 'second', 'area', 'pupil', 'pupil_edge', 'oracle_area', 'oracle_pupil', 'oracle_error')
PREVIEW = 'hold-slant-stop-weave-2.25-+1'


def cropped(example, image):
    return image if example.crop is None else image[rect(example.crop)]


def nominal(example, pair, first, second):
    if example.crop is None:
        return ((np.float32((-3,0)), np.float32((-6,0))), (np.float32((3,0)), np.float32((6,0))))
    unshifted = pair.removesuffix('-offset')
    if unshifted != pair:
        _, first, second = next(e for e in example.pairs if e[0] == unshifted)
    ba = (first.back_shift-second.back_shift)/2.
    fo = (first.front_shift-second.front_shift)/2.
    return ((ba,fo),(-ba,-fo))


def setup_plan(example, focus, by_pair):
    """Compute direction priorities using only center coverage and nominal poses."""
    alpha = example.layers.coverage
    spread = cv2.dilate(alpha, np.ones((5,5),np.uint8))-cv2.erode(alpha,np.ones((5,5),np.uint8))
    if focus == 'foreground':
        weight = (.15+.85*(1.-alpha))*(.20+.80*spread)
    else:
        weight = (.15+.85*spread)*(.25+.75*4.*alpha*(1.-alpha))
    area = example.area
    w = cropped(example,weight) * cropped(example,area)
    raw, fields = {}, {}
    for pair, one, two in by_pair:
        for side, (b,a) in zip((one,two), nominal(example,pair,one,two)):
            key = pair, side.name
            _, far, gate, _ = coverage_gates(alpha,a,b)
            prospect = alpha * far
            fields[key] = np.float32(prospect)
            raw[key] = float((gate*far)[area].sum(dtype=np.float64))
    return raw, fields, w


def do_views(example, pairs):
    result, props = {'center':example.layers.back}, {}
    for pair, left, right in pairs:
        for view in (left,right):
            key = pair, view.name
            props[key] = side_back(example.rgb,view.rgb,example.layers.coverage,example.layers.back,
                                   view.back_shift,view.front_shift,example.area)
            result[key] = props[key].back
    return result,props


def visibility_label(example, focus, view, measured, variant):
    return measured[focus][variant][view] if example.crop is not None else example.true_exposure[focus][view]


def evaluate(example, folder, measured=None):
    scores, cases = [], []
    pairs = example.pairs
    keep = (example.case == PREVIEW and example.noise=='stress') or example.kind=='real'
    if keep:
        side_arrays = dict(center=cropped(example,example.rgb),coverage=cropped(example,example.layers.coverage))
    # Both lists are materialized before reading side RGB to compute proposed corrections.
    plan = {focus:setup_plan(example, focus, pairs) for focus in example.refs}
    backs, observed = do_views(example,pairs)
    valid = example.regions['valid']
    for focus,references in example.refs.items():
        area_score, maps, weight = plan[focus]
        extra = {}
        for key,value in observed.items():
            extra[key+('exposure',)] = value.hidden_probability
            extra[key+('ranking',)] = value.hidden_probability*value.reliability
        base, layers, fields = core(example, focus, {**maps, **extra}, backs)
        if keep:
            side_arrays[f'{focus}__ref'] = references['full']
            side_arrays[f'{focus}__base'] = base
        for pair, first, second in pairs:
            names = (first.name,second.name)
            keys = [(pair, name) for name in names]
            proposals = [np.clip(base+(layers[k]-layers['center']),0.,1.) for k in keys]
            candidates = [valid & (fields[k+('exposure',)]>=MIN_EXPOSURE) & (mae(frame,base)>=MIN_CHANGE)
                          for k,frame in zip(keys,proposals)]
            n = int(np.floor(.35 * min(m.sum() for m in candidates)+.5))
            masks = [largest(fields[k+('ranking',)],eligible,n) for k,eligible in zip(keys,candidates)]
            outputs = [np.where(mask[...,None],frame,base) for mask,frame in zip(masks,proposals)]
            if keep:
                for key, image, mask in zip(keys,outputs,masks):
                    label = f'{focus}__{pair}__{key[1]}'
                    side_arrays[label+'__out'] = image
                    side_arrays[label+'__mask'] = mask
                    side_arrays[label+'__prediction'] = fields[key]
            S = [area_score[k] for k in keys]
            P = [float(fields[k][valid].sum(dtype=np.float64)) for k in keys]
            W = [float((fields[k]*weight).sum(dtype=np.float64)) for k in keys]
            V = [int(side.newly_visible.sum()) for side in (first,second)]
            desired = 'near_background' if focus=='foreground' else 'mixed'
            region_key = desired if example.regions[desired].any() else 'valid'
            region = example.regions[region_key]
            for variant, ref in references.items():
                need, seen = zip(*(visibility_label(example,focus,side,measured,variant) for side in names))
                matched = [(a[region].sum(), b[region].sum()) for a,b in zip(need,seen)]
                cover = [float(b/a) if a else None for a,b in matched]
                truth = [c if c is not None else 0. for c in cover]
                errors = [100.*average(mae(out,ref), region) for out in outputs]
                base_error = mae(base,ref)
                base_score = 100.*average(base_error,region)
                # Choices are indexed without consulting image arrays. Oracle policies are diagnostic only.
                picks = (0,1,int(np.argmax(S)),int(np.argmax(P)),int(np.argmax(W)),int(np.argmax(V)),
                         int(np.argmax(truth)),int(np.argmin(errors)))
                for method,i in zip(POLICIES,picks):
                    outcome = mae(outputs[i],ref)
                    scores.append(dict(case=example.case, group=example.kind, noise=example.noise, focus=focus, pair=pair,
                                       reference=variant, region=region_key, policy=method, chosen=names[i], other=names[1-i],
                                       written=n, pixels=int(region.sum()), base_pp=base_score, mae_pp=errors[i],
                                       gain_pp=base_score-errors[i], regret_pp=errors[i]-min(errors),
                                       error_gap_pp=abs(errors[0]-errors[1]), damage=average(outcome-base_error>=.01,region),
                                       hidden_visible=V[i], true_coverage=cover[i],
                                       coverage_gap=max(truth)-truth[i] if cover[i] is not None else None,
                                       better_error=errors[i]<=errors[1-i], better_exposure=truth[i]>=truth[1-i]))
                for i in range(2):
                    cases.append(dict(case=example.case, group=example.kind, noise=example.noise, focus=focus,pair=pair,
                                      reference=variant,region=region_key, side=names[i], count=n,
                                      area=S[i], pupil=P[i], pupil_edge=W[i], true_area=V[i],
                                      needed=float(matched[i][0]), seen=float(matched[i][1]), truth_coverage=cover[i],
                                      mae_pp=errors[i]))
    if keep:
        np.savez_compressed(folder/f'{example.case}-{example.noise}.npz',**side_arrays)
    return scores,cases


def real_truth(example, geometry, plant, clear):
    """Use the removed-plant observations only in this retrospective measurement."""
    ids = {item['id']:item for item in geometry['calibration']}
    crop = rect(example.crop)
    shape = plant[CENTER].shape[:2]
    ids_and_group = {'full':geometry['pupil'],'a':geometry['split_a'],'b':geometry['split_b']}
    absent = example.kind != 'real'
    center_hidden = np.zeros(shape,dtype=bool) if absent else example.hidden
    # Hidden support outside the scoring polygon can still enter through the pupil.
    if not absent:
        central = example.rgb
        background, _ = radiometry(clear[CENTER],central,ids[CENTER]['removal_shift_px'])
        center_hidden = plant_mask(central,translate(background,ids[CENTER]['removal_shift_px']))
    masks = {}
    for idx in geometry['pupil']:
        if absent:
            masks[idx] = np.zeros(shape,dtype=np.float32)
        else:
            matched,_ = radiometry(clear[idx],plant[idx],ids[idx]['removal_shift_px'])
            masks[idx] = plant_mask(plant[idx],translate(matched,ids[idx]['removal_shift_px'])).astype(np.float32)
    projected_far = {}
    for _,one,two in example.pairs:
        for view in (one,two):
            if view.name in projected_far:
                continue
            raw = view.source_new > 0.
            core = distance_transform_edt(raw).astype(np.float32) > 1.
            projected_far[view.name] = translate(core.astype(np.float32),view.back_shift) > .95
    outputs = {}
    for focus in example.refs:
        needed,members = {},{}
        for i in geometry['pupil']:
            item = ids[i]
            relative = example.shifts[i]
            image_shift = np.asarray(item['board_shift_px']) + (relative if focus=='foreground' else 0.)
            back_shift = relative if focus=='foreground' else np.zeros(2)
            foreground = translate(masks[i],image_shift)[crop] > .50
            hidden = translate(center_hidden.astype(np.float32), back_shift)[crop] > .50
            mask = ~foreground & hidden
            needed[i] = mask
            members[i] = {s:mask & (translate(value.astype(np.float32),back_shift)[crop]>.95) for s,value in projected_far.items()}
        outputs[focus] = {code:{s:(np.mean([needed[i] for i in group],axis=0),
                                    np.mean([members[i][s] for i in group],axis=0)) for s in projected_far}
                          for code,group in ids_and_group.items()}
    return outputs


def run_synthetic(spec, config, folder):
    data = [evaluate(case,folder) for case in synthetic_examples(spec,config)]
    return tuple([row for part in data for row in part[i]] for i in range(2))


def summarize(data):
    groups = {}
    axes = ('group','noise','focus','pair','reference','region','policy')
    for row in data:
        groups.setdefault(tuple(row[key] for key in axes),[]).append(row)
    results = []
    for key, rows in groups.items():
        entry = dict(zip(axes,key))
        entry['n'] = len(rows)
        for field in ('regret_pp','mae_pp','gain_pp','error_gap_pp','written','damage','true_coverage','coverage_gap'):
            seen = [v[field] for v in rows if v[field] is not None]
            entry[field] = mean(seen) if seen else None
        entry.update(near_ties=sum(v['error_gap_pp']<=.02 for v in rows),
                     best_or_close=sum(v['regret_pp']<=.02 for v in rows),
                     better_exposure=sum(v['better_exposure'] for v in rows))
        results.append(entry)
    return results


def inputs(folder):
    parents = (R25/'local-001/run.json', R24/'light-field-001/run.json', R24/'mono-001/run.json')
    for parent in parents:
        record = load(parent)
        assert record['status']=='completed'
        for field in ('input_sha256','output_sha256'):
            verify_hashes(record[field])
    sources = [Path(__file__),Path(__file__).with_name('layouts.py'), *[TOOLS/path for path in (
              'research_round25_20261120/run.py','research_round25_20261120/datasets.py','research_round25_20261120/fusion.py',
              'research_round24_20261120/light_field.py','research_round24_20261120/ebb.py','research_round24_20261120/assets.py',
              'research_round23_20261120/side_view.py','research_round23_20261120/aperture.py',
              'research_round22_20261120/scenes.py','research_round22_20261120/estimate.py','research_round21_20261120/optics.py')]]
    assets = [*parents,R25/'local-001/roster.json',R25/'local-001/view_choice.csv',
              R24/'light-field-001/geometry.json',R24/'light-field-001/cds.npz',R24/'mono-001/cds-mono.npz',
              R24/'mono-001/depth_diagnostics.json',DATA/'stanford/cds.zip',DATA/'stanford/cds_without_plant.zip']
    freeze(folder,sources,assets,roster())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--freeze-only',action='store_true')
    args = parser.parse_args()
    folder = OUT/f'focus-view-{args.attempt:03}'
    if not folder.exists():
        inputs(folder)
    if args.freeze_only:
        print(f'Frozen {folder.name}',flush=True)
        return
    record=start(folder)
    config=load(folder/'roster.json')
    try:
        table,choices=[],[]
        with ProcessPoolExecutor(args.workers) as pool:
            for spec,(a,b) in zip(config['layouts'], pool.map(run_synthetic,config['layouts'],repeat(config),repeat(folder))):
                table.extend(a)
                choices.extend(b)
                print(spec['case'],flush=True)
        geometry=load(R24/'light-field-001/geometry.json')
        arrays=[unpack(DATA/'stanford'/f'{name}.zip')[0] for name in ('cds','cds_without_plant')]
        frames=[{key:linear(value) for key,value in group.items() if key in (CENTER,*geometry['pupil'])} for group in arrays]
        for example in real_examples():
            a,b=evaluate(example,folder,real_truth(example,geometry,*frames))
            table.extend(a)
            choices.extend(b)
            print(example.case,flush=True)
        write_csv(folder/'choices.csv',table)
        write_csv(folder/'views.csv',choices)
        dump(folder/'summary.json',summarize(table))
        finish(folder,record)
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc())
        dump(folder/'run.json',record)
        raise


if __name__=='__main__':
    main()
