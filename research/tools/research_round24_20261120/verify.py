"""Audit the paired photos, independent pupil views, and reported errors."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
import csv

import cv2
import numpy as np

from assets import DATA, PROJECT, sha, write_json
from ebb import OUT, THIN, read_rgb
from light_field import BOARD, CALIBRATION, CENTER, CROP, SIDE, linear, radiometry, rect, unpack


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def close(left, right, eps=3.e-6):
    np.testing.assert_allclose(left, right, rtol=0., atol=eps)


def check_fingerprints(receipt):
    data = load(receipt)
    assert data['status'] == 'completed', receipt
    for kind in ('input_sha256', 'output_sha256'):
        for path, digest in data[kind].items():
            assert sha(PROJECT/path) == digest, path
    return data


def score(a, b, m):
    return 100. * float(abs(a[m].astype(np.float64)-b[m]).mean())


def check_ebb(folder, inference):
    config = check_fingerprints(folder/'run.json')
    data = load(DATA/'ebb_subset.json')
    predicted = load(inference/'run.json')
    assert predicted['status'] == 'completed' and predicted['source_sha256'] == sha(DATA/'ebb_subset.json')
    for path, digest in predicted['checkpoint'].items():
        assert sha(PROJECT/path) == digest
    expected = {i['path']: i for i in data['files']}
    for path, entry in expected.items():
        assert (PROJECT/entry['local']).stat().st_size == entry['size']
        assert sha(PROJECT/entry['local']) == entry['sha256'], path
    for record in predicted['samples']:
        case = record['id']
        assert expected[f'validation/original/{case}.jpg']['sha256'] == record['image_sha256']
        assert sha(inference/f'{case}.npy') == record['prediction_sha256']
    rows = table(folder/'scores.csv')
    methods = ('sharp', 'single_disk', 'protected_gaussian', 'soft_layers')
    regions = ('edges', 'far_from_edges', 'valid')
    lookup = {(r['id'], r['method'], r['region']): r for r in rows}
    assert len(config['cases']) == 50 and len(expected) == 100
    assert len(lookup) == len(rows) == 50 * len(methods) * len(regions)
    assert set(lookup) == set(product(config['cases'], methods, regions))
    checks = 0
    for sid in THIN:
        with np.load(folder/f'{sid}.npz', allow_pickle=False) as arrays:
            expected_img = DATA/'ebb/validation/bokeh'/f'{sid}.jpg'
            np.testing.assert_array_equal(arrays['reference'], read_rgb(expected_img, arrays['depth'].shape))
            np.testing.assert_array_equal(arrays['depth'], np.load(inference/f'{sid}.npy', allow_pickle=False))
            fit = arrays['calibration_mask']
            for m, region in product(methods, regions):
                mask = arrays[f'mask_{region}']
                assert not np.any(fit & mask)
                row = lookup[sid, m, region]
                assert int(row['pixels']) == mask.sum()
                close(score(arrays[m], arrays['reference'], mask), float(row['mae_pct']))
                checks += 1
    sums = {}
    for label, cases in (('all', config['cases']), ('thin', THIN)):
        sums[label] = {}
        for region in regions:
            scores = {m: [float(lookup[i, m, region]['mae_pct']) for i in cases] for m in methods}
            delta = np.asarray(scores['soft_layers']) - scores['single_disk']
            samples = np.random.default_rng(3201).choice(delta, size=(10000, len(delta))).mean(axis=1)
            sums[label][region] = dict(mean_mae_pp={m:mean(vals) for m, vals in scores.items()},
                                       images=len(cases), soft_improved_over_disk=int((delta<0).sum()),
                                       soft_minus_disk_pp=float(delta.mean()),
                                       paired_bootstrap_95_pp=np.percentile(samples, (2.5,97.5)).tolist())
    params = load(folder/'calibration.json')
    sums['calibration'] = {k:median(r[k] for r in params) for k in ('radius_limit_px','edge_pixels','lowpass_before','lowpass_after')}
    return sums, len(rows), checks


def explicit_pupil(geometry, arrays):
    source, poses = unpack(DATA/'stanford/cds.zip')
    shift = {r['id']:np.asarray(r['board_shift_px']) for r in geometry['calibration']}
    x0, y0, x1, y1 = CROP
    x, y = np.meshgrid(np.arange(x0,x1,dtype=np.float32),np.arange(y0,y1,dtype=np.float32))
    central = linear(source[CENTER])
    checks = []
    for target in ('foreground', 'background'):
        colors = []
        for i in geometry['pupil']:
            frame, _ = radiometry(linear(source[i]), central, shift[i])
            d = shift[i] if target == 'background' else shift[i] + geometry['near_relative_slope']*poses[i]
            colors.append(cv2.remap(frame, x+np.float32(d[0]), y+np.float32(d[1]), cv2.INTER_LINEAR))
        observed = np.mean(colors, axis=0, dtype=np.float64)
        saved = arrays[f'plants__{target}__reference']
        residual = np.abs(observed-saved)
        assert residual.max() < .009 and residual.mean() < .00015
        checks.append(dict(focus=target, max_abs_rgb=float(residual.max()), mae_pp=100*float(residual.mean())))
    return checks


def check_light(folder, mono):
    check_fingerprints(folder/'run.json')
    check_fingerprints(mono/'run.json')
    geometry = load(folder/'geometry.json')
    keys = set(geometry['pupil'])
    assert len(keys) == 34 and set(geometry['split_a']).isdisjoint(geometry['split_b'])
    assert keys == set(geometry['split_a']+geometry['split_b'])
    assert keys.isdisjoint((CENTER, *SIDE, *CALIBRATION))
    assert keys == {104-i for i in keys}
    entries = table(folder/'scores.csv')
    lookup = {(r['case'],r['focus'],r['method'],int(r['side_id']),r['region']):r for r in entries}
    assert len(lookup) == len(entries)
    mono_rows = table(mono/'scores.csv')
    by_mono = {(r['case'],r['focus'],r['method'],int(r['side_id']),r['region'],r['reference']):r for r in mono_rows}
    assert len(by_mono) == len(mono_rows)
    checks, repeats = 0, 0
    children = {}
    with np.load(folder/'cds.npz', allow_pickle=False) as data, np.load(mono/'cds-mono.npz', allow_pickle=False) as model:
        for scene, focus in product(('plants','flat_control'),('foreground','background')):
            prefix = f'{scene}__{focus}__'
            gold = data[f'{prefix}reference']
            first, second = [data[f'{prefix}split_{x}'] for x in ('a','b')]
            na, nb = (len(geometry[f'split_{k}']) for k in ('a','b'))
            close((na*first+nb*second)/(na+nb), gold, 2.e-7)
            for region in ('near_background','mixed_edge_proxy','valid'):
                pixels = data[f'mask_{region}']
                for kind in ('center_layers', 'side', 'withheld', 'clean_background','project_gaussian'):
                    key = prefix+kind
                    if key not in data:
                        continue
                    use = 50 if kind in ('side','withheld') else CENTER
                    row = lookup[scene,focus,kind,use,region]
                    assert pixels.sum() == int(row['pixels'])
                    close(score(data[key],gold,pixels), float(row['mae_pct']))
                    close(score(first,second,pixels), float(row['split_reference_gap_pct']))
                    checks += 1
                for kind, side in (('center_layers',CENTER),('side',50),('side',54),('withheld',50),('withheld',54)):
                    key = f'{prefix}{kind}__{side}'
                    if key not in model:
                        continue
                    for name, target in (('reference',gold),('split_a',first),('split_b',second)):
                        row = by_mono[scene,focus,kind,side,region,name]
                        close(score(model[key],target,pixels), float(row['mae_pct']))
                        checks += 1
                if scene=='plants' and (focus,region) in (('foreground','near_background'),('background','mixed_edge_proxy')):
                    split_scores = {ref: {k:score(data[prefix+k],target,pixels) for k in ('center_layers','side','withheld')}
                                    for ref,target in (('reference',gold),('split_a',first),('split_b',second))}
                    children[f'{focus}__{region}'] = split_scores
        vp = table(folder/'visibility.csv')
        visible, = [r for r in vp if r['side_id']=='50']
        selected = data['hidden_recovered']
        assert selected.sum() == int(visible['visible_pixels'])
        for key, row in (('estimated_back','center_error_pp'),('side_back','side_error_pp'),('side_warped','direct_side_pp')):
            close(score(data[key], data['cleared'], selected),float(visible[row]))
            checks += 1
        repeats = explicit_pupil(geometry, data)
    return children, len(entries), len(mono_rows), checks, repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    number = f'{args.attempt:03}'
    depth, ebb, light, mono = [OUT/f'{name}-{number}' for name in ('depth','ebb','light-field','mono')]
    result, n1, n2 = check_ebb(ebb, depth)
    view, nl, nm, nc, nref = check_light(light, mono)
    inputs = [part/'run.json' for part in (depth,ebb,light,mono)]
    inputs.append(Path(__file__))
    write_json(OUT/f'DELIVERY_QA-{number}.json', dict(status='passed', ebb_score_rows=n1, independent_ebb_score_checks=n2,
               light_field_score_rows=nl, monocular_score_rows=nm, independent_light_score_checks=nc,
               explicit_pupil_reconstructions=nref, inputs={p.relative_to(PROJECT).as_posix():sha(p) for p in inputs},
               ebb=result, independent_reference_splits=view))
    print(f'Checked {n1} EBB rows ({n2} recalculated), {nl+nm} light-field rows, '
          f'{nc} saved-array scores, and {len(nref)} pupil reconstructions.')


if __name__ == '__main__':
    main()
