"""Check planar RGB registration at off-grid disparities and a sensor gain change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from statistics import mean, median

import cv2
import numpy as np

from run import (HERE, OUT, central, fold_receipts, hashes, load_json, mae, save_csv, save_json)
from research_round22_20261120.scenes import Scene, regions
from research_round23_20261120.aperture import reference_and_visibility, render_backgrounds
from research_round23_20261120.side_view import far_confidence, fuse, read_depth, register, sensor, warp

DISPARITIES = (2.37, 3.63)
CONDITIONS = ('same_response', 'channel_gain')
GAINS = np.float32((1.07, .95, 1.03))
FOCUSES = ('near_focus', 'between_focus')


def fitted_gain(rgb, alpha, side, confidence, shift):
    actual, weight = warp(side, confidence, shift)
    safe = (weight >= .85) & (alpha < .08) & (np.min(actual, axis=2) > .08)
    safe[:, :8] = safe[:, -8:] = False
    if safe.sum() < 40:
        return np.ones(3, np.float32)
    return np.clip(np.median(rgb[safe] / actual[safe], axis=0), .75, 1.25)


def layout(spec, config):
    cv2.setNumThreads(1)
    noise = 'stress'
    scene = Scene(spec, config['nominal_subsample'])
    rgb, depth, _, alpha, layers = central(scene, spec, noise, 1, 'actual')
    pupil = np.asarray(config['pupil'])
    masks = regions(scene, alpha)
    outcomes = []
    references = {focus: reference_and_visibility(scene, pupil, config['focus'][focus], {})[0] for focus in FOCUSES}
    for j, d in enumerate(DISPARITIES):
        raw, _, _ = sensor(scene, d, 'actual')
        raw = scene.grid.average(raw).astype(np.float32)
        side_depth = read_depth(scene, d, noise, spec['seed'] + 1 + config['side_seed_offset'] + j * 197, depth)
        conf = far_confidence(side_depth)
        nominal = float(round(d + (1. if (spec['seed'] // 2) % 2 == 0 else -1.), 0))
        for condition in CONDITIONS:
            side = raw if condition == 'same_response' else np.clip(raw * GAINS, 0., 1.)
            shift, count, fitted = register(rgb, layers.coverage, side, conf, nominal)
            corrected = np.clip(side * fitted_gain(rgb, layers.coverage, side, conf, shift), 0., 1.)
            fields = {'center': layers.back, 'nominal': fuse(side, conf, layers, nominal).back,
                      'exact_shift': fuse(side, conf, layers, d).back,
                      'registered': fuse(side, conf, layers, shift).back,
                      'registered_gain': fuse(corrected, conf, layers, shift).back}
            for focus in FOCUSES:
                ref = references[focus]
                outputs = render_backgrounds(layers, fields, pupil, config['focus'][focus], config['nominal_subsample'])
                for method, output in outputs.items():
                    for region in ('mixed', 'background_edge'):
                        if not masks[region].any():
                            continue
                        outcomes.append(dict(case=spec['case'], disparity_px=d, response=condition, nominal_px=nominal,
                                             recovered_px=shift, residual_px=shift-d, fitted=fitted, support_pixels=count,
                                             focus=focus, method=method, region=region, mae_pct=mae(output, ref, masks[region])))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--workers', default=5, type=int)
    args = parser.parse_args()
    folder = OUT / f'side-view-{args.attempt:03}'
    state = load_json(folder / 'run.json')
    assert state['status'] == 'completed'
    fold_receipts(state, ('source_sha256', 'input_sha256', 'output_sha256'))
    config = load_json(folder / 'roster.json')
    selected = [s for s in config['layouts'] if not s['plane']]
    table_path = OUT / f'subpixel-{args.attempt:03}.csv'
    receipt = OUT / f'subpixel-{args.attempt:03}.json'
    assert not table_path.exists() and not receipt.exists()
    initial = dict(status='specified', run=folder.name, cases=len(selected), disparities=DISPARITIES, gain=GAINS.tolist(),
                   input_sha256=hashes([folder / 'run.json', HERE / 'subpixel.py']))
    save_json(receipt, initial)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(layout, selected, repeat(config)) for row in batch]
    assert len(rows) == 36 * 2 * 2 * 2 * 5 * 2
    save_csv(table_path, rows)
    groups = []
    for condition in CONDITIONS:
        matched = [r for r in rows if r['response'] == condition and r['focus'] == FOCUSES[0]
                   and r['method'] == 'registered' and r['region'] == 'mixed']
        parts = {'response': condition, 'median_abs_residual_px': median(abs(r['residual_px']) for r in matched),
                 'max_abs_residual_px': max(abs(r['residual_px']) for r in matched),
                 'fits': sum(r['fitted'] for r in matched), 'cases': len(matched)}
        for focus in FOCUSES:
            for region in ('mixed', 'background_edge'):
                data = [r for r in rows if r['response'] == condition and r['focus'] == focus and r['region'] == region]
                methods = sorted({r['method'] for r in data})
                parts[f'{focus}__{region}'] = {method: mean(r['mae_pct'] for r in data if r['method'] == method)
                                             for method in methods}
        groups.append(parts)
    initial.update(status='completed', rows=len(rows), summary=groups, output_sha256=hashes([table_path]))
    save_json(receipt, initial)
    print(initial)


if __name__ == '__main__':
    main()
