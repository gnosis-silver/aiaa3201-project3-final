"""Compare controlled side views on the frozen thin-rod defocus layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product, repeat
from pathlib import Path
import shutil
import sys
import time
import traceback

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from research_round22_20261120.estimate import estimate
from research_round22_20261120.run import hashes, load_json, mae, save_csv, save_json
from research_round22_20261120.scenes import ReplayedScene, Scene, center, label_samples, noisy_depth, optics, regions
from research_round23_20261120.aperture import reference_and_visibility, render_backgrounds
from research_round23_20261120.side_view import (Fusion, far_confidence, fuse, mono_confidence, read_depth, register,
                                                 sensor, side_observation)

OUT = ROOT / 'outputs/part3/round23-20261120'
PRIOR = OUT.with_name('round22-20261120')
PRIOR_RUN = PRIOR / 'layers-001'
R21 = OUT.with_name('round21-20261120')
BASELINES = (0., .75, 1.5, 3., 5.)
TARGET = 3.
ERRORS = (-1., -.5, -.25, .25, .5, 1.)
DEPTH_MODES = ('mild', 'stress')
PREVIEWS = ('rod-w2-high-weave-curved', 'rod-w2-low-weave-curved', 'flat-w2-high-weave')


def fold_receipts(state, parts):
    for part in parts:
        assert hashes(ROOT / key for key in state[part]) == state[part], part


def run_now():
    return datetime.now(timezone.utc).isoformat()


def freeze(folder):
    prior = load_json(PRIOR_RUN / 'run.json')
    assert prior['status'] == 'completed' and load_json(PRIOR / 'DELIVERY_QA.json')['status'] == 'passed'
    fold_receipts(prior, ('source_sha256', 'input_sha256', 'output_sha256'))
    config = load_json(PRIOR_RUN / 'roster.json')
    config.update(disparities=BASELINES, target_disparity=TARGET, offset_errors=ERRORS,
                  modes=DEPTH_MODES, preview_cases=PREVIEWS, side_seed_offset=500000,
                  new_error_threshold_pp=1., decision=dict(mean_gain_pp=.10, improved_layouts=24, flat_damage=.02))
    folder.mkdir(parents=True)
    save_json(folder / 'roster.json', config)
    sources = [HERE / f for f in ('PROTOCOL.md', 'side_view.py', 'aperture.py', 'run.py')]
    sources.extend(ROOT / key for key in prior['source_sha256'] if key.endswith('.py'))
    for source in sources:
        target = folder / 'source_snapshot' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    inputs = [PRIOR_RUN / f for f in ('run.json', 'roster.json', 'scores.csv', 'hidden_pairs.csv')]
    inputs.extend((PRIOR / 'DELIVERY_QA.json', folder / 'roster.json'))
    record = dict(status='frozen', created_utc=run_now(), source_sha256=hashes(sources), input_sha256=hashes(inputs))
    save_json(folder / 'run.json', record)


def central(scene, spec, mode, mode_index, hidden):
    rgb, alpha = center(scene, hidden)
    depth = noisy_depth(scene, mode, spec['seed'] + mode_index)
    labels = label_samples(scene, alpha)
    layers = estimate(rgb, depth, labels, optics.NEAR, optics.FAR)
    return rgb, depth, labels, alpha, layers


def name_of_shift(error):
    return f'offset_{error:+g}'


def backgrounds(scene, rgb, depth, layers, sensors, config, mode, case_seed, extended):
    empty = np.zeros_like(layers.coverage)
    fused = {('center', 0.): Fusion(layers.back, empty)}
    observations = {}
    pose = None
    for i, (d, (raw, newly_visible, pure)) in enumerate(sensors.items()):
        views = side_observation(scene, raw, newly_visible, layers.back, d)
        seed = case_seed + config['side_seed_offset'] + i * 197
        side_depth = read_depth(scene, d, mode, seed, depth)
        if d == 0.:
            np.testing.assert_array_equal(views['side'], rgb)
            np.testing.assert_array_equal(views['withheld'], rgb)
            np.testing.assert_array_equal(side_depth, depth)
        observations[d] = (views, side_depth)
        far = far_confidence(side_depth)
        for method, view in views.items():
            fused[method, d] = fuse(view, far, layers, d)
        if d == config['target_disparity']:
            side = views['side']
            fused['pure_source', d] = fuse(side, pure.astype(np.float32), layers, d)
            if extended:
                fused['side_rgb_only', d] = fuse(side, mono_confidence(layers.coverage, d), layers, d)
                for error in config['offset_errors']:
                    fused[name_of_shift(error), d] = fuse(side, far, layers, d + error)
                nominal = d + (1. if (case_seed // 2) % 2 == 0 else -1.)
                shift, count, found = register(rgb, layers.coverage, side, far, nominal)
                fused['registered', d] = fuse(side, far, layers, shift)
                pose = dict(nominal_px=nominal, recovered_px=shift, residual_px=shift - d, pixels=count, fitted=found)
    return fused, observations, pose


def region_mean(x, mask):
    return float(x[mask].mean(dtype=np.float64)) if mask.any() else None


def view_visibility(mask, exposure, visible, sampled):
    total = float(exposure[mask].sum())
    return dict(needed_mean=region_mean(exposure, mask),
                geometric_fraction=float(visible[mask].sum()) / total if total else None,
                sampled_fraction=float(sampled[mask].sum()) / total if total else None)


def key_for(noise, focus, method, disparity):
    return f'{noise}__{focus}__{method}__{disparity:g}'


def main_case(spec, config, folder):
    cv2.setNumThreads(1)
    scene = Scene(spec, config['nominal_subsample'])
    pupil = np.asarray(config['pupil'])
    disparities = config['disparities']
    sensors = {d: sensor(scene, d, 'actual') for d in disparities}
    pure = {d: values[2] for d, values in sensors.items()}
    rgb, alpha = center(scene)
    selections = regions(scene, alpha)
    selections['valid'] = selections['edge_band'] | selections['far']
    far_rgb = scene.grid.average(scene.background(0., 0.)).astype(np.float32)
    truth_hidden = selections['edge_band'] & (alpha > 0)
    truth_visible = selections['edge_band'] & (alpha == 0)
    keep = spec['case'] in config['preview_cases']
    preview = dict(rgb=rgb, alpha=alpha, true_back=far_rgb,
                   **{f'mask__{region}': mask for region, mask in selections.items()}) if keep else None
    case_data = {key: spec[key] for key in ('case', 'plane', 'width_px', 'contrast', 'texture', 'profile')}
    scores, visibility, poses, updates = [], [], [], []
    references = {}
    for focus, scales in config['focus'].items():
        reference, exposure, observed = reference_and_visibility(scene, pupil, scales, pure)
        references[focus] = reference
        for d, (visible, sampled) in observed.items():
            assert np.all(sampled <= visible) and np.all(visible <= exposure)
            if d == 0.:
                assert not visible.any() and not sampled.any()
            if spec['plane']:
                assert not exposure.any()
            for region, mask in selections.items():
                if mask.any():
                    visibility.append(dict(**case_data, disparity_px=d, focus=focus, region=region,
                                           **view_visibility(mask, exposure, visible, sampled)))
            if keep:
                preview[f'geometry__{focus}__{d:g}'] = visible
                preview[f'sampled__{focus}__{d:g}'] = sampled
        if keep:
            preview[f'ref__{focus}'] = reference
            preview[f'exposure__{focus}'] = exposure

    for i, noise in enumerate(config['modes']):
        inputs = central(scene, spec, noise, i, 'actual')
        central_rgb, depth, labels, _, layers = inputs
        fused, observations, pose = backgrounds(scene, central_rgb, depth, layers, sensors, config, noise, spec['seed'] + i, True)
        poses.append(dict(**case_data, noise=noise, **pose))
        if keep:
            preview.update({f'{noise}__depth': depth, f'{noise}__labels': labels, f'{noise}__coverage': layers.coverage,
                            f'{noise}__front': layers.front, f'{noise}__back': layers.back})
            for method in ('side', 'withheld', 'resample_same'):
                preview[f'{noise}__input__{method}'] = observations[TARGET][0][method]
            preview[f'{noise}__side_depth'] = observations[TARGET][1]
        for (method, d), fusion in fused.items():
            delta = np.abs(fusion.back - layers.back).mean(axis=-1)
            changed = delta >= config['new_error_threshold_pp'] / 100.
            damage = np.abs(fusion.back - far_rgb).mean(axis=-1) - np.abs(layers.back - far_rgb).mean(axis=-1)
            updates.append(dict(**case_data, noise=noise, method=method, disparity_px=d,
                                mean_weight=region_mean(fusion.weight, selections['edge_band']),
                                hidden_color_change_pct=None if not truth_hidden.any() else 100. * region_mean(delta, truth_hidden),
                                visible_mean_weight=region_mean(fusion.weight, truth_visible),
                                visible_color_write=region_mean(changed, truth_visible),
                                visible_new_error=region_mean(damage >= config['new_error_threshold_pp'] / 100., truth_visible)))
            if keep:
                preview[key_for(noise, 'background', method, d)] = fusion.back
                preview[key_for(noise, 'weight', method, d)] = fusion.weight

        material = {key: f.back for key, f in fused.items()}
        for focus, scales in config['focus'].items():
            target = references[focus]
            images = render_backgrounds(layers, material, pupil, scales, config['nominal_subsample'])
            base = images['center', 0.]
            base_local = np.abs(base - target).mean(axis=-1)
            for (method, d), output in images.items():
                local = np.abs(output - target).mean(axis=-1)
                large = (local - base_local) >= config['new_error_threshold_pp'] / 100.
                for region, mask in selections.items():
                    score = mae(output, target, mask)
                    score0 = mae(base, target, mask)
                    scores.append(dict(**case_data, noise=noise, focus=focus, region=region, method=method, disparity_px=d,
                                       n=int(mask.sum()), mae_pct=score, gain_pct=score0-score if score is not None else None,
                                       new_large_error=region_mean(large, mask)))
                if keep:
                    preview[key_for(noise, focus, method, d)] = output
    if keep:
        np.savez_compressed(folder / f"{spec['case']}.npz", **preview)
    return scores, visibility, poses, updates


def pair_case(spec, config, folder):
    cv2.setNumThreads(1)
    scene = ReplayedScene(spec, config['nominal_subsample'])
    pupil = np.asarray(config['pupil'])
    names = ('green', 'violet')
    raw_views = [{d: sensor(scene, d, hidden) for d in config['disparities']} for hidden in names]
    pure = {d: v[2] for d, v in raw_views[0].items()}
    rgb, alpha = center(scene, names[0])
    selections = {k: m for k, m in regions(scene, alpha).items() if k != 'far'}
    keep = spec['case'] == config['hidden_layouts'][1]['case']
    preview = dict(rgb=rgb, alpha=alpha, **{f'mask__{r}': m for r, m in selections.items()}) if keep else None
    references = {}
    for focus, shifts in config['focus'].items():
        references[focus] = [reference_and_visibility(scene, pupil, shifts, pure, hidden) for hidden in names]
        if keep:
            for name, (ref, _, _) in zip(names, references[focus]):
                preview[f'{focus}__{name}'] = ref

    rows = []
    for i, noise in enumerate(config['modes']):
        a, b = [central(scene, spec, noise, i, name) for name in names]
        for x, y in zip(a[:4], b[:4]):
            np.testing.assert_array_equal(x, y)
        layers = a[-1]
        products = [backgrounds(scene, a[0], a[1], layers, raw, config, noise, spec['seed'] + i, False) for raw in raw_views]
        left, right = products
        for d in pure:
            inputs_a, depth_a = left[1][d]
            inputs_b, depth_b = right[1][d]
            np.testing.assert_array_equal(depth_a, depth_b)
            for method in ('withheld', 'resample_same'):
                np.testing.assert_array_equal(inputs_a[method], inputs_b[method])
                np.testing.assert_array_equal(left[0][method, d].back, right[0][method, d].back)
            if d == 0.:
                np.testing.assert_array_equal(inputs_a['side'], inputs_b['side'])
            if keep:
                for name, data in zip(names, (inputs_a, inputs_b)):
                    preview[f'{noise}__side__{d:g}__{name}'] = data['side']
                preview[f'{noise}__withheld__{d:g}'] = inputs_a['withheld']
        mats = {(*key, j): val.back for j, (maps, _, _) in enumerate(products) for key, val in maps.items()}
        for focus, scales in config['focus'].items():
            outputs = render_backgrounds(layers, mats, pupil, scales, config['nominal_subsample'])
            (ra, exposure, observed), (rb, _, _) = references[focus]
            for (method, d), _ in left[0].items():
                oa, ob = outputs[method, d, 0], outputs[method, d, 1]
                if method in ('center', 'withheld', 'resample_same') or d == 0.:
                    np.testing.assert_array_equal(oa, ob)
                count_changed = int(np.count_nonzero(np.any(left[1][d][0]['side'] != right[1][d][0]['side'], axis=-1)))
                for region, mask in selections.items():
                    gap = mae(ra, rb, mask)
                    err_a, err_b = mae(oa, ra, mask), mae(ob, rb, mask)
                    output_gap = mae(oa, ob, mask)
                    assert err_a + err_b + output_gap >= gap - 3.e-6
                    rows.append(dict(case=spec['case'], width_px=spec['width_px'], noise=noise, focus=focus, method=method,
                                     disparity_px=d, region=region, n=int(mask.sum()), reference_gap_pct=gap,
                                     old_bound_pct=gap/2., pair_mae_pct=(err_a + err_b)/2., prediction_gap_pct=output_gap,
                                     side_rgb_changed_pixels=count_changed,
                                     **view_visibility(mask, exposure, *observed[d])))
                if keep:
                    for name, output in zip(names, (oa, ob)):
                        preview[f'{key_for(noise, focus, method, d)}__{name}'] = output
    if keep:
        np.savez_compressed(folder / 'pair-1.45.npz', **preview)
    return rows


def summarize(rows, dimensions, metrics, improvement=False):
    groups = {}
    for item in rows:
        groups.setdefault(tuple(item[k] for k in dimensions), []).append(item)
    results = []
    for key, items in groups.items():
        record = dict(zip(dimensions, key))
        record['cases'] = len(items)
        for metric in metrics:
            values = [r[metric] for r in items if r[metric] is not None]
            record[metric] = float(np.mean(values)) if values else None
            record[f'{metric}_cases'] = len(values)
        if improvement:
            record['improved'] = sum((r['gain_pct'] or 0.) > 1.e-7 for r in items)
        results.append(record)
    return results


def compare_prior(scores, pairs):
    import csv
    with (PRIOR_RUN / 'scores.csv').open(encoding='utf-8', newline='') as f:
        old = {(r['case'], r['noise'], r['focus'], r['region']): float(r['mae_pct']) for r in csv.DictReader(f)
               if r['method'] == 'rgbd_marked' and r['mae_pct']}
    gains = [abs(r['mae_pct'] - old[r['case'], r['noise'], r['focus'], r['region']]) for r in scores
             if r['method'] == 'center' and r['region'] != 'valid' and r['mae_pct'] is not None]
    assert len(gains) == len(old) and max(gains) < .0003
    with (PRIOR_RUN / 'hidden_pairs.csv').open(encoding='utf-8', newline='') as f:
        old = {(r['case'], r['noise'], r['focus'], r['region']): float(r['pair_error_pct']) for r in csv.DictReader(f)}
    hidden = [abs(r['pair_mae_pct'] - old[r['case'], r['noise'], r['focus'], r['region']]) for r in pairs if r['method'] == 'center']
    assert len(hidden) == len(old) and max(hidden) < .0003
    return dict(round22_rows=len(gains), max_mae_difference_pp=max(gains), pair_rows=len(hidden),
                max_pair_difference_pp=max(hidden))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1 or args.workers < 1:
        parser.error('positive attempt and worker count required')
    folder = OUT / f'side-view-{args.attempt:03}'
    if not folder.exists():
        freeze(folder)
    record_path = folder / 'run.json'
    state = load_json(record_path)
    if state['status'] != 'frozen':
        parser.error('select an unused or already frozen attempt')
    fold_receipts(state, ('source_sha256', 'input_sha256'))
    if args.freeze_only:
        print(f'Frozen {folder.name}: 48 layouts and 3 pairs.', flush=True)
        return
    config = load_json(folder / 'roster.json')
    start = time.perf_counter()
    state.update(status='running', started_utc=run_now(), command=sys.argv, workers=args.workers,
                 python=sys.version, numpy=np.__version__, opencv=cv2.__version__)
    save_json(record_path, state)
    try:
        scores, visibility, poses, updates, pairs = [], [], [], [], []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for spec, (s, v, p, u) in zip(config['layouts'], pool.map(main_case, config['layouts'], repeat(config), repeat(folder))):
                scores.extend(s)
                visibility.extend(v)
                poses.extend(p)
                updates.extend(u)
                print(f"{spec['case']} scored", flush=True)
            for spec, rows in zip(config['hidden_layouts'], pool.map(pair_case, config['hidden_layouts'], repeat(config), repeat(folder))):
                pairs.extend(rows)
                print(f"{spec['case']} paired", flush=True)
        prior_check = compare_prior(scores, pairs)
        for name, table in (('scores', scores), ('visibility', visibility), ('registration', poses), ('updates', updates), ('pairs', pairs)):
            save_csv(folder / f'{name}.csv', table)
        score_keys = ('plane', 'noise', 'focus', 'region', 'method', 'disparity_px')
        score_values = ('mae_pct', 'gain_pct', 'new_large_error')
        vis_keys = ('plane', 'disparity_px', 'focus', 'region')
        summary = dict(scores=summarize(scores, score_keys, score_values, True),
                       by_width=summarize(scores, (*score_keys, 'width_px'), score_values, True),
                       by_texture=summarize(scores, (*score_keys, 'texture'), score_values, True),
                       visibility=summarize(visibility, vis_keys, ('needed_mean', 'geometric_fraction', 'sampled_fraction')),
                       updates=summarize(updates, ('plane', 'noise', 'method', 'disparity_px'),
                                         ('mean_weight', 'hidden_color_change_pct', 'visible_mean_weight',
                                          'visible_color_write', 'visible_new_error')),
                       prior_check=prior_check)
        save_json(folder / 'summary.json', summary)
        state.update(status='completed', seconds=time.perf_counter() - start, finished_utc=run_now(),
                     output_sha256=hashes(sorted(p for p in folder.iterdir() if p.is_file() and p != record_path)))
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save_json(record_path, state)


if __name__ == '__main__':
    main()
