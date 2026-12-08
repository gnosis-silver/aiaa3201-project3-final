"""Independently score previews, compose selected rays, and audit the run tables."""
import argparse
from collections import defaultdict
import csv
from itertools import product

import numpy as np

from run import HERE, OUT, ROOT, RECEIPT, hashes, load_json, save_json
from research_round22_20261120.estimate import estimate
from research_round22_20261120.render import ESTIMATORS, GEOMETRIES, REPLACEMENTS
from research_round22_20261120.scenes import ReplayedScene, Scene, center, optics

TOLERANCE = 3.e-6
REGIONS = ('mixed', 'background_edge', 'edge_band', 'far')
NOISE = ('mild', 'stress')
METHODS = (*ESTIMATORS, 'hard_single', *REPLACEMENTS)


def table(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def close(a, b, atol=TOLERANCE):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0.)


def index(rows, *keys):
    result = {tuple(row[key] for key in keys): row for row in rows}
    assert len(result) == len(rows), keys
    return result


def image_error(image, target, mask):
    return float(np.linalg.norm((image[mask] - target[mask]).astype(np.float64).ravel(), ord=1) * 100.
                 / (int(mask.sum()) * target.shape[2]))


def check_summary(records, dimensions, metrics, published):
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[name] for name in dimensions)
        groups[key].append(row)
    found = {tuple(str(row[name]) for name in dimensions) for row in published}
    assert len(found) == len(published) and found == set(groups)
    for row in published:
        key = tuple(str(row[name]) for name in dimensions)
        for metric in metrics:
            values = [float(r[metric]) for r in groups[key] if r[metric] != '']
            assert row[f'{metric}_cases'] == len(values)
            if values:
                close(sum(values) / len(values), row[metric], atol=2.e-12)
            else:
                assert row[metric] is None


def check_previews(folder, config, scores, coverage):
    n_scores, n_masks = 0, 0
    for case in config['preview_cases']:
        with np.load(folder / f'{case}.npz', allow_pickle=False) as data:
            a = data['alpha']
            e = data['mask_edge_band']
            ratio_denom = np.std(data['rgb'][data['mask_far']] @ [.2126, .7152, .0722])
            for noise, focus in product(NOISE, config['focus']):
                target = data[f'{focus}__reference']
                for method in METHODS if focus != 'near_focus' else (*METHODS, 'project_gaussian'):
                    result = data[f'{noise}__{focus}__{method}']
                    for region in REGIONS:
                        selected = data[f'mask_{region}']
                        row = scores[case, noise, focus, method, region]
                        assert int(row['pixels']) == selected.sum()
                        if selected.any():
                            close(image_error(result, target, selected), float(row['mae_pct']))
                            n_scores += 1
                        else:
                            assert row['mae_pct'] == ''
                        far = data['mask_far']
                        close(np.std(result[far] @ [.2126, .7152, .0722]) / ratio_denom, float(row['far_texture_ratio']))
                        close(np.std(target[far] @ [.2126, .7152, .0722]) / ratio_denom, float(row['ref_far_texture_ratio']))
            for noise, method in product(NOISE, (*ESTIMATORS, 'hard_single')):
                row = coverage[case, noise, method]
                result = data[f'{noise}__{method}__alpha']
                close(np.mean(abs(result[e] - a[e]), dtype=np.float64) * 100., float(row['edge_mae_pct']))
                close(np.mean(result[e], dtype=np.float64), float(row['mean_coverage']))
                for field, actual, predicted in (('miss_rate', e & (a >= .25), result < .25),
                                                   ('false_rate', e & (a == 0), result >= .25)):
                    if actual.any():
                        close(np.count_nonzero(predicted & actual) / actual.sum(), float(row[field]))
                        n_masks += 1
                    else:
                        assert row[field] == ''
    return n_scores, n_masks


def direct_composition(scene, item, a, pupil, scales, hidden):
    """Explicitly compose each oracle image. The production run integrates deltas."""
    sf, sb = scales
    sum_rgb = defaultdict(lambda: np.zeros((*scene.grid.high_shape, 3), dtype=np.float64))
    for u, v in pupil:
        fx, fy, bx, by = sf*u, sf*v, sb*u, sb*v
        gf, gb = scene.grid.index(fx, fy), scene.grid.index(bx, by)
        cover = (item.coverage[gf], a[gf], scene.occupancy(fx, fy))
        front = (item.front[gf], scene.foreground(fx, fy))
        bf, bt = item.back[gb], scene.background(bx, by, hidden)
        where = scene.occupancy(bx, by)[..., None]
        back = {(0, 0): bf, (1, 1): bt, (0, 1): np.where(where, bt, bf), (1, 0): np.where(where, bf, bt)}
        for i, v_flag, h_flag in product(range(len(cover)), (0, 1), (0, 1)):
            opacity = cover[i][..., None]
            name = f'{GEOMETRIES[i]}_v{v_flag}_h{h_flag}'
            sum_rgb[name] += opacity * front[v_flag] + (1 - opacity) * back[v_flag, h_flag]
    return {name: scene.grid.average(image) / len(pupil) for name, image in sum_rgb.items()}


def check_rays(folder, config):
    spec, = [s for s in config['layouts'] if s['case'] == config['preview_cases'][0]]
    cell = (35, 16, 55, 32)
    scene = Scene(spec, config['nominal_subsample'], cell)
    l, t, r, b = cell
    crop = np.s_[t:b, l:r]
    rays = np.asarray(config['pupil'])
    max_error = 0.
    with np.load(folder / f"{spec['case']}.npz", allow_pickle=False) as data:
        for noise in NOISE:
            layers = estimate(data['rgb'], data[f'{noise}__depth'], data['labels'], optics.NEAR, optics.FAR)
            np.testing.assert_array_equal(layers.coverage, data[f'{noise}__rgbd_marked__alpha'])
            for focus, shifts in config['focus'].items():
                images = direct_composition(scene, layers, data['alpha'], rays, shifts, 'actual')
                for method, image in images.items():
                    other = data[f'{noise}__{focus}__{method}'][crop]
                    max_error = max(max_error, float(np.max(abs(other - image))))
    assert max_error < TOLERANCE, max_error
    return dict(crop=cell, independently_composed_crops=2 * 3 * len(REPLACEMENTS), max_rgb_difference=max_error)


def audit(folder):
    record = load_json(folder / 'run.json')
    assert record['status'] == 'completed'
    for name in ('source_sha256', 'input_sha256', 'output_sha256'):
        assert hashes(ROOT / item for item in record[name]) == record[name]
    snapshots = (folder / 'source_snapshot' / item for item in record['source_sha256'])
    assert tuple(hashes(snapshots).values()) == tuple(record['source_sha256'].values())

    config = load_json(folder / 'roster.json')
    layouts = config['layouts']
    assert len(layouts) == 48 and sum(s['plane'] for s in layouts) == 12 and len(config['hidden_layouts']) == 3
    assert len(config['pupil']) == 128 and config['nominal_subsample'] == 4
    scores = table(folder / 'scores.csv')
    coverage = table(folder / 'coverage.csv')
    exposure = table(folder / 'exposure.csv')
    paired = table(folder / 'hidden_pairs.csv')
    controls = table(folder / 'controls.csv')
    score_index = index(scores, 'case', 'noise', 'focus', 'method', 'region')
    cover_index = index(coverage, 'case', 'noise', 'method')
    assert len(scores) == (3 * len(METHODS) + 1) * len(NOISE) * len(REGIONS) * len(layouts)
    assert len(coverage) == len(layouts) * len(NOISE) * (len(ESTIMATORS) + 1)
    assert len(exposure) == (len(layouts) * len(REGIONS) - 12) * len(NOISE) * 3
    assert len(controls) == len(layouts) * 3
    assert len(paired) == 3 * len(NOISE) * 3 * 3
    assert len(index(exposure, 'case', 'noise', 'focus', 'region')) == len(exposure)
    assert len(index(controls, 'case', 'focus')) == len(controls)
    assert len(index(paired, 'case', 'noise', 'focus', 'region')) == len(paired)

    for spec, noise in product(layouts, NOISE):
        case = spec['case']
        for focus, region in product(config['focus'], REGIONS):
            marked = score_index[case, noise, focus, 'rgbd_marked', region]
            assert (marked['mae_pct'] == '') == (region == 'mixed' and spec['plane'])
            assert marked['mae_pct'] == score_index[case, noise, focus, 'estimate_v0_h0', region]['mae_pct']
            oracle = score_index[case, noise, focus, 'contour_v1_h1', region]
            assert oracle['mae_pct'] == '' or float(oracle['mae_pct']) < .0003
        row = cover_index[case, noise, 'rgbd_marked']
        n_near, n_far = int(row['near_clicks']), int(row['far_clicks'])
        assert 0 <= n_near <= 6 and n_far == 12
        assert n_near == (0 if spec['plane'] or spec['width_px'] < 1 else 6)
        for method in (*ESTIMATORS, 'hard_single'):
            if method != 'rgbd_marked':
                c = cover_index[case, noise, method]
                assert int(c['near_clicks']) == int(c['far_clicks']) == 0

    for row in controls:
        assert float(row['zero_aperture_max']) == 0.
        assert float(row['oracle_max_difference']) < TOLERANCE
    for row in paired:
        assert float(row['max_exposure_closure']) < 4.e-6
        gap = float(row['ref_gap_pct'])
        close(gap / 2., float(row['lower_bound_pct']), atol=1.e-12)
        error = (float(row['error_a_pct']) + float(row['error_b_pct'])) / 2.
        close(error, float(row['pair_error_pct']), atol=1.e-12)
        assert error + 1.e-9 >= gap / 2.

    flat, = [s for s in layouts if s['case'] == config['preview_cases'][2]]
    high, = [s for s in layouts if s['case'] == config['preview_cases'][1]]
    photo_flat, opacity_flat = center(Scene(flat))
    photo_rod, opacity_rod = center(Scene(high))
    flat_rgb_gap = float(np.max(abs(photo_flat - photo_rod)))
    close(photo_flat, photo_rod, atol=np.finfo(np.float32).eps)
    assert not opacity_flat.any() and opacity_rod.any()
    lens = np.asarray(config['pupil'])
    with np.load(folder / 'hidden_pair.npz', allow_pickle=False) as data:
        geometry = ReplayedScene(config['hidden_layouts'][1])
        a, opacity = center(geometry, 'green')
        b, _ = center(geometry, 'violet')
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, data['rgb'])
        np.testing.assert_array_equal(opacity, data['alpha'])
        exact, _ = optics.ray_image(geometry.model, *config['focus']['between_focus'], lens, 'violet')
        close(exact, data['between_focus__violet'])

    summary = load_json(folder / 'summary.json')
    check_summary(scores, ('plane', 'noise', 'focus', 'region', 'method'),
                  ('mae_pct', 'far_texture_ratio', 'ref_far_texture_ratio'), summary['renderer'])
    cover_metrics = ('edge_mae_pct', 'mixed_mae_pct', 'miss_rate', 'false_rate', 'mean_coverage')
    check_summary(coverage, ('plane', 'noise', 'method'), cover_metrics, summary['coverage'])
    check_summary(coverage, ('plane', 'noise', 'width_px', 'contrast', 'method'), cover_metrics,
                  summary['by_width_and_contrast'])
    check_summary(exposure, ('plane', 'noise', 'focus', 'region'),
                  ('mean_actual', 'mean_predicted', 'mae_pct', 'exposed_recall', 'exposed_precision'), summary['exposure'])
    n_preview, n_masks = check_previews(folder, config, score_index, cover_index)
    dense = load_json(folder / 'dense.json')
    assert dense['aperture_points'] == 1313 and dense['supersample'] == 8 and len(dense['rows']) == 12
    assert all(row['pixels'] > 0 for row in dense['rows'])

    old = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    old_state = load_json(old / 'QA.json')
    assert old_state['status'] == 'passed' and old_state['sample_count'] == 654
    for file, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert next(iter(hashes([old / file]).values())) == old_state[key]
    return dict(status='passed', run=folder.name, layouts=len(layouts), audited_score_rows=len(scores),
                aggregate_rows=sum(map(len, summary.values())), audited_coverage_rows=len(coverage),
                audited_exposure_rows=len(exposure), audited_hidden_rows=len(paired), audited_control_rows=len(controls),
                independently_recalculated_preview_rgb_rows=n_preview, independently_recalculated_preview_detection_rates=n_masks,
                independent_pupil_check=check_rays(folder, config), matched_planar_and_rod_max_rgb_difference=flat_rgb_gap,
                visible_pair_inputs_and_exposure_closure_pass=True, dense_aperture_points=dense['aperture_points'],
                original_654_receipts_verified=True, receipts=hashes([folder / 'run.json', RECEIPT, HERE / 'verify.py']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f'layers-{args.attempt:03}'
    record = audit(folder)
    save_json(OUT / 'DELIVERY_QA.json', record)
    print(record)


if __name__ == '__main__':
    main()
