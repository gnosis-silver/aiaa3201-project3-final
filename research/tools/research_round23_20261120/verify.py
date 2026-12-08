"""Audit side-view receipts, saved arrays, ray integration, and grouped scores."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from statistics import mean, median

import numpy as np

from run import (HERE, OUT, PRIOR_RUN, R21, ROOT, TARGET, compare_prior, fold_receipts, hashes,
                 key_for, load_json, save_json)
from research_round22_20261120.estimate import Layers
from research_round22_20261120.scenes import ReplayedScene, Scene, optics
from research_round23_20261120.aperture import reference_and_visibility
from research_round23_20261120.side_view import far_confidence, fuse


def table(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def indexed(rows, fields):
    values = {tuple(row[k] for k in fields): row for row in rows}
    assert len(values) == len(rows), fields
    return values


def close(a, b, atol=2.e-6):
    np.testing.assert_allclose(a, b, rtol=0., atol=atol)


def number(value):
    return float(value) if value else None


def pct_error(a, b, selected):
    return float(100. * np.abs(a[selected].astype(np.float64) - b[selected]).sum() / (3 * selected.sum()))


def verify_summary(rows, summary, keys, metrics, gains=False):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    assert indexed(summary, keys) and len(summary) == len(groups)
    for group in summary:
        members = groups[tuple(str(group[k]) for k in keys)]
        assert group['cases'] == len(members)
        for metric in metrics:
            values = [float(r[metric]) for r in members if r[metric] != '']
            assert len(values) == group[f'{metric}_cases']
            if values:
                close(mean(values), group[metric], 1.e-12)
            else:
                assert group[metric] is None
        if gains:
            assert group['improved'] == sum(float(r['gain_pct']) > 1.e-7 for r in members if r['gain_pct'])


def explicit_renders(grid, layers, backs, pupil, scales):
    """Check sparse transport by directly averaging every pixel sub-sample."""
    sf, sb = scales
    total = np.zeros((len(backs), *grid.high_shape, 3), dtype=np.float64)
    for u, v in pupil:
        f = grid.index(sf*u, sf*v)
        b = grid.index(sb*u, sb*v)
        a = layers.coverage[f][..., None]
        total += a * layers.front[f] + (1. - a) * backs[:, *b]
    return [grid.average(image)/len(pupil) for image in total]


def check_previews(folder, config, score, view):
    pupil = np.asarray(config['pupil'])
    methods = ('center', 'side', 'withheld', 'registered', 'offset_+1')
    recomputed, transport_checks, max_rgb_error = 0, 0, 0.
    for case in config['preview_cases']:
        with np.load(folder / f'{case}.npz', allow_pickle=False) as data:
            with np.load(PRIOR_RUN / f'{case}.npz', allow_pickle=False) as old:
                np.testing.assert_array_equal(data['rgb'], old['rgb'])
                np.testing.assert_array_equal(data['alpha'], old['alpha'])
                for noise in config['modes']:
                    np.testing.assert_array_equal(data[f'{noise}__depth'], old[f'{noise}__depth'])
                    np.testing.assert_array_equal(data[f'{noise}__labels'], old['labels'])
                    np.testing.assert_array_equal(data[f'{noise}__coverage'], old[f'{noise}__rgbd_marked__alpha'])
                    for focus in config['focus']:
                        close(data[key_for(noise, focus, 'center', 0.)], old[f'{noise}__{focus}__rgbd_marked'])
            for noise, focus in product(config['modes'], config['focus']):
                layers = Layers(*(data[f'{noise}__{k}'] for k in ('coverage', 'front', 'back')))
                reference = data[f'ref__{focus}']
                base = data[key_for(noise, focus, 'center', 0.)]
                prefix = f'{noise}__{focus}__'
                for field in [n for n in data.files if n.startswith(prefix)]:
                    _, _, method, ss = field.split('__')
                    output = data[field]
                    rgb_delta = np.abs(output - reference).mean(axis=2) - np.abs(base - reference).mean(axis=2)
                    for region in ('mixed', 'background_edge', 'edge_band', 'far', 'valid'):
                        mask = data[f'mask__{region}']
                        row = score[case, noise, focus, region, method, str(float(ss))]
                        assert int(row['n']) == mask.sum()
                        if mask.any():
                            value = pct_error(output, reference, mask)
                            close(float(row['mae_pct']), value, 3.e-6)
                            close(float(row['gain_pct']), pct_error(base, reference, mask) - value, 3.e-6)
                            close(float(row['new_large_error']), (rgb_delta[mask] >= .01).mean(), 1.e-12)
                            recomputed += 1
                        else:
                            assert row['mae_pct'] == row['gain_pct'] == row['new_large_error'] == ''
                if case != config['preview_cases'][0]:
                    continue
                selected, = (s for s in config['layouts'] if s['case'] == case)
                window = (31, 15, 59, 34)
                l, t, r, b = window
                subscene = Scene(selected, config['nominal_subsample'], window)
                backs = np.stack([data[key_for(noise, 'background', name, 0. if name == 'center' else TARGET)] for name in methods])
                for name, observed in zip(methods, explicit_renders(subscene.grid, layers, backs, pupil, config['focus'][focus])):
                    saved = data[key_for(noise, focus, name, 0. if name == 'center' else TARGET)][t:b, l:r]
                    max_rgb_error = max(max_rgb_error, float(np.max(np.abs(saved - observed))))
                    transport_checks += 1
            for focus, d in product(config['focus'], config['disparities']):
                n = data[f'exposure__{focus}']
                g = data[f'geometry__{focus}__{d:g}']
                u = data[f'sampled__{focus}__{d:g}']
                assert np.all(u <= g) and np.all(g <= n)
                if d == 0.:
                    assert not g.any()
                for region in ('mixed', 'background_edge', 'edge_band', 'far', 'valid'):
                    mask = data[f'mask__{region}']
                    if not mask.any():
                        continue
                    row = view[case, str(d), focus, region]
                    total = n[mask].sum()
                    close(float(row['needed_mean']), float(n[mask].mean()), 1.e-12)
                    if total:
                        close(float(row['geometric_fraction']), g[mask].sum()/total, 1.e-12)
                        close(float(row['sampled_fraction']), u[mask].sum()/total, 1.e-12)
                    else:
                        assert row['geometric_fraction'] == row['sampled_fraction'] == ''
    assert max_rgb_error < 3.e-6
    return recomputed, transport_checks, max_rgb_error


def check_pair(folder, config, pairs):
    pupil = np.asarray(config['pupil'])
    scene = ReplayedScene(config['hidden_layouts'][1])
    disparity = config['target_disparity']
    with np.load(folder / 'pair-1.45.npz', allow_pickle=False) as data:
        for focus in config['focus']:
            for name in ('green', 'violet'):
                original, _ = optics.ray_image(scene.model, *config['focus'][focus], pupil, name)
                close(original, data[f'{focus}__{name}'])
        for noise in config['modes']:
            np.testing.assert_array_equal(data[f'{noise}__side__0__green'], data[f'{noise}__side__0__violet'])
            assert np.any(data[f'{noise}__side__{disparity:g}__green'] != data[f'{noise}__side__{disparity:g}__violet'])
            for focus, method, region in product(config['focus'], ('side', 'withheld'), ('mixed', 'background_edge', 'edge_band')):
                ra, rb = (data[f'{focus}__{name}'] for name in ('green', 'violet'))
                values = [data[f'{key_for(noise, focus, method, disparity)}__{name}'] for name in ('green', 'violet')]
                if method == 'withheld':
                    np.testing.assert_array_equal(*values)
                mask = data[f'mask__{region}']
                row = pairs[scene.spec['case'], noise, focus, method, str(disparity), region]
                close(pct_error(ra, rb, mask)/2., float(row['old_bound_pct']), 3.e-6)
                close(mean((pct_error(values[0], ra, mask), pct_error(values[1], rb, mask))), float(row['pair_mae_pct']), 3.e-6)


def check_reprojection(folder, config):
    case = config['preview_cases'][0]
    d = config['target_disparity']
    with np.load(folder / f'{case}.npz', allow_pickle=False) as data:
        noise = 'stress'
        layers = Layers(*(data[f'{noise}__{key}'] for key in ('coverage', 'front', 'back')))
        conf = far_confidence(data[f'{noise}__side_depth'])
        simulated = fuse(data[f'{noise}__input__side'], conf, layers, d)
        np.testing.assert_array_equal(simulated.back, data[key_for(noise, 'background', 'side', d)])
        row, col = np.unravel_index(np.argmax(simulated.weight), simulated.weight.shape)
        assert col >= d
        gate = np.clip((layers.coverage[row, col] - .12) / .38, 0., 1.)
        expected = gate * conf[row, col-int(d)] * data[f'{noise}__input__side'][row, col-int(d)]
        expected += (1. - gate * conf[row, col-int(d)]) * layers.back[row, col]
        close(expected, simulated.back[row, col])


def check_visibility_rays(data, scene, sample, config):
    grid = scene.grid
    x, y = grid.x[None, :], grid.y[:, None]
    l, t, r, b = grid.window
    pupil = np.asarray(config['pupil'])
    sf, sb = config['focus']['between_focus']
    full = Scene(sample, config['nominal_subsample'])
    outputs = 0
    for disparity in (.75, 3.):
        source = full.distance(full.x + 2*disparity, full.y) >= full.half
        pure = full.grid.average(source) == 1.
        visible = np.zeros_like(x + y, dtype=np.int32)
        supported = np.zeros_like(visible)
        for u, v in pupil:
            xb, yb = x + sb*u, y + sb*v
            behind = scene.distance(x + sf*u, y + sf*v) >= scene.half
            center_hides = scene.distance(xb, yb) < scene.half
            side_sees = scene.distance(xb + disparity, yb) >= scene.half
            recovered = behind & center_hides & side_sees
            visible += recovered
            row = np.floor(yb+.5).astype(int)
            source_x = np.floor(xb+.5) - disparity
            col_l, col_r = np.floor(source_x).astype(int), np.ceil(source_x).astype(int)
            supported += recovered & (pure[row, col_l] | pure[row, col_r])
        expected = data[f'geometry__between_focus__{disparity:g}'][t:b, l:r]
        close(grid.average(visible) / len(pupil), expected, 1.e-12)
        expected = data[f'sampled__between_focus__{disparity:g}'][t:b, l:r]
        close(grid.average(supported) / len(pupil), expected, 1.e-12)
        outputs += 2
    return outputs


def audit_subpixel(path):
    check = load_json(path)
    assert check['status'] == 'completed' and check['disparities'] == [2.37, 3.63]
    fold_receipts(check, ('input_sha256', 'output_sha256'))
    rows = table(path.with_suffix('.csv'))
    assert len(rows) == check['rows'] == 2880
    indexed(rows, ('case', 'disparity_px', 'response', 'focus', 'method', 'region'))
    for group in check['summary']:
        cases = [row for row in rows if row['response'] == group['response']]
        selected = indexed([r for r in cases if r['method'] == 'registered' and r['focus'] == 'near_focus'
                            and r['region'] == 'mixed'], ('case', 'disparity_px'))
        residuals = [abs(float(row['residual_px'])) for row in selected.values()]
        assert len(residuals) == 72 and group['fits'] == 72
        assert all(r['fitted'] == 'True' and int(r['support_pixels']) >= 40 for r in selected.values())
        close(median(residuals), group['median_abs_residual_px'], 1.e-12)
        close(max(residuals), group['max_abs_residual_px'], 1.e-12)
        for focus, region in product(('near_focus', 'between_focus'), ('mixed', 'background_edge')):
            for method, value in group[f'{focus}__{region}'].items():
                errors = [float(r['mae_pct']) for r in cases if (r['focus'], r['region'], r['method']) == (focus, region, method)]
                assert len(errors) == 72
                close(mean(errors), value, 1.e-12)
    return len(rows)


def audit(folder):
    state = load_json(folder / 'run.json')
    assert state['status'] == 'completed'
    fold_receipts(state, ('source_sha256', 'input_sha256', 'output_sha256'))
    snapshot = [folder / 'source_snapshot' / key for key in state['source_sha256']]
    assert list(hashes(snapshot).values()) == list(state['source_sha256'].values())
    config = load_json(folder / 'roster.json')
    summary = load_json(folder / 'summary.json')
    scores, visibility, updates, pairs, poses = (table(folder / f'{n}.csv') for n in ('scores', 'visibility', 'updates', 'pairs', 'registration'))
    score = indexed(scores, ('case', 'noise', 'focus', 'region', 'method', 'disparity_px'))
    view = indexed(visibility, ('case', 'disparity_px', 'focus', 'region'))
    pair = indexed(pairs, ('case', 'noise', 'focus', 'method', 'disparity_px', 'region'))
    indexed(poses, ('case', 'noise'))
    indexed(updates, ('case', 'noise', 'method', 'disparity_px'))
    layouts = len(config['layouts'])
    assert layouts == 48 and sum(s['plane'] for s in config['layouts']) == 12
    methods = 1 + 3 * len(config['disparities']) + 3 + len(config['offset_errors'])
    assert len(score) == layouts * 2 * 3 * 5 * methods
    assert len(view) == (layouts * 5 - 12) * 3 * len(config['disparities'])
    assert len(pair) == 3 * 2 * 3 * 3 * (2 + 3 * len(config['disparities']))
    assert len(poses) == 2 * layouts and len(updates) == 2 * layouts * methods
    score_keys = ('plane', 'noise', 'focus', 'region', 'method', 'disparity_px')
    metrics = ('mae_pct', 'gain_pct', 'new_large_error')
    verify_summary(scores, summary['scores'], score_keys, metrics, True)
    verify_summary(scores, summary['by_width'], (*score_keys, 'width_px'), metrics, True)
    verify_summary(scores, summary['by_texture'], (*score_keys, 'texture'), metrics, True)
    verify_summary(visibility, summary['visibility'], ('plane', 'disparity_px', 'focus', 'region'),
                   ('needed_mean', 'geometric_fraction', 'sampled_fraction'))
    verify_summary(updates, summary['updates'], ('plane', 'noise', 'method', 'disparity_px'),
                   ('mean_weight', 'hidden_color_change_pct', 'visible_mean_weight', 'visible_color_write', 'visible_new_error'))
    for row in pairs:
        bound, error, observed = (float(row[k]) for k in ('old_bound_pct', 'pair_mae_pct', 'prediction_gap_pct'))
        if row['method'] in ('center', 'withheld', 'resample_same') or float(row['disparity_px']) == 0.:
            assert observed == 0. and error + 2.e-6 >= bound
        assert error + .5 * observed + 2.e-6 >= bound
    for row in visibility:
        if row['geometric_fraction']:
            assert 0 <= float(row['sampled_fraction']) <= float(row['geometric_fraction']) <= 1 + 1.e-12
    n_scores, n_rays, max_ray_error = check_previews(folder, config, score, view)
    check_pair(folder, config, pair)
    check_reprojection(folder, config)
    case = config['preview_cases'][0]
    sample, = (s for s in config['layouts'] if s['case'] == case)
    crop = (31, 15, 59, 34)
    l, t, r, b = crop
    scene = Scene(sample, config['nominal_subsample'], crop)
    pupil = np.asarray(config['pupil'])
    ref, exposure, _ = reference_and_visibility(scene, pupil, config['focus']['between_focus'], {})
    with np.load(folder / f'{case}.npz', allow_pickle=False) as data:
        close(ref, data['ref__between_focus'][t:b, l:r])
        np.testing.assert_array_equal(exposure, data['exposure__between_focus'][t:b, l:r])
        n_visibility = check_visibility_rays(data, scene, sample, config)
    typed_scores = [{**row, 'mae_pct': number(row['mae_pct'])} for row in scores]
    typed_pairs = [{**row, 'pair_mae_pct': float(row['pair_mae_pct'])} for row in pairs]
    assert compare_prior(typed_scores, typed_pairs) == summary['prior_check']
    first_qa = load_json(R21 / 'DELIVERY_QA.json')
    assert first_qa['status'] == 'passed' and first_qa['original_654_receipts_verified']
    return dict(status='passed', run=folder.name, layouts=layouts, score_rows=len(scores), visibility_rows=len(visibility),
                update_rows=len(updates), pair_rows=len(pairs), registration_rows=len(poses),
                independently_recalculated_scores=n_scores, explicit_pupil_render_checks=n_rays,
                explicit_visibility_checks=n_visibility, max_render_difference=max_ray_error, reproduced_round22=summary['prior_check'],
                equal_pair_after_withholding_color=True, receipts=hashes([folder / 'run.json', HERE / 'verify.py']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    record = audit(OUT / f'side-view-{args.attempt:03}')
    subpixel = OUT / f'subpixel-{args.attempt:03}.json'
    if subpixel.exists():
        record['subpixel_rows'] = audit_subpixel(subpixel)
        record['receipts'].update(hashes([subpixel]))
    save_json(OUT / f'verification-{args.attempt:03}.json', record)
    print(record)


if __name__ == '__main__':
    main()
