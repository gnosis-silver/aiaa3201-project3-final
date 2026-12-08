"""Check the pose math and independently replay the reported scale estimates."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from records import FORMAL, OUT, R28, PROJECT, checked, csv_rows, digest, dump, load, stage_folder

STAGES = ('geometry', 'geometry-depth', 'capture', 'capture-depth', 'score', 'gate-check')
GATES = (2., 4., 8., 16.)
METHODS = ('raw', 'pred_alignment', 'triangulated', 'oracle_same', 'oracle_all')


def key_rows(rows, order):
    result = {tuple(row[key] for key in order): row for row in rows}
    assert len(rows) == len(result)
    return result


def bounds(uv, rgb):
    return ((uv >= 0.) & (uv < np.array(rgb.shape[1::-1]) - 1)).all(axis=1)


def extract(image, uv):
    result = map_coordinates(image.astype(float), uv[:, ::-1].T, order=1, prefilter=False,
                             mode='constant', cval=np.nan)
    assert np.isfinite(result).all()
    return result


def homog_rays(pixels, intrinsic):
    x, y = pixels.T
    return np.column_stack(((x-intrinsic[0, 2])/intrinsic[0, 0],
                            (y-intrinsic[1, 2])/intrinsic[1, 1], np.ones(len(x))))


def projected(points, k):
    uv = points[:, :2] / points[:, 2, None]
    return uv * [k[0, 0], k[1, 1]] + k[:2, 2]


def low_level(uv0, uv1, k, rot, location):
    wanted = len(uv0)
    if np.linalg.norm(location) < 1.e-9:
        return (np.array([np.full(wanted, np.nan)] * 2), np.zeros(wanted), np.full(wanted, np.inf))
    # Cross-product form of the closest points on two directed lines.
    a = homog_rays(uv0, k)
    b = homog_rays(uv1, k) @ rot.T
    a /= np.linalg.norm(a, axis=1)[:, None]
    b /= np.linalg.norm(b, axis=1)[:, None]
    span = np.cross(a, b)
    magnitude = np.square(span).sum(axis=1)
    safe = np.maximum(magnitude, 1.e-12)
    first_step = np.einsum('ij,ij->i', np.cross(location, b), span)/safe
    second_step = np.einsum('ij,ij->i', np.cross(location, a), span)/safe
    midpoint = (a * first_step[:, None] + location + b * second_step[:, None]) / 2.
    transformed = (midpoint - location) @ rot
    visible = ((magnitude > 1.e-12) & (first_step > 0.) & (second_step > 0.) &
               (midpoint[:, 2] > 0.) & (transformed[:, 2] > 0.))
    px = np.full(wanted, np.inf)
    for i, (view, directions) in enumerate(((midpoint, uv0), (transformed, uv1))):
        difference = np.linalg.norm(projected(view[visible], k) - directions[visible], axis=1)
        px[visible] = difference if i == 0 else np.maximum(px[visible], difference)
    outward = np.cross(a, np.cross(a, location))
    length = np.linalg.norm(outward, axis=1)
    sine = np.einsum('ij,ij->i', outward/np.maximum(length[:, None], 1.e-12), b)
    cosine = np.einsum('ij,ij->i', a, b)
    angle = np.arctan2(sine, cosine)
    angle[length < 1.e-9] = 0.
    view_z = np.where(visible, np.stack((midpoint[:, 2], transformed[:, 2])), np.nan)
    return view_z, angle * np.sqrt(k[0, 0] * k[1, 1]), px


def close(value, observed, atol=1.e-6):
    if value is None:
        assert observed == ''
    elif isinstance(value, (bool, np.bool_)):
        assert str(bool(value)) == observed
    else:
        np.testing.assert_allclose(value, float(observed), rtol=0., atol=atol)


def robust_factor(model, z):
    return np.exp(np.median(np.log(z/model), axis=1))


def errors(first, second, ref, xy, k, rot, center):
    result = {}
    absolute = np.abs(np.stack((first, second)) - ref)
    relative = absolute / ref
    for i in (0, 1):
        result[f'absrel{i}'] = 100. * relative[i].mean()
        result[f'medianrel{i}'] = 100. * np.median(relative[i])
        result[f'mae{i}_cm'] = 100. * absolute[i].mean()
        result[f'over10_{i}'] = 100. * np.mean(relative[i] > .1)
    a = homog_rays(xy[0], k) * first[:, None]
    b = (homog_rays(xy[1], k) * second[:, None]) @ rot.T + center
    distance = np.linalg.norm(homog_rays(xy[0], k) * ref[0, :, None], axis=1)
    result['cross_pct'] = 100. * np.median(np.linalg.norm(b-a, axis=1)/distance)
    return result


def audit_group(records, pixels, predictions, ref, select, fit, supported, k, rot, center, expected=None):
    first, second = pixels[:2]
    a = (first[fit], second[fit])
    view_z, disp, pixel_error = low_level(*a, k, rot, center)
    if expected is not None:
        if np.linalg.norm(center) == 0.:
            assert np.isnan(view_z).all()
        else:
            np.testing.assert_allclose(view_z, expected, atol=1.e-7, rtol=0.)
    original = np.stack([extract(im, uv) for im, uv in zip(predictions, a, strict=True)])
    reference_available = supported[fit]
    fit_ref = ref[:, fit]
    xy = (first[select], pixels[2][select]) if len(pixels) == 3 else (first[select], second[select])
    sample = np.stack([extract(im, uv) for im, uv in zip(predictions, xy, strict=True)])
    z0cam = homog_rays(a[0], k) * original[0, :, None]
    nominal_second = ((z0cam - center) @ rot)[:, 2]
    valid = nominal_second > 0.
    align = (1., robust_factor(original[1:2, valid], nominal_second[None, valid])[0]) if valid.sum() >= 8 else None
    all_ref = robust_factor(original[:, reference_available], fit_ref[:, reference_available]) if reference_available.sum() >= 8 else None
    for gate in GATES:
        used = (disp >= gate) & (pixel_error <= 1.5)
        scored_anchors = used & reference_available
        triangle = robust_factor(original[:, used], view_z[:, used]) if used.sum() >= 8 else None
        oracle = robust_factor(original[:, scored_anchors], fit_ref[:, scored_anchors]) if scored_anchors.sum() >= 8 else None
        geometry = (100. * np.median(np.abs(view_z[0, scored_anchors] / fit_ref[0, scored_anchors] - 1.))
                    if scored_anchors.any() else None)
        estimators = ((1., 1.), align, triangle, oracle, all_ref)
        for name, factor in zip(METHODS, estimators, strict=True):
            row = records[str(gate), name]
            close(int(used.sum()), row['anchors'])
            close(int(scored_anchors.sum()), row['scored_anchors'])
            close(len(a[0]), row['anchor_pool'])
            close(int(select.sum()), row['test_points'])
            close(np.linalg.norm(center) < 1.e-9, row['pose_degenerate'])
            close(geometry, row['anchor_error_pct'])
            close(factor[0] if factor is not None else None, row['scale0'])
            close(factor[1] if factor is not None else None, row['scale1'])
            graded = factor is not None and select.sum() >= 8
            close(graded, row['scoreable'])
            if graded:
                p = sample * np.asarray(factor)[:, None]
                values = errors(*p, ref[:, select], xy, k, rot, center)
                for key, value in values.items():
                    close(value, row[key])
    return len(records)


def geometry_audit(folders):
    source = folders['geometry']
    predicted = folders['geometry-depth']
    ledger = key_rows(csv_rows(folders['score']/'synthetic.csv'), ('case', 'view', 'noise_px', 'repeat', 'gate_px', 'method'))
    consumed, fitting, test = 0, 0, 0
    sampled = set()
    for meta in load(source/'roster.json'):
        name = meta['case']
        with np.load(source/f'{name}.npz', allow_pickle=False) as data:
            z, uv, world, fit = (data[k] for k in ('z', 'uv', 'xyz', 'anchor'))
            assert len(np.unique(data['ids'])) == len(world)
            fitting += int(fit.sum())
            test += int((~fit).sum())
            assert fit.shape == (len(world),) and z.shape == uv.shape[:-1]
            k, centers, rotations = (data[k] for k in ('k', 'center', 'rotation'))
            assert np.array_equal(rotations[1:], np.repeat(rotations[1:2], len(rotations)-1, axis=0))
            arrays = np.load(predicted/f'{name}.npy', allow_pickle=False)
            with np.load(R28/'render-depth-001'/f'{name}.npz', allow_pickle=False) as earlier:
                np.testing.assert_array_equal(arrays[:2], earlier['auto_z'][data['round28_views']])
            samples = np.random.default_rng(32012900 + int(name.split('-')[-1])).normal(size=(12, len(fit), 2))
            for view in meta['views']:
                j = view['view']
                camera = (world-centers[j]) @ rotations[j]
                np.testing.assert_allclose(camera[:, 2], z[j], atol=1.e-12)
                np.testing.assert_allclose(projected(camera, k), uv[j], atol=1.e-10)
                for sigma, reps in ((0., (0,)), (.5, (0, 5, 11)), (1., (0, 5, 11))):
                    for repeat in reps:
                        prefix = name, str(j), str(sigma), str(repeat)
                        local = {(str(gate), method): ledger[prefix+(str(gate), method)]
                                 for gate in GATES for method in METHODS}
                        assert prefix not in sampled
                        sampled.add(prefix)
                        changed = uv[j] + samples[repeat] * sigma
                        consumed += audit_group(local, (uv[0], changed, uv[j]), arrays[[0, j]], z[[0, j]],
                                                ~fit, fit, np.ones_like(fit), k, rotations[j], centers[j],
                                                expected=z[[0, j]][:, fit] if sigma == 0. else None)
    assert len(ledger) == 66000 and consumed == 18480
    return dict(synthetic_score_rows=len(ledger), synthetic_rows_recomputed=consumed,
                synthetic_disjoint_fit_points=fitting, synthetic_disjoint_test_points=test)


def real_audit(folders):
    source, predicted, score = [folders[name] for name in ('capture', 'capture-depth', 'score')]
    rows = csv_rows(score/'capture.csv')
    index = key_rows(rows, ('clip', 'endpoint', 'gate_px', 'method'))
    total = 0
    for meta in load(source/'roster.json'):
        clip, j = meta['clip'], meta['view']
        maps = np.load(predicted/f'{clip}.npy', allow_pickle=False)
        with np.load(source/f'{clip}.npz', allow_pickle=False) as data:
            xy = data['xy']
            assert (xy[0] >= 0.).all()
            assignment = (np.floor(xy[0]/24.).astype(int).sum(axis=1) % 2) == 0
            np.testing.assert_array_equal(assignment, data['anchor'])
            if meta['kind'] == 'rotation':
                with np.load(R28/'capture-depth-001'/f'{clip}.npz', allow_pickle=False) as earlier:
                    np.testing.assert_array_equal(maps, earlier['auto_z'])
            fit = assignment & ((xy[0] >= 3.) & (xy[0] < [332., 220.])).all(axis=1)
            fit &= ((xy[j] >= 3.) & (xy[j] < [332., 220.])).all(axis=1)
            valid = data[f'full_support_{j}']
            test = valid & ~assignment
            assert not np.any(test & fit)
            for i in (0, j):
                assert bounds(xy[i, fit | test], data['rgb'][i]).all()
            essential = {(str(g), m): index[clip, str(meta['endpoint']), str(g), m]
                         for g in GATES for m in METHODS}
            reference = np.stack([data[f'z{i}_{j}'] for i in (0, 1)])
            total += audit_group(essential, xy[[0, j]], maps[[0, j]], reference, test, fit, valid,
                                 data['intrinsics'][0], data['rotations'][j], data['centers'][j])
    assert total == len(rows) == 840
    return dict(photo_rows_recomputed=total)


def summary_audit(folders):
    report = load(folders['score']/'summary.json')
    real = csv_rows(folders['score']/'capture.csv')
    controls = csv_rows(folders['gate-check']/'selection.csv')
    tables = defaultdict(dict)
    for row in real:
        tables[row['clip'], row['endpoint'], float(row['gate_px'])][row['method']] = row
    for summary in report['real']:
        gate, name = (summary[k] for k in ('gate_px', 'group'))
        chosen = [tab for (_, _, g), tab in tables.items() if g == gate and tab['triangulated']['scoreable'] == 'True'
                  and (name == 'all' or tab['raw']['kind'] == name)]
        assert summary['pairs'] == len(chosen)
        for method, summary_values in summary['measurements'].items():
            valid = [item[method] for item in chosen if item[method]['scoreable'] == 'True']
            assert summary_values['n'] == len(valid)
            for field in ('absrel0', 'absrel1', 'cross_pct'):
                expected = np.median([float(i[field]) for i in valid]) if valid else None
                assert expected == summary_values[field]
    old = key_rows([r for r in csv_rows(folders['score']/'synthetic.csv') if r['noise_px'] == '1.0'
                    and r['gate_px'] == '4.0' and r['method'] == 'triangulated'],
                   ('case', 'view', 'repeat'))
    count = 0
    for row in controls:
        if row['method'] != 'observed4':
            continue
        prior = old[row['case'], row['view'], row['repeat']]
        assert row['n'] == prior['anchors']
        if row['eligible'] == 'True':
            close(float(row['holdout_absrel0']), prior['absrel0'])
        count += 1
    assert count == 1440 and len(controls) == 4320
    return dict(photo_summary_groups=len(report['real']), observed_threshold_replayed=count, gate_control_rows=len(controls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in STAGES:
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    folders = {name: stage_folder(name, getattr(args, name.replace('-', '_')+'_attempt')) for name in STAGES}
    destination = OUT/f'DELIVERY_QA-{args.attempt:03}.json'
    assert not destination.exists()
    stamps = {name: checked(directory) for name, directory in folders.items()}
    for name in ('geometry', 'capture'):
        assert stamps[name]['end'] <= stamps[name+'-depth']['start']
        assert stamps[name+'-depth']['end'] <= stamps['score']['start']
    old = load(FORMAL/'QA.json')
    assert old['sample_count'] == 654 and old['status'] == 'passed'
    for name, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL/name) == old[key]
    counts = dict(**geometry_audit(folders), **real_audit(folders), **summary_audit(folders))
    links = [Path(__file__), FORMAL/'QA.json', *(p/'run.json' for p in folders.values())]
    dump(destination, dict(status='passed', **counts, official_test_receipts_checked=True,
                           sha256={p.relative_to(PROJECT).as_posix(): digest(p) for p in links}))
    print(counts, flush=True)


if __name__ == '__main__':
    main()
