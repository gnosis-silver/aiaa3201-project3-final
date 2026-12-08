"""Independently replay the scores, whole-plane exclusions, and weak-baseline controls."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
from scipy.ndimage import label as components

from workspace import CAPTURE, CAPTURE_DEPTH, FORMAL, GEOMETRY, GEOMETRY_DEPTH, PREVIOUS, PROJECT
from workspace import OUT, checked, csv_rows, digest, dump, hashes, load, parent_inputs, stage_folder
from research_round29_20261120.evaluate import REPEATS, noise_vectors
from research_round29_20261120.verify import close, extract, homog_rays, low_level, projected, robust_factor
from summarize import METHODS, group


STAGES = ('split', 'score', 'weak', 'same-surface')


def absrel(estimate, truth):
    return 100. * np.mean(np.abs(estimate - truth) / truth, axis=1)


def check_metrics(row, method, estimate, truth):
    for i, value in enumerate(absrel(estimate, truth)):
        close(value, row[f'{method}_absrel{i}'])


def audit_group(rows, allowed, uv, maps, test_uv, test_z, k, rotation, center):
    pool = np.flatnonzero(allowed)
    depths, disp, residual = low_level(*uv[:, pool], k, rotation, center)
    good = (disp >= 4.) & (residual <= 1.5)
    ids = pool[good]
    depth = depths[:, good]
    originals = np.stack([extract(image, coords) for image, coords in zip(maps, uv[:, ids], strict=True)])
    sample = np.stack([extract(image, coords) for image, coords in zip(maps, test_uv, strict=True)])
    assigned = {i: pos for pos, i in enumerate(ids)}
    ranked = np.sort(depth[0])
    third = len(ids) // 3
    for row in rows:
        assert int(row['fit_candidates']) == len(pool) and int(row['good_indices']) == len(ids)
        assert int(row['test_points']) == test_z.shape[1] >= 24
        close(np.median(test_z[0]), row['reference_m'])
        check_metrics(row, 'raw', sample, test_z)
        check_metrics(row, 'all_scale', sample * robust_factor(originals, depth)[:, None], test_z)
        count = int(row['anchor_count'])
        for style in ('compact', 'spread'):
            selected = list(map(int, row[f'{style}_indices'].split()))
            assert len(set(selected)) == count and all(i in assigned for i in selected)
            indexes = [assigned[i] for i in selected]
            observed, estimates = depth[:, indexes], originals[:, indexes]
            assert (np.diff(observed[0]) >= -1.e-7).all()
            a, b = observed[0, :count//2], observed[0, count//2:]
            if style == 'spread':
                assert a.max() <= ranked[third-1] + 1.e-7 and b.min() >= ranked[-third] - 1.e-7
            else:
                assert a.min() >= ranked[third] - 1.e-7 and b.max() <= ranked[-third-1] + 1.e-7
            scale = robust_factor(estimates, observed)
            check_metrics(row, f'{style}_scale', sample * scale[:, None], test_z)
            log_p = np.median(np.log(estimates).reshape(2, 2, -1), axis=2)
            log_z = np.median(np.log(observed).reshape(2, 2, -1), axis=2)
            updated = sample * scale[:, None]
            for i, (x, y) in enumerate(zip(log_p, log_z, strict=True)):
                close(scale[i], row[f'{style}_scale{i}'])
                close(np.exp(x[1] - x[0]), row[f'{style}_pred_ratio{i}'])
                apply = x[1] - x[0] >= np.log(1.08) and y[1] > y[0]
                close(apply, row[f'{style}_curve_used{i}'])
                if apply:
                    position = np.clip((np.log(sample[i]) - x[0]) / (x[1] - x[0]), 0., 1.)
                    offsets = y - x
                    updated[i] = sample[i] * np.exp((1. - position) * offsets[0] + position * offsets[1])
                    assert np.all(np.diff(updated[i, np.argsort(sample[i])]) >= -1.e-10)
            check_metrics(row, f'{style}_curve', updated, test_z)
    return len(rows)


def audit_synthetic(scores):
    rows = csv_rows(scores / 'synthetic_scores.csv')
    n = 0
    for (case,), selected in group(rows, 'case').items():
        maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
        with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as data:
            uv, z, k = data['uv'], data['z'], data['k']
            surface_map, reserved = data['labels'], data['anchor']
            rotation, center = data['rotation'], data['center']
        noise = noise_vectors(case, len(reserved))
        for (end, sigma, repeat, surface), block in group(selected, 'endpoint', 'noise_px', 'repeat', 'surface').items():
            j, trial, plane = int(end), int(repeat), int(surface)
            test = surface_map == plane
            fit = reserved & ~test
            exact = uv[[0, j]]
            observed = np.stack((exact[0], exact[1] + float(sigma) * noise[trial]))
            n += audit_group(block, fit, observed, maps[[0, j]], exact[:, test], z[[0, j]][:, test],
                             k, rotation[j], center[j])
    assert n == len(rows) == 4368
    return n


def locations(coords, shape):
    positions = np.rint(coords).astype(int)
    limit = np.array(shape[::-1]) - 1
    return np.clip(positions, 0, limit)[:, ::-1].T


def audit_captured(split, score):
    roster = load(split / 'roster.json')
    rows = csv_rows(score / 'capture_scores.csv')
    ledger = group(rows, 'case', 'endpoint', 'surface')
    seen, test_total, audit_masks, planes = 0, 0, 0, set()
    for (clip,), cases in group(roster, 'clip').items():
        maps = np.load(CAPTURE_DEPTH / f'{clip}.npy', allow_pickle=False)
        with np.load(CAPTURE / f'{clip}.npz', allow_pickle=False) as data:
            xy, depth, k = data['xy'], data['registered_depth'], data['intrinsics'][0]
            rotations, centers = data['rotations'], data['centers']
        h, w = depth[0].shape
        with np.load(split / f'{clip}.npz', allow_pickle=False) as frozen:
            for case in cases:
                j, surface = case['view'], case['surface']
                tag = f'{surface}_v{j}'
                fit, uv, z = (frozen[f'{tag}_{suffix}'] for suffix in ('fit', 'uv', 'z'))
                masks = [frozen[f'{surface}_guard0'], frozen[f'{tag}_guard1']]
                region = frozen[f'{surface}_region']
                if (clip, surface) not in planes:
                    assert components(region, structure=np.ones((3, 3), bool))[1] == 1
                    assert region.sum() >= 280
                    planes.add((clip, surface))
                coords = xy[[0, j]]
                valid = ((coords >= 3.) & (coords < [w-3., h-3.])).all(axis=(0, 2))
                allowed = valid.copy()
                for mask, pixels in zip(masks, coords, strict=True):
                    y, x = locations(pixels, mask.shape)
                    allowed &= ~mask[y, x]
                np.testing.assert_array_equal(fit, allowed)
                assert int(fit.sum()) == case['fit_candidates']
                pos = uv[0].astype(int)
                assert int(region.sum()) == case['region_px']
                assert np.array_equal(pos, uv[0]) and ((pos % 4) == 0).all() and region[pos[:, 1], pos[:, 0]].all()
                ref = homog_rays(uv[0], k) * z[0, :, None]
                endpoints = (ref - centers[j]) @ rotations[j]
                np.testing.assert_allclose(projected(endpoints, k), uv[1], rtol=0., atol=1.e-9)
                for frame, image in enumerate(depth[[0, j]]):
                    np.testing.assert_allclose(extract(image, uv[frame]), z[frame], rtol=0., atol=1.e-8)
                assert (np.abs(endpoints[:, 2] - z[1]) <= np.maximum(.04, .025 * z[1])).all()
                block = ledger.get((clip, str(case['endpoint']), surface), [])
                assert not block or case['eligible']
                if block:
                    seen += audit_group(block, fit, coords, maps[[0, j]], uv, z, k, rotations[j], centers[j])
                test_total += z.shape[1]
                audit_masks += 1
    assert seen == len(rows) == 222
    return seen, audit_masks, len(planes), test_total


def audit_weak(weak):
    rows = csv_rows(weak / 'trials.csv')
    previous = PREVIOUS / 'gate-check-001'
    parent_inputs([(previous, ('selection.csv',))])
    old = {(r['case'], r['view'], r['repeat']): r for r in csv_rows(previous / 'selection.csv') if r['method'] == 'observed4'}
    replays, conditioned = 0, 0
    for (case,), records in group(rows, 'case').items():
        case_id = int(case.split('-')[-1])
        maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
        with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as layout:
            u, truth, k = layout['uv'], layout['z'][0], layout['k']
            pose, center, fit = layout['rotation'], layout['center'], layout['anchor']
        estimate = extract(maps[0], u[0])
        original = absrel(estimate[None, ~fit], truth[None, ~fit])[0]
        start = u[0, fit]
        a = noise_vectors(case, len(fit))[:, fit]
        b, c = [np.random.default_rng(s + case_id).standard_normal(a.shape) for s in (8729, 9379)]
        assert a.shape[0] == REPEATS
        for (end, repeat), block in group(records, 'view', 'repeat').items():
            j, rep = int(end), int(repeat)
            exact_end = u[j, fit]
            scenarios = [low_level(start, exact_end + noise[rep], k, pose[j], center[j]) for noise in (a, b, c)]
            depth, disparity, err = (np.stack(part) for part in zip(*scenarios, strict=True))
            first = (disparity[0] >= 4.) & (err[0] <= 1.5)
            shared = first & (disparity[1] >= 0.) & (err[1] <= 1.5)
            signal = median(disparity[1, first]) if first.any() else None
            checked_view = signal is not None and signal >= 4. and first.sum() >= 8
            confirmed = first & checked_view & (disparity[2] >= 0.) & (err[2] <= 1.5)
            masks = {'same': (first, 0), 'same_positions': (shared, 0), 'separate': (shared, 1),
                     'confirm_then_estimate': (confirmed, 2)}
            for row in block:
                mask, source = masks[row['method']]
                n = int(mask.sum())
                assert n == int(row['anchors'])
                close(signal, row['confirm_median_px'])
                close(n >= 8, row['accepted'])
                if n >= 8:
                    readout = depth[source, :1, mask].reshape(1, -1)
                    factor = robust_factor(estimate[None, fit][:, mask], readout)[0]
                    bias = 100. * np.median(readout[0] / truth[fit][mask] - 1.)
                    scored = absrel(estimate[None, ~fit]*factor, truth[None, ~fit])[0]
                    close(bias, row['signed_depth_bias_pct'])
                    close(scored, row['absrel0'])
                else:
                    scored = original
                    close(None, row['absrel0'])
                close(scored, row['fallback_absrel0'])
                if row['method'] == 'same' and j > 1:
                    prior = old[case, end, repeat]
                    assert prior['n'] == row['anchors'] and prior['eligible'] == row['accepted']
                    if n >= 8:
                        close(scored, prior['holdout_absrel0'])
                    replays += 1
                conditioned += 1
    assert conditioned == 6336 and replays == len(old) == 1440
    return conditioned, replays


def audit_local(path):
    rows = csv_rows(path / 'paired.csv')
    ledger = {scene['case']: scene for scene in load(GEOMETRY / 'roster.json')}
    for (case,), block in group(rows, 'case').items():
        view = next(r['view'] for r in ledger[case]['views'] if r['motion'] == 'lateral' and r['baseline_m'] == .20)
        maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
        with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as data:
            z, label = data['z'][0], data['labels']
            p, designated = extract(maps[0], data['uv'][0]), data['anchor']
        for row in block:
            plane = label == int(row['surface'])
            test = plane & ~designated
            assert int(row['test_points']) == test.sum()
            close(absrel(p[None, test], z[None, test])[0], row['raw'])
            for name, allowed in (('on_surface', plane), ('outside', ~plane)):
                indices = np.array(list(map(int, row[f'{name}_indices'].split())))
                assert len(set(indices)) == 8 and (allowed & designated)[indices].all()
                factor = robust_factor(p[None, indices], z[None, indices])[0]
                close(absrel(p[None, test] * factor, z[None, test])[0], row[name])
        assert view > 1
    result = load(path / 'summary.json')
    assert result['surfaces'] == len(rows) == 42
    assert result['local_wins'] == sum(float(r['on_surface']) < float(r['outside']) for r in rows)
    return len(rows)


def audit_headlines(score):
    summary = load(score / 'summary.json')
    specs = [(8, [row for row in csv_rows(score/'synthetic_scores.csv') if (
        row['anchor_count'], row['motion'], row['baseline_m'], row['noise_px']) == ('8', 'lateral', '0.2', '0.0')], False),
             (8, [r for r in csv_rows(score/'capture_scores.csv') if r['anchor_count'] == '8'], True)]
    checks = 0
    for count, rows, capture in specs:
        headline = (next(r for r in summary['capture'] if r['anchor_count'] == count) if capture else
                    next(r for r in summary['synthetic'] if (r['anchor_count'], r['motion'], r['baseline_m'], r['noise_px'])
                         == (count, 'lateral', .20, 0.)))
        for method in METHODS:
            for frame in (0, 1):
                field = f'{method}_absrel{frame}'
                if capture:
                    all_records = defaultdict(list)
                    for (record, clip), members in group(rows, 'sequence', 'case').items():
                        endpoint_values = [fmean(float(r[field]) for r in trial) for trial in group(members, 'endpoint').values()]
                        all_records[record].append(median(endpoint_values))
                    score_value = median(median(interval) for interval in all_records.values())
                else:
                    score_value = median(fmean(float(r[field]) for r in members) for members in group(rows, 'case').values())
                np.testing.assert_allclose(score_value, headline['errors']['all'][field], rtol=0., atol=1.e-10)
                checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in STAGES:
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    folders = {name: stage_folder(name, getattr(args, name.replace('-', '_') + '_attempt')) for name in STAGES}
    destination = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not destination.exists()
    for folder in folders.values():
        checked(folder)
    official = load(FORMAL/'QA.json')
    assert official['status'] == 'passed' and official['sample_count'] == 654
    for file, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL/file) == official[key]
    synthetic = audit_synthetic(folders['score'])
    capture, masks, planes, ref = audit_captured(folders['split'], folders['score'])
    weak, replays = audit_weak(folders['weak'])
    local = audit_local(folders['same-surface'])
    headlines = audit_headlines(folders['score'])
    files = [Path(__file__), FORMAL/'QA.json', *(folder/'run.json' for folder in folders.values())]
    record = dict(status='passed', synthetic_rows_recomputed=synthetic, capture_rows_recomputed=capture,
                  capture_exclusions_checked=masks, distinct_frozen_planes_checked=planes,
                  shared_reference_locations_checked=ref, weak_controls_recomputed=weak,
                  prior_threshold_rows_replayed=replays, same_surface_rows_recomputed=local,
                  headline_metrics_recomputed=headlines, official_test_receipts_checked=True, sha256=hashes(files))
    dump(destination, record)
    print({key: result for key, result in record.items() if key != 'sha256'}, flush=True)


if __name__ == '__main__':
    main()
