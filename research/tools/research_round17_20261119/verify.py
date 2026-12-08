"""Reconstruct round 17 from native RGB, PFM, calibration, and prediction files."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from run import FORMAL, MODEL_MANIFEST, OUTPUT, ROOT, SCENES, checked_run, dev_core, document, fingerprints, run_path
from measure import read_csv


def near(expected, actual):
    np.testing.assert_allclose(expected, actual, atol=1e-9, rtol=1e-9)


def read_pfm(path):
    with path.open('rb') as file:
        assert file.readline().split() == [b'Pf']
        width, height = map(int, file.readline().split())
        scale = float(file.readline())
        assert scale != 0
        raster = np.fromfile(file, dtype='<f4' if scale < 0 else '>f4')
    return raster.reshape(height, width)[::-1]


def geometry(path):
    entries = dict(line.split('=', 1) for line in (path / 'calib.txt').read_text().splitlines() if '=' in line)
    matrices = [np.loadtxt(entries[f'cam{i}'].strip('[]').split(';')) for i in range(2)]
    assert float(entries['doffs']) == 0 and np.array_equal(*matrices)
    return matrices[0], float(entries['baseline']) / 1000


def lerp(raster, row, column):
    low = int(np.floor(column))
    return np.average(raster[row, low:low + 2].astype(float), axis=0, weights=(low + 1 - column, column - low))


def audit_point(record, rgb, d, k, inv_k, baseline):
    u, v = int(record['u_left']), int(record['v'])
    left_d = float(d[0][v, u])
    if not np.isfinite(left_d) or left_d <= 0:
        return 'left_disparity_invalid', None
    left_z = k[0, 0] * baseline / left_d
    xyz = inv_k @ [u, v, 1] * left_z
    projected = k @ (xyz - [baseline, 0, 0])
    ur = u - left_d
    near([ur, v, left_z, left_d], [*(projected[:2] / projected[2]), float(record['left_ref_z_m']),
                                   float(record['disparity_left_px'])])
    near(ur, float(record['u_right']))
    if 2 > ur or ur >= rgb[1].shape[1] - 3:
        return 'right_patch_out_of_frame', None
    low = int(np.floor(ur))
    d0, d1 = map(float, d[1][v, low:low + 2])
    if not (np.isfinite(d0) and np.isfinite(d1) and min(d0, d1) > 0):
        return 'right_disparity_invalid', None
    near([d0, d1], [float(record[f'disparity_right{i}_px']) for i in (0, 1)])
    if abs(d1 - d0) > 1:
        return 'right_disparity_jump', None
    right_d = lerp(d[1], v, ur)
    right_z = k[0, 0] * baseline / right_d
    xyz_right = inv_k @ [ur, v, 1] * right_z
    returned = k @ (xyz_right + [baseline, 0, 0])
    cycle = np.linalg.norm((returned / returned[2])[:2] - [u, v])
    depth_gap = abs(right_z / left_z - 1)
    near([right_d, right_z, cycle, depth_gap], [float(record[key]) for key in (
        'disparity_right_px', 'right_ref_z_m', 'cycle_px', 'ref_z_relative_gap')])
    if cycle > 1 or depth_gap > .01:
        return 'reference_cycle_or_depth_gap', None

    lpatch = np.asarray(rgb[0][v - 2:v + 3, u - 2:u + 3], dtype=float)
    low_patch = rgb[1][v - 2:v + 3, low - 2:low + 3]
    high_patch = rgb[1][v - 2:v + 3, low - 1:low + 4]
    rpatch = np.average([low_patch, high_patch], axis=0, weights=(low + 1 - ur, ur - low))
    mae = np.sum(abs(lpatch - rpatch)) / 75
    gray = [np.einsum('ijk,k->ij', patch, (.299, .587, .114)).ravel() for patch in (lpatch, rpatch)]
    std = np.std(gray, axis=1)
    near([mae, *std], [float(record[key]) for key in ('rgb_mae', 'gray_std_left', 'gray_std_right')])
    correlation = np.corrcoef(gray)[0, 1] if min(std) >= 4 else None
    if correlation is None:
        assert not record['zncc']
    else:
        near(correlation, float(record['zncc']))
    if mae > 30:
        return 'rgb_patch_difference', None
    if correlation is not None and correlation < .60:
        return 'rgb_patch_correlation', None
    return 'accepted', np.stack([xyz, xyz_right])


def audit_scene(scene, inferred, tables):
    source = ROOT / 'sources/datasets/middlebury-mobile-2021' / scene
    k, baseline = geometry(source)
    inv_k = np.linalg.inv(k)
    d = [read_pfm(source / f'disp{i}.pfm') for i in (0, 1)]
    rgb = []
    for i in (0, 1):
        with Image.open(source / f'im{i}.png') as img:
            rgb.append(np.asarray(img.convert('RGB')))
    prediction = [np.load(inferred / 'depth' / f'{scene}-{i}.npy', allow_pickle=False) for i in (0, 1)]
    h, w = rgb[0].shape[:2]
    assert all(arr.shape[:2] == (h, w) for arr in [*d, *rgb, *prediction])
    inferred_roster = [r for r in tables['views'] if r['scene'] == scene]
    assert [r['view'] for r in inferred_roster] == [0, 1]
    for r, pred in zip(inferred_roster, prediction, strict=True):
        assert pred.dtype == np.float32 and np.isfinite(pred).all() and (pred > 0).all()
        assert r['rgb_shape'] == [h, w, 3] and r['depth_shape'] == [h, w] and r['dtype'] == 'float32'
        near([pred.min(), pred.max()], [r['min_m'], r['max_m']])

    points = tables['points']
    predicted = {int(r['point_id']): r for r in tables['predictions']}
    coords, xyz_ref, xyz_pred = {}, {}, {}
    xy = product(range(32, h - 2, 64), range(32, w - 2, 64))
    for pid, (record, (v, u)) in enumerate(zip(points, xy, strict=True)):
        assert (int(record['point_id']), int(record['v']), int(record['u_left'])) == (pid, v, u)
        status, xyz = audit_point(record, rgb, d, k, inv_k, baseline)
        assert status == record['status'], (scene, v, u, status, record)
        if status == 'accepted':
            coords[pid] = (u, v)
            xyz_ref[pid] = xyz
            ur = float(record['u_right'])
            z0, z1 = prediction[0][v, u], lerp(prediction[1], v, ur)
            near([z0, z1], [float(predicted[pid][key]) for key in ('left_pred_z_m', 'right_pred_z_m')])
            xyz_pred[pid] = np.array([(inv_k @ [u, v, 1]) * z0, (inv_k @ [ur, v, 1]) * z1])
    assert predicted.keys() == xyz_ref.keys()

    offsets = ((64, 0), (0, 64), (128, 0), (0, 128), (64, 64), (-64, 64))
    expected = []
    point_at = {point: pid for pid, point in coords.items()}
    for a, (u, v) in coords.items():
        for dx, dy in offsets:
            b = point_at.get((u + dx, v + dy))
            if b is None:
                continue
            refs = np.linalg.norm(xyz_ref[a] - xyz_ref[b], axis=1)
            if .08 <= refs.mean() <= 2:
                expected.append((a, b, dx // 64, dy // 64, refs))

    center = np.array([w, h]) / 2 - .5
    anchor_options = [(np.sum((np.mean([coords[a], coords[b]], axis=0) - center) ** 2), i)
                      for i, (a, b, dx, dy, _) in enumerate(expected) if dx + dy == 2 and (dx == 0 or dy == 0)]
    _, anchor_index = min(anchor_options)
    anchor_a, anchor_b, *_ = expected[anchor_index]
    anchor_lengths = np.linalg.norm(xyz_pred[anchor_a] - xyz_pred[anchor_b], axis=1)
    scale = anchor_lengths[0] / anchor_lengths[1]
    anchor, = tables['anchors']
    assert (int(anchor['a']), int(anchor['b']), int(anchor['pair_id'])) == (anchor_a, anchor_b, anchor_index)
    near([*anchor_lengths, scale, expected[anchor_index][4].mean()], [float(anchor[key]) for key in (
        'left_pred_m', 'right_pred_m', 'scale', 'reference_m')])

    evaluated = {int(r['pair_id']): r for r in tables['evaluated']}
    output = []
    for pid, ((a, b, dx, dy, refs), frozen_pair) in enumerate(zip(expected, tables['pairs'], strict=True)):
        assert (pid, a, b, dx, dy) == tuple(int(frozen_pair[key]) for key in ('pair_id', 'a', 'b', 'dx', 'dy'))
        axial = abs(xyz_ref[a][0, 2] - xyz_ref[b][0, 2]) / refs[0]
        near([*refs, refs.mean(), axial], [float(frozen_pair[key]) for key in (
            'reference_left_m', 'reference_right_m', 'reference_m', 'axial_fraction')])
        group = 'nearly_equal_depth' if axial <= .25 else 'axial' if axial >= .75 else 'intermediate'
        assert frozen_pair['group'] == group
        if pid == anchor_index:
            assert frozen_pair['role'] == 'anchor' and pid not in evaluated
        elif {a, b} & {anchor_a, anchor_b}:
            assert frozen_pair['role'] == 'anchor_overlap' and pid not in evaluated
        else:
            row = evaluated[pid]
            assert frozen_pair['role'] == 'evaluation' and all(row[key] == value for key, value in frozen_pair.items())
            pl, pr = np.linalg.norm(xyz_pred[a] - xyz_pred[b], axis=1)
            near([pl, pr, scale * pr], [float(row[key]) for key in ('left_pred_m', 'right_pred_m', 'right_aligned_pred_m')])
            output.append(dict(row, max_ref_z_m=float(np.max([xyz_ref[a][:, 2], xyz_ref[b][:, 2]]))))
    assert len(output) == len(evaluated) == len(tables['evaluated'])
    return output


def statistics(rows, mode):
    names = ('reference_m', 'left_pred_m', 'right_pred_m' if mode == 'raw' else 'right_aligned_pred_m')
    references, lefts, rights = np.array([[float(r[key]) for key in names] for r in rows]).T
    average = (lefts + rights) / 2
    left_pct, right_pct = 100 * (lefts - references) / references, 100 * (rights - references) / references
    error = 100 * np.abs(average - references) / references
    gap = 100 * np.abs(lefts - rights) / average
    agrees, large = gap <= 5, error > 10
    same_direction = (lefts - references) * (rights - references) > 0
    both_large = (np.minimum(abs(left_pct), abs(right_pct)) > 10) & same_direction
    return dict(pairs=len(rows), gap=gap, error=error, agrees_count=agrees.sum(), large_average_count=large.sum(),
                agrees_large_average_count=(agrees & large).sum(),
                agrees_both_large_same_direction_count=(agrees & both_large).sum(),
                mean_gap_pct=gap.mean(), median_gap_pct=np.median(gap), mean_gap_cm=100 * abs(lefts - rights).mean(),
                mean_left_abs_cm=100 * abs(lefts - references).mean(), mean_right_abs_cm=100 * abs(rights - references).mean(),
                mean_average_abs_cm=100 * abs(average - references).mean(), mean_average_abs_pct=error.mean(),
                mean_left_abs_pct=abs(left_pct).mean(), mean_right_abs_pct=abs(right_pct).mean(),
                p90_average_abs_pct=np.quantile(error, .90), agrees_rate_pct=100 * agrees.mean(),
                large_average_rate_pct=100 * large.mean(),
                large_given_agreement_pct=100 * large[agrees].mean() if agrees.any() else None,
                both_large_same_direction_given_agreement_pct=100 * both_large[agrees].mean() if agrees.any() else None,
                same_direction_rate_pct=100 * same_direction.mean(),
                spearman_gap_vs_error=np.corrcoef(rankdata(gap), rankdata(error))[0, 1]
                if len(rows) > 1 and np.ptp(gap) > 0 and np.ptp(error) > 0 else None)


def compare(record, calc, skip=()):
    for key, value in calc.items():
        if key in ('gap', 'error') or key in skip:
            continue
        if value is None:
            assert record[key] is None or record[key] == ''
        else:
            near(float(record[key]), value)


def macro(rows):
    numeric = [key for key in rows[0] if key not in ('gap', 'error', 'pairs') and not key.endswith('_count')]
    return dict(scenes=len(rows), pairs=sum(r['pairs'] for r in rows), **{
        key: np.mean([r[key] for r in rows if r[key] is not None]) if any(r[key] is not None for r in rows) else None
        for key in numeric
    })


def retained(rows, mode, fraction):
    gaps = statistics(rows, mode)['gap']
    indices = sorted(range(len(rows)), key=lambda index: (gaps[index], int(rows[index]['pair_id'])))
    return [rows[i] for i in indices[:int(np.ceil(fraction * len(indices)))]]


def interval(deltas):
    index = np.random.default_rng(32011119).integers(len(deltas), size=(10_000, len(deltas)))
    resamples = [sum(deltas[i] for i in sample) / len(sample) for sample in index]
    return dict(scenes=len(deltas), mean=np.mean(deltas), interval95=np.quantile(resamples, [.025, .975]),
                improved_scenes=sum(d < 0 for d in deltas))


def audit_summaries(rows_by_scene, scored, result):
    scene_table = {(r['mode'], r['scene'], r['group']): r for r in read_csv(scored / 'per_scene.csv')}
    coverage_table = {(r['mode'], r['scene'], float(r['target_coverage'])): r for r in read_csv(scored / 'coverage.csv')}
    all_rows = sum(rows_by_scene.values(), [])
    totals = {}
    for mode in ('raw', 'aligned'):
        stats = result['modes'][mode]
        compare(stats['pooled'], statistics(all_rows, mode))
        for group in ('all', 'nearly_equal_depth', 'intermediate', 'axial'):
            group_stats = []
            for scene, rows in rows_by_scene.items():
                selected = [r for r in rows if group == 'all' or r['group'] == group]
                if selected:
                    actual = statistics(selected, mode)
                    compare(scene_table.pop((mode, scene, group)), actual)
                    group_stats.append(actual)
            compare(stats['by_group'][group], macro(group_stats))
            if group == 'all':
                totals[mode] = group_stats

        error_delta = []
        for fraction in (.25, .5, .75, 1.0):
            cover = []
            for scene, rows in rows_by_scene.items():
                selected = retained(rows, mode, fraction)
                summary = statistics(selected, mode)
                entry = coverage_table.pop((mode, scene, fraction))
                compare(entry, summary, skip=('spearman_gap_vs_error',))
                assert not entry['spearman_gap_vs_error']
                near(float(entry['actual_coverage']), len(selected) / len(rows))
                cover.append(summary)
                if fraction == .25:
                    error_delta.append(summary['mean_average_abs_pct'] - statistics(rows, mode)['mean_average_abs_pct'])
            compare(stats['coverage'][str(fraction)], macro(cover), skip=('spearman_gap_vs_error',))
            assert stats['coverage'][str(fraction)]['spearman_gap_vs_error'] is None
        expected = stats['quarter_vs_full_relative_error_pp']
        actual = interval(error_delta)
        compare(expected, actual, skip=('interval95',))
        near(expected['interval95'], actual['interval95'])

    for key, expected in result['aligned_minus_raw'].items():
        actual = interval([a[key] - r[key] for a, r in zip(totals['aligned'], totals['raw'], strict=True)])
        compare(expected, actual, skip=('interval95',))
        near(expected['interval95'], actual['interval95'])
    assert not scene_table and not coverage_table

    refs_l, refs_r, refs = np.array([[float(r[key]) for key in ('reference_left_m', 'reference_right_m', 'reference_m')]
                                   for r in all_rows]).T
    cm = 100 * abs(refs_l - refs_r)
    pct = cm / refs
    compare(result['reference_agreement'], dict(median_cm=np.median(cm), p95_cm=np.quantile(cm, .95), max_cm=cm.max(),
                                                median_pct=np.median(pct), p95_pct=np.quantile(pct, .95),
                                                over_1cm=(cm > 1).sum()))

    eligible = []
    for row, ref, gap in zip(all_rows, refs, cm, strict=True):
        left, right = float(row['left_pred_m']), float(row['right_pred_m'])
        mean = (left + right) / 2
        ran_low, ran_high = max(left, right) < .90 * ref, min(left, right) > 1.10 * ref
        if ref >= .20 and gap <= 1 and abs(left - right) / mean <= .05 and (ran_low or ran_high):
            eligible.append((abs(mean - ref), row['scene'], int(row['pair_id']), row))
    if eligible:
        _, scene, pair_id, chosen = min(eligible, key=lambda item: (-item[0], item[1], item[2]))
        ex = result['example']
        assert ex['candidates'] == len(eligible) and (ex['pair']['scene'], int(ex['pair']['pair_id'])) == (scene, pair_id)
        assert all(ex['pair'][key] == value for key, value in chosen.items() if key in ex['pair'] and key not in (
            'left_pred_m', 'right_pred_m', 'right_aligned_pred_m'))
        fields = ('left_pred_m', 'right_pred_m', 'right_aligned_pred_m')
        near([float(chosen[key]) for key in fields], [ex['pair'][key] for key in fields])
        stats = statistics([chosen], 'raw')
        near([ex['gap_pct'], ex['average_abs_pct']], [stats['gap'][0], stats['error'][0]])
    else:
        assert result['example'] is None


def sensitivity(rows_by_scene):
    """Post-score checks of reference ambiguity and depth-range dependence."""
    results = {}
    for label, cap in [('reference_gap_at_most_1cm', np.inf), ('reference_gap_at_most_1cm_and_depth_at_most_10m', 10)]:
        filtered = [[r for r in rows if abs(float(r['reference_left_m']) - float(r['reference_right_m'])) <= .01
                     and r['max_ref_z_m'] <= cap] for rows in rows_by_scene.values()]
        modes = {}
        for mode in ('raw', 'aligned'):
            full = [statistics(rows, mode) for rows in filtered if rows]
            quarter = [statistics(retained(rows, mode, .25), mode) for rows in filtered if rows]
            summary = statistics(sum(filtered, []), mode)
            keys = ('pairs', 'agrees_count', 'agrees_large_average_count', 'agrees_both_large_same_direction_count')
            modes[mode] = dict(full=macro(full), quarter=macro(quarter), pooled={key: summary[key] for key in keys},
                               quarter_vs_full_relative_error_pp=interval([
                                   q['mean_average_abs_pct'] - f['mean_average_abs_pct'] for q, f in zip(quarter, full, strict=True)
                               ]))
        results[label] = modes
    return results


def near_example(rows_by_scene, points, predictions):
    """Keep a close-range illustration alongside the predeclared example."""
    candidates = []
    for rows in rows_by_scene.values():
        for r in rows:
            ref, rl, rr, l, h = (float(r[key]) for key in ('reference_m', 'reference_left_m', 'reference_right_m',
                                                          'left_pred_m', 'right_pred_m'))
            avg = (l + h) / 2
            if r['max_ref_z_m'] > 3 or ref < .20 or abs(rl - rr) > .01 or abs(l - h) > .05 * avg:
                continue
            if max(l, h) < .90 * ref or min(l, h) > 1.10 * ref:
                candidates.append((abs(avg - ref), r['scene'], int(r['pair_id']), r))
    if not candidates:
        return None
    error, scene, _, row = min(candidates, key=lambda item: (-item[0], item[1], item[2]))
    reference_pts = {r['point_id']: r for r in points if r['scene'] == scene}
    model_pts = {r['point_id']: r for r in predictions if r['scene'] == scene}
    return dict(pair=row, endpoints=[{**reference_pts[row[key]], **model_pts[row[key]]} for key in ('a', 'b')],
                candidates=len(candidates), absolute_error_cm=100 * error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    parser.add_argument('--infer-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen = run_path('freeze', args.freeze_attempt)
    inferred = run_path('infer', args.infer_attempt)
    scored = run_path('score', args.score_attempt)
    receipts = {}
    stages = [frozen, inferred, scored]
    for folder in stages:
        receipts.update(checked_run(folder))
        record = document(folder / 'run.json')
        for kind in ('input_sha256', 'source_sha256'):
            expected = record[kind]
            assert fingerprints(ROOT / path for path in expected) == expected
        for path, digest in record['source_sha256'].items():
            assert dev_core.legacy.sha(folder / 'source_snapshot' / path) == digest
    assert document(frozen / 'run.json')['ended_utc'] <= document(inferred / 'run.json')['started_utc']

    tables = {
        'points': read_csv(frozen / 'points.csv'), 'pairs': read_csv(frozen / 'pairs.csv'),
        'predictions': read_csv(scored / 'endpoint_predictions.csv'), 'evaluated': read_csv(scored / 'per_pair.csv'),
        'anchors': read_csv(scored / 'anchors.csv'), 'views': document(inferred / 'result.json')['views'],
    }
    assert all(set(row['scene'] for row in table) == set(SCENES) for table in tables.values())
    freeze_summary = document(frozen / 'result.json')
    assert freeze_summary['point_count'] == len(tables['points']) and freeze_summary['pair_count'] == len(tables['pairs'])
    assert len(tables['anchors']) == len(SCENES) and len(tables['views']) == 2 * len(SCENES)
    for r in freeze_summary['scenes']:
        scene = r['scene']
        assert r['points'] == dict(Counter(p['status'] for p in tables['points'] if p['scene'] == scene))
        assert r['pairs'] == dict(Counter(p['role'] for p in tables['pairs'] if p['scene'] == scene))
    audited = {scene: audit_scene(scene, inferred, {
        key: [r for r in table if r['scene'] == scene] for key, table in tables.items()
    }) for scene in SCENES}
    result = document(scored / 'result.json')
    assert result['evaluated_pairs'] == len(tables['evaluated']) and result['scenes'] == len(audited)
    assert result['accepted_points'] == len(tables['predictions'])
    audit_summaries(audited, scored, result)
    if result['example']:
        example = result['example']
        endpoints = {r['point_id']: r for r in tables['points'] if r['scene'] == example['pair']['scene']}
        assert example['endpoints'] == [endpoints[example['pair'][key]] for key in ('a', 'b')]

    formal_qa = document(FORMAL / 'QA.json')
    assert formal_qa['status'] == 'passed' and formal_qa['sample_count'] == 654
    assert formal_qa['all_sample_ids_exactly_once']
    manifest = document(MODEL_MANIFEST)
    for filename, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert dev_core.legacy.sha(FORMAL / filename) == formal_qa[key]
        assert formal_qa[key] == manifest['test_' + ('lock_sha256' if key == 'plan_sha256' else 'result_sha256')]
    qa = dict(status='passed', checked_utc=dev_core.stamp(), stages=[folder.name for folder in stages],
              scenes=list(audited), checked_rows={key: len(table) for key, table in tables.items()},
              point_status_counts=dict(Counter(r['status'] for r in tables['points'])), original_654_receipts_verified=True,
              post_score_sensitivity=sensitivity(audited),
              post_score_close_example=near_example(audited, tables['points'], tables['predictions']),
              receipt_and_output_sha256=receipts, verifier_sha256=fingerprints([Path(__file__).resolve()]))
    dev_core.dump(OUTPUT / 'DELIVERY_QA.json', qa)
    print(f"Verified {qa['checked_rows']}, 11-scene summaries, 654-study receipts, and reference sensitivity.")


if __name__ == '__main__':
    main()
