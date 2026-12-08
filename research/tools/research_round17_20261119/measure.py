"""Compute repeatability and reference accuracy on frozen, held-out segments."""
from collections import defaultdict
import csv

import numpy as np
from scipy.stats import spearmanr

from correspondences import SCENES, calibration, dev_core, interpolate_x, length, scene_files

COVERAGES = (.25, .50, .75, 1.0)
GROUPS = ('all', 'nearly_equal_depth', 'intermediate', 'axial')
MODES = {'raw': 'right_pred_m', 'aligned': 'right_aligned_pred_m'}
BOOTSTRAP_SEED = 32011119


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def grouped(rows):
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row['scene']].append(row)
    return by_scene


def float_array(rows, name):
    return np.array([float(r[name]) for r in rows])


def compute_metrics(reference, left, right):
    average = (left + right) / 2
    left_signed = 100 * (left - reference) / reference
    right_signed = 100 * (right - reference) / reference
    average_rel = 100 * abs(average - reference) / reference
    gap = abs(left - right)
    return dict(
        gap_pct=100 * gap / average, gap_cm=100 * gap,
        left_abs_cm=100 * abs(left - reference), right_abs_cm=100 * abs(right - reference),
        average_abs_cm=100 * abs(average - reference),
        left_abs_pct=abs(left_signed), right_abs_pct=abs(right_signed), average_abs_pct=average_rel,
        large_average=average_rel > 10,
        same_direction=(np.sign(left_signed) == np.sign(right_signed)) & (left_signed != 0),
        both_large_same_direction=((left_signed > 10) & (right_signed > 10)) |
                                  ((left_signed < -10) & (right_signed < -10)),
    )


def summarize(metrics, *, with_rank=True):
    gap = metrics['gap_pct']
    error = metrics['average_abs_pct']
    agreement = gap <= 5
    count = len(gap)
    agrees = int(agreement.sum())
    large = int(metrics['large_average'].sum())
    large_agreement = int((agreement & metrics['large_average']).sum())
    both_large_agreement = int((agreement & metrics['both_large_same_direction']).sum())
    rho = None
    if with_rank and count > 1 and np.ptp(gap) > 0 and np.ptp(error) > 0:
        rho = float(spearmanr(gap, error).statistic)
    return dict(
        pairs=count, agrees_count=agrees, large_average_count=large,
        agrees_large_average_count=large_agreement, agrees_both_large_same_direction_count=both_large_agreement,
        mean_gap_pct=float(gap.mean()), median_gap_pct=float(np.median(gap)),
        mean_gap_cm=float(metrics['gap_cm'].mean()),
        mean_left_abs_cm=float(metrics['left_abs_cm'].mean()), mean_right_abs_cm=float(metrics['right_abs_cm'].mean()),
        mean_average_abs_cm=float(metrics['average_abs_cm'].mean()),
        mean_left_abs_pct=float(metrics['left_abs_pct'].mean()), mean_right_abs_pct=float(metrics['right_abs_pct'].mean()),
        mean_average_abs_pct=float(error.mean()), p90_average_abs_pct=float(np.quantile(error, .9)),
        agrees_rate_pct=100 * agrees / count, large_average_rate_pct=100 * large / count,
        large_given_agreement_pct=100 * large_agreement / agrees if agrees else None,
        both_large_same_direction_given_agreement_pct=100 * both_large_agreement / agrees if agrees else None,
        same_direction_rate_pct=100 * float(metrics['same_direction'].mean()), spearman_gap_vs_error=rho,
    )


def equal_scene(rows):
    return dict(scenes=len(rows), pairs=sum(row['pairs'] for row in rows), **{
        key: float(np.mean(values)) if (values := [row[key] for row in rows if row[key] is not None]) else None
        for key in rows[0] if key != 'pairs' and not key.endswith('_count')
    })


def paired_interval(delta):
    values = np.array(delta)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(values), size=(10_000, len(values)))
    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(scenes=len(values), mean=float(values.mean()), interval95=[float(lo), float(hi)],
                improved_scenes=int((values < 0).sum()))


def measure_scene(scene, points, pairs, inferred):
    by_id = {int(point['point_id']): i for i, point in enumerate(points)}
    indices = np.array([[by_id[int(pair[end])] for end in ('a', 'b')] for pair in pairs])
    v = float_array(points, 'v').astype(int)
    ul = float_array(points, 'u_left').astype(int)
    ur = float_array(points, 'u_right')
    left, right = [np.load(inferred / 'depth' / f'{scene}-{i}.npy', allow_pickle=False) for i in (0, 1)]
    zl = left[v, ul].astype(float)
    zr = interpolate_x(right, ur, v)
    calib = calibration(scene_files(scene)['calib.txt'])
    left_m = length(calib['left'], ul[indices], v[indices], zl[indices])
    right_m = length(calib['right'], ur[indices], v[indices], zr[indices])
    assert np.all(np.isfinite(left_m) & np.isfinite(right_m) & (left_m > 0) & (right_m > 0))
    anchor_index, = [i for i, pair in enumerate(pairs) if pair['role'] == 'anchor']
    anchor_pair = pairs[anchor_index]
    anchor_ends = {anchor_pair['a'], anchor_pair['b']}
    scale = float(left_m[anchor_index] / right_m[anchor_index])
    aligned_right_m = length(calib['right'], ur[indices], v[indices], (scale * zr)[indices])
    assert np.allclose(aligned_right_m, scale * right_m, rtol=1e-12, atol=1e-12)
    anchor = dict(scene=scene, pair_id=int(anchor_pair['pair_id']), a=int(anchor_pair['a']), b=int(anchor_pair['b']),
                  scale=scale, left_pred_m=float(left_m[anchor_index]), right_pred_m=float(right_m[anchor_index]),
                  reference_m=float(anchor_pair['reference_m']))
    predictions = [dict(scene=scene, point_id=key, left_pred_z_m=float(zl[i]), right_pred_z_m=float(zr[i]))
                   for key, i in by_id.items()]
    measurements = []
    for i, pair in enumerate(pairs):
        if pair['role'] != 'evaluation':
            continue
        assert not anchor_ends & {pair['a'], pair['b']}
        measurements.append(dict(**pair, left_pred_m=float(left_m[i]), right_pred_m=float(right_m[i]),
                                 right_aligned_pred_m=float(aligned_right_m[i])))
    return predictions, measurements, anchor


def summarize_modes(by_scene):
    scene_rows, coverage_rows, modes = [], [], {}
    for mode, right_field in MODES.items():
        group_metrics = defaultdict(list)
        scene_full, scene_coverage = [], defaultdict(list)
        for scene, pairs in by_scene.items():
            reference = float_array(pairs, 'reference_m')
            left = float_array(pairs, 'left_pred_m')
            right = float_array(pairs, right_field)
            metrics = compute_metrics(reference, left, right)
            groups = np.array([r['group'] for r in pairs])
            for group in GROUPS:
                mask = np.ones(len(pairs), dtype=bool) if group == 'all' else groups == group
                if mask.any():
                    subset = {key: values[mask] for key, values in metrics.items()}
                    row = summarize(subset)
                    scene_rows.append(dict(mode=mode, scene=scene, group=group, **row))
                    group_metrics[group].append(row)
                    if group == 'all':
                        scene_full.append(metrics)

            order = np.lexsort((float_array(pairs, 'pair_id'), metrics['gap_pct']))
            for coverage in COVERAGES:
                retained = order[:int(np.ceil(coverage * len(order)))]
                row = summarize({key: values[retained] for key, values in metrics.items()}, with_rank=False)
                coverage_rows.append(dict(mode=mode, scene=scene, target_coverage=coverage,
                                          actual_coverage=len(retained) / len(order), **row))
                scene_coverage[coverage].append(row)

        pooled = {key: np.concatenate([m[key] for m in scene_full]) for key in scene_full[0]}
        modes[mode] = dict(
            pooled=summarize(pooled), by_group={key: equal_scene(rows) for key, rows in group_metrics.items()},
            coverage={str(key): equal_scene(rows) for key, rows in scene_coverage.items()},
            quarter_vs_full_relative_error_pp=paired_interval([
                first['mean_average_abs_pct'] - full['mean_average_abs_pct']
                for first, full in zip(scene_coverage[.25], scene_coverage[1.0], strict=True)
            ]),
        )

    all_rows = {(r['mode'], r['scene']): r for r in scene_rows if r['group'] == 'all'}
    effects = {name: paired_interval([all_rows['aligned', scene][name] - all_rows['raw', scene][name]
                                      for scene in by_scene])
               for name in ('mean_gap_pct', 'mean_average_abs_pct', 'mean_average_abs_cm')}
    return scene_rows, coverage_rows, modes, effects


def find_example(rows, point_rows):
    ref, left, right = [float_array(rows, name) for name in ('reference_m', 'left_pred_m', 'right_pred_m')]
    metrics = compute_metrics(ref, left, right)
    ref_gap = abs(float_array(rows, 'reference_left_m') - float_array(rows, 'reference_right_m'))
    eligible = ((metrics['gap_pct'] <= 5) & metrics['both_large_same_direction'] & (ref >= .20) & (ref_gap <= .01))
    if not eligible.any():
        return None
    best = min(np.flatnonzero(eligible), key=lambda i: (-metrics['average_abs_cm'][i], rows[i]['scene'], int(rows[i]['pair_id'])))
    pair = rows[best]
    points_by_id = {(r['scene'], r['point_id']): r for r in point_rows}
    return dict(pair=pair, endpoints=[points_by_id[pair['scene'], pair[key]] for key in ('a', 'b')],
                gap_pct=float(metrics['gap_pct'][best]), average_abs_pct=float(metrics['average_abs_pct'][best]),
                candidates=int(eligible.sum()))


def score(folder, frozen, inferred):
    points = [r for r in read_csv(frozen / 'points.csv') if r['status'] == 'accepted']
    points_by_scene = grouped(points)
    frozen_pairs = grouped(read_csv(frozen / 'pairs.csv'))
    predictions, pairs, anchors = [], [], []
    by_scene = {}
    for scene in SCENES:
        z, lengths, anchor = measure_scene(scene, points_by_scene[scene], frozen_pairs[scene], inferred)
        predictions.extend(z)
        by_scene[scene] = lengths
        pairs.extend(lengths)
        anchors.append(anchor)

    scene_rows, coverage_rows, modes, effects = summarize_modes(by_scene)
    ref_gap_cm = 100 * abs(float_array(pairs, 'reference_left_m') - float_array(pairs, 'reference_right_m'))
    ref_gap_pct = ref_gap_cm / float_array(pairs, 'reference_m')
    reference_agreement = dict(median_cm=float(np.median(ref_gap_cm)), p95_cm=float(np.quantile(ref_gap_cm, .95)),
                               max_cm=float(ref_gap_cm.max()), median_pct=float(np.median(ref_gap_pct)),
                               p95_pct=float(np.quantile(ref_gap_pct, .95)), over_1cm=int((ref_gap_cm > 1).sum()))
    dev_core.csvout(folder / 'endpoint_predictions.csv', predictions)
    dev_core.csvout(folder / 'per_pair.csv', pairs)
    dev_core.csvout(folder / 'anchors.csv', anchors)
    dev_core.csvout(folder / 'per_scene.csv', scene_rows)
    dev_core.csvout(folder / 'coverage.csv', coverage_rows)
    return dict(scenes=len(by_scene), evaluated_pairs=len(pairs), accepted_points=len(points),
                reference_agreement=reference_agreement, modes=modes, aligned_minus_raw=effects,
                example=find_example(pairs, points))
