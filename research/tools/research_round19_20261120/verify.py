"""Rebuild round 19 scores from saved tracks with independent geometric checks."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from run import OUTPUT, ROOT, checked_run, dev_core, doc, fingerprints, folder_for, rows
from fixtures import CONDITIONS, array_hash, render, textures

CENTER = np.array([167.5, 111.5])
METHODS = ('global', 'known_layers', 'automatic')
FIELDS = ('score', 'slow', 'fast', 'slow_middle', 'fast_middle', 'slow_points', 'fast_points',
          'slow_support', 'fast_support', 'slow_residual_px', 'fast_residual_px', 'end_sse')


def close(value, expected):
    if expected is None:
        assert value in (None, '')
    else:
        np.testing.assert_allclose(float(value), expected, atol=1e-9, rtol=1e-9)


def calculate_fit(origin, observed, ids):
    coords = origin[ids].ravel()[:, None]
    values = observed[:, ids].reshape(2, -1).T
    scales = np.linalg.lstsq(coords, values, rcond=None)[0][0]
    errors = np.linalg.norm(observed[1, ids] - origin[ids] * scales[1], axis=1)
    return scales, len(ids), np.mean(errors <= 1.5), np.median(errors), np.linalg.norm(errors) ** 2


def fit_result(a, b):
    x, y = a[0], b[0]
    return (np.log(y[1]) - np.log(x[1]), x[1], y[1], x[0], y[0], a[1], b[1],
            a[2], b[2], a[3], b[3], a[4] + b[4])


def audit_fits(points, initial_mask):
    xy = np.array([[float(r[key]) for key in ('u0', 'v0', 'u16', 'v16', 'u31', 'v31')]
                   for r in points]).reshape(-1, 3, 2)
    np.testing.assert_array_equal(xy[:, 0], np.rint(xy[:, 0]))
    u, v = xy[:, 0].astype(int).T
    assert [int(r['track']) for r in points] == list(range(len(points)))
    assert np.all((xy[:, :, 0] >= 0) & (xy[:, :, 0] < 336) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < 224))

    structure = np.ones((13, 13), dtype=bool)
    interior = binary_erosion(initial_mask, structure)
    exterior = ~binary_dilation(initial_mask, structure)
    known = interior[v, u].astype(np.uint8) * 2 + exterior[v, u]
    np.testing.assert_array_equal(known, [int(p['reference_group']) for p in points])

    first = xy[:, 0] - CENTER
    other = (xy[:, 1:] - CENTER).transpose(1, 0, 2)
    squared_length = np.sum(first ** 2, axis=1)
    length = np.sqrt(squared_length)
    dot = (first * other).sum(axis=-1)
    cross = first[:, 0] * other[:, :, 1] - first[:, 1] * other[:, :, 0]
    off = abs(cross) / length
    usable = length >= 28
    radial = usable & (off[0] <= 1.25) & (off[1] <= 1.5)
    np.testing.assert_array_equal(usable, [p['usable'] == 'True' for p in points])
    np.testing.assert_array_equal(radial, [p['radial'] == 'True' for p in points])

    null = (None,) * 5 + (0, 0) + (None,) * 5
    fits = dict.fromkeys(METHODS, null)
    labels = np.zeros(len(points), dtype=int)
    if usable.sum() >= 8:
        scales, count, *_ = calculate_fit(first, other, np.flatnonzero(usable))
        if scales[1] > 0:
            fits['global'] = (np.log(scales[1]), scales[1], None, None, None, count, 0, None, None, None, None, None)
    if radial.sum() >= 20 and radial.sum() >= .70 * usable.sum():
        groups = [np.flatnonzero(radial & (known == group)) for group in (1, 2)]
        if min(map(len, groups)) >= 8:
            a, b = [calculate_fit(first, other, group) for group in groups]
            if min(a[0][1], b[0][1]) > 0:
                fits['known_layers'] = fit_result(a, b)

        ids = np.flatnonzero(radial)
        per_track = dot[1, ids] / squared_length[ids]
        sorted_positions = np.argsort(per_track, kind='stable')
        order = ids[sorted_positions]
        candidates = per_track[sorted_positions]
        least = max(8, int(np.ceil(.07 * len(order))))
        best = np.inf
        for j in range(least, len(order) - least + 1):
            if candidates[j - 1] >= candidates[j]:
                continue
            groups = order[:j], order[j:]
            spatial = [first[ids] for ids in groups]
            if any(np.ptp(g, axis=0).min() < 16 or (np.var(g, axis=0).sum() < 225) for g in spatial):
                continue
            a, b = [calculate_fit(first, other, ids) for ids in groups]
            difference = b[0] - a[0]
            if difference[1] < 0 or not -.003 <= difference[0] <= difference[1] + .003:
                continue
            if min(a[0][1], b[0][1]) <= 0 or min(a[2], b[2]) < .8:
                continue
            if a[4] + b[4] < best:
                best = a[4] + b[4]
                fits['automatic'] = fit_result(a, b)
                labels[groups[0]], labels[groups[1]] = 1, 2
    np.testing.assert_array_equal(labels, [int(p['auto_group']) for p in points],
                                  err_msg=f"{points[0]['layout']} / {points[0]['condition']}" if points else '')
    return fits, int(usable.sum()), int(radial.sum()), xy, known, labels


def audit_physical(record, layout, name, rgb, mask, pose):
    depth_f = layout['far_m']
    depth_n = depth_f - layout['weak_gap_m' if name == 'weak_gap' else 'gap_m']
    t = np.clip((np.arange(32) - 5) / 21., 0, 1)
    travel = layout['push_m'] * (3 * t**2 - 2 * t**3)
    pushes = name in ('push', 'weak_gap', 'weak_texture')
    zooms = name.startswith('zoom')
    camera_delta = travel if pushes else np.zeros(32)
    focal_ratio = depth_f / (depth_f - travel) if zooms else np.ones(32)
    if name.startswith('zoom_object'):
        board_delta = travel * (depth_f - depth_n) / (depth_f - travel)
    elif name == 'object_static_camera':
        board_delta = travel
    else:
        board_delta = np.zeros(32)
    sideways = layout['lateral_m'] * t**2 * (3 - 2*t) if name == 'zoom_object_lateral' else np.zeros(32)
    for key, expected in dict(focal_px=280 * focal_ratio, camera_z_m=camera_delta, board_z_m=board_delta,
                              board_x_m=sideways, near_m=depth_n - camera_delta - board_delta,
                              far_m=depth_f - camera_delta).items():
        np.testing.assert_allclose(pose[key], expected, atol=1e-12, rtol=0)
    assert rgb.shape == (32, 224, 336, 3) and rgb.dtype == np.uint8
    assert mask.shape == rgb.shape[:-1] and mask.dtype == np.bool_
    assert record['rgb_sha256'] == array_hash(rgb) and record['masks_sha256'] == array_hash(mask)
    for key, expected in dict(focal_ratio=focal_ratio[-1], camera_delta_m=camera_delta[-1], board_delta_m=board_delta[-1],
                              board_sideways_m=sideways[-1], start_far_m=depth_f, end_far_m=pose['far_m'][-1],
                              start_near_m=depth_n, end_near_m=pose['near_m'][-1],
                              near_scale=focal_ratio[-1] * depth_n / pose['near_m'][-1],
                              far_scale=focal_ratio[-1] * depth_f / pose['far_m'][-1]).items():
        close(record[key], expected)


def audit_stage(folder, holdout, thresholds):
    plan = doc(folder / 'layout_roster.json')
    score_rows = {(r['layout'], r['condition'], r['method']): r for r in rows(folder / 'scores.csv')}
    physical = {(r['layout'], r['condition']): r for r in rows(folder / 'physical_inputs.csv')}
    tracked = defaultdict(list)
    for r in rows(folder / 'tracks.csv'):
        tracked[r['layout'], r['condition']].append(r)
    contrasts = {r['layout']: r for r in doc(folder / 'result.json')['byte_identical_controls']} if holdout else {}
    counts = Counter()
    diagnostic = defaultdict(lambda: Counter())
    for layout in plan:
        files = textures(layout)
        rendered = {}
        for condition in CONDITIONS if holdout else ('zoom',):
            key = layout['layout'], condition
            rgb, mask, poses = render(layout, condition, *files)
            audit_physical(physical.pop(key), layout, condition, rgb, mask, poses)
            if layout['layout'] == 'holdout-00':
                with np.load(folder / 'example' / f'{condition}.npz', allow_pickle=False) as example:
                    np.testing.assert_array_equal(rgb, example['rgb'])
                    np.testing.assert_array_equal(mask, example['masks'])
                    for name, truth in poses.items():
                        np.testing.assert_array_equal(truth, example[name])
            if condition in ('push', 'zoom_object'):
                rendered[condition] = (rgb, mask, poses)

            points = tracked.pop(key)
            fits, usable, radial, coords, reference, auto_labels = audit_fits(points, mask[0])
            counts.update(clips=1, tracks=len(points), score_rows=len(fits))
            for method, values in fits.items():
                r = score_rows.pop((*key, method))
                assert int(r['full_tracks']) == len(points) <= int(r['initial_corners']) <= 240
                assert int(r['radial_count']) == radial and int(r['usable_count']) == usable
                for attr, expected in zip(FIELDS, values, strict=True):
                    close(r[attr], expected)
                if not holdout:
                    continue
                cutoff, slow, score = thresholds[method], values[1], values[0]
                close(r['threshold'], cutoff)
                close(r['focal_ratio'], poses['focal_px'][-1] / 280)
                trigger = score is not None and score > cutoff
                state = 'insufficient_tracks' if score is None else 'weak_evidence'
                if trigger:
                    state = 'local_expansion' if method != 'global' and slow < 1.025 else 'push_compatible'
                with_focal = state == 'push_compatible' and method != 'global' and slow >= 1.025 * float(r['focal_ratio'])
                assert r['state'] == state and (r['triggered'] == 'True') == trigger
                assert (r['external_focal_trigger'] == 'True') == with_focal
                if method == 'automatic' and state == 'push_compatible':
                    fast = auto_labels == 2
                    diagnostic[condition].update(triggered_clips=1, fast_points=int(fast.sum()),
                                                 near_points=int(np.sum(fast & (reference == 2))),
                                                 far_points=int(np.sum(fast & (reference == 1))),
                                                 boundary_points=int(np.sum(fast & (reference == 0))),
                                                 clips_without_near_interior=int(not np.any(fast & (reference == 2))))
                    far_starts = coords[fast & (reference == 1), 0]
                    far_ends = coords[fast & (reference == 1), 2]
                    scale = poses['focal_px'][-1] / 280 * poses['far_m'][0] / poses['far_m'][-1]
                    error = np.linalg.norm(far_ends - (CENTER + scale * (far_starts - CENTER)), axis=1)
                    diagnostic[condition].update(far_points_gt_error_over_1px=int((error > 1).sum()))

        if holdout:
            a, b = rendered['push'], rendered['zoom_object']
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            compare = contrasts.pop(layout['layout'])
            assert compare['equal_frames'] == len(a[0]) == 32 and compare['sha256'] == array_hash(a[0])
            close(compare['camera_push_m'], a[2]['camera_z_m'][-1])
            close(compare['camera_zoom_object_m'], 0.)
            close(compare['compensated_board_motion_m'], b[2]['board_z_m'][-1])
            close(compare['zoom_focal_ratio'], b[2]['focal_px'][-1] / 280)
    assert not score_rows and not physical and not tracked and not contrasts
    return dict(counts), {key: dict(count) for key, count in diagnostic.items()}


def audit_summaries(calibration, holdout, thresholds):
    for method in METHODS:
        values = [float(r['score']) if r['score'] else 0. for r in rows(calibration / 'scores.csv') if r['method'] == method]
        assert len(values) == 24
        close(thresholds[method], sorted(values)[22])
        result = doc(calibration / 'result.json')['calibration'][method]
        assert result['above_threshold'] == sum(x > thresholds[method] for x in values) == 1

    result = doc(holdout / 'result.json')
    scores = rows(holdout / 'scores.csv')
    totals = {(r['method'], r['condition']): r for r in rows(holdout / 'summary.csv')}
    for r in result['summary']:
        s = totals.pop((r['method'], r['condition']))
        selected = [x for x in scores if x['method'] == r['method'] and x['condition'] == r['condition']]
        values = [float(x['score']) for x in selected if x['score']]
        expected = dict(clips=24, scoreable=len(values), triggered=sum(x['triggered'] == 'True' for x in selected),
                        with_focal_support=sum(x['external_focal_trigger'] == 'True' for x in selected),
                        median_score=np.median(values) if values else None,
                        median_radial_count=np.median([int(x['radial_count']) for x in selected]))
        for state in ('push_compatible', 'weak_evidence', 'insufficient_tracks', 'local_expansion'):
            expected[state] = sum(x['state'] == state for x in selected)
        for key, value in expected.items():
            close(r[key], value)
            close(s[key], value)
    assert not totals

    matched_false_alarms = []
    for pairing in result['paired_order']:
        z, p = [{r['layout']: (float(r['score']) if r['score'] else -np.inf)
                 for r in scores if r['condition'] == condition and r['method'] == pairing['method']}
                for condition in ('zoom', 'push')]
        finite = [key for key in z if np.isfinite(z[key]) and np.isfinite(p[key])]
        auc = np.mean([.5 if right == left else float(right > left) for left in z.values() for right in p.values()])
        assert pairing['joint_scoreable'] == len(finite) and pairing['push_higher'] == sum(p[k] > z[k] for k in finite)
        close(pairing['auc_missing_as_low'], auc)
        for target in (0, 1):
            operating_point = sorted(z.values())[-target - 1]
            matched_false_alarms.append(dict(method=pairing['method'], allowed_zoom_alarms=target,
                                             zoom_alarms=sum(v > operating_point for v in z.values()),
                                             detected_push=sum(v > operating_point for v in p.values()),
                                             descriptive_cutoff=operating_point))

    for method in METHODS:
        for layout in {r['layout'] for r in scores}:
            a, b = [[r for r in scores if r['condition'] == mode and r['method'] == method and r['layout'] == layout][0]
                    for mode in ('push', 'zoom_object')]
            assert all(a[key] == b[key] for key in (*FIELDS, 'state', 'triggered'))

    tracks = rows(holdout / 'tracks.csv')
    groups = Counter((r['condition'], int(r['auto_group']), int(r['reference_group'])) for r in tracks)
    for r in rows(holdout / 'automatic_group_check.csv'):
        c, group = r['condition'], int(r['auto_group'])
        classified = groups[c, group, 1] + groups[c, group, 2]
        clean = groups[c, group, group]
        for key, value in dict(known_points=classified, excluded_edge_points=groups[c, group, 0], matching_points=clean,
                               correct_fraction=clean / classified if classified else None).items():
            close(r[key], value)

    focal_sensitivity = []
    for shift in (-.05, -.03, -.02, -.01, 0., .01, .02, .03, .05):
        for condition in ('zoom', 'push', 'zoom_object', 'zoom_object_lateral'):
            selected = [r for r in scores if r['method'] == 'automatic' and r['condition'] == condition]
            count = sum(r['state'] == 'push_compatible' and float(r['slow']) / (float(r['focal_ratio']) * (1 + shift)) >= 1.025
                        for r in selected)
            focal_sensitivity.append(dict(condition=condition, focal_relative_bias=shift, clips=len(selected), supported=count))
    return focal_sensitivity, matched_false_alarms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-attempt', type=int, default=1)
    parser.add_argument('--holdout-attempt', type=int, default=1)
    args = parser.parse_args()
    cal = folder_for('calibration', args.calibration_attempt)
    held = folder_for('holdout', args.holdout_attempt)
    calibration_receipts = checked_run(cal)
    checked_run(held)
    for stage in (cal, held):
        receipt = doc(stage / 'run.json')
        assert receipt['input_sha256'] == fingerprints(ROOT / path for path in receipt['input_sha256'])
        for name, digest in receipt['source_sha256'].items():
            assert dev_core.legacy.sha(stage / 'source_snapshot' / name) == digest
    staged = doc(held / 'run.json')
    assert all(staged['input_sha256'][key] == value for key, value in calibration_receipts.items())
    assert doc(cal / 'run.json')['ended_utc'] <= staged['started_utc']
    roster_cal, roster_held = [doc(folder / 'layout_roster.json') for folder in (cal, held)]
    assert len(roster_cal) == len(roster_held) == 24
    assert {r['seed'] for r in roster_cal}.isdisjoint(r['seed'] for r in roster_held)
    thresholds = doc(cal / 'result.json')['thresholds']
    cal_counts, _ = audit_stage(cal, False, thresholds)
    holdout_counts, track_diagnostic = audit_stage(held, True, thresholds)
    focal_sensitivity, matched_false_alarms = audit_summaries(cal, held, thresholds)

    formal = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    prior = doc(formal / 'QA.json')
    assert prior['status'] == 'passed' and prior['sample_count'] == 654 and prior['all_sample_ids_exactly_once']
    for file, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert dev_core.legacy.sha(formal / file) == prior[key]
    qa = dict(status='passed', utc=dev_core.stamp(), holdout=held.name, calibration=cal.name,
              calibration_counts=cal_counts, holdout_counts=holdout_counts, byte_identical_camera_motion_pairs=24,
              original_654_receipts_verified=True, post_score_track_diagnostic=track_diagnostic,
              post_score_focal_sensitivity=focal_sensitivity,
              post_score_descriptive_matched_alarms=matched_false_alarms,
              receipts=fingerprints([cal / 'run.json', held / 'run.json', Path(__file__).resolve()]))
    dev_core.dump(OUTPUT / 'DELIVERY_QA.json', qa)
    print(f"Verified {cal_counts['clips']} calibration clips, {holdout_counts['clips']} held-out clips, 24 exact pairs, "
          f"and {cal_counts['tracks'] + holdout_counts['tracks']:,} trajectories.")


if __name__ == '__main__':
    main()
