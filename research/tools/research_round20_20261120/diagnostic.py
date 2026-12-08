"""Explain fixed-center failures and compare magnification on shared real tracks."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from run import OUT, MOTION_THRESHOLD, check_frozen, dev_core, doc, fingerprints, folder_for, rows
from measure import CHECKPOINTS, fit_background, normalize_tracks, prior_motion

HERE = Path(__file__).resolve().parent
NAMES = ('real_push', 'digital_zoom', 'real_push_zoom')


def coordinate_array(rows):
    return np.array([[float(row[f'{a}{t}']) for t in CHECKPOINTS for a in ('u', 'v')] for row in rows]).reshape(-1, 3, 2)


def centers_from_pose(position, pose0, k):
    origin = k[:2, 2]
    t = (position[np.array(CHECKPOINTS[1:])] - position[0]) @ pose0
    pixels = t @ k.T
    assert np.all(t[:, 2] > 0)
    return pixels[:, :2] / pixels[:, 2, None], origin


def radial_error(first, last, center):
    a, b = first - center, last - center
    norm = np.linalg.norm(a, axis=1)
    return abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.where(norm > 0, norm, np.nan)


def median(values):
    values = np.asarray(values)
    good = values[np.isfinite(values)]
    return float(np.median(good)) if len(good) else None


def centered_direction_scores(xy, mid, last):
    pair = [xy[:, (0, step)] - center + prior_motion.CENTER for step, center in ((1, mid), (2, last))]
    energy = [np.sum((p[:, 0] - prior_motion.CENTER) ** 2, axis=1) for p in pair]
    scale, off = [], []
    for p, w in zip(pair, energy, strict=True):
        a, b = p[:, 0] - prior_motion.CENTER, p[:, 1] - prior_motion.CENTER
        value = np.einsum('nd,nd->n', a, b) / np.where(w > 0, w, np.nan)
        scale.append(value)
        off.append(np.linalg.norm(b - a * value[:, None], axis=1))
    usable = (energy[0] >= 28**2) & (energy[1] >= 28**2)
    radial = usable & (off[0] <= 1.25) & (off[1] <= 1.50)
    if radial.sum() < 20 or radial.sum() < .70 * usable.sum():
        return prior_motion.empty_fit(len(xy)), usable, radial
    # Group estimation weights both instants by the final ray, with groups built on terminal motion.
    adjusted = np.stack([pair[1][:, 0], pair[0][:, 1], pair[1][:, 1]], axis=1)
    return prior_motion.split_automatically(adjusted, energy[1], np.stack(scale, axis=1), radial), usable, radial


def good_reference(row):
    return row['visible_reference'] == 'True' and bool(row['reprojection_error_px']) and float(row['reprojection_error_px']) <= 2


def anchored_comparison(name, bag, geometry):
    by_start = [{(row['u0'], row['v0']): row for row in bag[name, mode] if row['background_box'] == 'True'} for mode in NAMES]
    common = sorted(set.intersection(*(set(group) for group in by_start)))
    checks = [common, [coord for coord in common if all(good_reference(group[coord]) for group in by_start)]]
    table = []
    for subset, keys in zip(('same_rgb_points', 'reference_verified_points'), checks, strict=True):
        values = {}
        for mode, group in zip(NAMES, by_start, strict=True):
            k, ratios, pose = geometry[mode]
            xy = coordinate_array([group[coord] for coord in keys])
            compensated = normalize_tracks(xy, k, ratios, pose, 'focal_and_rotation')
            radial, similarity, _, kept = fit_background(compensated, np.ones(len(xy), dtype=bool), k[:2, 2])
            values[mode] = (radial, similarity, int(kept.sum()))
        for idx, method in enumerate(('background_radial', 'background_similarity')):
            numbers = [values[m][idx] for m in NAMES]
            table.append(dict(clip=name, subset=subset, method=method, common_points=len(keys), usable=values[NAMES[0]][2],
                              **dict(zip(NAMES, numbers, strict=True)), scoreable=all(v is not None for v in numbers),
                              trigger_pair=bool(all(v is not None for v in numbers) and numbers[0] >= MOTION_THRESHOLD > numbers[1]),
                              abs_change_with_zoom=abs(numbers[0] - numbers[2]) if numbers[0] is not None and numbers[2] is not None else None))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen, scored = folder_for('freeze', args.freeze_attempt), folder_for('score', args.score_attempt)
    paths = {**check_frozen(frozen), **check_frozen(scored)}
    plan = [r for r in doc(frozen / 'pose_roster.json') if r['kind'] == 'push']
    parameters = {(r['clip'], r['variant']): r for r in doc(scored / 'image_parameters.json')}
    threshold = doc(scored / 'result.json')['method_threshold']
    bag = defaultdict(list)
    for row in rows(scored / 'tracks.csv'):
        bag[row['clip'], row['variant']].append(row)
    directions, anchored = [], []
    for clip in plan:
        name = clip['clip']
        position, pose = [np.array([r[key] for r in clip['frames']]) for key in ('pos_world_m', 'camera_to_world')]
        k = np.array(parameters[name, NAMES[0]]['k'])
        (mid, last), origin = centers_from_pose(position, pose[0], k)
        geometry = {}
        for mode in NAMES:
            ratios = np.array(parameters[name, mode]['ratios'])
            r = pose if mode != 'digital_zoom' else np.repeat(pose[:1], 32, axis=0)
            geometry[mode] = k, ratios, r
            if mode == 'digital_zoom':
                continue
            points = bag[name, mode]
            xy = normalize_tracks(coordinate_array(points), k, ratios, r, 'focal_and_rotation')
            mask = np.array([good_reference(row) for row in points], dtype=bool)
            p, q = xy[mask][:, (0, 2)].transpose(1, 0, 2)
            fit, usable, radial = centered_direction_scores(xy, mid, last)
            old_count = sum(row['focal_and_rotation_radial'] == 'True' for row in points)
            good = fit['score'] is not None and fit['score'] > threshold and fit['slow'] >= MOTION_THRESHOLD
            directions.append(dict(clip=name, variant=mode, reference_tracks=int(mask.sum()),
                                   end_center_u=last[0], end_center_v=last[1], center_offset_px=np.linalg.norm(last - origin),
                                   residual_at_principal_px=median(radial_error(p, q, origin)),
                                   residual_at_motion_center_px=median(radial_error(p, q, last)), previous_radial=old_count,
                                   with_motion_center_radial=int(radial.sum()), with_motion_center_usable=int(usable.sum()),
                                   fitted_slow=fit['slow'], split_score=fit['score'], scoreable=fit['score'] is not None, trigger=good))
        anchored.extend(anchored_comparison(name, bag, geometry))

    prefix = OUT / f'post-score-{args.score_attempt:03}'
    prefix.mkdir(exist_ok=True)
    dev_core.csvout(prefix / 'motion_center.csv', directions)
    dev_core.csvout(prefix / 'shared_tracks.csv', anchored)
    front = [r for r in directions if r['variant'] == 'real_push']
    supported = [r for r in front if r['reference_tracks'] >= 8]
    summary = dict(sources={'freeze': frozen.name, 'score': scored.name},
                   front_windows=len(front), motion_center_scoreable=sum(r['scoreable'] for r in front),
                   motion_center_triggers=sum(r['trigger'] for r in front), reference_windows=len(supported),
                   median_principal_residual_px=median([r['residual_at_principal_px'] for r in supported]),
                   median_motion_center_residual_px=median([r['residual_at_motion_center_px'] for r in supported]),
                   median_motion_center_offset_px=median([r['center_offset_px'] for r in front]),
                   reference_tracks=sum(r['reference_tracks'] for r in front),
                   fixed_center_radial_tracks=sum(r['previous_radial'] for r in front),
                   motion_center_radial_tracks=sum(r['with_motion_center_radial'] for r in front),
                   input_receipts={key: value for key, value in paths.items() if key.endswith('/run.json')},
                   contents=fingerprints([prefix / 'motion_center.csv', prefix / 'shared_tracks.csv', Path(__file__).resolve(),
                                          HERE / 'POST_SCORE.md']))
    dev_core.dump(prefix / 'result.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
