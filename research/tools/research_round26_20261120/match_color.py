"""Compare feathering with uniform blending at equal total linear-RGB change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import traceback

import cv2
import numpy as np

from common import DATA, HERE, OUT, PROJECT, R24, csv_rows, dump, finish, freeze, largest, load, start
from common import verify_hashes, write_csv
from local_layers import blend_weights, disk, feature_maps, interpolate, lens_samples, local_layers, masks
from local_layers import nearest_radius, read_rgb, record_result


def evaluate(job):
    cv2.setNumThreads(1)
    image_id, calibration, sharp_path, reference_path, depth_path = job
    depth = np.load(PROJECT / depth_path, allow_pickle=False)
    sharp = read_rgb(PROJECT / sharp_path, depth.shape)
    focus, near, far = (1. / calibration[key] for key in ('focus_m', 'near_anchor_m', 'far_anchor_m'))
    scale = calibration['radius_limit_px'] / max(abs(focus - near), abs(focus - far), 1.e-5)
    radius = scale * np.abs(1. / depth - focus)
    indices = nearest_radius(radius)
    y, x = np.indices(depth.shape)

    def continuous(rgb):
        return np.stack([rgb, *(disk(rgb, r) for r in range(1, 12))])[indices, y, x]

    def calibrated(rgb):
        coefficients = np.asarray(calibration['rgb_affine'], dtype=np.float32)
        return np.clip(rgb * coefficients[:, 0] + coefficients[:, 1], 0., 1.)

    local, active, hint = local_layers(sharp, depth, focus, scale, lens_samples(4, 12))
    ranks, pool, _, distance, farther, texture = feature_maps(
        sharp, depth, continuous(sharp), local, hint, active, radius)
    count = int(np.floor(.20 * pool.sum() + .5))
    chosen = largest(ranks['focus_aware'], pool, count)
    base = continuous(calibrated(sharp))
    correction = calibrated(local) - base
    feather = blend_weights(chosen, 'feather')
    same_weight = blend_weights(chosen, 'same_mass')

    magnitude = np.abs(correction[chosen]).astype(np.float64).mean(axis=1)
    total_hard = magnitude.sum()
    total_soft = feather[chosen].astype(np.float64) @ magnitude
    uniform_alpha = total_soft / total_hard if total_hard else 0.
    same_color = chosen.astype(np.float32) * np.float32(uniform_alpha)
    assert 0. <= uniform_alpha <= 1.
    reference = read_rgb(PROJECT / reference_path, depth.shape)
    _, regions = masks(depth)
    regions.update(near_background=regions['valid'] & (distance <= 8.) & farther & (distance > 1.),
                   focus_texture=regions['valid'] & texture)
    scores, borders = [], []
    totals = {}
    for name, weight in (('feather', feather), ('same_mass', same_weight), ('same_rgb_change', same_color)):
        image = interpolate(base, correction, weight)
        np.testing.assert_array_equal(image[~chosen], base[~chosen])
        totals[name] = float(np.abs(image[chosen] - base[chosen]).astype(np.float64).mean(axis=1).sum())
        record_result(scores, borders, image, base, reference, regions, chosen, weight, True,
                      id=image_id, method='focus_aware', budget=.20, blend=name)
    match_gap = abs(totals['feather'] - totals['same_rgb_change'])
    assert match_gap <= max(8.e-5, totals['feather'] * 2.e-6), (image_id, match_gap)
    receipt = dict(id=image_id, candidate_pixels=int(pool.sum()), written=count, full_pixels=int(depth.size),
                   feather_total_rgb=totals['feather'], same_mass_total_rgb=totals['same_mass'],
                   matched_total_rgb=totals['same_rgb_change'], matched_gap=match_gap,
                   matched_alpha=uniform_alpha)
    return scores, borders, receipt


def check_replay(scores, borders, original):
    keys = ('id', 'method', 'budget', 'blend')
    n = 0
    max_drift = 0.
    for data, fields, metrics, file in (
        (scores, (*keys, 'region'), ('mae_pp', 'gain_pp', 'damage'), 'scores.csv'),
        (borders, keys, ('boundary_mae_pp', 'boundary_base_pp', 'correction_step_pp', 'mass'), 'boundaries.csv'),
    ):
        prior = {tuple(row[k] for k in fields): row for row in csv_rows(original / file)}
        for row in data:
            if row['blend'] == 'same_rgb_change':
                continue
            expected = prior[tuple(str(row[k]) for k in fields)]
            assert row['written'] == int(expected['written'])
            for metric in metrics:
                diff = abs(row[metric] - float(expected[metric]))
                max_drift = max(max_drift, diff)
                assert diff < 2.e-7, (row['id'], metric, diff)
            n += 1
    return n, max_drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--ebb-attempt', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folder = OUT / f'color-match-{args.attempt:03}'
    original = OUT / f'ebb-local-{args.ebb_attempt:03}'
    parent = load(original / 'run.json')
    assert parent['status'] == 'completed'
    for field in ('source_sha256', 'input_sha256', 'output_sha256'):
        verify_hashes(parent[field])
    config = load(original / 'roster.json')
    files = {PROJECT / path for path in (*parent['input_sha256'], *parent['output_sha256'])}
    files.add(original / 'run.json')
    source = [Path(__file__), HERE / 'COLOR_CONTROL.md',
              *(PROJECT / path for path in parent['source_sha256'] if path not in {
                  (HERE / 'PROTOCOL.md').relative_to(PROJECT).as_posix(),
                  (HERE / 'common.py').relative_to(PROJECT).as_posix(),
              })]
    freeze(folder, source, sorted(files), dict(ebb=original.name, jobs=config['jobs'], budget=.20))
    run = start(folder)
    try:
        scores, borders, receipts = [], [], []
        with ProcessPoolExecutor(args.workers) as pool:
            for rows, seams, receipt in pool.map(evaluate, config['jobs']):
                scores.extend(rows)
                borders.extend(seams)
                receipts.append(receipt)
                if len(receipts) % 10 == 0:
                    print(f"Color-matched pairs: {len(receipts)}/{len(config['jobs'])}", flush=True)
        replays, drift = check_replay(scores, borders, original)
        assert len(receipts) == 50 and replays == 600
        write_csv(folder / 'scores.csv', scores)
        write_csv(folder / 'boundaries.csv', borders)
        write_csv(folder / 'color_change.csv', receipts)
        dump(folder / 'qa.json', dict(pairs=len(receipts), previous_rows_replayed=replays,
                                      max_previous_score_drift=drift,
                                      max_total_rgb_gap=max(r['matched_gap'] for r in receipts)))
        finish(folder, run)
    except BaseException:
        run.update(status='failed', traceback=traceback.format_exc())
        dump(folder / 'run.json', run)
        raise


if __name__ == '__main__':
    main()
