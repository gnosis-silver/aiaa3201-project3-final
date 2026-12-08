"""Check a fixed-size card at a model-supplied or explicitly relative position."""
import argparse
import math
from pathlib import Path

import numpy as np

from near_control import OFFSETS, RANGES
from records import ASSETS, HERE, PROJECT, R17, TOOLS, check_completed, csv_rows, dump, load, running, stage_folder, write_csv
from research_round17_20261119.correspondences import calibration, decode_pfm
from surface import consistent_right, reference_at, samples


def check_card(query, close_query):
    scene = query['scene']
    asset = ASSETS / scene
    left, right = [decode_pfm((asset / f'disp{i}.pfm').read_bytes())[0] for i in (0, 1)]
    network = np.load(R17 / 'infer-001/depth' / f'{scene}-0.npy', allow_pickle=False)
    cal = calibration(asset / 'calib.txt')
    scale = cal['left'].fx * cal['baseline_m']
    assert cal['doffs_px'] == 0.
    truth = int(close_query['both_truth'])
    original = int(query['base'])
    saved = None
    results = []
    card_z = None
    for index, radius in enumerate(RANGES):
        xy, axes = samples(query, radius, OFFSETS)
        x, y = np.moveaxis(xy, -1, 0)
        predicted = network[y, x]
        z_estimates = np.exp(np.median(np.log(predicted.astype(np.float64)), axis=(1, 2)))
        if card_z is None:
            card_z = float(np.sqrt(z_estimates[0] * z_estimates[1]))
        ref = consistent_right(left[y, x], right, xy)
        support = np.isfinite(ref)
        metrics = reference_at(ref, axes)
        assert metrics['order'] == truth
        z_ref = np.array([scale / metrics['bar_intercept'], scale / metrics['stem_intercept']])
        with np.errstate(divide='ignore', invalid='ignore'):
            physical_visibility = card_z < scale / ref
        model_visibility = card_z < predicted
        relative_actions = (np.array([original < 0, original > 0]), np.array([False, True]))
        reference_relative = np.array([truth < 0, truth > 0])
        results.append(dict(id=query['id'], scene=scene, band=index, depth_bar=z_estimates[0],
                            depth_stem=z_estimates[1], ref_bar_m=z_ref[0], ref_stem_m=z_ref[1],
                            original_order=original, t_order=1, truth_order=truth,
                            depth_inside_reference_interval=min(z_ref) < card_z < max(z_ref), card_z_m=card_z,
                            relative_depth_correct=int((relative_actions[0] == reference_relative).sum()),
                            relative_t_correct=int((relative_actions[1] == reference_relative).sum()),
                            support=int(support.sum()), metric_ref_visible=int(physical_visibility[support].sum()),
                            metric_depth_correct=int((physical_visibility == model_visibility)[support].sum()),
                            metric_t_correct=int((physical_visibility == relative_actions[1][:, None, None])[support].sum())))
        if index == 0:
            saved = dict(xy=xy, support=support, metric_ref=physical_visibility, metric_depth=model_visibility,
                         rel_ref=reference_relative, rel_depth=relative_actions[0], rel_t=relative_actions[1])
    return results, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--near-attempt', type=int, default=1)
    args = parser.parse_args()
    score = stage_folder('score', args.score_attempt)
    near = stage_folder('near', args.near_attempt)
    scored = check_completed(score)
    check_completed(near)
    assert load(near / 'configuration.json')['primary'] == score.name
    selected = [r for r in csv_rows(near / 'near_queries.csv') if r['kind'] == 'tee' and
                abs(float(r['pred_gap'])) <= math.log1p(.03) and r['both_truth'] in ('-1', '1')]
    previous = {r['id']: r for r in csv_rows(score / 'per_query.csv')}
    ids = [r['id'] for r in selected]
    inputs = [score / 'run.json', score / 'per_query.csv', near / 'run.json', near / 'near_queries.csv']
    inputs.extend(PROJECT / name for name in scored['input_sha256'] if name.endswith(('.npy', '.pfm', 'calib.txt')))
    sources = (Path(__file__), HERE / 'CARD_CONTROL.md', HERE / 'surface.py', HERE / 'junction.py',
               HERE / 'near_control.py', TOOLS / 'research_round11_20261119/assets.py',
               TOOLS / 'research_round11_20261119/stereo.py')
    folder = stage_folder('card', args.attempt)
    with running(folder, sources, inputs, dict(score=score.name, near=near.name, ids=ids)):
        rows = []
        for row in selected:
            results, arrays = check_card(previous[row['id']], row)
            rows.extend(results)
            np.savez_compressed(folder / f"{row['id']}.npz", **arrays)
        if rows:
            write_csv(folder / 'cards.csv', rows)
        summary = dict(queries=len(ids), support_bands=len(rows), both_in_reference_interval=0,
                       correct_original_order=0, correct_t_order=0)
        for query_id in ids:
            bands = [row for row in rows if row['id'] == query_id]
            summary['both_in_reference_interval'] += all(row['depth_inside_reference_interval'] for row in bands)
            summary['correct_original_order'] += all(row['relative_depth_correct'] == 2 for row in bands)
            summary['correct_t_order'] += all(row['relative_t_correct'] == 2 for row in bands)
        dump(folder / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
