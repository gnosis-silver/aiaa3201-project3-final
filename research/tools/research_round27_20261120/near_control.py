"""Recheck the frozen RGB queries with reference samples near the junction."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from records import ASSETS, HERE, PROJECT, R17, SCENES, TOOLS, check_completed, csv_rows, dump, running, stage_folder, write_csv
from research_round17_20261119.correspondences import decode_pfm
from surface import combine, consistent_right, reference_at, samples

RANGES = ((2.5, 4., 5.5, 7.), (3.5, 5., 6.5, 8.))
OFFSETS = (-4.5, -3., -1.5, 0., 1.5, 3., 4.5)


def resample(row, left, right, depth):
    first, second = [], []
    gaps = []
    for radii in RANGES:
        coords, axes = samples(row, radii, OFFSETS)
        x, y = np.moveaxis(coords, -1, 0)
        values = left[y, x].copy()
        values[~np.isfinite(values) | (values <= 0.)] = np.nan
        first.append(reference_at(values, axes))
        second.append(reference_at(consistent_right(values, right, coords), axes))
        values = np.median(-np.log(depth[y, x].astype(np.float64)), axis=(1, 2))
        gaps.append(float(values[0] - values[1]))
    truth, left_reason = combine(*first)
    both, both_reason = combine(*second)
    return dict(id=row['id'], scene=row['scene'], kind=row['kind'],
                original_truth=int(row['truth']) if row['truth'] else None,
                original_both_truth=int(row['both_truth']) if row['both_truth'] else None,
                pred_gap=float(row['pred_gap']), near_gap=gaps[0], near_shifted_gap=gaps[1],
                truth=truth, both_truth=both,
                left_reason=left_reason, both_reason=both_reason,
                left_gap=first[0]['gap'], left_shifted_gap=first[1]['gap'],
                both_gap=second[0]['gap'], both_shifted_gap=second[1]['gap'])


def rollup(rows):
    table = []
    for name in ('tee', 'edge'):
        cases = [row for row in rows if row['kind'] == name]
        for label in ('truth', 'both_truth'):
            original = 'original_' + label
            for column in ('pred_gap', 'near_gap'):
                for limit in (None, .01, .03, .05):
                    selected = [r for r in cases if limit is None or abs(r[column]) <= math.log1p(limit)]
                    counts = Counter(r[label] for r in selected)
                    steps = [r for r in selected if r[label] in (-1, 1)]
                    states = [(r[label], r[original], int(np.sign(r[column]))) for r in steps]
                    table.append(dict(kind=name, reference=label, predictor=column, weakness=limit, n=len(selected),
                                      steps=len(steps), flat=counts[0], unknown=counts[None],
                                      originally_unknown_steps=sum(prior is None for _, prior, _ in states),
                                      reference_class_conflicts=sum(r[original] is not None and r[label] is not None
                                                                    and r[original] != r[label] for r in selected),
                                      depth_correct=sum(truth == model for truth, _, model in states),
                                      t_correct=sum(truth == 1 for truth, _, _ in states) if name == 'tee' else None,
                                      gained=sum(truth == 1 and truth != model for truth, _, model in states) if name == 'tee' else None,
                                      lost=sum(truth == model and truth != 1 for truth, _, model in states) if name == 'tee' else None))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    main_run = stage_folder('score', args.score_attempt)
    prior = check_completed(main_run)
    folder = stage_folder('near', args.attempt)
    scoring = main_run / 'per_query.csv'
    inputs = [main_run / 'run.json', scoring, *(PROJECT / path for path in prior['input_sha256']
                                              if path.endswith(('.pfm', '.npy')))]
    sources = [Path(__file__), HERE / 'NEAR_CONTROL.md', HERE / 'surface.py',
               TOOLS / 'research_round11_20261119/assets.py']
    with running(folder, sources, inputs, dict(primary=main_run.name, radii=RANGES, tangent=OFFSETS)):
        cases = csv_rows(scoring)
        results = []
        for scene in SCENES:
            left, right = [decode_pfm((ASSETS / scene / f'disp{i}.pfm').read_bytes())[0] for i in (0, 1)]
            prediction = np.load(R17 / 'infer-001' / 'depth' / f'{scene}-0.npy', allow_pickle=False)
            results.extend(resample(row, left, right, prediction) for row in cases if row['scene'] == scene)
        write_csv(folder / 'near_queries.csv', results)
        dump(folder / 'summary.json', rollup(results))
    print(f'{len(results)} frozen queries resampled.', flush=True)


if __name__ == '__main__':
    main()
