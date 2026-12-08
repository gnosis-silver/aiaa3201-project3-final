"""Test how a noisy disparity threshold selects overestimated positive parallax."""
import argparse
from pathlib import Path

import numpy as np

from records import CAMERA_MATH, HERE, bound, csv_rows, dump, load, running, stage_folder, write_csv
from camera_math import bilinear
from evaluate import REPEATS, group, median, noise_vectors, scale_to
from triangulate import MAIN_GATE, MINIMUM, triangulate


def number(x):
    return float(x) if x != '' else None


def controls(source, maps, roster):
    case = roster['case']
    uv = source['uv']
    fit = source['anchor']
    base_depth = bilinear(maps[0], uv[0])
    reference = source['z'][0]
    k = source['k']
    a = uv[0, fit]
    first_noise = noise_vectors(case, len(fit))[:, fit]
    seed = 8729 + int(case.split('-')[-1])
    second_noise = np.random.default_rng(seed).normal(size=first_noise.shape)
    outputs = []
    for view in roster['views'][1:]:
        j = view['view']
        b = uv[j, fit]
        rotation = source['rotation'][j]
        center = source['center'][j]
        exact = triangulate(a, b, k, rotation, center)
        truth = exact.parallax
        truth_max = float(truth.max())
        for i in range(REPEATS):
            first = triangulate(a, b + first_noise[i], k, rotation, center)
            second = triangulate(a, b + second_noise[i], k, rotation, center)
            joint = triangulate(a, b + .5 * (first_noise[i] + second_noise[i]), k, rotation, center)
            tests = (
                ('observed4', first, first.accepted(MAIN_GATE)),
                ('observed6', first, first.accepted(6.)),
                ('confirmed4', joint, first.accepted(4.) & second.accepted(4.) & joint.accepted(4.)),
            )
            for method, geom, take in tests:
                exact_z = reference[fit][take]
                enough = take.sum() >= MINIMUM
                scale = scale_to(base_depth[fit][take], geom.first_z[take]) if enough else None
                absrel = 100. * np.mean(np.abs(scale * base_depth[~fit] / reference[~fit] - 1.)) if enough else None
                outputs.append(dict(case=case, **view, repeat=i, method=method, n=int(take.sum()),
                                    eligible=enough, noise_free_max_px=truth_max,
                                    true_px=median(truth[take]), observed_px=median(geom.parallax[take]),
                                    fraction_below4=float(np.mean(truth[take] < 4.)) if take.any() else None,
                                    signed_depth_error_pct=median(100. * (geom.first_z[take]/exact_z - 1.)),
                                    scale=scale, holdout_absrel0=float(absrel) if enough else None))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    score = stage_folder('score', args.score_attempt)
    previous = load(score/'configuration.json')
    geometry, inference = (score.parent/previous[key] for key in ('geometry', 'geometry-depth'))
    files = [*bound(score), *bound(geometry), *bound(inference)]
    recorded = {}
    for row in csv_rows(score/'synthetic.csv'):
        if row['method'] == 'triangulated' and row['gate_px'] == '4.0' and row['noise_px'] == '1.0':
            recorded[row['case'], int(row['view']), int(row['repeat'])] = row
    out = stage_folder('gate-check', args.attempt)
    with running(out, (Path(__file__), HERE/'GATE_CONTROL.md', HERE/'evaluate.py', HERE/'triangulate.py',
                       CAMERA_MATH), files, dict(parent=score.name, perturbation_sigma_px=1.)):
        results = []
        for scene in load(geometry/'roster.json'):
            case = scene['case']
            depth = np.load(inference/f'{case}.npy', allow_pickle=False)
            with np.load(geometry/f'{case}.npz', allow_pickle=False) as data:
                results.extend(controls(data, depth, scene))
        replay = 0
        for row in results:
            if row['method'] == 'observed4':
                old = recorded[row['case'], row['view'], row['repeat']]
                assert row['n'] == int(old['anchors']) and row['eligible'] == (old['scoreable'] == 'True')
                if row['eligible']:
                    np.testing.assert_allclose(row['holdout_absrel0'], number(old['absrel0']), atol=1.e-9)
                replay += 1
        assert replay == 1440
        summary = []
        for (motion, baseline, method), subset in group(results, ('motion', 'baseline_m', 'method')).items():
            passed = [r for r in subset if r['eligible']]
            per_case = group(passed, ('case',))
            fields = ('n', 'true_px', 'observed_px', 'fraction_below4', 'signed_depth_error_pct', 'holdout_absrel0')
            row = dict(motion=motion, baseline_m=baseline, method=method, total=len(subset), scored=len(passed),
                       max_noiseless_px=max(r['noise_free_max_px'] for r in subset))
            for name in fields:
                row[name] = median([median([r[name] for r in block]) for block in per_case.values()])
            summary.append(row)
        write_csv(out/'selection.csv', results)
        dump(out/'summary.json', dict(scoring_replays=replay, conditions=summary))


if __name__ == '__main__':
    main()
