"""Separate disparity selection, scene-level confirmation, and range estimation."""

import argparse
from pathlib import Path

import numpy as np

from workspace import CAMERA, EVAL, GEOMETRY, GEOMETRY_DEPTH, TRIANGLE
from workspace import dump, experiment, load, parent_inputs, stage_folder, write_csv
from camera_math import bilinear
from research_round29_20261120.evaluate import REPEATS, noise_vectors, scale_to
from research_round29_20261120.triangulate import MAIN_GATE, MINIMUM, triangulate
from summarize import group, median


def readout(selected, result, base, truth, test, noiseless, original):
    count = int(selected.sum())
    accepted = count >= MINIMUM
    score = None
    depth_bias = None
    if accepted:
        depth = result.first_z[selected]
        scale = scale_to(base[test][selected], depth)
        depth_bias = float(100. * np.median(depth / truth[test][selected] - 1.))
        score = float(100. * np.mean(np.abs(scale * base[~test] / truth[~test] - 1.)))
    return dict(anchors=count, accepted=accepted, true_selected_px=median(noiseless[selected]),
                signed_depth_bias_pct=depth_bias, absrel0=score,
                fallback_absrel0=score if accepted else original)


def trials(data, maps, scene):
    index = int(scene['case'].split('-')[-1])
    uv, k = data['uv'], data['k']
    rot, centers = data['rotation'], data['center']
    test, truth = data['anchor'], data['z'][0]
    start = uv[0, test]
    noise_a = noise_vectors(scene['case'], len(test))[:, test]
    noise_b = np.random.default_rng(8729 + index).normal(size=noise_a.shape)
    noise_c = np.random.default_rng(9379 + index).normal(size=noise_a.shape)
    primary = bilinear(maps[0], uv[0])
    original = float(100. * np.mean(np.abs(primary[~test] / truth[~test] - 1.)))
    rows = []
    for view in scene['views']:
        j = view['view']
        end = uv[j, test]
        exact = triangulate(start, end, k, rot[j], centers[j]).parallax
        for repeat in range(REPEATS):
            a, b, c = [triangulate(start, end + noise[repeat], k, rot[j], centers[j])
                       for noise in (noise_a, noise_b, noise_c)]
            observed = a.accepted(MAIN_GATE)
            shared = observed & b.accepted(0.)
            check = median(b.parallax[observed])
            confirmed = check is not None and check >= MAIN_GATE and observed.sum() >= MINIMUM
            rules = (('same', observed, a), ('separate', shared, b), ('same_positions', shared, a),
                     ('confirm_then_estimate', observed & c.accepted(0.) & confirmed, c))
            info = dict(case=scene['case'], **view, repeat=repeat, original_absrel0=original,
                        true_max_px=float(exact.max()), observed_candidates=int(observed.sum()), confirm_median_px=check)
            rows.extend(dict(**info, method=name, **readout(mask, estimates, primary, truth, test, exact, original))
                        for name, mask, estimates in rules)
    return rows


def summarize_trials(rows):
    output = []
    fields = ('motion', 'baseline_m', 'method')
    for names, subset in group(rows, *fields).items():
        accepted = [row for row in subset if row['accepted']]
        trials_below_gate = [row for row in subset if row['true_max_px'] < MAIN_GATE]
        on_scene = group(accepted, 'case')
        metrics = ('true_selected_px', 'signed_depth_bias_pct', 'absrel0')
        averaged = {metric: median(median(row[metric] for row in scene) for scene in on_scene.values())
                    for metric in metrics}
        with_fallback = median(median(row['fallback_absrel0'] for row in scene)
                               for scene in group(subset, 'case').values())
        output.append(dict(zip(fields, names), cases=len(subset), accepted=len(accepted),
                           below_true_gate=len(trials_below_gate), falsely_accepted=sum(r['accepted'] for r in trials_below_gate),
                           max_true_px=max(row['true_max_px'] for row in subset), fallback_absrel0=with_fallback, **averaged))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    inputs = parent_inputs([(GEOMETRY, ('roster.json', '*.npz')), (GEOMETRY_DEPTH, ('*.npy',))])
    target = stage_folder('weak', args.attempt)
    with experiment(target, [Path(__file__), CAMERA, TRIANGLE, EVAL, Path(__file__).with_name('summarize.py')],
                    inputs, dict(angular_gate=MAIN_GATE, sigma_xy_px=1., repeats=REPEATS)):
        rows = []
        for scene in load(GEOMETRY / 'roster.json'):
            case = scene['case']
            maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
            with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as data:
                rows.extend(trials(data, maps, scene))
        write_csv(target / 'trials.csv', rows)
        dump(target / 'summary.json', summarize_trials(rows))
        print(len(rows), 'weak-parallax control rows', flush=True)


if __name__ == '__main__':
    main()
