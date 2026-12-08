"""Fit scale on candidate anchors and evaluate disjoint points."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from records import CAMERA_MATH, HERE, bound, dump, load, running, stage_folder, write_csv
from camera_math import backproject, bilinear, in_camera, in_reference
from triangulate import GATES, MAIN_GATE, MINIMUM, triangulate

NOISE = (0., .5, 1.)
REPEATS = 12
PARALLAX_BINS = ((0., 2.), (2., 4.), (4., 8.), (8., 16.), (16., np.inf))
METHODS = ('raw', 'pred_alignment', 'triangulated', 'oracle_same', 'oracle_all')


def median(x):
    return float(np.median(x)) if len(x) else None


def scale_to(model, reference):
    return float(np.exp(np.median(np.log(reference) - np.log(model))))


def depth_errors(p0, p1, z0, z1, uv0, uv1, k, rotation, center):
    p0_xyz = backproject(uv0, p0, k)
    p1_xyz = in_reference(backproject(uv1, p1, k), rotation, center)
    reference = np.linalg.norm(backproject(uv0, z0, k), axis=1)
    a = np.abs(p0 - z0) / z0
    b = np.abs(p1 - z1) / z1
    inverse = 100. / reference
    return dict(
        absrel0=100. * float(a.mean()), absrel1=100. * float(b.mean()),
        medianrel0=100. * median(a), medianrel1=100. * median(b),
        mae0_cm=100. * float(np.abs(p0 - z0).mean()), mae1_cm=100. * float(np.abs(p1 - z1).mean()),
        over10_0=100. * float((a > .1).mean()), over10_1=100. * float((b > .1).mean()),
        cross_pct=median(np.linalg.norm(p1_xyz - p0_xyz, axis=1) * inverse))


def fit_and_score(u0, u1, k, rotation, center, depth_maps, anchor, evaluate, z0, z1,
                  evaluation_u1=None, metric_center=None, clean_anchor=None, thresholds=GATES):
    # All pose-based measurements are computed before consulting any reference values.
    metric_center = center if metric_center is None else metric_center
    fitting_uv0, fitting_uv1 = u0[anchor], u1[anchor]
    model0, model1 = bilinear(depth_maps[0], fitting_uv0), bilinear(depth_maps[1], fitting_uv1)
    base_as_second = in_camera(backproject(fitting_uv0, model0, k), rotation, metric_center)[:, 2]
    aligned = base_as_second > 0.
    pair_scale = scale_to(model1[aligned], base_as_second[aligned]) if aligned.sum() >= MINIMUM else None
    geometry = triangulate(fitting_uv0, fitting_uv1, k, rotation, metric_center)

    at_truth = np.ones(len(model0), dtype=bool) if clean_anchor is None else clean_anchor
    a0, a1 = z0[anchor], z1[anchor]
    endpoints = u1 if evaluation_u1 is None else evaluation_u1
    test0, test1 = u0[evaluate], endpoints[evaluate]
    eval0, eval1 = bilinear(depth_maps[0], test0), bilinear(depth_maps[1], test1)
    ref0, ref1 = z0[evaluate], z1[evaluate]
    scoreable = len(eval0) >= MINIMUM
    measured = {}

    def assess(scales):
        if scales is None or not scoreable:
            return None
        if scales not in measured:
            measured[scales] = depth_errors(scales[0] * eval0, scales[1] * eval1,
                                            ref0, ref1, test0, test1, k, rotation, center)
        return measured[scales]

    rows = []
    for threshold in thresholds:
        selected = geometry.accepted(threshold)
        used = selected & at_truth
        scale = (scale_to(model0[selected], geometry.first_z[selected]),
                 scale_to(model1[selected], geometry.second_z[selected])) if selected.sum() >= MINIMUM else None
        oracle_same = (scale_to(model0[used], a0[used]), scale_to(model1[used], a1[used])) if used.sum() >= MINIMUM else None
        oracle_all = (scale_to(model0[at_truth], a0[at_truth]),
                      scale_to(model1[at_truth], a1[at_truth])) if at_truth.sum() >= MINIMUM else None
        depth_valid = geometry.first_z[used]
        point_error = 100. * np.abs(depth_valid - a0[used]) / a0[used]
        scene = dict(gate_px=threshold, anchor_pool=len(model0), anchors=int(selected.sum()),
                     scored_anchors=int(used.sum()), reference_pool=int(at_truth.sum()),
                     test_points=len(eval0), geometrically_valid=int(np.isfinite(geometry.first_z).sum()),
                     pose_degenerate=bool(np.linalg.norm(metric_center) < 1.e-9), scale_supported=scale is not None,
                     anchor_error_pct=median(point_error), anchor_parallax_px=median(geometry.parallax[selected]),
                     reference_scale0=oracle_same[0] if oracle_same else None,
                     reference_scale1=oracle_same[1] if oracle_same else None)
        candidates = ((1., 1.), (1., pair_scale) if pair_scale else None, scale, oracle_same, oracle_all)
        for method, factors in zip(METHODS, candidates, strict=True):
            scores = assess(factors)
            rows.append(dict(**scene, method=method, scale0=factors[0] if factors else None,
                             scale1=factors[1] if factors else None, scoreable=scores is not None, **(scores or {
                                 key: None for key in ('absrel0', 'absrel1', 'medianrel0', 'medianrel1', 'mae0_cm',
                                                       'mae1_cm', 'over10_0', 'over10_1', 'cross_pct')})))

        if threshold == MAIN_GATE and scoreable and scale is not None:
            depth_bins = np.quantile(ref0, (.25, .75))
            for side, take in (('near', ref0 <= depth_bins[0]), ('far', ref0 >= depth_bins[1])):
                scores = tuple(float((np.abs(coeff * eval0[take] - ref0[take])/ref0[take]).mean() * 100.)
                               for coeff in (1., scale[0]))
                rows[-3][f'{side}_raw_absrel0'] = scores[0]
                rows[-3][f'{side}_tri_absrel0'] = scores[1]
    for row in rows:
        for band in ('near', 'far'):
            for method in ('raw', 'tri'):
                row.setdefault(f'{band}_{method}_absrel0', None)
    return rows, geometry


def noise_vectors(case, size):
    seed = 32012900 + int(case.split('-')[-1])
    return np.random.default_rng(seed).normal(size=(REPEATS, size, 2))


def point_bins(tri, truth, reference, case, meta, sigma, repeat):
    # Bin by noiseless geometry on the exact same anchors, keeping rejected points in the denominator.
    coverage = tri.accepted(MAIN_GATE)
    errors = 100. * np.abs(tri.first_z - reference) / reference
    rows = []
    for low, high in PARALLAX_BINS:
        use = (truth >= low) & (truth < high)
        passed = use & coverage
        if use.any():
            rows.append(dict(case=case, **meta, noise_px=sigma, repeat=repeat, low_px=low,
                             high_px=high if np.isfinite(high) else 'inf', candidates=int(use.sum()),
                             accepted=int(passed.sum()), error_pct=median(errors[passed])))
    return rows


def score_synthetic(path, roster, predicted):
    name = roster['case']
    with np.load(path, allow_pickle=False) as source:
        uv, depth, k, centers, rotations, anchor = (source[key] for key in ('uv', 'z', 'k', 'center', 'rotation', 'anchor'))
    output = np.load(predicted, allow_pickle=False)
    perturb = noise_vectors(name, len(anchor))
    out, bins, bias = [], [], []
    biases = (.90, 1.10)
    for meta in roster['views']:
        j = meta['view']
        geometry = triangulate(uv[0, anchor], uv[j, anchor], k, rotations[j], centers[j])
        if meta['motion'] == 'rotation':
            assert not np.isfinite(geometry.first_z).any()
        else:
            np.testing.assert_allclose(geometry.first_z, depth[0, anchor], atol=2.e-7, rtol=0.)
        for sigma in NOISE:
            repeats = 1 if sigma == 0. else REPEATS
            for i in range(repeats):
                altered = uv[j] + perturb[i] * sigma
                scores, triangulation = fit_and_score(uv[0], altered, k, rotations[j], centers[j],
                                                      (output[0], output[j]), anchor, ~anchor, depth[0], depth[j],
                                                      evaluation_u1=uv[j])
                entry = dict(case=name, family=roster['family'], **meta, noise_px=sigma, repeat=i)
                out.extend(dict(**entry, **row) for row in scores)
                bins.extend(point_bins(triangulation, geometry.parallax, depth[0, anchor], name, meta, sigma, i))
        if meta['baseline_m'] == .20:
            for factor in biases:
                table, _ = fit_and_score(uv[0], uv[j], k, rotations[j], centers[j], (output[0], output[j]),
                                         anchor, ~anchor, depth[0], depth[j], metric_center=centers[j] * factor,
                                         thresholds=(MAIN_GATE,))
                bias.extend(dict(case=name, **meta, assumed_baseline_ratio=factor, **row)
                            for row in table if row['method'] == 'triangulated')
    return out, bins, bias


def photo_score(pairs, folder, predicted):
    path = pairs[0]['clip']
    output = np.load(predicted/f'{path}.npy', allow_pickle=False)
    out = []
    with np.load(folder/f'{path}.npz', allow_pickle=False) as inputs:
        xy, k, rotations, centers, split = (inputs[key] for key in ('xy', 'intrinsics', 'rotations', 'centers', 'anchor'))
        for pair in pairs:
            j = pair['view']
            support = inputs[f'full_support_{j}']
            anchor = split & ((xy[0] >= 3.) & (xy[0] < [332., 220.])).all(axis=1)
            anchor &= ((xy[j] >= 3.) & (xy[j] < [332., 220.])).all(axis=1)
            evaluate = ~split & support
            reference0, reference1 = (inputs[f'z{i}_{j}'] for i in (0, 1))
            rows, _ = fit_and_score(xy[0], xy[j], k[0], rotations[j], centers[j], (output[0], output[j]),
                                    anchor, evaluate, reference0, reference1, clean_anchor=support[anchor])
            out.extend(dict(**pair, **row) for row in rows)
    return out


def group(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


CORE_METRICS = ('absrel0', 'absrel1', 'cross_pct', 'mae0_cm', 'mae1_cm', 'anchor_error_pct', 'anchors', 'anchor_parallax_px',
                'near_raw_absrel0', 'near_tri_absrel0', 'far_raw_absrel0', 'far_tri_absrel0')


def aggregate(rows, keys, equal_scene=False):
    result = []
    for key, subset in group(rows, keys).items():
        scored = [row for row in subset if row['scoreable']]
        same_scene = group(scored, ('case',)) if equal_scene else {(): scored}
        metrics = {}
        for name in CORE_METRICS:
            samples = [median([row[name] for row in rows if row[name] is not None]) for rows in same_scene.values()]
            metrics[name] = median([v for v in samples if v is not None])
        result.append(dict(zip(keys, key), total=len(subset), scored=len(scored), **metrics))
    return result


def paired_real(rows):
    keys = ('clip', 'endpoint', 'gate_px')
    cases = group(rows, keys)
    reports = []
    for gate in GATES:
        for name in ('all', 'push', 'rotation'):
            table = []
            for _, options in cases.items():
                result = {r['method']: r for r in options}
                chosen = result['triangulated']
                if chosen['gate_px'] != gate or not chosen['scoreable'] or (name != 'all' and chosen['kind'] != name):
                    continue
                table.append(result)
            stats = {}
            for method in METHODS:
                valid = [r[method] for r in table if r[method]['scoreable']]
                stats[method] = dict(n=len(valid), **{field: median([r[field] for r in valid])
                                                     for field in ('absrel0', 'absrel1', 'cross_pct')})
            wins0 = sum(r['triangulated']['absrel0'] < r['raw']['absrel0'] for r in table)
            wins1 = sum(r['triangulated']['absrel1'] < r['raw']['absrel1'] for r in table)
            reports.append(dict(gate_px=gate, group=name, pairs=len(table), wins0=wins0, wins1=wins1,
                                sequences=len({row['raw']['sequence'] for row in table}),
                                measurements=stats))
    return reports


def pooled_bins(rows):
    pick = [r for r in rows if r['motion'] != 'rotation']
    fields = ('noise_px', 'low_px', 'high_px')
    results = []
    for key, selected in group(pick, fields).items():
        cand = sum(r['candidates'] for r in selected)
        passed = sum(r['accepted'] for r in selected)
        errors = [r['error_pct'] for r in selected if r['error_pct'] is not None]
        results.append(dict(zip(fields, key), candidates=cand, accepted=passed,
                            acceptance=100.*passed/cand, median_of_nonempty_sets=median(errors)))
    return sorted(results, key=lambda r: (r['noise_px'], r['low_px']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in ('geometry', 'geometry-depth', 'capture', 'capture-depth'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    folders = {name: stage_folder(name, getattr(args, name.replace('-', '_') + '_attempt'))
               for name in ('geometry', 'geometry-depth', 'capture', 'capture-depth')}
    sources = [Path(__file__), HERE/'triangulate.py', CAMERA_MATH]
    input_paths = [path for folder in folders.values() for path in bound(folder)]
    for name in ('geometry', 'capture'):
        assert load(folders[f'{name}-depth']/'configuration.json')['source'] == folders[name].name
    target = stage_folder('score', args.attempt)
    with running(target, sources, input_paths, {name: folder.name for name, folder in folders.items()}):
        results, bins, bias = [], [], []
        for scene in load(folders['geometry']/'roster.json'):
            name = scene['case']
            table, samples, perturbations = score_synthetic(folders['geometry']/f'{name}.npz', scene,
                                                          folders['geometry-depth']/f'{name}.npy')
            results.extend(table)
            bins.extend(samples)
            bias.extend(perturbations)
            print(name, len(table), flush=True)
        real = []
        for (clip,), subset in group(load(folders['capture']/'roster.json'), ('clip',)).items():
            real.extend(photo_score(subset, folders['capture'], folders['capture-depth']))
        write_csv(target/'synthetic.csv', results)
        write_csv(target/'parallax_bins.csv', bins)
        write_csv(target/'baseline_bias.csv', bias)
        write_csv(target/'capture.csv', real)
        by_group = aggregate(results, ('motion', 'baseline_m', 'noise_px', 'gate_px', 'method'), equal_scene=True)
        dump(target/'summary.json', dict(synthetic=by_group, real=paired_real(real), parallax=pooled_bins(bins)))


if __name__ == '__main__':
    main()
