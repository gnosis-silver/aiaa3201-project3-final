"""Compare repeated geometry on identical physical points and retained RGB-D tracks."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from camera_math import backproject, bilinear, in_camera, in_reference, pixels, project, rays
from predict import MODES
from records import HERE, TOOLS, bound, dump, load, running, stage_folder, write_csv
from synthetic import H, W, surfaces, trace


def norm(array):
    return np.linalg.norm(array, axis=1)


def median(values):
    return float(np.median(values))


def geometry_errors(diff, distance):
    errors = norm(diff)
    return dict(median_cm=100. * median(errors), p95_cm=100. * float(np.percentile(errors, 95)),
                median_pct=100. * median(errors / distance),
                p95_pct=100. * float(np.percentile(errors / distance, 95)),
                x_abs_cm=100. * median(np.abs(diff[:, 0])), y_abs_cm=100. * median(np.abs(diff[:, 1])),
                z_abs_cm=100. * median(np.abs(diff[:, 2])))


def normal(points):
    median_point = points.mean(axis=0)
    delta = points - median_point
    _, _, rotated = np.linalg.svd(delta, full_matrices=False)
    return rotated[-1]


def degrees(u, v):
    c = abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, 0., 1.))))


def sample_prediction(output, mode, view, uv, expected_camera, rotation, translation):
    z = bilinear(output[f'{mode}_z'][view], uv)
    radius = bilinear(output[f'{mode}_radius'][view], uv)
    return in_reference(backproject(uv, z, expected_camera), rotation, translation), radius


def numerical_reference(scene, layout, indices, expected_xyz, uv, exact_view, calib, rotation):
    # Inverse axial depth is affine in image coordinates on each physical plane.
    directions = rays(pixels(W, H), calib) @ rotation.T
    reference, _ = trace(directions, layout)
    sampled = 1. / bilinear(1. / reference, uv)
    reconstructed = in_reference(backproject(uv, sampled, calib), rotation, 0.)
    oracle = norm(reconstructed - expected_xyz)
    exact = norm(in_reference(backproject(uv, exact_view[:, 2], calib), rotation, 0.) - expected_xyz)
    assert len(indices) == len(exact) == len(oracle)
    assert max(exact) < 1.e-10 and max(oracle) < 1.e-8, (scene, float(max(oracle)))
    return max(exact), max(oracle)


def synthetic_case(scene, input_folder, prediction_folder):
    name = scene['case']
    with np.load(input_folder / f'{name}.npz', allow_pickle=False) as src:
        raw = {field: src[field] for field in ('intrinsics', 'rotations', 'xy', 'xyz', 'labels',
                                               'common', 'calibration', 'edges', 'plane_normal')}
    with np.load(prediction_folder / f'{name}.npz', allow_pickle=False) as src:
        output = {field: src[field] for field in src.files}
    common = raw['common']
    xyz, xy = raw['xyz'][common], raw['xy'][common]
    calibrate = raw['calibration'][common]
    evaluate = ~calibrate
    labels = raw['labels'][common]
    wall = evaluate & (labels == 0)
    distance = norm(xyz)
    remap = np.full(len(common), -1, dtype=int)
    remap[common] = np.arange(len(xyz))
    edges = remap[raw['edges']]
    assert (edges >= 0).all()
    edges = edges[(~calibrate[edges]).all(axis=1)]
    a, b = edges.T
    edge_truth = np.sign(xyz[a, 2] - xyz[b, 2])
    assert len(edges) >= 20 and wall.sum() >= 100
    base_k = raw['intrinsics'][0]
    base = {mode: sample_prediction(output, mode, 0, xy, base_k, np.eye(3), 0.) for mode in MODES}
    baseline_edges = {mode: np.sign(base[mode][0][a, 2] - base[mode][0][b, 2]) for mode in MODES}
    layout = surfaces(int(name.split('-')[-1]) - 1)
    rows, source_checks = [], []
    for entry in scene['views']:
        j = entry['view']
        if j == 0:
            continue
        k, r = raw['intrinsics'][j], raw['rotations'][j]
        transformed = in_camera(xyz, r, 0.)
        uv = project(transformed, k)
        if entry['variant'] != 'warp':
            exact, ref = numerical_reference(name, layout, np.flatnonzero(common), xyz, uv, transformed, k, r)
            source_checks.append(dict(case=name, **entry, n=len(xyz), analytical_max_m=float(exact),
                                      raster_max_m=float(ref)))
        wobble = np.abs(transformed[:, 2] - xyz[:, 2])
        for mode in MODES:
            first, first_radius = base[mode]
            second, second_radius = sample_prediction(output, mode, j, uv, k, r, 0.)
            ratio = np.exp(np.median(np.log(first[calibrate, 2]) - np.log(second[calibrate, 2])))
            changes = geometry_errors(second[evaluate] - first[evaluate], distance[evaluate])
            normalized = geometry_errors(second[evaluate] * ratio - first[evaluate], distance[evaluate])
            first_error = geometry_errors(first[evaluate] - xyz[evaluate], distance[evaluate])
            second_error = geometry_errors(second[evaluate] - xyz[evaluate], distance[evaluate])
            k0, k1 = output[f'{mode}_k'][0], output[f'{mode}_k'][j]
            native_order = np.sign(second[a, 2] - second[b, 2])
            first_order = baseline_edges[mode]
            rows.append(dict(case=name, family=scene['family'], mode=mode, **entry, n=int(evaluate.sum()),
                             anchor_n=int(calibrate.sum()), edge_n=len(edges),
                             scale_to_base=float(ratio), fitted_pct=normalized['median_pct'],
                             fitted_cm=normalized['median_cm'], **changes,
                             frame0_ref_pct=first_error['median_pct'], frame1_ref_pct=second_error['median_pct'],
                             frame0_ref_cm=first_error['median_cm'], frame1_ref_cm=second_error['median_cm'],
                             radial_output_drift_pct=100. * median(np.abs(second_radius[evaluate]-first_radius[evaluate])/distance[evaluate]),
                             reference_axis_change_cm=100. * median(wobble[evaluate]),
                             wall_angle_deg=degrees(normal(first[wall]), normal(second[wall])),
                             wall_reference0_deg=degrees(normal(first[wall]), raw['plane_normal']),
                             wall_reference1_deg=degrees(normal(second[wall]), raw['plane_normal']),
                             order_disagreement_pct=100. * float(np.mean(native_order != first_order)),
                             first_order_correct_pct=100. * float(np.mean(first_order == edge_truth)),
                             order_correct_pct=100. * float(np.mean(native_order == edge_truth)),
                             fx0=float(k0[0, 0]), fx1=float(k1[0, 0]), fy0=float(k0[1, 1]), fy1=float(k1[1, 1]),
                             cx0=float(k0[0, 2]), cx1=float(k1[0, 2]), cy0=float(k0[1, 2]), cy1=float(k1[1, 2])))
    repeat = {mode: float(np.max(np.abs(output[f'{mode}_z'][0] - output[f'{mode}_repeat']))) for mode in MODES}
    return rows, source_checks, repeat


def real_case(pairs, inputs, prediction):
    path = f"{pairs[0]['clip']}.npz"
    with np.load(inputs / path, allow_pickle=False) as src, np.load(prediction / path, allow_pickle=False) as output:
        rows = []
        xy = src['xy']
        intrinsics, rotations, centers = (src[field] for field in ('intrinsics', 'rotations', 'centers'))
        for pair in pairs:
            j = pair['view']
            k = intrinsics[0]
            r, c = rotations[j], centers[j]
            for threshold, subset in (('2px', 'full_support'), ('1px', 'strict_support')):
                keep = src[f'{subset}_{j}']
                total = int(keep.sum())
                enough = total >= 8
                out = dict(**pair, support=threshold, n=total, scoreable=enough)
                tags = ('median_cm', 'p95_cm', 'median_pct', 'p95_pct', 'x_abs_cm', 'y_abs_cm', 'z_abs_cm',
                        'frame0_ref_cm', 'frame1_ref_cm', 'frame0_ref_pct', 'frame1_ref_pct')
                for mode in ('rgbd', *MODES):
                    metrics = dict.fromkeys(tags)
                    if enough:
                        uv0, uv1 = xy[0, keep], xy[j, keep]
                        z0, z1 = src[f'z0_{j}'][keep], src[f'z1_{j}'][keep]
                        ref0, ref1 = backproject(uv0, z0, k), in_reference(backproject(uv1, z1, k), r, c)
                        distance = norm(ref0)
                        if mode == 'rgbd':
                            p0, p1 = ref0, ref1
                        else:
                            p0, _ = sample_prediction(output, mode, 0, uv0, k, np.eye(3), 0.)
                            p1, _ = sample_prediction(output, mode, j, uv1, k, r, c)
                        metrics = geometry_errors(p1 - p0, distance)
                        m0 = geometry_errors(p0 - ref0, distance)
                        m1 = geometry_errors(p1 - ref1, norm(ref1 - c))
                        metrics.update(frame0_ref_cm=m0['median_cm'], frame1_ref_cm=m1['median_cm'],
                                       frame0_ref_pct=m0['median_pct'], frame1_ref_pct=m1['median_pct'])
                    rows.append(dict(**out, mode=mode, **metrics))
    return rows


def group_medians(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, data in groups.items():
        result.append(dict(zip(keys, key), pairs=len(data), **{m: median([d[m] for d in data]) for m in metrics}))
    return result


def paired_comparison(rows, first, second, field):
    select = {(r['case'], r['deg'], r['mode'], r['variant']): r[field]
              for r in rows if r['axis'] == 'yaw' and abs(r['deg']) == 16}
    result = {}
    for mode in MODES:
        by_scene = []
        wins = 0
        for scene in sorted({key[0] for key in select}):
            diff = [select[scene, deg, mode, first] - select[scene, deg, mode, second] for deg in (-16, 16)]
            wins += sum(x > 0 for x in diff)
            by_scene.append(np.mean(diff))
        by_scene = np.asarray(by_scene)
        bootstrap = np.random.default_rng(320128).choice(by_scene, size=(6000, len(by_scene))).mean(axis=1)
        result[mode] = dict(mean_paired_difference=float(by_scene.mean()), positive_pairs=int(wins),
                            scenes=len(by_scene), ci95=np.percentile(bootstrap, (2.5, 97.5)).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in ('render', 'render-depth', 'capture', 'capture-depth'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    paths = {name: stage_folder(name, getattr(args, name.replace('-', '_') + '_attempt'))
             for name in ('render', 'render-depth', 'capture', 'capture-depth')}
    files = [path for folder in paths.values() for path in bound(folder)]
    for source in ('render', 'capture'):
        assert load(paths[source + '-depth'] / 'configuration.json')['source'] == paths[source].name
    target = stage_folder('score', args.attempt)
    source_paths = [Path(__file__), HERE / 'camera_math.py', HERE / 'synthetic.py',
                    HERE / 'predict.py', TOOLS / 'research_round18_20261120/scene.py']
    config = {name: folder.name for name, folder in paths.items()}
    with running(target, source_paths, files, config):
        scenes = load(paths['render'] / 'scenes.json')
        synthetic, oracle, repeat = [], [], {}
        for scene in scenes:
            rows, closure, repetitions = synthetic_case(scene, paths['render'], paths['render-depth'])
            synthetic.extend(rows)
            oracle.extend(closure)
            repeat[scene['case']] = repetitions
        assert max(v for checks in repeat.values() for v in checks.values()) < 1.e-6
        pairs = load(paths['capture'] / 'pairs.json')
        real = []
        for clip in dict.fromkeys(pair['clip'] for pair in pairs):
            real.extend(real_case([pair for pair in pairs if pair['clip'] == clip], paths['capture'], paths['capture-depth']))
        write_csv(target / 'synthetic.csv', synthetic)
        write_csv(target / 'reference_closure.csv', oracle)
        write_csv(target / 'capture.csv', real)
        for row in synthetic:
            row['abs_deg'] = abs(row['deg'])
        summary = dict(
            repeat_max_m=max(v for checks in repeat.values() for v in checks.values()),
            reference_max_m=max(item['raster_max_m'] for item in oracle),
            synthetic=group_medians(synthetic, ('mode', 'axis', 'abs_deg', 'variant'),
                                   ('median_cm', 'median_pct', 'p95_pct', 'fitted_pct', 'wall_angle_deg',
                                    'order_disagreement_pct', 'first_order_correct_pct', 'order_correct_pct',
                                    'frame0_ref_pct', 'frame1_ref_pct', 'radial_output_drift_pct',
                                    'reference_axis_change_cm')),
            relative_to_offaxis=paired_comparison(synthetic, 'direct', 'off_axis', 'median_pct'),
            real=group_medians([row for row in real if row['scoreable']], ('support', 'mode'),
                               ('median_cm', 'median_pct', 'p95_pct', 'frame0_ref_cm', 'frame1_ref_cm')),
            synthetic_pairs=len(synthetic), synthetic_layouts=len(scenes), real_pairs=len(pairs))
        dump(target / 'summary.json', summary)
    print(f'Compared {len(synthetic)} synthetic output pairs and {len(pairs)} photographed endpoint pairs.')


if __name__ == '__main__':
    main()
