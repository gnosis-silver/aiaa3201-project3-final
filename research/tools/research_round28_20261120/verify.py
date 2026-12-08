"""Audit camera conventions, support masks, predictions and numerical summaries."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from records import FORMAL, OUT, PROJECT, R20, checked, csv_rows, digest, dump, load, stage_folder

MODES = ('auto', 'given')
NAMES = ('render', 'render-depth', 'capture', 'capture-depth', 'score',
         'virtual', 'virtual-depth', 'virtual-score')


def near(a, b, tol=2.e-8):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


def indexed(rows, fields):
    result = {tuple(row[key] for key in fields): row for row in rows}
    assert len(result) == len(rows), fields
    return result


def lookup_depth(depth, uv):
    return map_coordinates(np.asarray(depth, dtype=np.float64), uv[:, ::-1].T, order=1,
                           mode='constant', cval=np.nan, prefilter=False)


def camera_rays(uv, intrinsic):
    u, v = uv.T
    return np.column_stack(((u - intrinsic[0, 2]) / intrinsic[0, 0],
                            (v - intrinsic[1, 2]) / intrinsic[1, 1], np.ones(len(u))))


def image_coord(points, intrinsic):
    x, y, z = points.T
    return np.column_stack((intrinsic[0, 0] * x / z + intrinsic[0, 2],
                            intrinsic[1, 1] * y / z + intrinsic[1, 2]))


def calc_errors(delta, truth):
    meters = np.sqrt(np.square(delta).sum(axis=1))
    fraction = meters / np.sqrt(np.square(truth).sum(axis=1))
    return dict(median_cm=100. * np.median(meters), p95_cm=100. * np.quantile(meters, .95),
                median_pct=100. * np.median(fraction), p95_pct=100. * np.quantile(fraction, .95),
                x_abs_cm=100. * np.median(np.abs(delta[:, 0])), y_abs_cm=100. * np.median(np.abs(delta[:, 1])),
                z_abs_cm=100. * np.median(np.abs(delta[:, 2])))


def verify_values(record, measures):
    for field, value in measures.items():
        near(float(record[field]), value)


def chosen_points(points, k, q, center):
    moved = np.einsum('ij,ik->kj', q, (points - center).T)
    uv = image_coord(moved, k)
    return uv, moved


def prediction(depth, uv, k, q, center):
    values = lookup_depth(depth, uv)
    assert np.isfinite(values).all()
    local = camera_rays(uv, k) * values[:, None]
    return np.einsum('ij,kj->ki', q, local) + center


def fitted_ratio(first, second, fit):
    log = np.log(first[fit, 2] / second[fit, 2])
    return np.exp(np.median(log))


def plane_angle(first, second):
    def fit(points):
        _, vectors = np.linalg.eigh(np.cov(points.T))
        return vectors[:, 0]

    return np.degrees(np.arccos(np.clip(np.abs(fit(first) @ fit(second)), 0., 1.)))


def audit_synthetic(paths):
    source, estimate, score = [paths[key] for key in ('render', 'render-depth', 'score')]
    scenes = load(source / 'scenes.json')
    scores = indexed(csv_rows(score / 'synthetic.csv'), ('case', 'mode', 'view'))
    checks = indexed(csv_rows(score / 'reference_closure.csv'), ('case', 'view'))
    count, closure = 0, 0.
    unique_points, unique_edges = 0, 0
    for row in scenes:
        case = row['case']
        with (
            np.load(source / f'{case}.npz', allow_pickle=False) as src,
            np.load(estimate / f'{case}.npz', allow_pickle=False) as out,
        ):
            pick = src['common']
            assert pick.sum() == row['common']
            anchor = src['calibration'][pick]
            test = ~anchor
            world = src['xyz'][pick]
            intrinsics, rotations = src['intrinsics'], src['rotations']
            uv0 = src['xy'][pick]
            near(image_coord(world, intrinsics[0]), uv0)
            wall = test & (src['labels'][pick] == 0)
            edges = src['edges'][~src['calibration'][src['edges']].any(axis=1)]
            map_ids = np.cumsum(pick) - 1
            edge0, edge1 = map_ids[edges].T
            truth_order = world[edge0, 2] > world[edge1, 2]
            assert np.unique(uv0, axis=0).shape == uv0.shape
            assert np.unique(edges, axis=0).shape == edges.shape
            unique_points += int(test.sum())
            unique_edges += len(edges)
            for mode in MODES:
                np.testing.assert_array_equal(out[f'{mode}_z'][0], out[f'{mode}_repeat'])
                sequence = out[f'{mode}_z']
                base = prediction(sequence[0], uv0, intrinsics[0], np.eye(3), 0.)
                for view in row['views'][1:]:
                    j = view['view']
                    k, rot = intrinsics[j], rotations[j]
                    near(rot @ rot.T, np.eye(3), 1.e-12)
                    uv, physical = chosen_points(world, k, rot, 0.)
                    exact = camera_rays(uv, k) * physical[:, 2, None]
                    closure = max(closure, np.max(np.linalg.norm(exact @ rot.T - world, axis=1)))
                    future = prediction(sequence[j], uv, k, rot, 0.)
                    coefficient = fitted_ratio(base, future, anchor)
                    measured = calc_errors(future[test] - base[test], world[test])
                    adjusted = calc_errors(coefficient * future[test] - base[test], world[test])
                    first = base[edge0, 2] > base[edge1, 2]
                    second = future[edge0, 2] > future[edge1, 2]
                    stored = scores[case, mode, str(j)]
                    assert int(stored['n']) == int(test.sum())
                    assert int(stored['anchor_n']) == int(anchor.sum())
                    assert int(stored['edge_n']) == len(edges)
                    verify_values(stored, dict(**measured, scale_to_base=coefficient, fitted_pct=adjusted['median_pct'],
                                               wall_angle_deg=plane_angle(base[wall], future[wall]),
                                               first_order_correct_pct=100. * np.mean(first == truth_order),
                                               order_correct_pct=100. * np.mean(second == truth_order),
                                               order_disagreement_pct=100. * np.mean(second != first)))
                    if view['variant'] != 'warp':
                        assert float(checks[case, str(j)]['raster_max_m']) < 1.e-8
                    count += 1
    assert count == len(scores) and closure < 1.e-10
    return dict(synthetic_scored_rows=count, disjoint_evaluation_points=unique_points,
                disjoint_edge_probes=unique_edges, independent_closure_m=float(closure))


def check_depth_patch(depth, uv):
    h, w = depth.shape
    uvx, uvy = uv.T
    inside = (uvx >= 4) & (uvy >= 4) & (uvx < w - 4) & (uvy < h - 4)
    indices = np.rint(uv[inside]).astype(int)
    patch = np.array([depth[y-1:y+2, x-1:x+2] for x, y in indices]).reshape(-1, 9)
    smooth = (np.max(patch, axis=1) - np.min(patch, axis=1)) <= np.maximum(.055, .04 * np.median(patch, axis=1))
    positive = ((patch >= .45) & (patch <= 6.)).all(axis=1)
    inside[inside.copy()] = smooth & positive
    return inside


def audit_capture(paths):
    source = paths['capture']
    previous = {row['clip']: row for row in load(R20 / 'freeze-001/pose_roster.json') if row['kind'] == 'rotation'}
    estimate = paths['capture-depth']
    pairs = load(source / 'pairs.json')
    scores = indexed(csv_rows(paths['score'] / 'capture.csv'), ('clip', 'endpoint', 'support', 'mode'))
    support = indexed(csv_rows(source / 'support.csv'), ('clip', 'endpoint', 'track'))
    pair_groups = defaultdict(list)
    for row in pairs:
        pair_groups[row['clip']].append(row)
    count, tracks = 0, 0
    split_count = defaultdict(int)
    for clip, samples in pair_groups.items():
        with (
            np.load(source / f'{clip}.npz', allow_pickle=False) as src,
            np.load(estimate / f'{clip}.npz', allow_pickle=False) as out,
        ):
            k = src['intrinsics'][0]
            measured_depth = src['registered_depth']
            trajectories = src['xy']
            for row in samples:
                j = row['view']
                initial = previous[clip]['frames'][0]
                final = previous[clip]['frames'][row['endpoint']]
                initial_cam = np.asarray(initial['camera_to_world'])
                rotation = initial_cam.T @ np.asarray(final['camera_to_world'])
                center = initial_cam.T @ (np.asarray(final['pos_world_m']) - initial['pos_world_m'])
                near(rotation, src['rotations'][j])
                near(center, src['centers'][j])
                near(np.linalg.norm(center), row['translation_m'])
                near(np.degrees(Rotation.from_matrix(rotation).magnitude()), row['angle_deg'])
                uv0, uv1 = trajectories[0], trajectories[j]
                z0, z1 = src[f'z0_{j}'], src[f'z1_{j}']
                local0 = camera_rays(uv0, k) * z0[:, None]
                local1 = camera_rays(uv1, k) * z1[:, None]
                first_at_second = (local0 - center) @ rotation
                second_at_first = local1 @ rotation.T + center
                geometric = check_depth_patch(measured_depth[0], uv0) & check_depth_patch(measured_depth[j], uv1)
                geometric &= (first_at_second[:, 2] > .25) & (second_at_first[:, 2] > .25)
                pair_err = np.full((len(uv0), 2), np.inf)
                pair_err[geometric, 0] = np.linalg.norm(image_coord(first_at_second[geometric], k) - uv1[geometric], axis=1)
                pair_err[geometric, 1] = np.linalg.norm(image_coord(second_at_first[geometric], k) - uv0[geometric], axis=1)
                geometric &= np.abs(first_at_second[:, 2] - z1) <= np.maximum(.05, .035 * z1)
                geometric &= np.abs(second_at_first[:, 2] - z0) <= np.maximum(.05, .035 * z0)
                for width, mask in ((2, 'full_support'), (1, 'strict_support')):
                    keep = geometric & (pair_err <= width).all(axis=1)
                    np.testing.assert_array_equal(keep, src[f'{mask}_{j}'])
                    field = 'accepted' if width == 2 else 'strict'
                    for present, tid in zip(keep, src['ids'], strict=True):
                        assert str(bool(present)) == support[clip, str(row['endpoint']), str(tid)][field]
                    tracks += int(keep.sum())
                    for mode in ('rgbd', *MODES):
                        stored = scores[clip, str(row['endpoint']), f'{width}px', mode]
                        assert int(stored['n']) == int(keep.sum())
                        assert stored['scoreable'] == str(bool(keep.sum() >= 8))
                        if keep.sum() >= 8:
                            p0, p1 = local0[keep], second_at_first[keep]
                            if mode != 'rgbd':
                                p0 = prediction(out[f'{mode}_z'][0], uv0[keep], k, np.eye(3), 0.)
                                p1 = prediction(out[f'{mode}_z'][j], uv1[keep], k, rotation, center)
                            verify_values(stored, calc_errors(p1 - p0, local0[keep]))
                            split_count[f'{width}px_{mode}'] += 1
                        else:
                            assert not stored['median_pct']
                        count += 1
    assert count == len(scores)
    return dict(real_scored_rows=count, retained_track_checks=tracks, real_support_scored=dict(split_count))


def audit_virtual(paths):
    inputs, estimated, scoring = [paths[key] for key in ('virtual', 'virtual-depth', 'virtual-score')]
    by_scene = load(inputs / 'scenes.json')
    scores = indexed(csv_rows(scoring / 'virtual.csv'), ('clip', 'mode', 'angle'))
    count, points = 0, 0
    for item in by_scene:
        case = item['clip']
        with (
            np.load(paths['capture'] / f'{case}.npz', allow_pickle=False) as native,
            np.load(inputs / f'{case}.npz', allow_pickle=False) as src,
            np.load(estimated / f'{case}.npz', allow_pickle=False) as out,
        ):
            xyz = src['xyz']
            grid = src['xy']
            fit = src['calibration']
            assert len(xyz) == item['points'] and fit.any() and not fit.all()
            near(image_coord(xyz, native['intrinsics'][0]), src['source_xy'])
            reference_depth = lookup_depth(native['registered_depth'][0], src['source_xy'])
            near(reference_depth, xyz[:, 2])
            for mode in MODES:
                k = src['intrinsics'][0]
                first = prediction(out[f'{mode}_z'][0], grid, k, np.eye(3), 0.)
                for j, angle in enumerate((-8, 8), 1):
                    q = src['rotations'][j]
                    near(Rotation.from_matrix(q).as_rotvec(degrees=True), (0, angle, 0))
                    uv, _ = chosen_points(xyz, k, q, 0.)
                    second = prediction(out[f'{mode}_z'][j], uv, k, q, 0.)
                    coef = fitted_ratio(first, second, fit)
                    score = scores[case, mode, str(angle)]
                    verify_values(score, dict(**calc_errors(second[~fit] - first[~fit], xyz[~fit]), scale=coef,
                                              fitted_pct=calc_errors(coef * second[~fit] - first[~fit], xyz[~fit])['median_pct'],
                                              aligned_reference_pct=calc_errors(coef * second[~fit] - xyz[~fit],
                                                                                xyz[~fit])['median_pct']))
                    assert int(score['n']) == int((~fit).sum())
                    count += 1
            points += int((~fit).sum())
    assert count == len(scores)
    return dict(virtual_scored_rows=count, virtual_holdout_points=points)


def audit_summary(paths):
    summary = load(paths['score'] / 'summary.json')
    metrics = ('median_pct', 'median_cm', 'p95_pct')
    results = []
    for folder, stem, rows, fields in (
        (paths['score'], 'synthetic', summary['synthetic'], ('mode', 'axis', 'abs_deg', 'variant')),
        (paths['score'], 'capture', summary['real'], ('mode', 'support')),
        (paths['virtual-score'], 'virtual', load(paths['virtual-score'] / 'summary.json'), ('mode',)),
    ):
        values = csv_rows(folder / f'{stem}.csv')
        for row in values:
            if 'deg' in row:
                row['abs_deg'] = str(abs(int(row['deg'])))
        for aggregate in rows:
            group = [item for item in values if all(item[key] == str(aggregate[key]) for key in fields) and item['median_pct']]
            assert len(group) == aggregate['pairs']
            for field in metrics:
                if field in aggregate:
                    near(np.median([float(item[field]) for item in group]), aggregate[field])
            if 'fitted_pct' in aggregate:
                near(np.median([float(item['fitted_pct']) for item in group]), aggregate['fitted_pct'])
        results.extend(rows)
    return len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in NAMES:
        parser.add_argument(f'--{name}-attempt', type=int, default=2 if name in ('virtual', 'virtual-score') else 1)
    args = parser.parse_args()
    paths = {name: stage_folder(name, getattr(args, name.replace('-', '_') + '_attempt')) for name in NAMES}
    destination = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not destination.exists()
    stages = {name: checked(folder) for name, folder in paths.items()}
    for name in ('render', 'capture', 'virtual'):
        assert stages[name]['end'] <= stages[name + '-depth']['start']
    expected = load(FORMAL / 'QA.json')
    assert expected['status'] == 'passed' and expected['sample_count'] == 654
    for name, field in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL / name) == expected[field]
    checks = [audit_synthetic(paths), audit_capture(paths), audit_virtual(paths)]
    bound_files = [Path(__file__), FORMAL / 'QA.json', *(path / 'run.json' for path in paths.values())]
    merged = {key: value for entry in checks for key, value in entry.items()}
    qa = dict(status='passed', **merged, summary_groups=audit_summary(paths),
              official_test_receipts_checked=True,
              sha256={file.relative_to(PROJECT).as_posix(): digest(file) for file in bound_files})
    dump(destination, qa)
    print(merged)


if __name__ == '__main__':
    main()
