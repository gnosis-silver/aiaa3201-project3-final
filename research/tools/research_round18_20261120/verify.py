"""Audit the pinhole identities, track fits, noisy comparisons and raw model scores."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from run import OUTPUT, ROOT, checked_outputs, dev_core, doc, fingerprints, stage_path
from scene import array_hash


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def compare(value, expected):
    if expected is None:
        assert value in (None, '')
    else:
        np.testing.assert_allclose(float(value), expected, atol=1e-9, rtol=1e-9)


def audit_receipts(geometry, replay):
    sources = []
    for folder in (geometry, replay):
        checked_outputs(folder)
        record = doc(folder / 'run.json')
        source = record['source_sha256']
        for key, digest in source.items():
            assert dev_core.legacy.sha(folder / 'source_snapshot' / key) == digest
        sources.append(source)
    for key in sources[0]:
        if not key.endswith('/run.py'):
            assert sources[0][key] == sources[1][key]
    record = doc(replay / 'run.json')
    assert fingerprints(ROOT / name for name in record['input_sha256']) == record['input_sha256']
    for name, digest in checked_outputs(geometry).items():
        assert record['input_sha256'][name] == digest
    assert doc(geometry / 'run.json')['ended_utc'] <= record['started_utc']


def audit_simulation(path):
    rows = read_rows(path)
    settings = product((.05, .10, .25, .50, 1., 1.5), (.3, .6, .9), (0, .5, 1, 2), (0, .5, .8))
    rng = np.random.default_rng(32012018)
    coordinates = np.array(list(product((-30., -15., 0., 15., 30.), (-36., -12., 12., 36.))))
    for row, (gap, push, noise, fraction) in zip(rows, settings, strict=True):
        assert (gap, push, noise, fraction) == tuple(float(row[key]) for key in ('gap_m', 'travel_m', 'noise_px', 'hidden_fraction'))
        kept = round(20 * (1 - fraction))
        assert int(row['near_points']) == kept and int(row['far_points']) == 20
        assert int(row['calibration_zoom']) == int(row['evaluated_per_motion']) == 400
        factors = [1. / (1. - push / depth) for depth in (4., 4. - gap)]

        def fit(n, scale):
            a, b = rng.normal(0, noise, size=(2, 400, n, 2))
            x, y = coordinates[:n] + a, scale * coordinates[:n] + b
            total_x, total_y = x.sum(axis=1), y.sum(axis=1)
            cov = np.einsum('nkd,nkd->n', x, y) - np.einsum('nd,nd->n', total_x, total_y) / n
            var = np.einsum('nkd,nkd->n', x, x) - np.einsum('nd,nd->n', total_x, total_x) / n
            return cov / var

        def auc(a, b):
            z = np.sort(a)
            return np.mean((np.searchsorted(z, b, side='left') + np.searchsorted(z, b, side='right')) / (2 * len(z)))

        f, n = factors
        null = np.log(fit(kept, f) / fit(20, f))
        zf, pf = fit(20, f), fit(20, f)
        zd, pd = np.log(fit(kept, f) / zf), np.log(fit(kept, n) / pf)
        threshold = np.percentile(null, 95)
        for key, value in dict(true_far_growth_pct=100 * (f - 1), true_near_growth_pct=100 * (n - 1),
                               true_difference_log=np.log(n / f), threshold_log=threshold,
                               differential_auc=auc(zd, pd), far_only_auc=auc(zf, pf),
                               zoom_false_positive=np.mean(zd > threshold), push_detected=np.mean(pd > threshold)).items():
            compare(row[key], value)
    return len(rows)


def audit_clips(folder):
    cases = doc(folder / 'clips.json')
    expected = [(None, 0)] + [(gap, layout) for layout in range(6) for gap in (.05, .10, .25, .50, 1., 1.5)]
    times = np.clip((np.arange(32) - 5) / 21, 0, 1)
    displacement = .6 * times * times * (3 - 2 * times)
    initial_zoom = {}
    for spec, (gap, layout) in zip(cases, expected, strict=True):
        assert (spec['gap_m'], spec['appearance']) == (gap, layout)
        assert spec['replay'] == (gap in (None, .50, 1.50))
        buffers = []
        for mode in ('zoom', 'push'):
            meta = spec['files'][mode]
            with np.load(folder / 'clips' / meta['path'], allow_pickle=False) as stream:
                rgb, regions, f, d = (stream[k] for k in ('rgb', 'regions', 'focal_px', 'travel_m'))
            assert rgb.shape == (32, 224, 336, 3) and rgb.dtype == np.uint8
            assert regions.shape == rgb.shape[:-1] and regions.dtype == np.uint8
            np.testing.assert_allclose(d, displacement if mode == 'push' else 0.)
            np.testing.assert_allclose(f, 280. if mode == 'push' else 280. * 4. / (4. - displacement))
            np.testing.assert_allclose(f / (4. - d), 280. / (4. - displacement))
            assert [array_hash(frame) for frame in rgb] == meta['per_frame_sha256']
            assert array_hash(rgb) == meta['rgb_sha256']
            for layer in ([1] if gap is None else [1, 2]):
                assert np.all(np.count_nonzero(regions == layer, axis=(1, 2)) >= 4000)
            if gap is None:
                assert not np.any(regions == 2)
            elif mode == 'zoom':
                prior = initial_zoom.setdefault(layout, meta['rgb_sha256'])
                assert prior == meta['rgb_sha256']
            buffers.append((rgb, regions, f, d))
        (zr, zm, zf, zd), (pr, pm, pf, pd) = buffers
        equal = np.flatnonzero((zr == pr).all(axis=(1, 2, 3))).tolist()
        assert equal == spec['equal_rgb_frames'] == list(range(32 if gap is None else 6))
        far = zm == 1
        assert np.array_equal(pm == 1, far) and np.array_equal(zr[far], pr[far])
        if gap is None:
            assert (4. - zd[-1], 4. - pd[-1]) == (4., 3.4)
        else:
            assert np.array_equal(zm[0], pm[0])
            near_z, near_p = (zf[-1] / (4. - gap - zd[-1]), pf[-1] / (4. - gap - pd[-1]))
            assert near_p > near_z
    return cases


def fitted_scale(first, last):
    x, y = first.T
    zero, one = np.zeros(len(x)), np.ones(len(x))
    blocks = np.concatenate((np.column_stack((x, one, zero)), np.column_stack((y, zero, one))))
    return np.linalg.lstsq(blocks, last.T.ravel(), rcond=None)[0]


def audit_tracks(folder):
    tracks, estimates = read_rows(folder / 'rgb_tracks.csv'), read_rows(folder / 'rgb_estimates.csv')
    keys = {(r['case'], r['mode'], r['layer']) for r in tracks}
    actual = {}
    for r in estimates:
        scales = {}
        for layer, layer_id in (('far', 1), ('near', 2)):
            k = r['case'], r['mode'], layer
            points = [p for p in tracks if (p['case'], p['mode'], p['layer']) == k]
            assert len(points) == int(r[layer + '_surviving']) <= int(r[layer + '_initial_corners'])
            assert [int(p['point_id']) for p in points] == list(range(len(points)))
            if points:
                keys.remove(k)
            chosen = np.zeros(len(points), dtype=bool)
            final_scale, error = None, None
            if points:
                a, b = np.split(np.array([[float(p[f]) for f in ('u0', 'v0', 'u1', 'v1')] for p in points]), 2, axis=1)
                with np.load(folder / 'clips' / f"{r['case']}-{r['mode']}.npz", allow_pickle=False) as clip:
                    region = clip['regions'][0]
                ua, va = a.astype(int).T
                assert np.all(region[va, ua] == layer_id)
                if len(points) >= 8:
                    initial, *_ = fitted_scale(a, b)
                    delta = b - initial * a
                    chosen = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) <= 1.25
                    if chosen.sum() >= 8:
                        final_scale, *offset = fitted_scale(a[chosen], b[chosen])
                        error = np.median(np.linalg.norm(b[chosen] - final_scale * a[chosen] - offset, axis=1))
            assert np.array_equal(chosen, [p['inlier'] == 'True' for p in points])
            assert chosen.sum() == int(r[layer + '_inliers'])
            compare(r[layer + '_scale'], final_scale)
            compare(r[layer + '_median_residual_px'], error)
            scales[layer] = final_scale
        x, y = scales['near'], scales['far']
        differential = np.log(x) - np.log(y) if x is not None and y is not None else None
        compare(r['differential_log'], differential)
        actual[r['case'], r['mode']] = (differential, y, float(r['gap_m']) if r['gap_m'] else None)
    assert not keys
    for row in doc(folder / 'result.json')['rgb_by_gap']:
        valid = []
        candidates = [case for (case, mode), value in actual.items() if value[2] == row['gap_m'] and mode == 'zoom']
        for case in candidates:
            z, p = actual[case, 'zoom'], actual[case, 'push']
            if z[0] is not None and p[0] is not None:
                valid.append((z[0], p[0], abs(np.log(p[1]) - np.log(z[1]))))
        z_values, p_values, d_values = np.array(valid).T
        assert row['pairs'] == len(candidates) and row['paired_tracks'] == len(valid)
        assert row['push_higher'] == int(np.sum(p_values > z_values))
        for key, value in dict(median_zoom_log=np.median(z_values), median_push_log=np.median(p_values),
                               median_paired_difference_log=np.median(p_values - z_values),
                               median_far_only_absolute_difference_log=np.median(d_values)).items():
            compare(row[key], value)
    return len(tracks), len(estimates)


def audit_model_outputs(geometry, replay, cases):
    trajectories = {(r['case'], r['mode'], r['model'], int(r['frame'])): r for r in read_rows(replay / 'model_frames.csv')}
    endpoints = {(r['case'], r['mode'], r['model']): r for r in read_rows(replay / 'model_endpoints.csv')}
    identities = {(r['case'], r['model']): r for r in read_rows(replay / 'output_identities.csv')}
    measures = {}
    vda_prefix_changes = 0
    for spec in (case for case in cases if case['replay']):
        case, gap = spec['case'], spec['gap_m']
        by_mode = {}
        for mode in ('zoom', 'push'):
            name = spec['files'][mode]['path']
            with np.load(geometry / 'clips' / name, allow_pickle=False) as clip:
                labels, travel = clip['regions'], clip['travel_m']
            with np.load(replay / 'predictions' / name, allow_pickle=False) as values:
                by_mode[mode] = {owner: values[owner] for owner in ('DAv2', 'VDA')}
            for owner, maps in by_mode[mode].items():
                assert maps.shape == labels.shape and maps.dtype == np.float32 and np.isfinite(maps).all()
                if gap is None:
                    continue
                contrast = []
                for frame, (depth, region, movement) in enumerate(zip(maps, labels, travel, strict=True)):
                    r = trajectories.pop((case, mode, owner, frame))
                    near, far = [float(np.quantile(depth[region == layer], .5)) for layer in (2, 1)]
                    zn, zf = 4. - gap - movement, 4. - movement
                    contrast.append(near - far)
                    for key, value in dict(near_output=near, far_output=far, contrast=near - far, near_z_m=zn, far_z_m=zf,
                                           true_contrast_per_m=1 / zn - 1 / zf).items():
                        compare(r[key], value)
                first, last = np.median(contrast[:6]), np.median(contrast[-6:])
                travel_last = travel[-1]
                change = last / first - 1 if min(first, last) > 0 else None
                true_factor = (4 * (4 - gap)) / ((4 - travel_last) * (4 - gap - travel_last))
                r = endpoints.pop((case, mode, owner))
                for key, value in dict(first_contrast=first, last_contrast=last, contrast_log_ratio=np.log1p(change) if change is not None else None,
                                       contrast_percent_change=100 * change if change is not None else None,
                                       order_correct_frames=sum(x > 0 for x in contrast), true_log_ratio=np.log(true_factor)).items():
                    compare(r[key], value)
                measures[owner, gap, case, mode] = change
        for owner in ('DAv2', 'VDA'):
            z, p = [by_mode[mode][owner] for mode in ('zoom', 'push')]
            r = identities.pop((case, owner))
            assert array_hash(z) == r['zoom_output_sha256'] and array_hash(p) == r['push_output_sha256']
            difference = np.abs(z - p)
            prefix = float(difference[:6].max())
            compare(r['prefix_max_abs'], prefix)
            compare(r['full_max_abs'], difference.max())
            assert (r['identical_prefix'] == 'True') == bool(prefix == 0)
            if owner == 'DAv2':
                assert prefix == 0
            if gap is None:
                assert np.array_equal(z, p)
            elif owner == 'VDA':
                vda_prefix_changes += int(prefix > 0)
    assert not trajectories and not endpoints and not identities

    for r in read_rows(replay / 'model_summary.csv'):
        model, gap = r['model'], float(r['gap_m'])
        pairs = list((measures[model, gap, case['case'], 'zoom'], measures[model, gap, case['case'], 'push'])
                     for case in cases if case['gap_m'] == gap)
        z = [x for x, _ in pairs if x is not None]
        p = [y for _, y in pairs if y is not None]
        deltas = [np.log1p(y) - np.log1p(x) for x, y in pairs if x is not None and y is not None]
        true_change = 100 * (4 * (4 - gap) / (3.4 * (3.4 - gap)) - 1)
        for key, value in dict(pairs=len(pairs), scoreable_pairs=len(deltas), zoom_scoreable=len(z), push_scoreable=len(p),
                               push_higher=sum(x > 0 for x in deltas), median_zoom_change_pct=100 * np.median(z),
                               median_push_change_pct=100 * np.median(p), median_push_minus_zoom_log=np.median(deltas),
                               zoom_stable_10pct=sum(abs(x) <= .10 for x in z),
                               push_grows_over_10pct=sum(x > .10 for x in p), push_true_change_pct=true_change).items():
            compare(r[key], value)
    return dict(model_clip_scores=len(measures), model_frame_rows=32 * len(measures), vda_nonidentical_initial_prefix_pairs=vda_prefix_changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-attempt', type=int, default=1)
    parser.add_argument('--replay-attempt', type=int, default=2)
    args = parser.parse_args()
    geometry, replay = stage_path('geometry', args.geometry_attempt), stage_path('replay', args.replay_attempt)
    audit_receipts(geometry, replay)
    cells = audit_simulation(geometry / 'simulation.csv')
    cases = audit_clips(geometry)
    tracks, track_estimates = audit_tracks(geometry)
    model_qa = audit_model_outputs(geometry, replay, cases)

    formal = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    old = doc(formal / 'QA.json')
    assert old['status'] == 'passed' and old['sample_count'] == 654 and old['all_sample_ids_exactly_once']
    for name, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert dev_core.legacy.sha(formal / name) == old[key]
    result = dict(status='passed', utc=dev_core.stamp(), geometry=geometry.name, replay=replay.name,
                  simulation_cells=cells, verified_clip_pairs=len(cases), verified_tracks=tracks,
                  verified_track_estimates=track_estimates, **model_qa, original_654_receipts_verified=True,
                  receipts=fingerprints([geometry / 'run.json', replay / 'run.json', Path(__file__).resolve()]))
    dev_core.dump(OUTPUT / 'DELIVERY_QA.json', result)
    print(f"Verified {len(cases)} clip pairs, {cells} simulation cells, {tracks} RGB tracks, and {model_qa['model_frame_rows']} frame scores.")


if __name__ == '__main__':
    main()
