"""Audit real rosters, coordinate transforms, track fits, and comparison counts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from acquire import ROOT, sha_file
from diagnostic import coordinate_array, good_reference
from measure import CHECKPOINTS, FOCAL_BIASES, METHODS, PIPELINES, automatic_fitter, read_images
from run import DOWNLOADS, OUT, VARIANTS, check_frozen, dev_core, doc, fingerprints, folder_for, rows
from tum import META, freeze_windows, metadata

def same(value, expected, tol=1e-9):
    if expected is None:
        assert value in (None, '')
    else:
        np.testing.assert_allclose(float(value), expected, atol=tol, rtol=1e-9)


def roster_audit(frozen):
    roster = doc(frozen / 'pose_roster.json')
    source = doc(DOWNLOADS)['archives']
    counts = {r['sequence']: r for r in doc(frozen / 'result.json')['sequences']}

    def verify_source(entry):
        name, record = entry
        path = ROOT / record['path']
        assert path.stat().st_size == record['bytes'] and sha_file(path) == record['sha256']
        native = frozen / 'native_inputs' / name
        inputs = {filename: (native / filename).read_bytes() for filename in META}
        assert metadata(name) == inputs
        selection, counter = freeze_windows(name, inputs)
        assert selection == [clip for clip in roster if clip['sequence'] == name]
        assert all(counts[name][key] == value for key, value in counter.items())
        return counts[name]['files_retained']

    with ThreadPoolExecutor(max_workers=4) as pool:
        native_count = sum(pool.map(verify_source, source.items()))
    assert len(roster) == len({clip['clip'] for clip in roster})
    for clip in roster:
        position, pose, times = pose_arrays(clip)
        to_first = pose[0].T
        movement = (to_first @ (position - position[0]).T).T
        relative = to_first @ pose
        # Rotation magnitude from the Frobenius norm avoids a second use of the roster's angle conversion.
        theta = np.rad2deg(2 * np.arcsin(np.clip(np.linalg.norm(relative - np.eye(3), axis=(1, 2)) / np.sqrt(8), 0, 1)))
        np.testing.assert_allclose(movement[:, 2], clip['axial_path_m'], atol=1e-11)
        for key, value in dict(axial_m=movement[-1, 2], lateral_m=np.linalg.norm(movement[-1, :2]),
                               max_lateral_m=np.linalg.norm(movement[:, :2], axis=1).max(), duration_s=times[-1]-times[0],
                               max_rotation_deg=theta.max(), end_rotation_deg=theta[-1]).items():
            same(clip[key], value)
        assert np.diff(times).max() <= .075 and .86 <= times[-1]-times[0] <= 1.25
        assert {0, 31} <= {r['index'] for r in clip['depths']}
        assert all(abs(times[d['index']] - d['time']) <= .022 for d in clip['depths'])
    return {row['clip']: row for row in roster}, native_count


def pose_arrays(clip):
    return tuple(np.array([r[key] for r in clip['frames']]) for key in ('pos_world_m', 'camera_to_world', 'rgb_time'))


def transformed(xy, k, factors, r, mode):
    out = np.empty_like(xy)
    p0 = r[0]
    for i, t in enumerate(CHECKPOINTS):
        e = k.copy()
        if mode != 'raw':
            e[0, 0] *= factors[t]
            e[1, 1] *= factors[t]
        points_h = np.column_stack((xy[:, i], np.ones(len(xy))))
        ray = np.linalg.solve(e, points_h.T)
        if mode == 'focal_and_rotation':
            ray = np.linalg.solve(p0, r[t] @ ray)
        dst = (k @ ray).T
        out[:, i] = dst[:, :2] / dst[:, 2:]
    return out


def terminal_scales(xy, k, selected):
    center = k[:2, 2]
    rad0 = xy[:, 0] - center
    keep = selected & (np.linalg.norm(rad0, axis=1) >= 28.)
    if keep.sum() < 12:
        return None, None, None, keep
    first, last = xy[keep, 0], xy[keep, 2]
    dot = np.einsum('nd,nd->n', rad0[keep], last - center)
    radial = float(np.median(dot / np.linalg.norm(rad0[keep], axis=1)**2))
    sectors = (first[:, 0] >= center[0]).astype(int) * 2 + (first[:, 1] >= center[1])
    if len(set(sectors)) < 2 or np.ptp(first, axis=0).min() < 25:
        return radial, None, None, keep

    def regress(a, b):
        u, v = a.T
        one, zero = np.ones(len(a)), np.zeros(len(a))
        design = np.vstack((np.column_stack((u, one, zero)), np.column_stack((v, zero, one))))
        scale, *translation = np.linalg.lstsq(design, b.T.ravel(), rcond=None)[0]
        return scale, np.linalg.norm(scale * a + translation - b, axis=1)

    _, errors = regress(first, last)
    good = errors <= max(1.5, 2.5 * np.median(errors))
    if good.sum() < 12 or len(set(sectors[good])) < 2 or np.ptp(first[good], axis=0).min() < 25:
        return radial, None, None, keep
    scale, errors = regress(first[good], last[good])
    return radial, scale, float(np.median(errors)), keep


def independent_projection(xy, depth, k, factors, t, r, digital):
    uv = xy[:, 0]
    u, v = np.rint(uv).astype(int).T
    z = depth[0][v, u]
    rays = np.linalg.solve(k, np.column_stack((uv, np.ones(len(xy)))).T)
    points = r[0] @ (rays * z) + (t[0] - t[-1])[:, None]
    local = np.linalg.solve(r[-1], points).T
    use = (z >= .45) & (z <= 6.) & (local[:, 2] > .15)
    uv_final = np.full_like(uv, np.nan)
    cam = local[use, :] @ k.T
    uv_final[use] = cam[:, :2] / cam[:, 2, None]
    dest = factors[-1] * uv_final + (1 - factors[-1]) * k[:2, 2]
    reference_gap = np.linalg.norm(dest - xy[:, -1], axis=1)
    if digital:
        return z, local[:, 2], reference_gap, use
    u, v = uv_final.T
    within = use & (u >= 0) & (u < 335.5) & (v >= 0) & (v < 223.5)
    tu, tv = np.rint(uv_final[within]).astype(int).T
    actual = depth[31][tv, tu]
    valid = within.copy()
    valid[within] = (actual > 0) & (abs(actual - local[within, 2]) <= np.maximum(.06, .04 * local[within, 2]))
    return z, local[:, 2], reference_gap, valid


def box_audit(depth, boxes):
    occupied = set()
    for b in boxes:
        region = tuple(b['region'])
        assert region not in occupied
        occupied.add(region)
        view = depth[b['y0']:b['y1'], b['x0']:b['x1']]
        assert view.shape == (54, 66)
        valid = view[(view >= .45) & (view <= 6)]
        lo, mid, hi = np.percentile(valid, [10, 50, 90])
        assert len(valid) >= .8 * view.size and hi - lo <= .14 * mid
        same(b['valid_fraction'], len(valid) / view.size)
        same(b['depth_m'], mid)
        same(b['span_m'], hi - lo)


def scores_audit(frozen, scored, roster):
    ledger = defaultdict(list)
    for entry in rows(scored / 'tracks.csv'):
        ledger[entry['clip'], entry['variant']].append(entry)
    scores = {(r['clip'], r['variant'], r['pipeline'], r['method']): r for r in rows(scored / 'scores.csv')}
    bias_rows = {(r['clip'], r['variant'], r['method'], float(r['relative_bias'])): r for r in rows(scored / 'focal_bias_per_clip.csv')}
    parameters = defaultdict(dict)
    for item in doc(scored / 'image_parameters.json'):
        parameters[item['clip']][item['variant']] = item
    boxes = {r['clip']: r for r in doc(scored / 'background_regions.json')}
    threshold = doc(scored / 'result.json')['method_threshold']
    counts = Counter()
    geometry = {}
    for key, clip in roster.items():
        observed = VARIANTS[:3] if clip['kind'] == 'push' else VARIANTS[3:]
        assert set(parameters[key]) == set(observed)
        native = frozen / 'native_inputs' / clip['sequence']
        rgb, depth, k = read_images(clip, native)
        p, r, _ = pose_arrays(clip)
        bg = boxes[key]['boxes']
        box_audit(depth[0], bg)
        fresh = np.array(clip['axial_path_m'])
        distance = boxes[key]['depth_reference_m']
        if distance is not None:
            same(distance, np.median([a['depth_m'] for a in bg]) if bg else np.percentile(
                depth[0][15:-15, 15:-15][(depth[0][15:-15, 15:-15] >= .45) & (depth[0][15:-15, 15:-15] <= 6.)], 60))
        for variant in observed:
            digital = variant == 'digital_zoom'
            design = parameters[key][variant]
            factors = np.array(design['ratios'])
            np.testing.assert_array_equal(k, design['k'])
            expectations = np.ones(32) if variant in ('real_push', 'real_rotation') else distance / (distance - np.maximum(fresh, 0))
            np.testing.assert_allclose(expectations, factors, atol=1e-12)
            pos, rot = (np.repeat(p[:1], 32, axis=0), np.repeat(r[:1], 32, axis=0)) if digital else (p, r)
            pts = ledger[key, variant]
            assert [int(row['track']) for row in pts] == list(range(len(pts)))
            xy = coordinate_array(pts)
            geometry[key, variant] = xy, k, factors, rot
            u, v = xy[:, 0].T
            in_boxes = np.zeros(len(u), dtype=bool)
            for a in bg:
                in_boxes |= (a['x0'] <= u) & (u < a['x1']) & (a['y0'] <= v) & (v < a['y1'])
            np.testing.assert_array_equal(in_boxes, [line['background_box'] == 'True' for line in pts])
            z, z_final, errors, supported = independent_projection(xy, depth, k, factors, pos, rot, digital)
            for field, array in (('reference_z_m', z), ('projected_z_m', z_final), ('reprojection_error_px', errors)):
                received = np.array([float(a[field]) if a[field] else np.nan for a in pts])
                np.testing.assert_allclose(received, array, equal_nan=True, atol=1e-8)
            np.testing.assert_array_equal(supported, [line['visible_reference'] == 'True' for line in pts])
            fit_auto = automatic_fitter(k[:2, 2])
            for mode in PIPELINES:
                transformed_points = transformed(xy, k, factors, rot, mode)
                automated, meta = fit_auto(transformed_points)
                radial, similarity, error, selected = terminal_scales(transformed_points, k, in_boxes)
                np.testing.assert_array_equal(meta['radial'], [x[mode + '_radial'] == 'True' for x in pts])
                np.testing.assert_array_equal(automated['membership'], [int(x[mode + '_group']) for x in pts])
                for method, (scale, fit, fitted_error, mask) in zip(METHODS, (
                    (automated['slow'], automated['score'], automated['slow_residual_px'], automated['membership'] == 1),
                    (radial, None, None, selected), (similarity, None, error, selected),
                ), strict=True):
                    rec = scores.pop((key, variant, mode, method))
                    same(rec['scale'], scale)
                    same(rec['split_score'], fit)
                    same(rec['fit_residual_px'], fitted_error)
                    assert (rec['scoreable'] == 'True') == (scale is not None)
                    trigger = scale is not None and scale >= 1.025 and (method != 'automatic' or fit > threshold)
                    assert (rec['trigger'] == 'True') == trigger
                    verified = mask & supported
                    assert int(rec['support_points']) == verified.sum() and int(rec['method_points']) == mask.sum()
                    assert int(rec['full_tracks']) == len(xy) and int(rec['radial']) == meta['radial'].sum()
                    same(rec['median_reprojection_px'], float(np.median(errors[verified])) if verified.any() else None)
            for bias in FOCAL_BIASES:
                scale_multiplier = 1. + bias * np.arange(32) / 31
                coords = transformed(xy, k, factors * scale_multiplier, rot, 'focal_and_rotation')
                automated, _ = fit_auto(coords)
                radial, similarity, *_ = terminal_scales(coords, k, in_boxes)
                for method, scale in zip(METHODS, (automated['slow'], radial, similarity), strict=True):
                    row = bias_rows.pop((key, variant, method, bias))
                    split = automated['score'] if method == 'automatic' else None
                    same(row['scale'], scale)
                    same(row['split_score'], split)
                    assert (row['scoreable'] == 'True') == (scale is not None)
                    assert (row['trigger'] == 'True') == (scale is not None and scale >= 1.025 and (method != 'automatic' or split > threshold))
            counts.update(tracks=len(xy), variants=1, scores=9, bias_scores=21)
    assert not scores and not bias_rows
    return dict(counts), ledger, geometry


def summaries_audit(scored):
    scores = rows(scored / 'scores.csv')
    for r in rows(scored / 'summary.csv'):
        keys = ('variant', 'pipeline', 'method')
        bag = [s for s in scores if all(s[k] == r[k] for k in keys) and (r['sequence'] == 'all' or r['sequence'] == s['sequence'])]
        scales = [float(s['scale']) for s in bag if s['scoreable'] == 'True']
        for field, wanted in dict(clips=len(bag), scored=len(scales), no_score=len(bag)-len(scales),
                                  triggers=sum(s['trigger'] == 'True' for s in bag), median_scale=np.median(scales) if scales else None).items():
            same(r[field], wanted)
    by_key = {(a['clip'], a['variant'], a['pipeline'], a['method']): a for a in scores}
    for a in rows(scored / 'paired_summary.csv'):
        mode, method = a['pipeline'], a['method']
        ids = [r['clip'] for r in scores if (r['variant'], r['pipeline'], r['method']) == ('real_push', mode, method)]
        variants = [[by_key[clip, v, mode, method] for clip in ids] for v in VARIANTS[:3]]
        arr = [[float(r['scale']) if r['scale'] else -np.inf for r in v] for v in variants]
        p, z, c = map(np.array, arr)
        pz, pa = np.isfinite(p) & np.isfinite(z), np.isfinite(p) & np.isfinite(c)
        flags = [np.array([r['trigger'] == 'True' for r in v]) for v in variants]
        pairs = (p[:, None] > z[None, :]) + .5 * (p[:, None] == z[None, :])
        for field, wanted in dict(paired_clips=len(p), joint_scoreable=pz.sum(), real_higher=(p[pz] > z[pz]).sum(),
                                  correct_pair=(pz & flags[0] & ~flags[1]).sum(), real_zoom_joint=pa.sum(),
                                  median_scale_difference_added_zoom=np.median(abs(p[pa] - c[pa])) if pa.any() else None,
                                  same_real_zoom_decision=(flags[0][pa] == flags[2][pa]).sum(), auc_missing_as_low=pairs.mean()).items():
            same(a[field], wanted)
    biases = rows(scored / 'focal_bias_per_clip.csv')
    for a in rows(scored / 'focal_bias.csv'):
        chosen = [r for r in biases if all(r[k] == a[k] for k in ('variant', 'method', 'relative_bias'))]
        assert int(a['clips']) == len(chosen)
        assert int(a['scored']) == sum(r['scoreable'] == 'True' for r in chosen)
        assert int(a['triggers']) == sum(r['trigger'] == 'True' for r in chosen)


def post_audit(post, roster, ledger, geometry):
    receipt = doc(post / 'result.json')
    for name, digest in {**receipt['input_receipts'], **receipt['contents']}.items():
        assert sha_file(ROOT / name) == digest
    med_old, med_new = [], []
    for r in rows(post / 'motion_center.csv'):
        key = r['clip'], r['variant']
        xy, k, factors, rot = geometry[key]
        pos, _, _ = pose_arrays(roster[r['clip']])
        a, b = transformed(xy, k, factors, rot, 'focal_and_rotation')[:, (0, 2)].transpose(1, 0, 2)
        supported = np.array([good_reference(row) for row in ledger[key]])
        assert int(r['reference_tracks']) == supported.sum()
        t = np.linalg.solve(rot[0], pos[-1] - pos[0])
        motion_center = (k @ t)[:2] / t[2]
        np.testing.assert_allclose(motion_center, [float(r['end_center_u']), float(r['end_center_v'])], atol=1e-10)
        same(r['center_offset_px'], np.linalg.norm(motion_center - k[:2, 2]))
        for field, point in (('residual_at_principal_px', k[:2, 2]), ('residual_at_motion_center_px', motion_center)):
            start, flow = a[supported] - point, b[supported] - a[supported]
            unit = start / np.linalg.norm(start, axis=1, keepdims=True)
            tangent = flow - np.sum(flow * unit, axis=1, keepdims=True) * unit
            error = float(np.median(np.linalg.norm(tangent, axis=1))) if supported.any() else None
            same(r[field], error)
            if r['variant'] == 'real_push' and supported.sum() >= 8:
                (med_old if 'principal' in field else med_new).append(error)
    same(receipt['median_principal_residual_px'], np.median(med_old))
    same(receipt['median_motion_center_residual_px'], np.median(med_new))
    shared = rows(post / 'shared_tracks.csv')
    for rec in shared:
        clip = rec['clip']
        def subset(variant):
            return {(r['u0'], r['v0']): r for r in ledger[clip, variant] if r['background_box'] == 'True' and
                    (rec['subset'] == 'same_rgb_points' or good_reference(r))}
        tracks = {v: subset(v) for v in VARIANTS[:3]}
        common = sorted(set.intersection(*(set(p) for p in tracks.values())))
        assert int(rec['common_points']) == len(common)
        for mode in VARIANTS[:3]:
            points = coordinate_array([tracks[mode][k] for k in common])
            _, k, factors, rot = geometry[clip, mode]
            output = transformed(points, k, factors, rot, 'focal_and_rotation')
            value = terminal_scales(output, k, np.ones(len(output), dtype=bool))[int(rec['method'] == 'background_similarity')]
            same(rec[mode], value)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen, scored = folder_for('freeze', args.freeze_attempt), folder_for('score', args.score_attempt)
    receipts = [check_frozen(path) for path in (frozen, scored)]
    for path in (frozen, scored):
        record = doc(path / 'run.json')
        assert fingerprints(ROOT / p for p in record['input_sha256']) == record['input_sha256']
        for name, digest in record['source_sha256'].items():
            assert sha_file(path / 'source_snapshot' / name) == digest
    scored_receipt = doc(scored / 'run.json')
    assert doc(frozen / 'run.json')['end'] <= scored_receipt['start']
    assert all(scored_receipt['input_sha256'][key] == val for key, val in receipts[0].items())
    roster, native_count = roster_audit(frozen)
    counts, ledger, geometry = scores_audit(frozen, scored, roster)
    summaries_audit(scored)
    post = OUT / f'post-score-{args.score_attempt:03}'
    audit = post_audit(post, roster, ledger, geometry)

    test = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    prior = doc(test / 'QA.json')
    assert prior['sample_count'] == 654 and prior['status'] == 'passed'
    for p, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert sha_file(test / p) == prior[key]
    result = dict(status='passed', utc=dev_core.stamp(), freeze=frozen.name, score=scored.name, post=post.name,
                  native_files=native_count, clips=len(roster), **counts, motion_center=audit,
                  original_654_receipts_verified=True,
                  receipts=fingerprints([frozen / 'run.json', scored / 'run.json', post / 'result.json', Path(__file__).resolve()]))
    dev_core.dump(OUT / 'DELIVERY_QA.json', result)
    print(f"Verified {len(roster)} clips, {native_count} source PNGs, {counts['tracks']} tracks, {counts['scores']} scores and {counts['bias_scores']} bias scores.")


if __name__ == '__main__':
    main()
