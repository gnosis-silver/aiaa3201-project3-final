"""Independently recompute lengths by pinhole projection and audit the gates."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from paths32 import AMBIGUITY, FORMAL, MEASURE, OUT, SELECTION, checked, csv_rows, digest, dump, hashes, load, stage
from paths32 import calibration, decode_pfm, scene_files
from calculation import METHODS, SCENARIOS
from reference import CROSS, PLANAR, UNKNOWN


STAGES = ('freeze', 'score', 'witness', 'followup')
OFFSET_UV = np.array(((-4, 0), (4, 0), (0, -4), (0, 4)))


def pinhole(uv, k):
    p = (uv-k[:2, 2]) / (k[0, 0], k[1, 1])
    return np.concatenate((p, np.ones((*uv.shape[:-1], 1))), axis=-1)


def euclidean(rays, first, second):
    offsets = rays[:, 0]*first[..., None] - rays[:, 1]*second[..., None]
    return np.sqrt(np.sum(np.square(offsets), axis=-1))


def verify_placements(data, name, domain):
    ids = data['ids']
    ends, first = data['ends'], data['first']
    assert ((first[:, None, :] != ends).any(axis=2)).all()
    distance_a = np.hypot(*(ends[:, 0]-first).T)
    distance_b = np.hypot(*(ends[:, 1]-first).T)
    far = np.where(distance_a != distance_b, distance_b > distance_a, ids % 2).astype(int)
    np.testing.assert_array_equal(far, data['far'])
    with (np.load(SELECTION/f'{name}.npz', allow_pickle=False) as previous,
          np.load(MEASURE/f'{name}.npz', allow_pickle=False) as measured):
        np.testing.assert_array_equal(first, previous['menu'][np.arange(len(far)), previous['rgb_pick']])
        np.testing.assert_array_equal(data['range_first'], measured['range_m'][3])
        np.testing.assert_array_equal(data['original_single'], measured['output_m'][3, 0])
        np.testing.assert_array_equal(data['geometry'], measured['geometry'])
        np.testing.assert_array_equal(data['eligible'], measured['eligible'])
    supported = 0
    if domain == 'stereo':
        assets = scene_files(name)
        camera = calibration(assets['calib.txt'])
        left, right = [decode_pfm(assets[f'disp{i}.pfm'].read_bytes())[0] for i in (0, 1)]
        locations = np.concatenate((ends, ends[np.arange(len(far)), far][:, None]+OFFSET_UV), axis=1)
        readings = np.concatenate((data['range_ends'], data['displaced_ranges']), axis=1)
        has_depth = np.isfinite(readings)
        x, y = locations[has_depth].T
        d = left[y, x].astype(float)
        right_col = x-d
        assert ((right_col >= 2.) & (right_col < right.shape[1]-3.)).all()
        i = np.floor(right_col).astype(int)
        right_diff = right[y, i+1].astype(float)-right[y, i].astype(float)
        right_d = right[y, i].astype(float) + (right_col-i)*right_diff
        assert (np.abs(right_diff) <= 1.).all() and (np.abs(right_d-d) <= np.minimum(1., .01*right_d)).all()
        truth = camera['left'].fx*camera['baseline_m']/d
        np.testing.assert_allclose(readings[has_depth], truth, atol=1.e-8, rtol=0.)
        supported = len(truth)
    return far, supported


def independent_scores(data, far, first_noise, second_noise, bias):
    index = np.arange(len(far))
    left = 1-far
    z_initial, p_initial = data['range_first'], data['anchor_prediction']
    first, repeat = z_initial+bias+first_noise, z_initial+bias+second_noise
    p = data['endpoint_prediction']
    p_near, p_far = p[index, left], p[index, far]
    read = data['range_ends']
    near, other = read[index, left]+bias+first_noise, read[index, far]+bias+second_noise
    direction = pinhole(data['ends'], data['intrinsic'])[index[:, None], np.column_stack((left, far))]
    scale1 = first/p_initial
    scale2 = (first+repeat)/(2.*p_initial)
    single = euclidean(direction, p_near*scale1, p_far*scale1)
    repeated = euclidean(direction, p_near*scale2, p_far*scale2)
    equal_depth = euclidean(direction, (first+repeat)/2., (first+repeat)/2.)
    dual = (first*other/(p_initial*p_far))**.5
    averaged = euclidean(direction, p_near*dual, p_far*dual)
    length_other = euclidean(direction, p_near*scale1, other)
    two_endpoints = euclidean(direction, near, other)
    return np.stack((single, repeated, equal_depth, averaged, length_other, two_endpoints)), direction


def lookup_score(scene, data, far, score_folder, scene_i, domain, rows, budgets, routed, followed):
    z_end = data['range_ends']
    index = np.arange(len(far))
    first_ok = data['eligible'] & np.isfinite(data['range_first'])
    both = first_ok & np.isfinite(z_end[index, far])
    dual_end = both & np.isfinite(z_end[index, 1-far])
    p = data['endpoint_prediction']
    axial = data['axial_fraction']
    planar = data['geometry'] == PLANAR
    cases = {'all': np.ones_like(both), 'near_equal': planar & (axial <= .2), 'sloped': planar & (axial >= .4),
             'cross': data['geometry'] == CROSS, 'unknown': data['geometry'] == UNKNOWN}
    rng = np.random.default_rng(32013200+scene_i)
    raw = rng.standard_normal((2, 64, len(far)))
    results = {}
    for name, sigma, bias in SCENARIOS:
        inputs = sigma*raw if sigma else np.zeros((2, 1, len(far)))
        meters, rays = independent_scores(data, far, *inputs, bias)
        if name == 'exact':
            np.testing.assert_allclose(meters[0, 0], data['original_single'], atol=1.e-9, rtol=0.)
        errors = 100.*np.abs(meters-data['reference'])
        results[name] = errors
        if name != 'sigma2':
            continue
        sigma2 = errors
        risky = (100.*np.abs(p[:, 0]-p[:, 1])*(data['range_first']+inputs[0])/data['anchor_prediction']/5. +
                 data['color']/12.)
        check_adaptive(risky, sigma2, both, first_ok, cases, budgets, routed)
        if domain == 'stereo':
            right = 100.*np.abs(meters-data['right_reference'])
            near_truth = data['range_ends'][index, 1-far]
            far_read = z_end[index, far]+inputs[1]
            ideal = 100.*np.abs(euclidean(rays, near_truth, far_read)-data['reference'])
            single = data['range_first'] + inputs[0]
            one_flat = 100.*np.abs(euclidean(rays, single, single)-data['reference'])
            for item in followed:
                subset = cases[item['group']] & dual_end
                replayed = [np.mean(sigma2[k][:, subset]) for k in (1, 4, 5, 2)]
                replayed.extend([ideal[:, subset].mean(), one_flat[:, subset].mean()])
                names = ('repeat', 'opposite', 'two_endpoints', 'repeat_flat', 'ideal_near', 'once_flat')
                np.testing.assert_allclose(replayed, [float(item[method]) for method in names], atol=1.e-9, rtol=0.)
    if domain == 'stereo':
        results['sigma2_right_reference'] = right
    with np.load(score_folder/f'{scene}.npz', allow_pickle=False) as saved:
        recorded = saved['mean_error_cm']
        threshold = saved['over5']
    # The right-reference diagnostic is saved immediately after the main noise path.
    order = [name for name, _, _ in SCENARIOS]
    if domain == 'stereo':
        order.insert(3, 'sigma2_right_reference')
    for i, label in enumerate(order):
        evidence = results[label]
        np.testing.assert_allclose(recorded[i], evidence.mean(axis=1), atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(threshold[i], np.where(np.isfinite(evidence[:, 0]), (evidence > 5.).mean(axis=1), np.nan))
    for item in rows:
        method = METHODS.index(item['method'])
        allowed = dual_end if item['method'] == 'two_endpoints' else both
        subset = allowed & cases[item['group']]
        errors = results[item['scenario']][method][:, subset]
        assert int(item['scored']) == int(subset.sum())
        np.testing.assert_allclose([errors.mean(), 100.*(errors > 5.).mean()],
                                   [float(item[field]) for field in ('mae_cm', 'over5_pct')], atol=1.e-9, rtol=0.)
    return int(first_ok.sum()), int(both.sum()), int(dual_end.sum()), sum(int(np.isfinite(r).sum()) for r in results.values())


def check_adaptive(signal, errors, common, first, cases, budgets, routed):
    one, opposite = errors[[0, 4]]
    for row in budgets:
        count = int(row['requests'])
        above = np.argsort(-signal[:, common], axis=1, kind='stable')[:, :count]
        one_ = one[:, common].copy()
        np.put_along_axis(one_, above, np.take_along_axis(opposite[:, common], above, axis=1), axis=1)
        probability = count / common.sum()
        random = (1.-probability)*one[:, common].mean() + probability*opposite[:, common].mean()
        np.testing.assert_allclose([one_.mean(), random, 100.*(one_ > 5.).mean()],
                                   [float(row[key]) for key in ('ranked_mae_cm', 'random_expected_mae_cm', 'ranked_over5_pct')],
                                   atol=1.e-9, rtol=0.)
    for row in routed:
        cover = cases[row['group']] & first
        requested = signal[:, cover] > 2.
        can_finish = np.isfinite(opposite[:, cover])
        vote = dict(request=requested.sum(), stop_after_one=(~requested).sum(),
                    replayed_second=(requested & can_finish).sum(), missing_second=(requested & ~can_finish).sum())
        assert all(int(row[key]) == count for key, count in vote.items())


def verify_witness(root):
    summary = load(root/'summary.json')
    ends, first = (np.asarray(summary[key]) for key in ('endpoints', 'anchor_xy'))
    far = summary['second_endpoint_index']
    lengths = {}
    with (np.load(root/'witness.npz', allow_pickle=False) as data,
          np.load(AMBIGUITY/'geometry.npz', allow_pickle=False) as previous):
        np.testing.assert_array_equal(data['rgb'], previous['flat_rgb'])
        direction = pinhole(ends[None, ...], data['intrinsic'])
        for row in summary['cases']:
            truth = data[f'{row["scene"]}_z']
            reading = truth[first[1], first[0]]
            end_z = truth[ends[:, 1], ends[:, 0]]
            np.testing.assert_allclose(row['readings_separate_m'], [reading, end_z[far]], atol=1.e-12)
            prediction = float(euclidean(direction, end_z[0], end_z[1])[0])
            np.testing.assert_allclose(prediction, row['reference_length_m'], atol=1.e-12)
            lengths[row['scene']] = prediction
    lower_bound = 50.*abs(lengths['flat']-lengths['rotated_plane'])
    np.testing.assert_allclose(summary['remaining_two_read_error_floor_cm'], lower_bound, atol=1.e-9)
    return len(lengths)


def by_scene(path):
    result = defaultdict(list)
    for row in csv_rows(path):
        result[row['scene']].append(row)
    return result


def check_headline(summary, source):
    rows = [row for group in source.values() for row in group if row['scenario'] == 'sigma2']
    tested = 0
    for line in summary['pairing']:
        if line['scenario'] != 'sigma2':
            continue
        fields = ('domain', 'group', 'method')
        selected = [r for r in rows if all(r[key] == line[key] for key in fields)]
        assert line['lines'] == sum(int(r['scored']) for r in selected)
        np.testing.assert_allclose(line['mae_cm'], fmean(float(r['mae_cm']) for r in selected), atol=1.e-10)
        tested += 1
    return tested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in STAGES:
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    folders = {name: stage(name, getattr(args, name+'_attempt')) for name in STAGES}
    stamps = {name: checked(folder) for name, folder in folders.items()}
    assert stamps['freeze']['end'] <= stamps['score']['start'] <= stamps['followup']['start']
    official = load(FORMAL/'QA.json')
    assert official['status'] == 'passed' and official['sample_count'] == 654
    for name, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL/name) == official[key]
    frozen, score, followup = (folders[k] for k in ('freeze', 'score', 'followup'))
    scores, budgets, routed = (by_scene(score/file) for file in ('by_scene.csv', 'request_budgets.csv', 'fixed_request_rule.csv'))
    followed = by_scene(followup/'matched_endpoint_support.csv')
    support, sums = 0, []
    for i, case in enumerate(load(frozen/'roster.json')):
        name, domain = case['scene'], case['domain']
        with np.load(frozen/f'{name}.npz', allow_pickle=False) as data:
            far, counts = verify_placements(data, name, domain)
            support += counts
            sums.append(lookup_score(name, data, far, score, i, domain, scores[name], budgets[name], routed[name], followed[name]))
    original, complete, endpoint, measured = map(sum, zip(*sums, strict=True))
    assert (original, complete, endpoint) == (13739, 13125, 12447)
    evid = dict(status='passed', physical_scenes_replayed=len(sums), first_reference_lines=original,
                both_budget_reference_lines=complete, both_endpoints_with_original_reference=endpoint,
                valid_stereo_point_and_offset_reads=support, length_draws_recomputed=measured,
                summarized_groups_recomputed=check_headline(load(score/'summary.json'), scores),
                identical_input_controls=verify_witness(folders['witness']), official_test_receipts_checked=True)
    hashes_ = hashes([Path(__file__), FORMAL/'QA.json', *(folder/'run.json' for folder in folders.values())])
    out = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not out.exists()
    dump(out, dict(**evid, sha256=hashes_))
    print(evid, flush=True)


if __name__ == '__main__':
    main()
