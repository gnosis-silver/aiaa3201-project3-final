"""Replay aligned profiles from frozen depth and verify the real geometry probes."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import cv2
import numpy as np

from phase_paths import FORMAL, HERE, OUT, bound_run, csv_rows, decode_pfm, digest, dump, hashes
from phase_paths import load, scene_files, stage


PHASES = (-3, -1, 0, 3, 7)
CYCLES = (-14, 0, 14)
FILLS = ('reflect', 'edge')


def check_alignment(rgb, k):
    h, w = rgb.shape[:2]
    shape = (378, 616) if h < w else (616, 378)
    lead_x, lead_y = (shape[1]-w)//2, (shape[0]-h)//2
    principal = k[:2, 2]
    focal = np.diag(k)[:2]
    landmark = np.array((w//2, h//2))
    for axis in range(2):
        for pad_mode in (cv2.BORDER_REFLECT_101, cv2.BORDER_REPLICATE):
            for cycle in CYCLES:
                for phase in PHASES:
                    offset = np.array([lead_x, lead_y])
                    offset[axis] += cycle+phase
                    x, y = offset
                    canvas = cv2.copyMakeBorder(rgb, y, shape[0]-h-y, x, shape[1]-w-x, pad_mode)
                    np.testing.assert_array_equal(canvas[y:y+h, x:x+w], rgb)
                    np.testing.assert_allclose((landmark + offset - (principal + offset))/focal,
                                               (landmark-principal)/focal, atol=1.e-10, rtol=0.)


def real_support(scene, data, sites):
    files = scene_files(scene)
    left, right = [decode_pfm(files[f'disp{i}.pfm'].read_bytes())[0] for i in (0, 1)]
    source_h, source_w = left.shape
    h, w = data['rgb'].shape[:2]
    count = 0
    for site in sites:
        lo, hi, line = [np.asarray(site[key]) for key in ('lo', 'hi', 'line')]
        across = np.column_stack((lo-3, (hi+lo)//2, hi+3))
        along = np.broadcast_to(line[:, None], across.shape)
        x, y = (across, along) if site['axis'] == 'x' else (along, across)
        src_x = np.floor((x+.5)*source_w/w).astype(int)
        src_y = np.floor((y+.5)*source_h/h).astype(int)
        disparity = left[src_y, src_x].astype(float)
        np.testing.assert_array_equal(disparity, data['disparity'][y, x])
        transformed = src_x-disparity
        column = np.clip(np.floor(transformed), 0, source_w-2).astype(int)
        prior = right[src_y, column].astype(float)
        after = right[src_y, column+1].astype(float)
        residual = np.abs((1.-(transformed-column))*prior + (transformed-column)*after - disparity)
        passed = ((transformed >= 0.) & (transformed < source_w-1.) &
                  (prior > 0.) & (after > 0.) & (np.abs(after-prior) <= 1.5) & (residual <= np.minimum(1.5,.015*disparity)))
        np.testing.assert_array_equal(passed, data['support'][y, x])
        np.testing.assert_allclose(site['right_fraction'], passed.mean(axis=0), atol=1.e-10)
        assert (passed.mean(axis=0) >= [.45, .70, .45]).all()
        count += passed.size
    return count


def longest_streak(flags):
    states = np.pad(flags.astype(int), (1, 1))
    breaks = np.diff(states)
    starts, ends = np.flatnonzero(breaks == 1), np.flatnonzero(breaks == -1)
    return int((ends-starts).max(initial=0))


def independent_metrics(depth, site):
    integer_axis = depth if site['axis'] == 'x' else depth.T
    strengths, left, right, area = [], [], [], []
    for line, first, last in zip(site['line'], site['lo'], site['hi'], strict=True):
        v = -np.log(integer_axis[line].astype(np.float64))
        half = np.arange(first, last+1)
        half = half[np.abs(half - (first+last)/2.) <= max(.5, .24*(last-first))]
        sides = max(median(v[first-7:first-2]), median(v[last+3:last+8]))
        strengths.append(median(v[half])-sides)
        left.append(np.diff(v[first-3:first+3]).max())
        right.append(-np.diff(v[last-2:last+4]).min())
        area.append(np.mean(v[first-2:last+3]-sides >= np.log1p(.03)))
    strengths, left, right = map(np.asarray, (strengths, left, right))
    common = (left >= np.log1p(.01)) & (right >= np.log1p(.01))
    result = dict(strength=100.*median(strengths), left_edge=100.*median(left), right_edge=100.*median(right),
                  positive_area=100.*fmean(area))
    for percent in (2, 3, 5):
        span = longest_streak(common & (strengths >= np.log1p(percent/100.)))
        result[f'continuity{percent:02}'] = span/len(strengths)
        result[f'detected{percent:02}'] = span >= np.ceil(.7*len(strengths))
    return result


def values_for(item, cached):
    if item['method'] == 'high':
        return cached['high']
    axis = ('x', 'y').index(item['axis'])
    cycle = int(item['cycle'])
    phase = PHASES.index(int(item['phase']))
    if item['method'] == 'auto':
        return cached['auto'][axis, (0,14).index(cycle), phase]
    return cached['depth'][axis, FILLS.index(item['fill']), CYCLES.index(cycle), phase]


def audit_profiles(table, depth, sites):
    look = defaultdict(dict)
    count = 0
    for row in table:
        j = int(row['site'])
        metrics = independent_metrics(values_for(row, depth), sites[j])
        for name, expected in metrics.items():
            if name.startswith('detected'):
                assert row[name] == str(bool(expected))
            else:
                np.testing.assert_allclose(float(row[name]), expected, atol=1.e-9, rtol=0.)
        if row['method'] == 'known' and row['axis'] == sites[j]['axis']:
            look[j][row['fill'], int(row['cycle']), int(row['phase'])] = metrics
        count += 1
    return count, look


def audit_baseline(row, lookup):
    pool = [(pad, c) for pad in FILLS for c in CYCLES]
    label = []
    for percent in (2, 3, 5):
        key = f'detected{percent:02}'
        nominal = sum(lookup[pad, cy, 0][key] for pad, cy in pool)
        other = [sum(lookup[pad, cy, p][key] for pad, cy in pool) for p in PHASES if p]
        stable = nominal == 0 and max(other) == 6
        assert row[f'stable_alt{percent}'] == str(stable)
        assert int(row[f'best_nonzero_votes{percent}']) == max(other)
        label.append(stable)
    equal, unequal = [], []
    for pad in FILLS:
        for a, b in zip(CYCLES[:-1], CYCLES[1:], strict=True):
            m = lambda c, p: lookup[pad, c, p]['strength']
            equal += [abs(m(a,-1)-m(b,-1)), abs(m(a,0)-m(b,0))]
            unequal += [abs(m(a,-1)-m(b,0)), abs(m(a,0)-m(b,-1))]
    np.testing.assert_allclose([fmean(equal), fmean(unequal)],
                               [float(row[key]) for key in ('same_phase_log_points', 'adjacent_phase_log_points')], atol=1.e-9)
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=2)
    parser.add_argument('--inference-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen, inferred, score = folders = [stage(name, getattr(args, f'{name}_attempt'))
                                         for name in ('freeze','inference','score')]
    for folder in folders:
        bound_run(folder)
    events = [load(folder/'run.json') for folder in folders]
    assert events[0]['end'] <= events[1]['start'] and events[1]['end'] <= events[2]['start']
    assert load(inferred/'configuration.json')['freeze'] == frozen.name
    assert load(score/'configuration.json')['inference'] == inferred.name
    official = load(FORMAL/'QA.json')
    assert official['status'] == 'passed' and official['sample_count'] == 654
    for name, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL/name) == official[key]
    rows = defaultdict(list)
    for r in csv_rows(score/'profiles.csv'):
        rows[r['scene']].append(r)
    sites = {(r['scene'], int(r['site'])): r for r in csv_rows(score/'per_site.csv')}
    summary = load(score/'summary.json')
    runtime = load(inferred/'runtime.json')
    assert runtime['stride'] == [14,14] and runtime['repeated_depth_max_m'] == 0.
    assert sum(runtime['observed_canvas_counts'].values()) == runtime['logical_replays'] + 4
    frame_count, referenced, replayed, painted, recovered = 0, 0, 0, 0, []
    for group in load(frozen/'sites.json'):
        name, pieces = group['scene'], group['sites']
        if not pieces:
            continue
        with (np.load(frozen/f'{name}.npz', allow_pickle=False) as source,
              np.load(inferred/f'{name}.npz', allow_pickle=False) as model):
            check_alignment(source['rgb'], source['k'])
            predictions = {k: model[k] for k in ('depth', 'auto', 'high') if k in model.files}
            if group['domain'] == 'stereo':
                referenced += real_support(name, source, pieces)
            else:
                painted += sum(p['kind'] == 'rod' and p['reference_center'] != p['reference_flanks_m'] for p in pieces)
            frame_count += np.prod(predictions['depth'].shape[:-2]).item() + 1
            if 'auto' in predictions:
                frame_count += np.prod(predictions['auto'].shape[:-2]).item()
            n, records = audit_profiles(rows[name], predictions, pieces)
        replayed += n
        for j, table in records.items():
            row = sites[name, j]
            if audit_baseline(row, table)[1]:
                recovered.append((row['domain'], row['kind'], name))
    for name, group in summary['groups'].items():
        for kind, detail in group.items():
            count = sum(info['domain'] == name and info['kind'] == kind for info in sites.values())
            assert count == detail['segments']
            assert sum(d == name and k == kind for d, k, _ in recovered) == detail['thresholds']['3']['stable_alt']
    assert frame_count == runtime['logical_replays'] and replayed == sum(map(len, rows.values()))
    assert all(summary['decision_checks'].values()) == summary['continue_to_two_edge_repair']
    assert painted == summary['identical_rgb_geometry_control']['segments']
    count = dict(profile_rows_recomputed=replayed, source_frames=frame_count, sites=len(sites),
                 two_view_check_points=referenced, repeatable_sites=recovered, print_counterfactual_strips=painted,
                 official_test_receipts_checked=True)
    assert not (OUT/f'DELIVERY_QA-{args.attempt:03}.json').exists()
    dump(OUT/f'DELIVERY_QA-{args.attempt:03}.json', dict(status='passed', **count, sha256=hashes([
         Path(__file__), FORMAL/'QA.json', *(file/'run.json' for file in folders)])))
    print(count, flush=True)


if __name__ == '__main__':
    main()
