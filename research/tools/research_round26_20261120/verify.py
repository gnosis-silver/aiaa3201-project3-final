"""Independently verify round 26 receipts, saved renders, scores and view choices."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from common import OUT, PROJECT, csv_rows, digest, dump, load, verify_hashes

POLICIES = ('first', 'second', 'area', 'pupil', 'pupil_edge', 'oracle_area', 'oracle_pupil', 'oracle_error')
SCORE_METRICS = ('mae_pp', 'gain_pp', 'damage', 'damage_written', 'candidate_pixels', 'written', 'effective_mass')
BOUNDARY_METRICS = ('boundary_mae_pp', 'boundary_base_pp', 'correction_step_pp', 'boundary_pairs', 'mass')
VIEW_METRICS = ('regret_pp', 'mae_pp', 'gain_pp', 'error_gap_pp', 'written', 'damage', 'true_coverage', 'coverage_gap')


def close(actual, expected, tolerance=2.e-8):
    assert abs(float(actual) - float(expected)) <= tolerance, (actual, expected)


def verify_run(folder):
    run = load(folder / 'run.json')
    assert run['status'] == 'completed', folder
    verify_hashes(run['source_sha256'])
    verify_hashes(run['input_sha256'])
    verify_hashes(run['output_sha256'])
    for name, expected in run['source_sha256'].items():
        assert digest(folder / 'source_snapshot' / name) == expected, name
    return run


def keyed(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    assert len(result) == len(rows), fields
    return result


def verify_rollup(raw, summary, axes, metrics):
    groups = defaultdict(list)
    for item in raw:
        key = tuple(item[field] for field in axes)
        groups[('all', *key)].append(item)
        if item['thin'] == 'True':
            groups[('thin', *key)].append(item)
    reported = set()
    for row in summary:
        key = (row['scope'], *(str(row[field]) for field in axes))
        assert key not in reported
        reported.add(key)
        subset = groups[key]
        assert len(subset) == int(row['n']), (row, len(subset))
        for field in metrics:
            values = [float(item[field]) for item in subset if item[field] != '']
            if not values:
                assert row[field] is None, (row, field)
            else:
                close(row[field], np.mean(values, dtype=np.float64))
        if 'region' in row:
            gains = np.asarray([float(item['gain_pp']) for item in subset])
            assert int(row['wins']) == int((gains > 1.e-8).sum())
            assert int(row['losses']) == int((gains < -1.e-8).sum())
            draws = np.random.default_rng(320126).choice(gains, size=(4000, len(gains))).mean(axis=1)
            np.testing.assert_allclose(row['paired_bootstrap_95_pp'], np.percentile(draws, (2.5, 97.5)),
                                       rtol=0., atol=2.e-8)
    assert reported == set(groups)
    return len(reported)


def verify_area_counts(rows, boundaries, image_ids):
    score_groups = defaultdict(list)
    summary_groups = defaultdict(dict)
    baseline = {}
    for row in rows:
        image_id, method, budget, blend, region = (row[key] for key in ('id', 'method', 'budget', 'blend', 'region'))
        assert int(row['pixels']) > 0
        if method == 'single_disk':
            baseline[image_id, region] = row['mae_pp']
        if float(budget) == 0.:
            continue
        count = int(np.floor(float(budget) * int(row['candidate_pixels']) + .5))
        assert int(row['written']) == count
        assert 0 <= int(row['written_region']) <= min(count, int(row['pixels']))
        assert (row['damage_written'] == '') == (int(row['written_region']) == 0)
        assert -.0001 <= float(row['effective_mass']) <= count + .0001
        score_groups[image_id, method, budget, region].append(row)
        if region == 'valid':
            summary_groups[image_id, method, budget][blend] = row
    for row in rows:
        close(float(baseline[row['id'], row['region']]) - float(row['mae_pp']), row['gain_pp'], 1.e-5)
    for key, group in score_groups.items():
        assert len({row['written_region'] for row in group}) == 1, key
        blends = {row['blend']: row for row in group}
        if 'same_mass' in blends:
            count = float(blends['hard']['written'])
            close(blends['hard']['effective_mass'], count)
            close(blends['feather']['effective_mass'], blends['same_mass']['effective_mass'], max(3.e-4, count * 1.e-7))
    boundary_groups = keyed(boundaries, ('id', 'method', 'budget', 'blend'))
    for image_id in image_ids:
        baseline_edges = set()
        for blend in ('hard', 'feather', 'same_mass'):
            row = boundary_groups[image_id, 'focus_aware', '0.2', blend]
            score = summary_groups[image_id, 'focus_aware', '0.2'][blend]
            assert row['written'] == score['written']
            close(row['mass'], score['effective_mass'])
            baseline_edges.add((row['boundary_base_pp'], row['boundary_pairs']))
        assert len(baseline_edges) == 1
        full = boundary_groups[image_id, 'global_same_mask', '0.2', 'feather']
        local = boundary_groups[image_id, 'focus_aware', '0.2', 'feather']
        for field in ('written', 'mass', 'boundary_pairs', 'boundary_base_pp'):
            assert full[field] == local[field]
    return len(score_groups)


def verify_local_layers(folder):
    rows = csv_rows(folder / 'scores.csv')
    boundaries = csv_rows(folder / 'boundaries.csv')
    summary = load(folder / 'summary.json')
    scores_by_key = keyed(rows, ('id', 'method', 'budget', 'blend', 'region'))
    image_ids = {row['id'] for row in rows}
    assert image_ids == {job[0] for job in load(folder / 'roster.json')['jobs']}
    assert len(image_ids) == 50
    assert summary['round24_score_count'] == 600
    assert summary['round24_max_drift'] < 3.e-4

    previous_scores = csv_rows(OUT.parent / 'round24-20261120' / 'ebb-001' / 'scores.csv')
    previous = {(row['id'], row['method'], row['region']): float(row['mae_pct'])
                for row in previous_scores if row['mae_pct']}
    drift = []
    matched = set()
    for row in rows:
        if row['method'] not in ('sharp', 'single_disk', 'protected_gaussian', 'whole_layers'):
            continue
        key = (row['id'], {'whole_layers': 'soft_layers'}.get(row['method'], row['method']), row['region'])
        if key not in previous:
            continue
        old = previous[key]
        matched.add(key)
        drift.append(abs(float(row['mae_pp']) - old))
    assert matched == set(previous)
    assert len(drift) == summary['round24_score_count']
    assert max(drift) < 3.e-4

    score_groups = verify_rollup(rows, summary['scores'], ('method', 'budget', 'blend', 'region'), SCORE_METRICS)
    boundary_groups = verify_rollup(boundaries, summary['boundaries'], ('method', 'budget', 'blend'), BOUNDARY_METRICS)
    equal_area_groups = verify_area_counts(rows, boundaries, image_ids)
    edge_rows = keyed(boundaries, ('id', 'method', 'budget', 'blend'))

    preview_paths = sorted(folder.glob('ebb-*.npz'))
    thin_ids = {row['id'] for row in rows if row['thin'].lower() == 'true'}
    assert {path.stem.removeprefix('ebb-') for path in preview_paths} == thin_ids
    array_scores = 0
    array_boundaries = 0
    for path in preview_paths:
        image_id = path.stem.removeprefix('ebb-')
        with np.load(path, allow_pickle=False) as arrays:
            base = arrays['base']
            candidate = arrays['local_candidate']
            reference = arrays['ref']
            base_error = np.abs(base - reference).mean(axis=2)
            chosen = arrays['focus_aware__hard__w'] > .5
            distance = distance_transform_edt(chosen)
            distance = np.clip(distance / 3., 0., 1.)
            expected_feather = (distance * distance * (3. - 2. * distance)).astype(np.float32)
            expected_same_mass = chosen.astype(np.float32) * expected_feather[chosen].mean(dtype=np.float64)

            np.testing.assert_array_equal(arrays['focus_aware__hard__w'] > 0., chosen)
            np.testing.assert_allclose(arrays['focus_aware__feather__w'], expected_feather, rtol=0., atol=2.e-7)
            np.testing.assert_allclose(arrays['focus_aware__same_mass__w'], expected_same_mass,
                                       rtol=0., atol=2.e-7)
            close(arrays['focus_aware__feather__w'].sum(dtype=np.float64),
                  arrays['focus_aware__same_mass__w'].sum(dtype=np.float64), 2.e-4)

            for blend in ('hard', 'feather', 'same_mass'):
                alpha = arrays[f'focus_aware__{blend}__w']
                image = arrays[f'focus_aware__{blend}']
                mask = alpha > 0.
                assert np.array_equal(mask, chosen)
                assert np.array_equal(image[~mask], base[~mask])
                np.testing.assert_allclose(image, base + alpha[..., None] * (candidate - base),
                                           rtol=0., atol=2.e-7)
                error = np.abs(image - reference).mean(axis=2)
                gain = base_error - error
                damage = gain <= -.01
                for region in ('edges', 'far_from_edges', 'valid', 'near_background', 'focus_texture'):
                    zone = arrays[f'area__{region}']
                    written_zone = zone & mask
                    row = scores_by_key[(image_id, 'focus_aware', '0.2', blend, region)]
                    assert int(row['written']) == int(mask.sum())
                    assert int(row['written_region']) == int(written_zone.sum())
                    close(row['effective_mass'], alpha.sum(dtype=np.float64))
                    close(row['mae_pp'], 100. * error[zone].mean(dtype=np.float64))
                    close(row['gain_pp'], 100. * gain[zone].mean(dtype=np.float64))
                    close(row['damage'], damage[zone].mean(dtype=np.float64))
                    if written_zone.any():
                        close(row['damage_written'], damage[written_zone].mean(dtype=np.float64))
                    else:
                        assert row['damage_written'] == ''
                    array_scores += 1
                valid = arrays['area__valid']
                boundary = edge_rows[image_id, 'focus_aware', '0.2', blend]
                for name, values in (
                    ('boundary_mae_pp', (image, reference)),
                    ('boundary_base_pp', (base, reference)),
                    ('correction_step_pp', (image, base)),
                ):
                    selected = []
                    for axis in (0, 1):
                        left, right = ((np.s_[:-1, :], np.s_[1:, :]) if axis == 0
                                       else (np.s_[:, :-1], np.s_[:, 1:]))
                        crossing = valid[left] & valid[right] & (chosen[left] != chosen[right])
                        difference = np.diff(values[0], axis=axis) - np.diff(values[1], axis=axis)
                        selected.append(np.abs(difference[crossing]))
                    pairs = np.concatenate(selected)
                    assert len(pairs) == int(boundary['boundary_pairs'])
                    close(boundary[name], 100. * pairs.mean(dtype=np.float64))
                array_boundaries += 1

    return dict(score_rows=len(rows), boundary_rows=len(boundaries), score_rollup_groups=score_groups,
                boundary_rollup_groups=boundary_groups, equal_area_groups=equal_area_groups,
                baseline_rows_replayed=len(drift),
                baseline_max_drift_pp=max(drift), saved_preview_arrays=len(preview_paths),
                saved_array_scores_recomputed=array_scores, saved_array_boundaries_recomputed=array_boundaries)


def expected_winners(views):
    assert len(views) == 2
    return {
        'first': views[0]['side'],
        'second': views[1]['side'],
        'area': max(views, key=lambda row: float(row['area']))['side'],
        'pupil': max(views, key=lambda row: float(row['pupil']))['side'],
        'pupil_edge': max(views, key=lambda row: float(row['pupil_edge']))['side'],
        'oracle_area': max(views, key=lambda row: float(row['true_area']))['side'],
        'oracle_pupil': max(views, key=lambda row: float(row['truth_coverage'] or 0.))['side'],
        'oracle_error': min(views, key=lambda row: float(row['mae_pp']))['side'],
    }


def verify_direction(folder):
    choices = csv_rows(folder / 'choices.csv')
    views = csv_rows(folder / 'views.csv')
    summary = load(folder / 'summary.json')
    keys = ('case', 'noise', 'focus', 'pair', 'reference', 'region')
    choice_groups = defaultdict(dict)
    for row in choices:
        key = tuple(row[field] for field in keys)
        assert row['policy'] not in choice_groups[key]
        choice_groups[key][row['policy']] = row
    view_groups = defaultdict(list)
    for row in views:
        view_groups[tuple(row[field] for field in keys)].append(row)
    assert set(choice_groups) == set(view_groups)

    selection_without_reference = {}
    replayed = 0
    for key, policies in choice_groups.items():
        assert set(policies) == set(POLICIES)
        winners = expected_winners(view_groups[key])
        by_side = {row['side']: row for row in view_groups[key]}
        assert len({int(row['written']) for row in policies.values()} |
                   {int(row['count']) for row in by_side.values()}) == 1
        best = min(float(row['mae_pp']) for row in by_side.values())
        for name, side in winners.items():
            choice = policies[name]
            assert choice['chosen'] == side and choice['other'] in by_side and choice['other'] != side
            picked, other = by_side[side], by_side[choice['other']]
            close(choice['mae_pp'], picked['mae_pp'])
            close(choice['gain_pp'], float(choice['base_pp']) - float(picked['mae_pp']))
            close(choice['regret_pp'], float(picked['mae_pp']) - best)
            close(choice['error_gap_pp'], abs(float(picked['mae_pp']) - float(other['mae_pp'])))
            assert (choice['true_coverage'] == '') == (picked['truth_coverage'] == '')
            if picked['truth_coverage']:
                close(choice['true_coverage'], picked['truth_coverage'])
                close(picked['truth_coverage'], float(picked['seen']) / float(picked['needed']), 4.e-8)
            if not name.startswith('oracle'):
                pair = key[3]
                nominal = ('nominal' if pair == 'offset' else pair.removesuffix('-offset'))
                deployment_key = (*key[:3], nominal, name)
                earlier = selection_without_reference.setdefault(deployment_key, side)
                assert earlier == side
            replayed += 1

    summary_groups = defaultdict(list)
    axes = ('group', 'noise', 'focus', 'pair', 'reference', 'region', 'policy')
    for row in choices:
        summary_groups[tuple(row[field] for field in axes)].append(row)
    assert len(summary) == len(summary_groups)
    for row in summary:
        group = summary_groups[tuple(row[field] for field in axes)]
        assert len(group) == int(row['n'])
        for field in VIEW_METRICS:
            values = [float(item[field]) for item in group if item[field] != '']
            if values:
                close(row[field], np.mean(values, dtype=np.float64))
            else:
                assert row[field] is None
        regrets = [float(item['regret_pp']) for item in group]
        assert int(row['near_ties']) == sum(float(item['error_gap_pp']) <= .02 for item in group)
        assert int(row['best_or_close']) == sum(regret <= .02 for regret in regrets)
        assert int(row['better_exposure']) == sum(item['better_exposure'].lower() == 'true' for item in group)

    crops = OUT.parent / 'round24-20261120' / 'light-field-001'
    side_array_checks = 0
    with np.load(folder / 'plants-mono.npz', allow_pickle=False) as arrays, \
            np.load(crops / 'cds.npz', allow_pickle=False) as references:
        for name in arrays.files:
            if not name.endswith('__out'):
                continue
            focus, pair, side, _ = name.split('__')
            region = 'near_background' if focus == 'foreground' else 'mixed'
            mask_name = 'near_background' if focus == 'foreground' else 'mixed_edge_proxy'
            mask = arrays[name.removesuffix('__out') + '__mask']
            out, base = arrays[name], arrays[f'{focus}__base']
            np.testing.assert_array_equal(out[~mask], base[~mask])
            zone = references[f'mask_{mask_name}']
            for variant, source in (('full', 'reference'), ('a', 'split_a'), ('b', 'split_b')):
                key = ('plants', 'mono', focus, pair, variant, region)
                row = next(item for item in view_groups[key] if item['side'] == side)
                assert int(row['count']) == int(mask.sum())
                ref = references[f'plants__{focus}__{source}']
                close(row['mae_pp'], 100. * np.abs(out[zone] - ref[zone]).mean(dtype=np.float64), 2.e-7)
                side_array_checks += 1
    return dict(choice_rows=len(choices), side_rows=len(views), paired_view_groups=len(choice_groups),
                policy_winners_replayed=replayed, summary_groups=len(summary),
                saved_array_reference_scores_recomputed=side_array_checks)


def paired_summary(differences, seed):
    differences = np.asarray(differences, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(differences, size=(4000, len(differences))).mean(axis=1)
    return dict(n=len(differences), mean=float(differences.mean()), wins=int((differences > 0.).sum()),
                bootstrap_95=np.percentile(draws, (2.5, 97.5)).tolist())


def verify_color_match(folder):
    colors = csv_rows(folder / 'color_change.csv')
    scores = csv_rows(folder / 'scores.csv')
    seams = csv_rows(folder / 'boundaries.csv')
    identifiers = {row['id'] for row in colors}
    assert len(colors) == len(identifiers) == 50
    for row in colors:
        target = float(row['feather_total_rgb'])
        difference = abs(target - float(row['matched_total_rgb']))
        close(difference, row['matched_gap'], 1.e-12)
        assert difference <= max(8.e-5, target * 2.e-6)
        assert 0. <= float(row['matched_alpha']) <= 1.
    lookup = keyed(scores, ('id', 'blend', 'region'))
    regions = sorted({row['region'] for row in scores})
    seam_lookup = keyed(seams, ('id', 'blend'))
    matched_regions = {
        region: paired_summary([float(lookup[image_id, 'same_rgb_change', region]['mae_pp']) -
                                float(lookup[image_id, 'feather', region]['mae_pp'])
                                for image_id in sorted(identifiers, key=int)], 320127)
        for region in regions
    }
    matched_boundaries = {
        field: paired_summary([float(seam_lookup[image_id, 'same_rgb_change'][field]) -
                               float(seam_lookup[image_id, 'feather'][field])
                               for image_id in sorted(identifiers, key=int)], 320128)
        for field in ('boundary_mae_pp', 'correction_step_pp')
    }
    return dict(photos=len(colors), scores=len(scores), boundaries=len(seams),
                matched_rgb_max_gap=max(float(row['matched_gap']) for row in colors),
                feather_minus_uniform_improvement=matched_regions, boundary_improvement=matched_boundaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--ebb-attempt', type=int, default=2)
    parser.add_argument('--view-attempt', type=int, default=1)
    parser.add_argument('--color-attempt', type=int, default=1)
    args = parser.parse_args()
    destination = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not destination.exists(), destination
    ebb_folder = OUT / f'ebb-local-{args.ebb_attempt:03}'
    view_folder = OUT / f'focus-view-{args.view_attempt:03}'
    color_folder = OUT / f'color-match-{args.color_attempt:03}'
    for folder in (ebb_folder, view_folder, color_folder):
        verify_run(folder)
    ebb = verify_local_layers(ebb_folder)
    direction = verify_direction(view_folder)
    color = verify_color_match(color_folder)
    official = PROJECT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    prior = load(official / 'QA.json')
    assert prior['status'] == 'passed' and prior['sample_count'] == 654
    for file, field in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(official / file) == prior[field]
    bound_files = [Path(__file__), ebb_folder / 'run.json', view_folder / 'run.json',
                   color_folder / 'run.json', official / 'QA.json']
    qa = dict(status='passed', attempt=args.attempt, local_layer_checks=ebb, direction_checks=direction,
              matched_color_checks=color, official_654_receipts_checked=True,
              hash_bound_files={path.relative_to(PROJECT).as_posix(): digest(path) for path in bound_files})
    dump(destination, qa)
    print(f"Passed. Recomputed {ebb['saved_array_scores_recomputed']} saved-array scores and "
          f"{direction['policy_winners_replayed']} side-policy decisions across "
          f"{color['photos']} color-matched images.")
    print(destination.relative_to(PROJECT).as_posix())


if __name__ == '__main__':
    main()
