"""Aggregate phase evidence by physical image and retain the adoption decision."""

from collections import defaultdict

import numpy as np


def by_scene(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scene']].append(row)
    return grouped


def equal_scene(rows, getter, bootstrap=False):
    means = []
    for scene in by_scene(rows).values():
        values = [value for row in scene if (value := getter(row)) is not None]
        if values:
            means.append(float(np.mean(values)))
    if not means:
        return None
    if not bootstrap:
        return float(np.mean(means))
    rng = np.random.default_rng(32013304)
    repeated = rng.choice(means, (4000, len(means)), replace=True).mean(axis=1)
    return dict(mean=float(np.mean(means)), interval95=np.quantile(repeated, (.025, .975)).tolist(), scenes=len(means))


def counts(subset, threshold):
    row = {field: sum(bool(r[f'{field}{threshold}']) for r in subset) for field in
           ('base', 'plus7', 'high', 'all_base_missing', 'stable_alt', 'repeated5of6_alt', 'single_alt', 'vary')}
    row['baseline_plus7_union'] = sum(r[f'base{threshold}'] or r[f'plus7{threshold}'] for r in subset)
    row['plus7_new'] = sum(not r[f'base{threshold}'] and r[f'plus7{threshold}'] for r in subset)
    row['high_new'] = sum(not r[f'base{threshold}'] and r[f'high{threshold}'] for r in subset)
    row['stable_scenes'] = sorted({r['scene'] for r in subset if r[f'stable_alt{threshold}']})
    return row


def group_scores(rows):
    fields = ('phase_residual_corr', 'along_residual_corr', 'same_phase_log_points', 'adjacent_phase_log_points',
              'along_same_log_points', 'along_adjacent_log_points', 'fill_log_points', 'phase_span_log_points',
              'base_area', 'plus7_area', 'high_area')
    averages = {key: equal_scene(rows, lambda r: r[key]) for key in fields}
    delta = equal_scene(rows, lambda r: r['adjacent_phase_log_points']-r['same_phase_log_points'], bootstrap=True)
    auto = [r for r in rows if r['auto_vary'] is not None]
    return dict(segments=len(rows), scenes=len(by_scene(rows)), phase_metrics=averages, cross_minus_same=delta,
                thresholds={str(key): counts(rows, key) for key in (2, 3, 5)},
                automatic_camera=dict(segments=len(auto), scenes=len(by_scene(auto)),
                    **{field: sum(bool(r[field]) for r in auto) for field in ('auto_base', 'auto_vary',
                       'auto_both_alternative', 'known_reflect_both_alternative')}))


def summarize(rows, timings):
    groups = {domain: {kind: group_scores([r for r in rows if r['domain'] == domain and r['kind'] == kind])
                       for kind in ('rod', 'print')} for domain in ('synthetic', 'stereo')}
    real = groups['stereo']
    stable = real['rod']['thresholds']['3']
    contrast = real['rod']['cross_minus_same']
    movement = real['rod']['phase_metrics']
    components = dict(three_segments_three_scenes=stable['stable_alt'] >= 3 and len(stable['stable_scenes']) >= 3,
                      no_stable_print_false_foreground=real['print']['thresholds']['3']['stable_alt'] == 0,
                      greater_than_translation_and_fill=(contrast is not None and contrast['interval95'][0] > 0. and
                           movement['phase_span_log_points'] > movement['fill_log_points']))
    condition = all(components.values())
    timings = {field: 1000.*float(np.median([r[field] for r in timings]))
               for field in ('typical_seconds', 'pair_seconds', 'high_seconds')}
    return {'groups': groups, 'continue_to_two_edge_repair': condition, 'decision_checks': components,
            'timing_ms': timings,
            'identical_rgb_geometry_control': dict(segments=groups['synthetic']['rod']['segments'],
                  explanation='The same image can be assigned planar depths at the synthetic rod locations. '
                              'All scores above those strips are identical under this alternative reference.')}
