"""Summarize paired length error, reading coverage and equally sized requests."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from paths32 import CAMERA, bound, dump, experiment, load, stage, write_csv
from calculation import METHODS, SCENARIOS, displaced, geometry, measurements, noise
from reference import CROSS, PLANAR, UNKNOWN


MAIN = 'sigma2'
BUDGETS = (.25, .50, .75)
THRESHOLD = 2.
WORSE = 5.


def sets(case):
    planar = case['geometry'] == PLANAR
    axial = case['axial_fraction']
    available = case['eligible']
    return {'all': available, 'near_equal': available & planar & (axial <= .2),
            'sloped': available & planar & (axial >= .4), 'cross': available & (case['geometry'] == CROSS),
            'unknown': available & (case['geometry'] == UNKNOWN)}


def masks(case, band):
    first = band & np.isfinite(case['range_first'])
    _, _, _, _, near, far = geometry(case)
    common = first & np.isfinite(far)
    return first, common, common & np.isfinite(near)


def distribution(errors):
    return {'mae_cm': float(errors.mean()), 'over5_pct': 100.*float(np.mean(errors > WORSE))}


def paired_by_group(case, errors, scenario, scene, domain):
    rows = []
    for group, band in sets(case).items():
        first, same, both = masks(case, band)
        if not same.any():
            continue
        for method, i in zip(METHODS, range(len(METHODS)), strict=True):
            selected = both if method == 'two_endpoints' else same
            if not selected.any():
                continue
            subset = errors[i][:, selected]
            repeat = errors[METHODS.index('repeat')][:, selected]
            rows.append(dict(domain=domain, scene=scene, group=group, scenario=scenario, method=method,
                             offers=int(band.sum()), first_ref=int(first.sum()), paired=int(same.sum()),
                             scored=int(selected.sum()), **distribution(subset),
                             delta_from_repeat_cm=float((subset-repeat).mean()),
                             wins_vs_repeat_pct=100.*float(np.mean(subset < repeat-1.e-10))))
    return rows


def select_budget(errors, common, risk, domain, scene):
    one = errors[METHODS.index('one')][:, common]
    second = errors[METHODS.index('opposite')][:, common]
    by_risk = np.argsort(-risk[:, common], axis=1, kind='stable')
    delta = second - one
    big_delta = (second > WORSE).astype(float) - (one > WORSE)
    rows = []
    for share in BUDGETS:
        count = math.ceil(share*one.shape[1])
        take = by_risk[:, :count]
        usage = count / one.shape[1]
        ranked = np.take_along_axis(delta, take, axis=1)
        ranked_big = np.take_along_axis(big_delta, take, axis=1)
        rows.append(dict(domain=domain, scene=scene, offered=one.shape[1], fraction=share, requests=count,
                         one_mae_cm=float(one.mean()), always_second_mae_cm=float(second.mean()),
                         ranked_mae_cm=float(one.mean()+usage*ranked.mean()),
                         random_expected_mae_cm=float(one.mean()+usage*delta.mean()),
                         ranked_over5_pct=100.*float((one > WORSE).mean()+usage*ranked_big.mean()),
                         random_expected_over5_pct=100.*float((one > WORSE).mean()+usage*big_delta.mean())))
    return rows


def fixed_router(case, errors, risk, domain, scene):
    rows = []
    one, second = (errors[METHODS.index(key)] for key in ('one', 'opposite'))
    for group, pool in sets(case).items():
        first, common, _ = masks(case, pool)
        if not first.any():
            continue
        ask = risk[:, first] > THRESHOLD
        output_one = ~ask
        replay = common[first][None, :]
        output_two = ask & replay
        after = np.where(ask, second[:, first], one[:, first])
        scored = np.isfinite(after)
        assert np.array_equal(scored, output_one | output_two)
        one_big = int(((one[:, first] > WORSE) & output_one).sum())
        two_big = int(((second[:, first] > WORSE) & output_two).sum())
        rows.append(dict(domain=domain, scene=scene, group=group, first_reference_lines=int(first.sum()),
                         trials=ask.size, request=int(ask.sum()), stop_after_one=int(output_one.sum()),
                         replayed_second=int(output_two.sum()), missing_second=int((ask & ~replay).sum()),
                         large_after_one=one_big, large_after_two=two_big,
                         mae_cm=float(after[scored].mean()) if scored.any() else None))
    return rows


def landing_evidence(errors, offsets, case, scene, domain):
    rows = []
    idx = METHODS.index('opposite')
    first, same, _ = masks(case, case['eligible'])
    far = geometry(case)[-1]
    absolute = 100.*np.abs(offsets-case['reference'])
    for i, jump in enumerate(case['displaced_ranges'].T):
        base = same & np.isfinite(jump)
        changed = np.abs(jump-far) > .05
        for condition, valid in (('all', base), ('changed_5cm', base & changed)):
            if not valid.any():
                continue
            exact = errors[idx][:, valid]
            displaced = absolute[i][:, valid]
            rows.append(dict(domain=domain, scene=scene, offset=i, grouping=condition, count=int(valid.sum()),
                             exact_mae_cm=float(exact.mean()), shifted_mae_cm=float(displaced.mean()),
                             paired_delta_cm=float((displaced-exact).mean())))
    return rows


def groups(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def average(records, field):
    return float(np.mean([row[field] for row in records]))


def interval(deltas):
    values = np.asarray(deltas)
    seed = np.random.default_rng(320132)
    lo, hi = np.quantile(values[seed.integers(len(values), size=(4000, len(values)))].mean(axis=1), [.025, .975])
    return [float(lo), float(hi)]


def aggregate(scores, budgets, router, landing, reproduction):
    geometry = []
    for key, pairs in groups(scores, 'domain', 'scenario', 'group', 'method').items():
        info = dict(zip(('domain', 'scenario', 'group', 'method'), key))
        deltas = [row['delta_from_repeat_cm'] for row in pairs]
        geometry.append(dict(**info, scenes=len(pairs), lines=sum(row['scored'] for row in pairs),
                             mae_cm=average(pairs, 'mae_cm'), over5_pct=average(pairs, 'over5_pct'),
                             delta_from_repeat_cm=float(np.mean(deltas)), paired_scene_interval95=interval(deltas),
                             scenes_improved_over_repeat=sum(x < 0. for x in deltas)))
    rates = []
    for (domain, budget), rows in groups(budgets, 'domain', 'fraction').items():
        fields = ('one_mae_cm', 'always_second_mae_cm', 'ranked_mae_cm', 'random_expected_mae_cm',
                  'ranked_over5_pct', 'random_expected_over5_pct')
        differences = [row['ranked_mae_cm'] - row['random_expected_mae_cm'] for row in rows]
        rates.append(dict(domain=domain, fraction=budget, scenes=len(rows), requests=sum(row['requests'] for row in rows),
                          offered=sum(row['offered'] for row in rows), **{key: average(rows, key) for key in fields},
                          ranked_minus_random_cm=interval(differences)))
    routes = [dict(domain=domain, group=band, scenes=len(rows),
                   **{key: sum(row[key] for row in rows) for key in ('first_reference_lines', 'trials', 'request',
                       'stop_after_one', 'replayed_second', 'missing_second', 'large_after_one', 'large_after_two')})
              for (domain, band), rows in groups(router, 'domain', 'group').items()]
    missed = []
    for (domain, category), scored in groups(landing, 'domain', 'grouping').items():
        scenes = groups(scored, 'scene')
        metrics = {}
        for key in ('exact_mae_cm', 'shifted_mae_cm', 'paired_delta_cm'):
            per_scene = [sum(row['count']*row[key] for row in rows)/sum(row['count'] for row in rows)
                         for rows in scenes.values()]
            metrics[key] = float(np.mean(per_scene))
        missed.append(dict(domain=domain, category=category, scenes=len(scenes),
                           line_offset_pairs=sum(row['count'] for row in scored), **metrics))
    return dict(pairing=geometry, request_budgets=rates, fixed_request_rule=routes, landing=missed,
                availability=reproduction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen = stage('freeze', args.freeze_attempt)
    target = stage('score', args.attempt)
    sources = [Path(__file__), Path(__file__).with_name('paths32.py'), Path(__file__).with_name('calculation.py'), CAMERA]
    roster = load(frozen/'roster.json')
    with experiment(target, sources, bound(frozen), dict(from_stage=frozen.name, scenarios=SCENARIOS,
                                                         methods=METHODS, budget=BUDGETS, request_threshold=THRESHOLD)):
        rows, budgets, route, landing, counts = [], [], [], [], []
        for scene_id, row in enumerate(roster):
            scene, domain = row['scene'], row['domain']
            with np.load(frozen/f'{scene}.npz', allow_pickle=False) as store:
                case = {name: store[name] for name in store.files}
            offer = case['eligible']
            first, shared, both = masks(case, offer)
            counts.append(dict(domain=domain, scene=scene, offered=int(offer.sum()), first=int(first.sum()),
                               first_and_second=int(shared.sum()), both_endpoints_and_first=int(both.sum())))
            draws = noise(scene_id, len(offer))
            outcomes = []
            for label, sigma, bias in SCENARIOS:
                n = sigma*draws if sigma else np.zeros((2, 1, draws.shape[-1]))
                values, risk = measurements(case, *n, common_bias=bias)
                if label == 'exact':
                    np.testing.assert_allclose(values[0, 0], case['original_single'], atol=1.e-9)
                err = 100.*np.abs(values-case['reference'])
                rows.extend(paired_by_group(case, err, label, scene, domain))
                finite_value = np.isfinite(values[0, 0])
                assert np.array_equal(finite_value, np.isfinite(case['range_first']))
                outcomes.append((err.mean(axis=1), np.where(np.isfinite(err[:, 0]), (err > WORSE).mean(axis=1), np.nan)))
                if label == MAIN:
                    budgets.extend(select_budget(err, shared, risk, domain, scene))
                    route.extend(fixed_router(case, err, risk, domain, scene))
                    landing.extend(landing_evidence(err, displaced(case, *n), case, scene, domain))
                    if domain == 'stereo':
                        right_only = 100.*np.abs(values-case['right_reference'])
                        rows.extend(paired_by_group(case, right_only, 'sigma2_right_reference', scene, domain))
                        outcomes.append((right_only.mean(axis=1), np.where(np.isfinite(right_only[:, 0]),
                                                                          (right_only > WORSE).mean(axis=1), np.nan)))
            summary = np.array(outcomes)
            np.savez_compressed(target/f'{scene}.npz', mean_error_cm=summary[:, 0], over5=summary[:, 1])
            print(scene, int(shared.sum()), 'paired', flush=True)
        write_csv(target/'by_scene.csv', rows)
        write_csv(target/'request_budgets.csv', budgets)
        write_csv(target/'fixed_request_rule.csv', route)
        write_csv(target/'landings.csv', landing)
        dump(target/'summary.json', aggregate(rows, budgets, route, landing, counts))


if __name__ == '__main__':
    main()
