"""Isolate first-end error and compare cues at one shared request budget."""

import argparse
import math
from pathlib import Path

import numpy as np

from paths32 import CAMERA, bound, dump, experiment, load, stage, write_csv
from calculation import METHODS, geometry, length, measurements, noise
from score import groups, interval, masks, sets


MEASURED = ('repeat', 'opposite', 'two_endpoints', 'repeat_flat')
ORDER = (*MEASURED, 'ideal_near', 'once_flat')


def run_scene(case, name, seed):
    perturb = .02*noise(seed, len(case['ids']))
    error_first, error_second = perturb
    values, risk = measurements(case, *perturb)
    near_ray, far_ray, p_near, p_far, z_near, z_far = geometry(case)
    chosen = [values[METHODS.index(method)] for method in MEASURED]
    chosen.extend((length(near_ray, far_ray, z_near, z_far + error_second),
                   np.linalg.norm(near_ray-far_ray, axis=1) * (case['range_first']+error_first)))
    first_depth = p_near * (case['range_first'] + error_first) / case['anchor_prediction']
    start_deviation = 100.*np.abs(first_depth-z_near)
    truth = case['reference']
    errors = 100.*np.abs(np.stack(chosen)-truth)
    score = []
    for label, pool in sets(case).items():
        _, _, all_reads = masks(case, pool)
        if not all_reads.any():
            continue
        metrics = errors[:, :, all_reads]
        score.append(dict(scene=name, group=label, lines=int(all_reads.sum()),
                          near_depth_abs_cm=float(start_deviation[:, all_reads].mean()),
                          **{k: float(value.mean()) for k, value in zip(ORDER, metrics, strict=True)},
                          **{f'{k}_over5_pct': 100.*float(np.mean(value > 5.)) for k, value in zip(ORDER, metrics, strict=True)}))

    _, shared, _ = masks(case, case['eligible'])
    one = values[METHODS.index('one')][:, shared]
    other = values[METHODS.index('opposite')][:, shared]
    base = 100.*np.abs(one-truth[shared])
    increment = 100.*np.abs(other-truth[shared]) - base
    count = math.ceil(.50*one.shape[1])
    depth_only = np.abs(p_near-p_far)*((case['range_first']+error_first)/case['anchor_prediction'])/.05
    color = np.broadcast_to(case['color'], risk.shape)
    method_values = {}
    for label, signal in (('both', risk), ('depth', depth_only), ('rgb', color)):
        chosen = np.argsort(-signal[:, shared], axis=1, kind='stable')[:, :count]
        method_values[label] = float(base.mean() + np.take_along_axis(increment, chosen, axis=1).mean()*count/one.shape[1])
    method_values['random'] = float(base.mean()+increment.mean()*count/one.shape[1])
    return score, dict(scene=name, offered=one.shape[1], requests=count, **method_values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen, score = stage('freeze', args.freeze_attempt), stage('score', args.score_attempt)
    target = stage('followup', args.attempt)
    files = [bound(frozen), bound(score, ('summary.json',))]
    sources = [Path(__file__), CAMERA, *(Path(__file__).with_name(name) for name in ('FOLLOWUP.md', 'calculation.py', 'score.py'))]
    settings = dict(read_sigma_m=.02, request_fraction=.50, freeze=frozen.name, score=score.name)
    with experiment(target, sources, [p for block in files for p in block], settings):
        observed, ranking = [], []
        for seed, row in enumerate(load(frozen/'roster.json')):
            if row['domain'] != 'stereo':
                continue
            name = row['scene']
            with np.load(frozen/f'{name}.npz', allow_pickle=False) as inputs:
                evidence, cues = run_scene(inputs, name, seed)
            observed.extend(evidence)
            ranking.append(cues)
        fields = ['near_depth_abs_cm', *ORDER, *(f'{method}_over5_pct' for method in ORDER)]
        cases = [dict(group=key, lines=sum(row['lines'] for row in block), scenes=len(block),
                      **{field: float(np.mean([r[field] for r in block])) for field in fields})
                 for (key,), block in groups(observed, 'group').items()]
        requests = {label: dict(mae_cm=float(np.mean([row[label] for row in ranking])),
                                versus_random_interval95_cm=interval([row[label]-row['random'] for row in ranking]))
                    for label in ('depth', 'rgb', 'both', 'random')}
        write_csv(target/'matched_endpoint_support.csv', observed)
        write_csv(target/'request_cues.csv', ranking)
        dump(target/'summary.json', dict(matched_support=cases, equal_budget=requests))
        print(cases[0], requests, flush=True)


if __name__ == '__main__':
    main()
