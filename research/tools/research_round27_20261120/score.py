"""Measure RGB T-junction order against frozen Middlebury disparity references."""
import argparse
from collections import Counter
import math
from pathlib import Path

import cv2
import numpy as np

from records import (ASSETS, HERE, PROJECT, R17, SCENES, TOOLS, check_completed, csv_rows,
                     digest, dump, load, running, stage_folder, write_csv)
from research_round17_20261119.correspondences import calibration, decode_pfm
from surface import policy, probe

COVERAGE = (.25, .50, .75, 1.)
METHODS = ('depth', 'depth_plane', 'depth_with_t', 'depth_on_fused_selection')
SOURCES = (
    'research_round17_20261119/correspondences.py',
    'research_round11_20261119/stereo.py',
    'research_round11_20261119/assets.py',
    'research_round10_20261119/geometry.py',
    'research_round10_20261119/nyu.py',
    'research_20261118/protocol.py',
)


def taken(row, direction, truth):
    order = row[truth]
    if order is None:
        return 'unknown'
    if direction == 0:
        return 'abstained'
    if order == 0:
        return 'flat'
    return 'correct' if direction == order else 'wrong_order'


def coverage_table(rows):
    results, selected = [], []
    for scene in SCENES:
        candidates = [r for r in rows if r['scene'] == scene]
        scores = {r['id']: policy(r) for r in candidates}
        for fraction in COVERAGE:
            target = math.ceil(fraction * len(candidates))
            rankings = {
                metric: sorted(candidates, key=lambda r: (-scores[r['id']][metric], r['id']))[:target]
                for metric in ('base_score', 'plane_score', 'fused_score')
            }
            for method, rank, output in zip(METHODS, ('base_score', 'plane_score', 'fused_score', 'fused_score'),
                                            ('base', 'plane', 'fused', 'base'), strict=True):
                picks = rankings[rank]
                for j, pick in enumerate(picks, 1):
                    flags = scores[pick['id']]
                    selected.append(dict(scene=scene, coverage=fraction, method=method, rank=j, id=pick['id'],
                                         kind=pick['kind'], prediction=flags[output], confidence=flags[rank]))
                for label in ('truth', 'both_truth'):
                    outcomes = Counter(taken(r, scores[r['id']][output], label) for r in picks)
                    results.append(dict(scene=scene, reference=label, coverage=fraction, method=method,
                                        eligible=len(candidates), selected=target,
                                        **{key: outcomes[key] for key in ('correct', 'wrong_order', 'flat', 'unknown', 'abstained')}))
    return results, selected


def subgroup(rows):
    tables = []
    for name in ('tee', 'edge'):
        group = [r for r in rows if r['kind'] == name]
        for label in ('truth', 'both_truth'):
            for gap, weakness in (('all', None), ('raw', .01), ('raw', .03), ('raw', .05), ('plane', .03),
                                  ('both_pred', .03)):
                chosen = group
                if weakness is not None:
                    columns = {'raw': ('pred_gap',), 'plane': ('pred_plane_gap',),
                               'both_pred': ('pred_gap', 'pred_plane_gap')}[gap]
                    chosen = [r for r in group if all(abs(r[key]) <= math.log1p(weakness) for key in columns)]
                flat = [r for r in chosen if r[label] == 0]
                known = [r for r in chosen if r[label] not in (None, 0)]
                correct = Counter()
                matched = []
                for row in known:
                    p = policy(row)
                    correct.update(key for key in ('base', 'plane', 't', 'fused') if p[key] == row[label])
                    matched.append((p['base'] == row[label], p['t'] == row[label]))
                tables.append(dict(kind=name, reference=label, weak_by=gap, weakness=weakness,
                                   n=len(chosen), real_step=len(known), flat=len(flat), unknown=len(chosen)-len(flat)-len(known),
                                   physical_scenes=len({r['scene'] for r in known}),
                                   correct_depth=correct['base'], correct_plane=correct['plane'],
                                   correct_t=correct['t'] if name == 'tee' else None,
                                   correct_fused=correct['fused'],
                                   gained_with_t=sum(not old and new for old, new in matched) if name == 'tee' else None,
                                   lost_with_t=sum(old and not new for old, new in matched) if name == 'tee' else None))
    return tables


def paired_interval(values, rng_seed):
    delta = np.array(values, np.float64)
    sampled = np.random.default_rng(rng_seed).choice(delta, size=(6000, len(delta))).mean(axis=1)
    return dict(n=len(delta), mean=float(delta.mean()), bootstrap95=np.percentile(sampled, (2.5, 97.5)).tolist())


def rollup(scored, coverage):
    tables = {}
    for label in ('truth', 'both_truth'):
        for fraction in COVERAGE:
            sample = [r for r in coverage if r['reference'] == label and r['coverage'] == fraction]
            methods = {name: [r for r in sample if r['method'] == name] for name in METHODS}
            metrics = ('correct', 'wrong_order', 'flat', 'unknown', 'abstained')
            totals = {name: {key: sum(r[key] for r in data) for key in ('selected', *metrics)}
                      for name, data in methods.items()}
            effects = {}
            for control in ('depth', 'depth_plane', 'depth_on_fused_selection'):
                table = zip(methods[control], methods['depth_with_t'], strict=True)
                delta = []
                for a, b in table:
                    assert a['scene'] == b['scene'] and a['selected'] == b['selected']
                    delta.append((b['correct'] - a['correct']) / a['selected'])
                effects[control] = paired_interval(delta, 320127)
            tables.setdefault(label, {})[str(fraction)] = dict(totals=totals, correct_fraction_delta=effects)
    known_pairs = {r['pair']: r for r in scored if r['kind'] == 'edge'}
    paired = [(r, known_pairs[r['pair']]) for r in scored if r['kind'] == 'tee' and r['pair'] in known_pairs]
    paired_classes = Counter((t['truth'] is not None, edge['truth'] is not None) for t, edge in paired)
    return dict(subgroups=subgroup(scored), coverage=tables,
                reference_agreement=dict(both_measured=sum(r['truth'] is not None and r['both_truth'] is not None for r in scored),
                                         agrees=sum(r['truth'] is not None and r['truth'] == r['both_truth'] for r in scored)),
                paired_edges=dict(total=len(paired), both_evaluable=paired_classes[True, True],
                                  t_step=sum(t['truth'] not in (None, 0) for t, e in paired if e['truth'] is not None),
                                  control_step=sum(e['truth'] not in (None, 0) for t, e in paired if t['truth'] is not None)),
                review=[{field:r[field] for field in ('id', 'scene', 'shape', 'appearance', 'truth', 'truth_reason',
                                                       'both_truth', 'pred_gap', 'pred_plane_gap')}
                        for r in scored if r['shape']])


def score_scene(scene, inputs, queries, annotations):
    scene_files = ASSETS / scene
    cal = calibration(scene_files / 'calib.txt')
    assert cal['doffs_px'] == 0. and cal['left'] == cal['right'] and cal['baseline_m'] > 0.
    left, right = [decode_pfm((scene_files / f'disp{i}.pfm').read_bytes())[0] for i in (0, 1)]
    depth = np.load(inputs / 'depth' / f'{scene}-0.npy', allow_pickle=False)
    assert left.shape == right.shape == depth.shape and np.isfinite(depth).all() and (depth > 0.).all()
    outputs, reference_diagnostics = [], []
    for query in queries:
        details, evidence = probe(query, left, right, depth)
        label = annotations.get(query['id'], {})
        row = dict(**query, **evidence, shape=label.get('shape', ''), appearance=label.get('appearance', ''))
        p = policy(row)
        outputs.append(dict(**row, **p))
        for (offset, subset), stats in details.items():
            reference_diagnostics.append(dict(id=query['id'], offsets=offset, subset=subset, **stats))
    return outputs, reference_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--rgb-attempt', type=int, default=1)
    parser.add_argument('--review-attempt', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rgb = stage_folder('rgb', args.rgb_attempt)
    review = stage_folder('review', args.review_attempt)
    check_completed(rgb)
    check_completed(review)
    assert load(review / 'configuration.json')['rgb'] == rgb.name
    inference = R17 / 'infer-001'
    original_freeze = R17 / 'freeze-001'
    prior = load(original_freeze / 'run.json')
    cache = load(inference / 'run.json')
    assert prior['status'] == cache['status'] == 'completed'
    truth_files = [ASSETS / scene / name for scene in SCENES for name in ('calib.txt', 'disp0.pfm', 'disp1.pfm')]
    depths = [inference / 'depth' / f'{scene}-0.npy' for scene in SCENES]
    for files, fingerprints in ((truth_files, prior['input_sha256']), (depths, cache['output_sha256'])):
        for path in files:
            assert digest(path) == fingerprints[path.relative_to(PROJECT).as_posix()], path
    inputs = [*truth_files, *depths, rgb / 'run.json', rgb / 'queries.csv', review / 'run.json',
              review / 'appearance.csv', inference / 'run.json', original_freeze / 'run.json']
    sources = [Path(__file__), HERE / 'surface.py', *(TOOLS / path for path in SOURCES)]
    folder = stage_folder('score', args.attempt)
    config = dict(scenes=SCENES, rgb=rgb.name, review=review.name, inference=inference.name,
                  coverage=COVERAGE, model_weak_relative_difference=.03)
    with running(folder, sources, inputs, config):
        frozen = csv_rows(rgb / 'queries.csv')
        annotations = {r['id']: r for r in csv_rows(review / 'appearance.csv')}
        all_scores, probes = [], []
        for scene in SCENES:
            rows, diagnostics = score_scene(scene, inference, [r for r in frozen if r['scene'] == scene], annotations)
            all_scores.extend(rows)
            probes.extend(diagnostics)
            print(scene, len(rows), flush=True)
        assert len(all_scores) == len(frozen) == len({r['id'] for r in all_scores})
        coverage, selected = coverage_table(all_scores)
        write_csv(folder / 'per_query.csv', all_scores)
        write_csv(folder / 'reference_probes.csv', probes)
        write_csv(folder / 'coverage.csv', coverage)
        write_csv(folder / 'selection.csv', selected)
        dump(folder / 'summary.json', rollup(all_scores, coverage))


if __name__ == '__main__':
    main()
