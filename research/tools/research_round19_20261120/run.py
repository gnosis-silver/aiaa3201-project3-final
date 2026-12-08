"""Calibrate global and layered RGB motion scores and evaluate held-out layouts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np
from scipy.stats import rankdata

from fixtures import CONDITIONS, FRAMES, ROUND18, array_hash, describe, layouts, render, textures
from motion_fit import METHODS, decision, endpoint_tracks, score_tracks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/part3_development'))
import dev_core

OUTPUT = ROOT / 'outputs/part3/round19-20261120'
PRIOR = ROOT / 'outputs/part3/round18-20261120/DELIVERY_QA.json'
SOURCE = [HERE / name for name in ('PROTOCOL.md', 'fixtures.py', 'motion_fit.py', 'run.py')]
SOURCE.extend([ROUND18 / 'scene.py', *(ROOT / 'tools' / name for name in (
    'part3_development/dev_core.py', 'part3/common.py', 'part2/evaluate_nyu.py',
))])


def doc(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): dev_core.legacy.sha(path) for path in paths}


def folder_for(stage, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUTPUT / f'{stage}-{attempt:03}'


def checked_run(folder):
    receipt = folder / 'run.json'
    record = doc(receipt)
    assert record['status'] == 'completed'
    assert record['source_sha256'] == fingerprints(SOURCE)
    assert record['output_sha256'] == fingerprints(ROOT / p for p in record['output_sha256'])
    return {**record['output_sha256'], **fingerprints([receipt])}


def analyse(layout, condition, rgb, mask, physical):
    xy, starting = endpoint_tracks(rgb)
    fits, track = score_tracks(xy, mask[0])
    automatic = fits['automatic']['membership']
    reference = track['reference_group']
    counts = dict(initial_corners=starting, full_tracks=len(xy), usable_count=int(track['usable'].sum()),
                  radial_count=int(track['radial'].sum()))
    records = []
    for method in METHODS:
        fit = fits[method]
        records.append(dict(layout=layout['layout'], condition=condition, method=method, **counts,
                            **{key: value for key, value in fit.items() if key != 'membership'},
                            focal_ratio=physical['focal_ratio']))
    points = [dict(layout=layout['layout'], condition=condition, track=i,
                   u0=a[0], v0=a[1], u16=b[0], v16=b[1], u31=c[0], v31=c[1],
                   usable=bool(track['usable'][i]), radial=bool(track['radial'][i]),
                   reference_group=int(reference[i]), auto_group=int(automatic[i]))
              for i, (a, b, c) in enumerate(xy)]
    return records, points


def collect(folder, roster, conditions, thresholds=None):
    measurements, tracks, clips, examples, equal_clips = [], [], [], [], []
    for layout in roster:
        bg, fg = textures(layout)
        identities = {}
        for condition in conditions:
            rgb, mask, poses = render(layout, condition, bg, fg)
            physical = describe(rgb, mask, poses)
            clips.append(dict(layout=layout['layout'], condition=condition, **physical))
            estimates, points = analyse(layout, condition, rgb, mask, physical)
            if thresholds is not None:
                for r in estimates:
                    cutoff = thresholds[r['method']]
                    r.update(threshold=cutoff, **decision(r['score'], r['slow'], r['method'], cutoff, r['focal_ratio']))
            measurements.extend(estimates)
            tracks.extend(points)
            identities[condition] = (physical, estimates)
            if layout['layout'] == 'holdout-00':
                filename = f'{condition}.npz'
                np.savez_compressed(folder / 'example' / filename, rgb=rgb, masks=mask, **poses)
                examples.append(dict(layout=layout['layout'], condition=condition, path=f'example/{filename}'))

        if 'zoom_object' in identities:
            a, a_est = identities['push']
            b, b_est = identities['zoom_object']
            assert a['rgb_sha256'] == b['rgb_sha256'] and a['masks_sha256'] == b['masks_sha256']
            for x, y in zip(a_est, b_est, strict=True):
                for key in ('score', 'slow', 'fast', 'state', 'triggered'):
                    assert x[key] == y[key]
            equal_clips.append(dict(layout=layout['layout'], equal_frames=FRAMES,
                                    camera_push_m=a['camera_delta_m'], camera_zoom_object_m=b['camera_delta_m'],
                                    compensated_board_motion_m=b['board_delta_m'], zoom_focal_ratio=b['focal_ratio'],
                                    sha256=a['rgb_sha256']))
        print(layout['layout'], flush=True)

    dev_core.dump(folder / 'layout_roster.json', roster)
    dev_core.csvout(folder / 'physical_inputs.csv', clips)
    dev_core.csvout(folder / 'scores.csv', measurements)
    dev_core.csvout(folder / 'tracks.csv', tracks)
    return measurements, tracks, examples, equal_clips


def calibrate(folder, roster):
    measured, tracks, _, _ = collect(folder, roster, ('zoom',))
    cutoffs = {}
    checks = {}
    for method in METHODS:
        scores = [r['score'] for r in measured if r['method'] == method]
        threshold = float(np.quantile([0. if x is None else x for x in scores], .95, method='higher'))
        cutoffs[method] = threshold
        checks[method] = dict(layouts=len(scores), scoreable=sum(x is not None for x in scores),
                              above_threshold=sum(x is not None and x > threshold for x in scores))
    return dict(thresholds=cutoffs, calibration=checks, tracks=len(tracks))


def summary(measured, points):
    groups = []
    for method in METHODS:
        for condition in CONDITIONS:
            subset = [r for r in measured if r['method'] == method and r['condition'] == condition]
            counts = Counter(r['state'] for r in subset)
            scores = [r['score'] for r in subset if r['score'] is not None]
            groups.append(dict(method=method, condition=condition, clips=len(subset), scoreable=len(scores),
                               triggered=sum(r['triggered'] for r in subset), push_compatible=counts['push_compatible'],
                               weak_evidence=counts['weak_evidence'], insufficient_tracks=counts['insufficient_tracks'],
                               local_expansion=counts['local_expansion'],
                               with_focal_support=sum(r['external_focal_trigger'] for r in subset),
                               median_score=float(np.median(scores)) if scores else None,
                               median_radial_count=float(np.median([r['radial_count'] for r in subset]))))

    pairing = []
    for method in METHODS:
        z = {r['layout']: r['score'] for r in measured if r['method'] == method and r['condition'] == 'zoom'}
        p = {r['layout']: r['score'] for r in measured if r['method'] == method and r['condition'] == 'push'}
        valid = [(z[key], p[key]) for key in z if z[key] is not None and p[key] is not None]
        z_all, p_all = [[float('-inf') if x is None else x for x in scores.values()] for scores in (z, p)]
        rz = rankdata(z_all + p_all)[len(z_all):]
        auc = (rz.sum() - len(p_all) * (len(p_all) + 1) / 2) / (len(z_all) * len(p_all))
        pairing.append(dict(method=method, layouts=len(z), joint_scoreable=len(valid),
                            push_higher=int(sum(b > a for a, b in valid)), auc_missing_as_low=float(auc)))

    scored_groups = Counter((r['condition'], r['auto_group'], r['reference_group']) for r in points if r['auto_group'])
    group_check = []
    for condition in CONDITIONS:
        for auto, target in ((1, 1), (2, 2)):
            known = sum(scored_groups[condition, auto, truth] for truth in (1, 2))
            clean = scored_groups[condition, auto, target]
            group_check.append(dict(condition=condition, auto_group=auto, known_points=known,
                                    excluded_edge_points=scored_groups[condition, auto, 0], matching_points=clean,
                                    correct_fraction=clean / known if known else None))
    return groups, pairing, group_check


def evaluate(folder, roster, calibrated):
    (folder / 'example').mkdir()
    thresholds = doc(calibrated / 'result.json')['thresholds']
    measured, tracks, examples, equal = collect(folder, roster, CONDITIONS, thresholds)
    aggregates, comparisons, group_check = summary(measured, tracks)
    dev_core.csvout(folder / 'summary.csv', aggregates)
    dev_core.csvout(folder / 'automatic_group_check.csv', group_check)
    return dict(layouts=len(roster), clips=len(roster) * len(CONDITIONS), score_rows=len(measured), tracks=len(tracks),
                examples=examples, byte_identical_controls=equal, paired_order=comparisons, summary=aggregates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibration', 'holdout'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--calibration-attempt', type=int, default=1)
    args = parser.parse_args()
    folder = folder_for(args.stage, args.attempt)
    folder.mkdir(parents=True)
    receipt = folder / 'run.json'
    start = perf_counter()
    record = dict(status='running', stage=args.stage, started_utc=dev_core.stamp(), command=sys.argv,
                  python=sys.executable, numpy=np.__version__, opencv=cv2.__version__)
    dev_core.dump(receipt, record)
    try:
        assert doc(PRIOR)['status'] == 'passed'
        record['source_sha256'] = fingerprints(SOURCE)
        for path in SOURCE:
            destination = folder / 'source_snapshot' / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        record['input_sha256'] = fingerprints([PRIOR])
        roster = list(layouts(args.stage))
        calibrated = folder_for('calibration', args.calibration_attempt)
        if args.stage == 'holdout':
            record['input_sha256'].update(checked_run(calibrated))
            assert not {r['seed'] for r in roster} & {r['seed'] for r in doc(calibrated / 'layout_roster.json')}
        dev_core.dump(receipt, record)
        cv2.setNumThreads(2)
        result = calibrate(folder, roster) if args.stage == 'calibration' else evaluate(folder, roster, calibrated)
        dev_core.dump(folder / 'result.json', result)
        files = [p for p in folder.iterdir() if p.is_file() and p != receipt]
        files.extend(sorted((folder / 'example').glob('*.npz')))
        record.update(status='completed', output_sha256=fingerprints(files))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter() - start)
        dev_core.dump(receipt, record)
        print(f'{folder.name}: {record["status"]} in {record["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
