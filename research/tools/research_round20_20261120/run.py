"""Freeze a real-motion roster and execute the locked paired tracking experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np
from scipy.stats import rankdata

from acquire import DATA, ROOT, SEQUENCES, archive_path, sha_file
from measure import (CHECKPOINTS, FOCAL_BIASES, METHODS, PIPELINES, automatic_fitter, background_membership,
                     background_patches, endpoint_tracks, fit_background, normalize_tracks, projection_error,
                     read_images, variant_images)
from tum import freeze_windows, metadata, retain_members

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools/part3_development'))
import dev_core

OUT = ROOT / 'outputs/part3/round20-20261120'
SOURCE_NOTE = ROOT / 'sources/web-evidence/2026-11-20-tum-rgbd-camera-motion.md'
PRIOR = ROOT / 'outputs/part3/round19-20261120'
DOWNLOADS = DATA / 'downloads.json'
VARIANTS = ('real_push', 'digital_zoom', 'real_push_zoom', 'real_rotation')
MOTION_THRESHOLD = 1.025


def doc(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): sha_file(path) for path in paths}


def folder_for(stage, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{stage}-{attempt:03}'


def freeze_scene(name, target, receipt):
    archive = archive_path(name)
    assert archive.stat().st_size == receipt['bytes'] and sha_file(archive) == receipt['sha256']
    texts = metadata(name)
    plan, counters = freeze_windows(name, texts)
    print(name, counters, flush=True)
    target.mkdir()
    for filename, content in texts.items():
        (target / filename).write_bytes(content)
    count = retain_members(name, target, plan)
    return plan, dict(sequence=name, files_retained=count, **counters)


def freeze(folder):
    data = folder / 'native_inputs'
    data.mkdir()
    archive_receipt = doc(DOWNLOADS)['archives']
    assert set(archive_receipt) == set(SEQUENCES)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {name: pool.submit(freeze_scene, name, data / name, archive_receipt[name]) for name in SEQUENCES}
        parts = [job.result() for job in jobs.values()]
    clips = [clip for selection, _ in parts for clip in selection]
    dev_core.dump(folder / 'pose_roster.json', clips)
    return dict(sequences=[summary for _, summary in parts], clips=len(clips),
                push=sum(r['kind'] == 'push' for r in clips), rotation=sum(r['kind'] == 'rotation' for r in clips),
                sources={name: archive_receipt[name] for name in SEQUENCES})


def check_frozen(folder):
    receipt = folder / 'run.json'
    record = doc(receipt)
    assert record['status'] == 'completed'
    assert record['output_sha256'] == fingerprints(ROOT / path for path in record['output_sha256'])
    for name, digest in record['source_sha256'].items():
        assert sha_file(ROOT / name) == digest
    return {**record['output_sha256'], **fingerprints([receipt])}


def finite_median(values):
    values = np.asarray(values)
    clean = values[np.isfinite(values)]
    return float(np.median(clean)) if len(clean) else None


def motion_scores(xy, selected, center, auto):
    fit, meta = auto(xy)
    radial, similarity, residual, chosen = fit_background(xy, selected, center)
    return {
        'automatic': (fit['slow'] if fit['score'] is not None else None, fit['score'],
                      fit['slow_residual_px'], fit['slow_points'], fit['membership'] == 1),
        'background_radial': (radial, None, None, int(chosen.sum()), chosen),
        'background_similarity': (similarity, None, residual, int(chosen.sum()), chosen),
    }, meta, fit['membership']


def triggered(method, scale, split_score, threshold):
    return bool(scale is not None and scale >= MOTION_THRESHOLD and (method != 'automatic' or split_score > threshold))


def observations(clip, name, rgb, ratios, t, r, k, depths, boxes, threshold):
    xy, starting = endpoint_tracks(rgb)
    beta = k[:2, 2]
    bg = background_membership(xy[:, 0], boxes)
    initial, error, projected_depth, supported = projection_error(xy, k, depths, ratios, t, r, name != 'digital_zoom')
    auto = automatic_fitter(beta)
    scores, ledgers = [], []
    assignments = {'background_box': bg, 'reference_z_m': initial, 'projected_z_m': projected_depth,
                   'reprojection_error_px': error, 'visible_reference': supported}
    for pipeline in PIPELINES:
        normalized = normalize_tracks(xy, k, ratios, r, pipeline)
        estimates, meta, membership = motion_scores(normalized, bg, beta, auto)
        assignments[pipeline + '_radial'] = meta['radial']
        assignments[pipeline + '_group'] = membership
        for method in METHODS:
            scale, split_score, residual, points, track_mask = estimates[method]
            selected = supported & track_mask
            scores.append(dict(clip=clip['clip'], sequence=clip['sequence'], category=clip['category'], variant=name,
                               pipeline=pipeline, method=method, scoreable=scale is not None,
                               trigger=triggered(method, scale, split_score, threshold), scale=scale,
                               threshold=MOTION_THRESHOLD, split_score=split_score, split_threshold=threshold if method == 'automatic' else None,
                               starting_corners=starting, full_tracks=len(xy), usable=int(meta['usable'].sum()),
                               radial=int(meta['radial'].sum()), method_points=points, support_points=int(selected.sum()),
                               median_reprojection_px=finite_median(error[selected]), fit_residual_px=residual,
                               focal_ratio=float(ratios[-1]), axial_m=0. if name == 'digital_zoom' else clip['axial_m'],
                               end_rotation_deg=0. if name == 'digital_zoom' else clip['end_rotation_deg']))

    for i, points in enumerate(xy):
        coords = {f'{axis}{t}': p[ix] for p, t in zip(points, CHECKPOINTS, strict=True) for ix, axis in enumerate(('u', 'v'))}
        ledgers.append(dict(clip=clip['clip'], variant=name, track=i, **coords,
                            **{key: values[i] for key, values in assignments.items()}))
    bias_records = []
    for bias in FOCAL_BIASES:
        assumed = ratios * (1 + bias * np.linspace(0, 1, len(ratios)))
        normalized = normalize_tracks(xy, k, assumed, r, 'focal_and_rotation')
        estimates, _, _ = motion_scores(normalized, bg, beta, auto)
        for method, (scale, split, *_unused) in estimates.items():
            bias_records.append(dict(clip=clip['clip'], variant=name, method=method, relative_bias=bias, scale=scale,
                                     split_score=split, scoreable=scale is not None,
                                     trigger=triggered(method, scale, split, threshold)))
    return scores, ledgers, bias_records


def rate_rows(estimates):
    result = []
    for sequence in ('all', *SEQUENCES):
        for name in VARIANTS:
            for pipeline in PIPELINES:
                for method in METHODS:
                    subset = [r for r in estimates if (sequence == 'all' or r['sequence'] == sequence) and
                              (r['variant'], r['pipeline'], r['method']) == (name, pipeline, method)]
                    if not subset:
                        continue
                    valid = [r for r in subset if r['scoreable']]
                    result.append(dict(sequence=sequence, variant=name, pipeline=pipeline, method=method,
                                       clips=len(subset), scored=len(valid), triggers=sum(r['trigger'] for r in subset),
                                       no_score=len(subset) - len(valid), median_scale=finite_median([r['scale'] for r in valid])))
    return result


def pair_rows(estimates):
    pairs = []
    for pipeline in PIPELINES:
        for method in METHODS:
            by_variant = {v: {r['clip']: r for r in estimates if (r['pipeline'], r['method'], r['variant']) == (pipeline, method, v)}
                          for v in VARIANTS[:3]}
            real, zoom, combined = [by_variant[name] for name in VARIANTS[:3]]
            assert real.keys() == zoom.keys() == combined.keys()
            clean = [key for key in real if real[key]['scoreable'] and zoom[key]['scoreable']]
            combined_valid = [key for key in real if real[key]['scoreable'] and combined[key]['scoreable']]
            absolute = [abs(real[key]['scale'] - combined[key]['scale']) for key in combined_valid]
            dz = [zoom[key]['scale'] if zoom[key]['scoreable'] else -np.inf for key in real]
            dp = [real[key]['scale'] if real[key]['scoreable'] else -np.inf for key in real]
            ranks = rankdata(dz + dp)[len(dz):]
            n = len(dz)
            auc = (ranks.sum() - n * (n + 1) / 2) / n**2
            pairs.append(dict(pipeline=pipeline, method=method, paired_clips=n, joint_scoreable=len(clean),
                              real_higher=sum(real[key]['scale'] > zoom[key]['scale'] for key in clean),
                              correct_pair=sum(real[key]['trigger'] and zoom[key]['scoreable'] and not zoom[key]['trigger'] for key in real),
                              real_zoom_joint=len(combined_valid), median_scale_difference_added_zoom=finite_median(absolute),
                              same_real_zoom_decision=sum(real[key]['trigger'] == combined[key]['trigger'] for key in combined_valid),
                              auc_missing_as_low=float(auc)))
    return pairs


def sensitivity(estimates):
    rows = []
    for bias in FOCAL_BIASES:
        for variant in VARIANTS:
            for method in METHODS:
                trials = [r for r in estimates if (r['relative_bias'], r['variant'], r['method']) == (bias, variant, method)]
                rows.append(dict(variant=variant, method=method, relative_bias=bias, clips=len(trials),
                                 scored=sum(r['scoreable'] for r in trials), triggers=sum(r['trigger'] for r in trials)))
    return rows


def score(folder, frozen):
    threshold = doc(PRIOR / 'calibration-001/result.json')['thresholds']['automatic']
    clips = doc(frozen / 'pose_roster.json')
    examples = folder / 'examples'
    examples.mkdir()
    scores, tracks, backgrounds, camera_data, focal_trials = [], [], [], [], []
    first_push = next(row['clip'] for row in clips if row['kind'] == 'push')
    for clip in clips:
        source = frozen / 'native_inputs' / clip['sequence']
        rgb, depth, k = read_images(clip, source)
        boxes = background_patches(depth[0])
        streams, reference = variant_images(clip, rgb, depth, k, boxes)
        backgrounds.append(dict(clip=clip['clip'], sequence=clip['sequence'], depth_reference_m=reference, boxes=boxes))
        for name, frames, factors, t, r in streams:
            result, ledger, bias = observations(clip, name, frames, factors, t, r, k, depth, boxes, threshold)
            scores.extend(result)
            tracks.extend(ledger)
            focal_trials.extend(bias)
            camera_data.append(dict(clip=clip['clip'], variant=name, k=k, ratios=factors, depth_reference_m=reference))
            if clip['clip'] == first_push:
                np.savez_compressed(examples / f'{name}.npz', rgb=frames, depth0=depth[0], depth31=depth[31],
                                    k=k, ratios=factors, position=t, pose=r)
        print(clip['clip'], ' -> ', len(streams), ' variants', flush=True)
    summary = rate_rows(scores)
    pair_summary = pair_rows(scores)
    dev_core.csvout(folder / 'scores.csv', scores)
    dev_core.csvout(folder / 'tracks.csv', tracks)
    dev_core.csvout(folder / 'summary.csv', summary)
    dev_core.csvout(folder / 'paired_summary.csv', pair_summary)
    dev_core.csvout(folder / 'focal_bias.csv', sensitivity(focal_trials))
    dev_core.csvout(folder / 'focal_bias_per_clip.csv', focal_trials)
    dev_core.dump(folder / 'background_regions.json', backgrounds)
    dev_core.dump(folder / 'image_parameters.json', camera_data)
    return dict(clips=len(clips), variants=len(camera_data), estimates=len(scores), tracks=len(tracks),
                first_example=first_push, method_threshold=threshold, paired=pair_summary, sums=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    args = parser.parse_args()
    folder = folder_for(args.stage, args.attempt)
    folder.mkdir(parents=True)
    info = folder / 'run.json'
    started = perf_counter()
    record = dict(status='running', start=dev_core.stamp(), args=sys.argv, python=sys.executable,
                  opencv=cv2.__version__, numpy=np.__version__)
    dev_core.dump(info, record)
    try:
        sources = [HERE / p for p in ('PROTOCOL.md', 'acquire.py', 'tum.py', 'measure.py', 'run.py')]
        sources.extend([HERE.parent / 'research_round19_20261120' / p for p in ('motion_fit.py', 'fixtures.py')])
        sources.extend([HERE.parent / 'research_round18_20261120/scene.py', ROOT / 'tools/part3_development/dev_core.py',
                        ROOT / 'tools/part3/common.py', ROOT / 'tools/part2/evaluate_nyu.py'])
        record['source_sha256'] = fingerprints(sources)
        for file in sources:
            destination = folder / 'source_snapshot' / file.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(file.read_bytes())
        source = [SOURCE_NOTE, DOWNLOADS, PRIOR / 'DELIVERY_QA.json', PRIOR / 'calibration-001/result.json']
        record['input_sha256'] = fingerprints(source)
        if args.stage == 'score':
            selected = folder_for('freeze', args.freeze_attempt)
            record['input_sha256'].update(check_frozen(selected))
        dev_core.dump(info, record)
        cv2.setNumThreads(2)
        result = freeze(folder) if args.stage == 'freeze' else score(folder, selected)
        dev_core.dump(folder / 'result.json', result)
        files = [p for p in folder.iterdir() if p.is_file() and p != info]
        for directory in ('native_inputs', 'examples'):
            files.extend(sorted(p for p in (folder / directory).rglob('*') if p.is_file()))
        record.update(status='completed', output_sha256=fingerprints(files))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(end=dev_core.stamp(), elapsed_s=perf_counter() - started)
        dev_core.dump(info, record)
        print(f'{folder.name}: {record["status"]} in {record["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
