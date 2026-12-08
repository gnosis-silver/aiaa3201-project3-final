"""Compare equal-budget anchor placement and monotone depth correction."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from workspace import CAMERA, CAPTURE, CAPTURE_DEPTH, EVAL, GEOMETRY, GEOMETRY_DEPTH, PROJECT, TRIANGLE
from workspace import checked, dump, experiment, load, parent_inputs, stage_folder, write_csv
from camera_math import bilinear
from research_round29_20261120.evaluate import REPEATS, noise_vectors, scale_to
from research_round29_20261120.triangulate import MAIN_GATE, triangulate
from summarize import summarize


COUNTS = (8, 16)
BASELINES = (.20, .40)
MINIMUM_GAP = 1.08
MIN_TEST_POINTS = 24


@dataclass
class CameraPair:
    uv: np.ndarray
    k: np.ndarray
    rotation: np.ndarray
    center: np.ndarray
    prediction: np.ndarray
    reference: np.ndarray
    reference_supported: np.ndarray


def take_evenly(indices, count):
    return indices[np.floor((np.arange(count) + .5) * len(indices) / count).astype(int)]


def choose_anchors(size, count):
    order = np.arange(size)
    lower, upper = size // 3, size - size // 3
    middle = order[lower:upper]
    if len(middle) < count or lower < count // 2:
        return None
    spread = np.concatenate((take_evenly(order[:lower], count // 2), take_evenly(order[upper:], count // 2)))
    return {'compact': take_evenly(middle, count), 'spread': spread}


def correct_depth(prediction, near, far):
    xp = [near[0], far[0]]
    offset = [near[1] - near[0], far[1] - far[0]]
    logp = np.log(prediction)
    return np.exp(logp + np.interp(logp, xp, offset))


def metrics(table, method, values, reference):
    for frame, (value, truth) in enumerate(zip(values, reference, strict=True)):
        table[f'{method}_absrel{frame}'] = float(100. * np.mean(np.abs(value / truth - 1.)))


def anchor_geometry(pair, allowed):
    ids = np.flatnonzero(allowed)
    coordinates = pair.uv[:, ids]
    result = triangulate(*coordinates, pair.k, pair.rotation, pair.center)
    good = np.flatnonzero(result.accepted(MAIN_GATE))
    rank = good[np.argsort(result.first_z[good], kind='stable')]
    found = ids[rank]
    depth = np.stack((result.first_z[rank], result.second_z[rank]))
    estimate = np.stack([bilinear(image, coords) for image, coords in zip(
        pair.prediction, pair.uv[:, found], strict=True)])
    return found, depth, estimate


def within_group(row, name, chosen, found, measured, estimate, predict, refz, anchor_truth, supported):
    ids = found[chosen]
    count = len(chosen)
    fit_measure, fit_predict = measured[:, chosen], estimate[:, chosen]
    split = count // 2
    settings = np.stack([np.median(np.log(data[:, side]), axis=1) for data in (fit_predict, fit_measure)
                         for side in (slice(None, split), slice(split, None))]).T
    row[f'{name}_indices'] = ' '.join(map(str, ids))
    near_m, far_m = np.exp(settings[0, 2:])
    row[f'{name}_near_m'], row[f'{name}_far_m'] = float(near_m), float(far_m)
    row[f'{name}_in_range'] = bool(near_m <= row['reference_m'] <= far_m)
    usable = supported[ids]
    row[f'{name}_supported_anchors'] = int(usable.sum())
    row[f'{name}_anchor_absrel0'] = (float(100. * np.median(np.abs(fit_measure[0, usable] /
                                                                 anchor_truth[0, ids[usable]] - 1.)))
                                          if usable.any() else None)
    scaling, shaped = [], []
    for frame, (pnear, pfar, znear, zfar) in enumerate(settings):
        factor = scale_to(fit_predict[frame], fit_measure[frame])
        permit = bool(pfar - pnear >= np.log(MINIMUM_GAP) and zfar > znear)
        scaled = factor * predict[frame]
        scaling.append(scaled)
        shaped.append(correct_depth(predict[frame], (pnear, znear), (pfar, zfar)) if permit else scaled)
        row[f'{name}_curve_used{frame}'] = permit
        row[f'{name}_pred_ratio{frame}'] = float(np.exp(pfar - pnear))
        row[f'{name}_scale{frame}'] = factor
    metrics(row, f'{name}_scale', scaling, refz)
    metrics(row, f'{name}_curve', shaped, refz)


def score_unit(meta, pair, allowed, refuv, refz):
    found, measured, estimate = anchor_geometry(pair, allowed)
    ref_ok = refz.shape[1] >= MIN_TEST_POINTS
    base = dict(**meta, fit_candidates=int(allowed.sum()), good_indices=len(found), test_points=refz.shape[1],
                reference_ok=ref_ok)
    coverage, scores = [], []
    for count in COUNTS:
        groups = choose_anchors(len(found), count)
        record = dict(**base, anchor_count=count, anchor_budget_ok=groups is not None)
        coverage.append(record)
        if not ref_ok or groups is None:
            continue
        sample = np.stack([bilinear(model, uv) for model, uv in zip(pair.prediction, refuv, strict=True)])
        row = dict(**record, reference_m=float(np.median(refz[0])))
        metrics(row, 'raw', sample, refz)
        scales = [scale_to(model, z) for model, z in zip(estimate, measured, strict=True)]
        metrics(row, 'all_scale', np.array(scales)[:, None] * sample, refz)
        for name, chosen in groups.items():
            within_group(row, name, chosen, found, measured, estimate, sample, refz,
                         pair.reference, pair.reference_supported)
        scores.append(row)
    return coverage, scores


def synthetic_scene(layout, scene, maps):
    case = scene['case']
    points = scene['views']
    perturb = noise_vectors(case, len(layout['anchor']))
    uv, z, k = layout['uv'], layout['z'], layout['k']
    rotations, centers = layout['rotation'], layout['center']
    mask, labels = layout['anchor'], layout['labels']
    labels_found = np.unique(labels)
    supported = np.ones(len(labels), dtype=bool)
    cover, score = [], []
    for view in points:
        if view['baseline_m'] not in BASELINES:
            continue
        j = view['view']
        for sigma, repeats in ((0., 1), (1., REPEATS)):
            for repeat in range(repeats):
                noisy = np.stack((uv[0], uv[j] + sigma * perturb[repeat]))
                pair = CameraPair(noisy, k, rotations[j], centers[j], maps[[0, j]], z[[0, j]], supported)
                for surface in labels_found:
                    test = labels == surface
                    meta = dict(case=case, sequence=scene['family'], endpoint=j, surface=str(surface),
                                motion=view['motion'], baseline_m=view['baseline_m'], noise_px=sigma, repeat=repeat)
                    rows, scores = score_unit(meta, pair, mask & ~test, uv[[0, j]][:, test], z[[0, j]][:, test])
                    cover.extend(rows)
                    score.extend(scores)
    return cover, score


def captured_scene(data, frozen, pairs, maps):
    k, rotations, centers = data['intrinsics'][0], data['rotations'], data['centers']
    uv, cover, score = data['xy'], [], []
    for row in pairs:
        j, surface = row['view'], row['surface']
        tag = f'{surface}_v{j}'
        reference = np.stack((data[f'z0_{j}'], data[f'z1_{j}']))
        pair = CameraPair(uv[[0, j]], k, rotations[j], centers[j], maps[[0, j]], reference, data[f'full_support_{j}'])
        meta = dict(case=row['clip'], sequence=row['sequence'], endpoint=row['endpoint'], surface=surface,
                    motion=row['kind'], baseline_m=float(np.linalg.norm(centers[j])), noise_px=None, repeat=0)
        rows, scores = score_unit(meta, pair, frozen[f'{tag}_fit'], frozen[f'{tag}_uv'], frozen[f'{tag}_z'])
        cover.extend(rows)
        score.extend(scores)
    return cover, score


def score_synthetic(target):
    cover, score = [], []
    for scene in load(GEOMETRY / 'roster.json'):
        case = scene['case']
        maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
        with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as layout:
            coverage, values = synthetic_scene(layout, scene, maps)
        cover.extend(coverage)
        score.extend(values)
        print(case, len(values), 'scored surface conditions', flush=True)
    write_csv(target / 'synthetic_coverage.csv', cover)
    write_csv(target / 'synthetic_scores.csv', score)
    return cover, score


def score_capture(target, split):
    roster = defaultdict(list)
    for row in load(split / 'roster.json'):
        roster[row['clip']].append(row)
    cover, score = [], []
    for clip, pairs in roster.items():
        maps = np.load(CAPTURE_DEPTH / f'{clip}.npy', allow_pickle=False)
        with (np.load(CAPTURE / f'{clip}.npz', allow_pickle=False) as data,
              np.load(split / f'{clip}.npz', allow_pickle=False) as frozen):
            coverage, values = captured_scene(data, frozen, pairs, maps)
        cover.extend(coverage)
        score.extend(values)
    write_csv(target / 'capture_coverage.csv', cover)
    write_csv(target / 'capture_scores.csv', score)
    return cover, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--split-attempt', type=int, default=1)
    args = parser.parse_args()
    split = stage_folder('split', args.split_attempt)
    inputs = parent_inputs([(GEOMETRY, ('roster.json', '*.npz')), (GEOMETRY_DEPTH, ('*.npy',)),
                            (CAPTURE, ('*.npz',)), (CAPTURE_DEPTH, ('*.npy',))])
    inputs.extend((split / 'run.json', *(PROJECT / path for path in checked(split)['output_sha256'])))
    config = dict(counts=COUNTS, main_gate=MAIN_GATE, min_predicted_span_ratio=MINIMUM_GAP, split=split.name)
    target = stage_folder('score', args.attempt)
    sources = [Path(__file__), Path(__file__).with_name('summarize.py'), CAMERA, TRIANGLE, EVAL]
    with experiment(target, sources, inputs, config):
        synthetic = score_synthetic(target)
        captured = score_capture(target, split)
        dump(target / 'summary.json', summarize(*synthetic, *captured))
        print('Synthetic:', len(synthetic[1]), '/', len(synthetic[0]), flush=True)
        print('TUM:', len(captured[1]), '/', len(captured[0]), flush=True)


if __name__ == '__main__':
    main()
