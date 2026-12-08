"""Render and score a fronto-parallel card for three distinct placement intents."""
import argparse
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from optical_paths import HERE, bound, csv_rows, dump, experiment, load, stage, write_csv
from card_inputs import (
    CROP, DATA, DEVELOPMENT, FIXED_DISTANCES, OPERATIONS, PHYSICAL_SIZE, REFERENCE_TIE, calibration,
    card_box, cv_tables, development_paths, dev_core, intrinsics, prediction_file, source_files,
)


def placement(depth, point, operation, camera):
    x, y = point
    z = FIXED_DISTANCES.get(operation, float(depth[y, x]))
    if operation == 'screen_at_click':
        left, top, width, height = card_box(x, y)
        return z, float(width), (left, top, left+width, top+height)
    width = camera['fx'] * PHYSICAL_SIZE[0] / z
    height = camera['fy'] * PHYSICAL_SIZE[1] / z
    left, top, right, bottom = np.ceil([x-width/2, y-height/2, x+width/2, y+height/2]).astype(int).tolist()
    return z, width, (left, top, right, bottom)


def card_on_grid(depth, pose, xx, yy):
    z, _, (left, top, right, bottom) = pose
    footprint = (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
    blocked = depth < z
    return footprint, blocked, footprint & ~blocked


def get_geometry(point, operation, camera, raw, corrected, gt):
    maps = (raw, corrected, gt)
    poses = [placement(depth, point, operation, camera) for depth in maps]
    boxes = [pose[2] for pose in poses]
    left = max(CROP[0], min(box[0] for box in boxes))
    top = max(CROP[1], min(box[1] for box in boxes))
    right = min(CROP[2], max(box[2] for box in boxes))
    bottom = min(CROP[3], max(box[3] for box in boxes))
    bounds = (left, top, right, bottom)
    yy, xx = np.ogrid[top:bottom, left:right]
    slices = np.s_[top:bottom, left:right]
    geometry = [card_on_grid(depth[slices], pose, xx, yy) for depth, pose in zip(maps, poses, strict=True)]
    return poses, bounds, gt[slices], geometry


def score_case(point, operation, camera, raw, corrected, gt):
    x, y = point
    if operation not in FIXED_DISTANCES and not dev_core.valid_gt(gt[y, x]):
        return None
    poses, _, truth, geometry = get_geometry(point, operation, camera, raw, corrected, gt)
    raw_footprint, raw_blocked, raw_display = geometry[0]
    strict_footprint, strict_blocked, strict_display = geometry[1]
    ref_footprint, ref_blocked, ref_display = geometry[2]
    reference_depth, reference_width, _ = poses[2]
    candidate_area = raw_footprint | strict_footprint | ref_footprint
    available = candidate_area & dev_core.valid_gt(truth)
    tie = available & (np.abs(truth.astype(np.float64) - reference_depth) <= REFERENCE_TIE)
    valid = available & ~tie
    valid_ref = valid & ref_footprint
    hidden = valid_ref & ref_blocked
    revealed = valid_ref & ~ref_blocked
    raw_wrong = valid & (raw_display != ref_display)
    strict_wrong = valid & (strict_display != ref_display)
    result = dict(reference_z_m=reference_depth, reference_width_px=reference_width,
                  candidate_pixels=int(candidate_area.sum()), valid_pixels=int(valid.sum()),
                  tie_pixels=int(tie.sum()), missing_pixels=int((candidate_area & ~available).sum()),
                  reference_area_pixels=int(valid_ref.sum()), reference_visible=int(revealed.sum()),
                  reference_hidden=int(hidden.sum()), ordinal_changed=int((valid_ref & (raw_blocked != strict_blocked)).sum()),
                  corrected_visible_pixels=int((raw_wrong & ~strict_wrong).sum()),
                  newly_wrong_visible_pixels=int((strict_wrong & ~raw_wrong).sum()))
    for name, (z, width, _), (footprint, blocked, display), wrong in zip(
        ('raw', 'strict'), poses[:2], geometry[:2], (raw_wrong, strict_wrong), strict=True
    ):
        extent_wrong = int((wrong & (footprint != ref_footprint)).sum())
        overlap_wrong = int((wrong & footprint & ref_footprint).sum())
        assert extent_wrong + overlap_wrong == int(wrong.sum())
        result.update({
            f'{name}_z_m': z, f'{name}_width_px': width,
            f'{name}_width_error_percent': abs(width/reference_width - 1.) * 100.,
            f'{name}_visible': int((valid & display).sum()),
            f'{name}_extent_wrong': extent_wrong, f'{name}_overlap_wrong': overlap_wrong,
            f'{name}_silhouette_wrong': int(wrong.sum()),
            f'{name}_occ_wrong': int((valid_ref & (blocked != ref_blocked)).sum()),
            f'{name}_miss': int((hidden & ~blocked).sum()),
            f'{name}_over': int((revealed & blocked).sum()),
        })
    return result


def paired_stats(rows, key, denom=None, multiplier=1.):
    scenes = defaultdict(list)
    per_click = []
    for row in rows:
        normalizer = row[denom] if denom else 1.
        if normalizer > 0:
            pair = np.array([row[f'{name}_{key}'] for name in ('raw', 'strict')], dtype=np.float64)
            scenes[row['scene']].append(pair * multiplier / normalizer)
            per_click.append(pair)
    if not scenes:
        return None
    values = np.array([np.mean(group, axis=0) for group in scenes.values()])
    gains = values[:, 0] - values[:, 1]
    rng = np.random.default_rng(32011120)
    bootstrap = gains[rng.integers(0, len(gains), (3000, len(gains)))].mean(axis=1)
    per_click = np.array(per_click)
    click_gain = per_click[:, 0] - per_click[:, 1]
    return dict(raw=float(values[:, 0].mean()), strict=float(values[:, 1].mean()), gain=float(gains.mean()),
                gain95=np.quantile(bootstrap, [.025, .975]).tolist(), scenes=len(scenes), clicks=len(per_click),
                better=int((click_gain > 1.e-10).sum()), tied=int((abs(click_gain) <= 1.e-10).sum()),
                worse=int((click_gain < -1.e-10).sum()))


def summary(rows, excluded):
    result = {}
    for name in OPERATIONS:
        subset = [row for row in rows if row['operation'] == name]
        prevented, created = [sum(row[key] for row in subset) for key in (
            'corrected_visible_pixels', 'newly_wrong_visible_pixels')]
        result[name] = dict(
            kept=len(subset), missing_anchors=sum(row['operation'] == name for row in excluded),
            no_measured_pixels=sum(row['valid_pixels'] == 0 for row in subset),
            reference_occlusion_pixels=sum(row['reference_area_pixels'] for row in subset),
            changed_order=sum(row['ordinal_changed'] for row in subset),
            fixed_visible_pixels=prevented, new_wrong_visible_pixels=created,
            silhouette=paired_stats(subset, 'silhouette_wrong', 'valid_pixels', 100.),
            projected_extent=paired_stats(subset, 'extent_wrong', 'valid_pixels', 100.),
            overlapping_extent=paired_stats(subset, 'overlap_wrong', 'valid_pixels', 100.),
            same_footprint_occlusion=paired_stats(subset, 'occ_wrong', 'reference_area_pixels', 100.),
            miss=paired_stats(subset, 'miss', 'reference_hidden', 100.),
            over=paired_stats(subset, 'over', 'reference_visible', 100.),
            width=paired_stats(subset, 'width_error_percent'),
            depth_score_improved_projection_worse=sum(
                row['AbsRel_strict'] < row['AbsRel_raw'] and
                row['strict_silhouette_wrong'] > row['raw_silhouette_wrong']
                for row in subset),
            width_improved_projection_worse=sum(
                row['strict_width_error_percent'] < row['raw_width_error_percent'] and
                row['strict_silhouette_wrong'] > row['raw_silhouette_wrong']
                for row in subset),
        )
    return result


def fields_for_scene(handle, cid, model):
    raw = np.load(prediction_file(cid), allow_pickle=False)
    gt = handle['rawDepths'][cid].T.copy()
    rgb = np.ascontiguousarray(handle['images'][cid].transpose(2, 1, 0))
    corrected = calibration.apply(raw, model, rgb if model.get('requires_rgb') else None)
    assert gt.shape == raw.shape == corrected.shape == rgb.shape[:2] == (480, 640)
    assert np.isfinite(raw).all() and (raw > 0).all()
    assert np.isfinite(corrected).all() and (corrected > 0).all()
    return rgb, raw, corrected, gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--lock-attempt', type=int, default=2)
    args = parser.parse_args()
    frozen = stage('cards-lock', args.lock_attempt)
    rows = load(frozen / 'card_roster.json')
    ids, groups, folds, models, strict_scores = cv_tables()
    assert all(row['id'] in ids and row['scene'] == groups[row['id']] and row['fold'] == folds[row['id']] for row in rows)
    camera = intrinsics()
    baseline_scores = {int(r['sample_id_python']): float(r['AbsRel'])
                       for r in csv_rows(DEVELOPMENT / 'per_image_metrics.csv')}
    inputs = [*bound(frozen), *development_paths(), DATA, *(prediction_file(row['id']) for row in rows)]
    out = stage('card', args.attempt)
    cfg = dict(reference='RGB-registered NYUv2 rawDepths', crop=CROP, reference_tie_m=REFERENCE_TIE,
               physical_size_m=PHYSICAL_SIZE, camera=camera, operations=OPERATIONS,
               reference_first_access_after_lock=True, baseline='cached development',
               comparison='strict003 outer-fold model', bootstrap_trials=3000)
    with experiment(out, [Path(__file__), HERE / 'CARD_PROTOCOL.md', *source_files()], inputs, cfg):
        outcomes, excluded = [], []
        with h5py.File(DATA, 'r') as handle:
            for index, row in enumerate(rows, start=1):
                cid = row['id']
                model = models[str(row['fold'])]['risk_strict']
                _, raw, corrected, gt = fields_for_scene(handle, cid, model)
                extra = dict(AbsRel_raw=baseline_scores[cid], AbsRel_strict=float(strict_scores[cid]['AbsRel']))
                for click, point in row['clicks'].items():
                    for operation in OPERATIONS:
                        meta = dict(id=cid, scene=row['scene'], fold=row['fold'], click=click,
                                    x=point[0], y=point[1], operation=operation)
                        record = score_case(point, operation, camera, raw, corrected, gt)
                        if record is None:
                            excluded.append(dict(meta, reason='no_reference_at_click'))
                        else:
                            outcomes.append(dict(meta, **extra, **record))
                if index % 25 == 0:
                    print(f'{index}/{len(rows)} scenes scored', flush=True)
        assert len(outcomes) + len(excluded) == 3 * len(OPERATIONS) * len(rows)
        write_csv(out / 'scores.csv', outcomes)
        dump(out / 'excluded.json', excluded)
        dump(out / 'summary.json', dict(scenes=len(rows), clicks=3*len(rows), attempted=len(outcomes)+len(excluded),
                                        missing_anchors=len(excluded), results=summary(outcomes, excluded)))
    print(f'{len(outcomes)} placements scored, {len(excluded)} lacked a measured click anchor.', flush=True)


if __name__ == '__main__':
    main()
