"""Select and feather local two-layer defocus using the sharp center observation."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import mean
import traceback

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from common import (DATA, OUT, PROJECT, R24, TOOLS, average, csv_rows, digest, dump, finish, freeze,
                    largest, load, mae, start, verify_hashes, write_csv)
from ebb import THIN, disk, masks, nearest_radius, read_rgb, render_layers
from part3_development.focus_blur import render as gaussian
from research_round21_20261120.optics import lens_samples
from research_round22_20261120.estimate import Layers, estimate

BUDGETS = (.10, .20, .35)
RULES = ('random', 'edge_band', 'change', 'geometry_rgb', 'focus_aware', 'oracle_pool', 'oracle_anywhere')
PRIMARY = 'focus_aware', .20, 'feather'
BLENDS = ('hard', 'feather', 'same_mass')
LUMA = np.float32((.2126, .7152, .0722))


def bounded_tiles(length, width=72, step=48):
    stop = length - width
    assert stop >= 0
    return sorted(set([*range(0, stop + 1, step), stop]))


def local_layers(rgb, depth, focus, px_per_inverse, pupil):
    h, w = depth.shape
    width = 72
    margin = 27
    depth_inv = 1. / depth
    influence = np.outer(np.hanning(width+2)[1:-1], np.hanning(width+2)[1:-1]).astype(np.float32)
    response = np.zeros_like(rgb)
    mass = np.zeros_like(depth)
    focus_hint = np.zeros_like(depth)
    for y in bounded_tiles(h):
        for x in bounded_tiles(w):
            region = np.s_[y:y+width, x:x+width]
            far, near = np.percentile(depth_inv[region], (20, 80))
            sf, sb = np.clip(px_per_inverse * (np.asarray([near, far])-focus), -11., 11.)
            if (near-far)/near < .09 or abs(sf-sb) < .70:
                continue
            t, l = max(0, y-margin), max(0, x-margin)
            b, r = min(h, y+width+margin), min(w, x+width+margin)
            image = rgb[t:b, l:r]
            local_depth = depth[t:b, l:r]
            layers = estimate(image, local_depth, np.zeros(local_depth.shape, dtype=np.int8), float(1./near), float(1./far))
            clean = np.clip((layers.coverage - .60) / .37, 0., 1.)
            front = layers.front + clean[..., None]*(image - layers.front)
            cropped = np.s_[y-t:y-t+width, x-l:x-l+width]
            tile = render_layers(Layers(layers.coverage, front, layers.back), pupil, (sf, sb))
            response[region] += influence[..., None]*tile[cropped]
            mass[region] += influence
            focus_weight = (.25 + .75*np.exp(-min(abs(sf), abs(sb))/1.5)) * (.25 + .75*np.clip(abs(sf-sb)/3., 0, 1))
            focus_hint[region] += influence * focus_weight
    active = mass > .025
    return response/np.maximum(mass[..., None], 1.e-6), active, focus_hint/np.maximum(mass, 1.e-6)


def feature_maps(rgb, depth, raw_base, candidate, focus_hint, active, coc):
    log_depth = cv2.GaussianBlur(np.log(depth), (0, 0), 1.)
    dx = cv2.Sobel(log_depth, -1, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(log_depth, -1, 0, 1, ksize=3, scale=.125)
    norm = np.hypot(dx, dy)
    footprint = np.ones((9, 9), np.uint8)
    span = cv2.dilate(log_depth, footprint) - cv2.erode(log_depth, footprint)
    edge_seed = (norm >= max(.008, np.percentile(norm, 91))) & (span >= .055)
    if edge_seed.any():
        dist, (iy, ix) = distance_transform_edt(~edge_seed, return_indices=True)
    else:
        dist = np.full(depth.shape, 100.)
        iy, ix = np.indices(depth.shape)
    im = cv2.GaussianBlur(rgb, (0, 0), .85)
    cx = cv2.Sobel(im, -1, 1, 0, ksize=3, scale=.125)
    cy = cv2.Sobel(im, -1, 0, 1, ksize=3, scale=.125)
    proj = np.abs(dx[..., None]*cx + dy[..., None]*cy).mean(axis=2)/np.maximum(norm, 1.e-5)
    co_located = cv2.dilate(proj, np.ones((5, 5), np.uint8))[iy, ix]
    co_located = np.clip(co_located / .043, 0, 1.)
    normalized_depth = np.clip(span[iy, ix] / .22, 0., 1.)
    geometry = np.exp(-dist/4.) * normalized_depth * (.22 + .78*co_located)
    near_value = cv2.erode(log_depth, footprint)
    far_value = cv2.dilate(log_depth, footprint)
    farther = log_depth >= (near_value + .62*(far_value-near_value))
    local_texture = np.abs((im-cv2.GaussianBlur(im, (0, 0), 1.8)) @ LUMA)
    texture = cv2.GaussianBlur(local_texture, (0, 0), 2.)
    preserved_detail = (coc <= 1.25) & (texture >= .010)
    focus_aware = geometry*focus_hint*(1.-.50*preserved_detail)
    h, w = depth.shape
    interior = np.zeros(depth.shape, dtype=bool)
    interior[14:h-14, 14:w-14] = True
    change = mae(raw_base, candidate)
    pool = interior & active & (dist <= 9.) & (change >= .0025)
    return dict(edge_band=-dist, change=change, geometry_rgb=geometry, focus_aware=focus_aware), pool, interior, dist, farther, preserved_detail


def blend_weights(mask, mode):
    binary = mask.astype(np.float32)
    if mode == 'hard' or not mask.any():
        return binary
    distance = np.clip(distance_transform_edt(mask)/3., 0., 1.)
    soft = (distance*distance*(3.-2.*distance)).astype(np.float32)
    if mode == 'feather':
        return soft
    assert mode == 'same_mass'
    return binary * np.float32(soft[mask].mean(dtype=np.float64))


def boundary_stats(image, base, ref, chosen, valid):
    masks = [(chosen[:, 1:] != chosen[:, :-1]) & valid[:, 1:] & valid[:, :-1],
             (chosen[1:] != chosen[:-1]) & valid[1:] & valid[:-1]]
    samples, start, steps = [], [], []
    for axis, edge in zip((1, 0), masks):
        dg = np.diff(image, axis=axis)[edge]
        db = np.diff(base, axis=axis)[edge]
        dr = np.diff(ref, axis=axis)[edge]
        samples.append(np.abs(dg - dr))
        start.append(np.abs(db - dr))
        steps.append(np.abs(dg - db))
    n = sum(int(m.sum()) for m in masks)
    if n == 0:
        return dict(boundary_pairs=0, boundary_mae_pp=None, boundary_base_pp=None, correction_step_pp=None)
    d, baseline, change = (100.*float(np.concatenate(block).mean(dtype=np.float64)) for block in (samples, start, steps))
    return dict(boundary_pairs=n, boundary_mae_pp=d, boundary_base_pp=baseline, correction_step_pp=change)


def interpolate(base, correction, alpha):
    return base + alpha[..., None] * correction


def record_result(rows, boundaries, image, base, ref, regions, chosen, alpha, primary, **meta):
    error = mae(image, ref)
    difference = mae(base, ref) - error
    damage = difference <= -.01
    for region, zone in regions.items():
        if not zone.any():
            continue
        chosen_here = chosen & zone
        rows.append(dict(**meta, region=region, pixels=int(zone.sum()), written=int(chosen.sum()),
                         written_region=int(chosen_here.sum()), effective_mass=float(alpha.sum(dtype=np.float64)),
                         mae_pp=100.*average(error, zone), gain_pp=100.*average(difference, zone),
                         damage=average(damage, zone), damage_written=average(damage, chosen_here)))
    if primary:
        boundaries.append(dict(**meta, written=int(chosen.sum()), mass=float(alpha.sum(dtype=np.float64)),
                               **boundary_stats(image, base, ref, chosen, regions['valid'])))


def evaluate(job, folder):
    cv2.setNumThreads(1)
    cid, calib, sharp_file, reference_file, depth_file = job
    depth = np.load(PROJECT/depth_file, allow_pickle=False)
    sharp = read_rgb(PROJECT/sharp_file, depth.shape)
    focus = 1./calib['focus_m']
    near, far = 1./calib['near_anchor_m'], 1./calib['far_anchor_m']
    px = calib['radius_limit_px']/max(abs(focus-near), abs(focus-far), 1.e-5)
    coc = px*np.abs(1./depth-focus)
    rr = nearest_radius(coc)
    y, x = np.indices(depth.shape)
    pupil = lens_samples(4, 12)
    rgb_affine = np.asarray(calib['rgb_affine'], dtype=np.float32)

    def calibrated(image):
        return np.clip(image*rgb_affine[:, 0] + rgb_affine[:, 1], 0., 1.)

    def render_disk(rgb):
        bank = np.stack([rgb, *(disk(rgb, r) for r in range(1, 12))])
        return bank[rr, y, x]

    raw_base = render_disk(sharp)
    raw_local, active, focus_hint = local_layers(sharp, depth, focus, px, pupil)
    rank, pool, interior, dist, farther, texture = feature_maps(sharp, depth, raw_base, raw_local, focus_hint, active, coc)
    selection_seed = int.from_bytes(hashlib.sha256(f'ebb26-{cid}'.encode()).digest()[:4], 'little')
    rank['random'] = np.random.default_rng(selection_seed).random(depth.shape)

    # The common radiometric transform and all calibrated numbers were frozen in round 24.
    rgb = calibrated(sharp)
    base = render_disk(rgb)
    classic = gaussian(rgb, depth, 1./focus, max(.35, abs(calib['far_radius_px'])/2.))
    original_layers = estimate(rgb, depth, np.zeros(depth.shape, np.int8), 1./near, 1./far)
    whole = render_layers(original_layers, pupil, (calib['near_radius_px'], calib['far_radius_px']))
    local = calibrated(raw_local)
    correction = local-base

    selected = {}
    for budget in BUDGETS:
        count = int(np.floor(budget*pool.sum()+.5))
        for name, priority in rank.items():
            selected[name, budget] = largest(priority, pool, count)
    ref = read_rgb(PROJECT/reference_file, depth.shape)
    _, regions = masks(depth)
    regions.update(near_background=regions['valid'] & (dist <= 8.) & farther & (dist > 1.),
                   focus_texture=regions['valid'] & texture)
    oracle = mae(base, ref)-mae(local, ref)
    for budget in BUDGETS:
        count = int(np.floor(budget*pool.sum()+.5))
        selected['oracle_pool', budget] = largest(oracle, pool, count)
        selected['oracle_anywhere', budget] = largest(oracle, interior & active, count)

    rows, borders = [], []
    area = int(pool.sum())
    meta = dict(id=cid, thin=cid in THIN, candidate_pixels=area)
    zero = np.zeros_like(depth)
    for name, output, location in (('sharp', rgb, interior), ('single_disk', base, zero.astype(bool)),
                                  ('protected_gaussian', classic, interior), ('whole_layers', whole, interior),
                                  ('all_local_candidates', np.where(pool[..., None], local, base), pool)):
        record_result(rows, borders, output, base, ref, regions, location, location.astype(np.float32), False,
                      **meta, method=name, budget=0., blend='reference')

    keep = cid in THIN
    if keep:
        preview = dict(sharp=rgb, base=base, full_layers=whole, local_candidate=local, ref=ref, pool=pool,
                       **{f'area__{key}': val for key,val in regions.items()})
    for (name, budget), mask in selected.items():
        for blend in BLENDS if not name.startswith('oracle') else ('hard',):
            weight = blend_weights(mask, blend)
            image = interpolate(base, correction, weight)
            record_result(rows, borders, image, base, ref, regions, mask, weight, budget == PRIMARY[1],
                          **meta, method=name, budget=budget, blend=blend)
            if keep and budget == PRIMARY[1] and name in ('edge_band', 'focus_aware', 'change'):
                preview[f'{name}__{blend}'] = image
                preview[f'{name}__{blend}__w'] = weight
    selected_mask = selected[PRIMARY[:2]]
    fair_weight = blend_weights(selected_mask, PRIMARY[2])
    global_patch = interpolate(base, whole-base, fair_weight)
    record_result(rows, borders, global_patch, base, ref, regions, selected_mask, fair_weight, True,
                  **meta, method='global_same_mask', budget=PRIMARY[1], blend=PRIMARY[2])
    if keep:
        preview['global_same_mask'] = global_patch
        np.savez_compressed(folder/f'ebb-{cid}.npz', **preview)
    return rows, borders


def rollup(rows, borders):
    summaries, edge_summaries = [], []
    for scope in ('all', 'thin'):
        for table, axes, output, metrics in (
                (rows, ('method','budget','blend','region'), summaries,
                 ('mae_pp','gain_pp','damage','damage_written','candidate_pixels','written','effective_mass')),
                (borders, ('method','budget','blend'), edge_summaries,
                 ('boundary_mae_pp','boundary_base_pp','correction_step_pp','boundary_pairs','mass'))):
            groups = {}
            for row in table:
                if scope=='all' or row['thin']:
                    groups.setdefault(tuple(row[k] for k in axes), []).append(row)
            for key, group in groups.items():
                entry = dict(scope=scope, **dict(zip(axes,key)), n=len(group))
                for field in metrics:
                    values = [r[field] for r in group if r[field] is not None]
                    entry[field] = mean(values) if values else None
                if 'region' in entry:
                    gains = np.array([r['gain_pp'] for r in group])
                    resampled = np.random.default_rng(320126).choice(gains, size=(4000,len(gains))).mean(axis=1)
                    entry.update(wins=int((gains>1.e-8).sum()), losses=int((gains< -1.e-8).sum()),
                                 paired_bootstrap_95_pp=np.percentile(resampled,(2.5,97.5)).tolist())
                output.append(entry)
    return dict(scores=summaries,boundaries=edge_summaries)


def inputs(folder):
    ebb_root = R24/'ebb-001'
    depth_root = R24/'depth-001'
    plan = load(ebb_root/'run.json')
    verify_hashes(plan['input_sha256'])
    verify_hashes(plan['output_sha256'])
    predicted = {v['id']: v for v in load(depth_root/'run.json')['samples']}
    listed = {item['path']: item for item in load(DATA/'ebb_subset.json')['files']}
    params = {str(v['id']):v for v in load(ebb_root/'calibration.json')}
    files, jobs = [], []
    for cid in plan['cases']:
        a, b = [listed[f'validation/{kind}/{cid}.jpg'] for kind in ('original','bokeh')]
        depth = depth_root/f'{cid}.npy'
        p, q = (PROJECT/item['local'] for item in (a,b))
        assert digest(p) == a['sha256'] == predicted[cid]['image_sha256'] and digest(q) == b['sha256']
        assert digest(depth) == predicted[cid]['prediction_sha256']
        files.extend((p,q,depth))
        jobs.append((cid,params[cid],a['local'],b['local'],depth.relative_to(PROJECT).as_posix()))
    sources = [Path(__file__), *[TOOLS/path for path in ('research_round24_20261120/ebb.py',
               'research_round24_20261120/assets.py','research_round22_20261120/estimate.py',
               'research_round21_20261120/optics.py','research_round23_20261120/aperture.py',
               'research_round23_20261120/side_view.py','part3_development/focus_blur.py')]]
    freeze(folder, sources, [*files, DATA/'ebb_subset.json', ebb_root/'run.json', ebb_root/'scores.csv',
                            ebb_root/'calibration.json',depth_root/'run.json'], dict(jobs=jobs, budgets=BUDGETS,
                            methods=RULES, primary=PRIMARY))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    assert args.attempt>0 and args.workers>0
    folder = OUT/f'ebb-local-{args.attempt:03}'
    if not folder.exists():
        inputs(folder)
    if args.freeze_only:
        print(f'Frozen {folder.name}', flush=True)
        return
    record = start(folder)
    config = load(folder/'roster.json')
    try:
        rows, borders = [], []
        with ProcessPoolExecutor(args.workers) as pool:
            for job, (score, seam) in zip(config['jobs'], pool.map(evaluate, config['jobs'], repeat(folder))):
                rows.extend(score)
                borders.extend(seam)
                print(f'EBB {job[0]}', flush=True)
        prior = {(r['id'],r['method'],r['region']):float(r['mae_pct']) for r in csv_rows(R24/'ebb-001/scores.csv') if r['mae_pct']}
        aliases = {'whole_layers':'soft_layers'}
        differences = [abs(row['mae_pp']-prior[row['id'],aliases.get(row['method'], row['method']),row['region']])
                       for row in rows if (row['id'],aliases.get(row['method'],row['method']),row['region']) in prior]
        assert len(differences) == len(prior) and max(differences) < .0003
        write_csv(folder/'scores.csv',rows)
        write_csv(folder/'boundaries.csv',borders)
        dump(folder/'summary.json',dict(**rollup(rows,borders), round24_score_count=len(differences), round24_max_drift=max(differences)))
        finish(folder,record)
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc())
        dump(folder/'run.json',record)
        raise


if __name__ == '__main__':
    main()
