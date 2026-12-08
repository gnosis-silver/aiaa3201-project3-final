"""Evaluate defocus outputs against the actual EBB aperture brackets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import repeat
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from assets import DATA, PROJECT, sha, write_json

sys.path.insert(0, str(PROJECT / 'tools'))
from part3_development.focus_blur import render as protected_gaussian
from research_round21_20261120.optics import lens_samples
from research_round22_20261120.estimate import estimate
from research_round22_20261120.run import save_csv
from research_round23_20261120.aperture import offset_pairs

OUT = PROJECT / 'outputs/part3/round24-20261120'
THIN = ('80', '120', '128', '152', '160', '192')
RADII = (1, 2, 3, 4, 6, 8, 11)
PERCENTILES = (10, 20, 35, 50, 65, 80, 90)


def linear(rgb):
    rgb = rgb.astype(np.float32) / 255.
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def read_rgb(path, shape=None):
    original = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if original is None:
        raise IOError(f'Cannot read {path}')
    rgb = linear(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    if shape is not None:
        rgb = cv2.resize(rgb, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return rgb


def disk(image, radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    kernel = np.float32(x*x + y*y <= radius*radius)
    return cv2.filter2D(image, -1, kernel/kernel.sum(), borderType=cv2.BORDER_REFLECT101)


def nearest_radius(radii):
    return np.clip(np.floor(radii + .5).astype(np.intp), 0, 11)


def render_layers(layers, pupil, shifts):
    height, width = layers.coverage.shape
    yy = np.arange(height)[:, None]
    xx = np.arange(width)[None, :]
    output = np.zeros_like(layers.back, dtype=np.float64)
    for (fx, fy, bx, by), weight in offset_pairs(pupil, shifts, 2):
        fi = ((yy + fy).clip(0, height-1), (xx + fx).clip(0, width-1))
        bi = ((yy + by).clip(0, height-1), (xx + bx).clip(0, width-1))
        a = layers.coverage[fi][..., None]
        output += weight * (a * layers.front[fi] + (1. - a) * layers.back[bi])
    return output.astype(np.float32)


def affine(rgb, target):
    coefs = []
    for x, y in zip(rgb.T, target.T):
        run = np.column_stack((x, np.ones_like(x)))
        selected = np.ones(len(x), dtype=bool)
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(run[selected], y[selected], rcond=None)
            errors = abs(run @ coef - y)
            selected = errors <= np.percentile(errors, 85)
        coefs.append(coef)
    return np.asarray(coefs, dtype=np.float32)


def masks(depth):
    smooth = cv2.GaussianBlur(np.log(depth), (0, 0), 1.)
    dx = cv2.Sobel(smooth, -1, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(smooth, -1, 0, 1, ksize=3, scale=.125)
    grad = np.hypot(dx, dy)
    footprint = np.ones((9, 9), np.uint8)
    contrast = cv2.dilate(smooth, footprint) - cv2.erode(smooth, footprint)
    edges = (grad >= max(.008, np.percentile(grad, 91))) & (contrast >= .055)
    dist = distance_transform_edt(~edges) if edges.any() else np.full(depth.shape, 100.)
    h, w = depth.shape
    y, x = np.indices(depth.shape)
    interior = (x >= 14) & (x < w-14) & (y >= 14) & (y < h-14)
    tx, ty = x % 64, y % 64
    inside = (tx >= 12) & (tx < 52) & (ty >= 12) & (ty < 52)
    pattern = ((x//64 + y//64) % 2) == 0
    fit = interior & inside & pattern & (dist >= 6) & (x % 3 == 0) & (y % 3 == 0)
    test = interior & inside & ~pattern
    return fit, {'edges': test & (dist <= 4), 'far_from_edges': test & (dist >= 8), 'valid': test}


def fit_blur(stack, inverse, target, fit):
    near, far = np.percentile(inverse, (90, 10))
    points = inverse[fit]
    collect = np.arange(len(points))
    references = stack[:, fit, :]
    actual = target[fit]
    best = (np.inf, 0., 0., 0.)
    for focus in np.percentile(inverse, PERCENTILES):
        scale = max(abs(focus-near), abs(focus-far), 1.e-5)
        for radius in RADII:
            selected = nearest_radius(abs(points-focus) / scale * radius)
            error = float(np.mean(abs(references[selected, collect] - actual), dtype=np.float64))
            if error < best[0]:
                best = (error, float(focus), radius, float(scale))
    return best, float(near), float(far)


def evaluate(job, depth_root, output):
    cv2.setNumThreads(1)
    sid, sharp_path, bokeh_path = job
    depth = np.load(depth_root / f'{sid}.npy', allow_pickle=False)
    sharp = read_rgb(sharp_path, depth.shape)
    reference = read_rgb(bokeh_path, depth.shape)
    fit, regions = masks(depth)
    assert fit.sum() > 300
    smooth = [cv2.GaussianBlur(c, (0, 0), 8.) for c in (sharp, reference)]
    color = affine(smooth[0][fit], smooth[1][fit])
    rgb = np.clip(sharp * color[:, 0] + color[:, 1], 0., 1.)
    before = float(np.mean(abs(smooth[0][fit] - smooth[1][fit]), dtype=np.float64))
    after = float(np.mean(abs((smooth[0][fit]*color[:, 0] + color[:, 1]) - smooth[1][fit]), dtype=np.float64))
    inverse = 1. / depth
    blurred = np.stack([rgb, *(disk(rgb, r) for r in range(1, 12))])
    (cost, focus, radius, scale), near, far = fit_blur(blurred, inverse, reference, fit)
    indices = nearest_radius(abs(inverse-focus) / scale * radius)
    yy, xx = np.indices(depth.shape)
    outputs = {'sharp': rgb, 'single_disk': blurred[indices, yy, xx]}
    far_radius = abs(far-focus) / scale * radius
    outputs['protected_gaussian'] = protected_gaussian(rgb, depth, 1./focus, max(.35, far_radius/2.))
    assert near > far > 0
    layers = estimate(rgb, depth, np.zeros(depth.shape, np.int8), 1./near, 1./far)
    pupil = lens_samples(4, 12)
    shifts = radius*(near-focus)/scale, radius*(far-focus)/scale
    # Near-focus and far-focus pupil models share the same fit and depth input.
    # The RGB textures are defined on an opaque pixel grid, as in the previous study.
    outputs['soft_layers'] = render_layers(layers, pupil, shifts)
    scores = []
    for key, image in outputs.items():
        for name, selected in regions.items():
            count = int(selected.sum())
            scores.append(dict(id=int(sid), thin=sid in THIN, method=key, region=name, pixels=count,
                               mae_pct=100.*float(np.mean(abs(image[selected]-reference[selected]), dtype=np.float64)) if count else None))
    if sid in THIN:
        np.savez_compressed(output / f'{sid}.npz', input=rgb, reference=reference, original=sharp, depth=depth,
                            calibration_mask=fit, **outputs, **{f'mask_{region}': mask for region, mask in regions.items()})
    row = dict(id=int(sid), thin=sid in THIN, fit_pixels=int(fit.sum()), edge_pixels=int(regions['edges'].sum()),
               focus_m=1./focus, near_anchor_m=1./near, far_anchor_m=1./far, radius_limit_px=radius,
               near_radius_px=shifts[0], far_radius_px=shifts[1], calibration_mae=100.*cost,
               lowpass_before=100.*before, lowpass_after=100.*after, rgb_affine=color.tolist())
    return row, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--depth-attempt', default=1, type=int)
    parser.add_argument('--workers', default=3, type=int)
    args = parser.parse_args()
    dest = OUT / f'ebb-{args.attempt:03}'
    dest.mkdir(parents=True, exist_ok=False)
    depth_root = OUT / f'depth-{args.depth_attempt:03}'
    dep = json.loads((depth_root / 'run.json').read_text(encoding='utf-8'))
    assert dep['status'] == 'completed'
    ledger = json.loads((DATA / 'ebb_subset.json').read_text(encoding='utf-8'))
    assets = {item['path']: item for item in ledger['files']}
    jobs = []
    for entry in dep['samples']:
        sid = entry['id']
        pair = [assets[f'validation/{k}/{sid}.jpg'] for k in ('original', 'bokeh')]
        a, b = [PROJECT/item['local'] for item in pair]
        assert sha(a) == pair[0]['sha256'] == entry['image_sha256'] and sha(b) == pair[1]['sha256']
        assert sha(depth_root/f'{sid}.npy') == entry['prediction_sha256']
        jobs.append((sid, a, b))
    sources = [Path(__file__), Path(__file__).with_name('EBB_PROTOCOL.md'), Path(__file__).with_name('assets.py'),
               PROJECT/'tools/research_round23_20261120/aperture.py', PROJECT/'tools/research_round23_20261120/side_view.py',
               PROJECT/'tools/research_round22_20261120/estimate.py', PROJECT/'tools/research_round21_20261120/optics.py',
               PROJECT/'tools/part3_development/focus_blur.py', depth_root/'run.json', DATA/'ebb_subset.json']
    receipt = dict(status='frozen', cases=[j[0] for j in jobs], thin=THIN,
                   input_sha256={p.relative_to(PROJECT).as_posix(): sha(p) for p in sources})
    write_json(dest/'run.json', receipt)
    scores, params = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for calibration, rows in pool.map(evaluate, jobs, repeat(depth_root), repeat(dest)):
            scores.extend(rows)
            params.append(calibration)
            print(f'EBB {calibration["id"]}: scored', flush=True)
    save_csv(dest/'scores.csv', scores)
    write_json(dest/'calibration.json', params)
    receipt.update(status='completed', output_sha256={p.relative_to(PROJECT).as_posix(): sha(p) for p in dest.iterdir()
                                                      if p.is_file() and p.name != 'run.json'})
    write_json(dest/'run.json', receipt)


if __name__ == '__main__':
    main()
