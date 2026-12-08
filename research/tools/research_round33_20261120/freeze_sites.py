"""Freeze synthetic rail/paint controls and reference-supported real strips."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from phase_paths import SCENES, TOOLS, calibration, decode_pfm, dump, experiment, read_rgb, scene_files, stage, stereo_inputs
from research_round18_20261120.scene import texture


H, W = 315, 560
STRIP_MARGIN = 43
HALF_SECTION = 6
WIDTHS = (2.25, 3.5, 5., 7.5, 10.5)
ASPECTS = ('x', 'y')
SLOPES = (0., -.25, .25, -.5, .5, -.75, .75, -1., 1.)
CAP = 5


def selection(axis, lines, low, high, kind, right=None):
    return {'axis': axis, 'kind': kind, 'line': lines.tolist(), 'lo': low.tolist(), 'hi': high.tolist(),
            'width_px': float(np.median(high-low+1)), 'right_fraction': right}


def paint(mask, canvas, color):
    canvas[:] = canvas*(1.-mask[..., None]) + mask[..., None]*color


def synthetic(index):
    rng = np.random.default_rng(3201330+index)
    wall_color = (145, 159, 163) if index % 2 else (164, 150, 143)
    wall = cv2.resize(texture(1301+index, wall_color), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    base = cv2.GaussianBlur(wall, (0, 0), 1.35)
    y, x = np.indices((H, W), dtype=float)
    end_wall = 246 + (index % 3)*6
    floor = cv2.resize(texture(601+index, (156, 143, 115)), (W, H-end_wall), interpolation=cv2.INTER_AREA)
    base[end_wall:] = floor
    cv2.line(base, (0, end_wall), (W-1, end_wall), (110, 106, 103), 4)
    cv2.rectangle(base, (32, 42), (71, 203), (127, 112, 103), -1)
    cv2.rectangle(base, (501, 60), (527, 193), (116, 130, 142), -1)
    is_left = index % 2 == 0
    beam_color = np.asarray(((64, 92, 115), (147, 86, 61), (174, 167, 130), (75, 91, 81))[index % 4], np.float32)
    centers = np.array([119., 213., 351., 445.]) + rng.uniform(-4, 4, size=4)
    selected = centers[:2] if is_left else centers[2:]
    a, b = map(lambda p: int(round(p)), selected)
    cv2.rectangle(base, (a-22, 84), (b+22, 91), tuple(map(float, beam_color*.97)), -1)
    cv2.rectangle(base, (a-22, 211), (b+22, 221), tuple(map(float, beam_color*.9)), -1)
    loci = []
    for p, shift in enumerate(centers):
        width = WIDTHS[(index + 2*(p % 2)) % len(WIDTHS)]
        slope = (0., .11, -.19, .28)[(index+2*p) % 4]
        true = (p < 2) == is_left
        center = shift + slope*(y - 151.)
        if not true:
            shade = np.array(wall_color, dtype=np.float32) * .91 + 12
            cv2.rectangle(base, (int(shift)-29, 83), (int(shift)+29, 222), tuple(map(float, shade)), -1)
        alpha = np.zeros((H, W), np.float32)
        for dx in (-.375, -.125, .125, .375):
            for dy in (-.375, -.125, .125, .375):
                alpha += ((np.abs(x+dx-center-slope*dy) < width/2) & (y+dy >= 87) & (y+dy < 216)) / 16.
        gain = .87 + .23*np.exp(-((x-center+width*.22)/max(1., width*.33))**2)
        color = beam_color * gain[..., None] + 3.*np.sin(y[..., None]*.18+p)
        paint(alpha, base, color)
        lines = np.arange(129+(index % 3), 162+(index % 3))
        center_1d = shift+slope*(lines-151.)
        low = np.floor(center_1d-width/2).astype(int)+1
        high = np.ceil(center_1d+width/2).astype(int)-1
        profile = selection('x', lines, low, high, 'rod' if true else 'print')
        profile.update(analytic_width_px=width, reference_center=np.where(true, 2.5+.16*(index % 3), 5.4).item(),
                       reference_flanks_m=5.4)
        loci.append(profile)
    k = np.array([[438., 0., (W-1)/2], [0., 438., (H-1)/2], [0., 0., 1.]])
    return np.uint8(np.rint(np.clip(base, 0, 255))), k, loci


def real_sample(name):
    files = scene_files(name)
    source = read_rgb(files['im0.png'])
    left, right = [decode_pfm(files[f'disp{i}.pfm'].read_bytes())[0] for i in (0, 1)]
    h, w = left.shape
    assert source.shape[:2] == right.shape == (h, w)
    hs, ws = (H, W) if w >= h else (W, H)
    rgb = cv2.resize(source, (ws, hs), interpolation=cv2.INTER_AREA)
    u, v = [np.floor((np.arange(n)+.5)*m/n).astype(int) for n, m in ((ws, w), (hs, h))]
    disparity = left[v[:, None], u].astype(np.float64)
    finite = (disparity > 0.) & np.isfinite(disparity)
    disparity[~finite] = np.nan
    projected = u-np.nan_to_num(disparity)
    supported = finite & (projected >= 0.) & (projected < w-1.)
    index = np.clip(np.floor(projected), 0, w-2).astype(int)
    low, high = (right[v[:, None], index+i].astype(np.float64) for i in (0, 1))
    has_ref = np.isfinite(low) & np.isfinite(high) & (low > 0.) & (high > 0.)
    low, high = np.where(has_ref, low, 0.), np.where(has_ref, high, 0.)
    measured = low + (projected-index)*(high-low)
    supported &= has_ref & (np.abs(high-low) <= 1.5) & (np.abs(measured-disparity) <= np.minimum(1.5, .015*disparity))
    camera = calibration(files['calib.txt'])
    c = camera['left']
    assert camera['doffs_px'] == 0. and c == camera['right']
    sx, sy = ws/w, hs/h
    k = np.array([[c.fx*sx, 0., (c.cx+.5)*sx-.5], [0., c.fy*sy, (c.cy+.5)*sy-.5], [0., 0., 1.]])
    return rgb, k, disparity, supported


def candidate_rows(disparity, support, lab, kind):
    h, w = disparity.shape
    lows = np.full((h, w), -1, dtype=np.int16)
    highs = lows.copy()
    quality = np.full((h, w), -np.inf)
    supported = np.zeros((h, w, 3), dtype=bool)
    for span in range(2, 13):
        start = np.arange(7, w-span-7)
        end = start+span-1
        midpoint = (start+end)//2
        centre = disparity[:, midpoint]
        current = np.stack([disparity[:, start+i] for i in range(span)], axis=0)
        near = np.min(current, axis=0)
        far = np.max(current, axis=0)
        before = disparity[:, start-2]
        after = disparity[:, end+2]
        foreground_ok = (far-near) <= np.maximum(1.5, .025*centre)
        support_three = np.stack([support[:, where] for where in (start-3, midpoint, end+3)], axis=-1)
        around = [start-4, start-3, start-2, start-1, end+1, end+2, end+3, end+4]
        flanks = np.stack([disparity[:, at] for at in around])
        coherent = (np.ptp(flanks[:4], axis=0) <= np.maximum(1.5, .025*before)) & (
            np.ptp(flanks[4:], axis=0) <= np.maximum(1.5, .025*after))
        if kind == 'rod':
            delta = np.minimum(near-disparity[:, start-1], near-disparity[:, end+1])
            contrast = delta / centre
            best = coherent & foreground_ok & (delta >= 2.) & (contrast >= .06)
            strength = 1.+contrast
        else:
            both = np.concatenate((flanks, current), axis=0)
            is_plane = np.ptp(both, axis=0) <= np.maximum(1.2, .014*centre)
            base_l = lab[:, start-1]
            base_r = lab[:, end+1]
            d_l = np.linalg.norm(lab[:, start]-base_l, axis=2)
            d_r = np.linalg.norm(lab[:, end]-base_r, axis=2)
            detail = np.minimum(np.linalg.norm(lab[:, midpoint]-base_l, axis=2),
                                np.linalg.norm(lab[:, midpoint]-base_r, axis=2))
            surrounds = np.linalg.norm(base_l-base_r, axis=2)
            best = is_plane & (d_l >= 7.) & (d_r >= 7.) & (detail >= 10.) & (surrounds <= .55*detail)
            strength = np.minimum(d_l, d_r) / 15.
        update = best & (strength > quality[:, midpoint])
        row, col = np.nonzero(update)
        mid = midpoint[col]
        lows[row, mid], highs[row, mid] = start[col], end[col]
        quality[row, mid] = strength[row, col]
        supported[row, mid] = support_three[row, col]
    return lows, highs, quality, supported


def strips(disparity, support, lab, axis, kind):
    if axis == 'y':
        disparity, support, lab = disparity.T, support.T, lab.transpose(1, 0, 2)
    lows, highs, quality, supported = candidate_rows(disparity, support, lab, kind)
    h, w = disparity.shape
    offsets = np.arange(-HALF_SECTION, HALF_SECTION+1)
    base_rows = np.arange(STRIP_MARGIN+HALF_SECTION, h-STRIP_MARGIN-HALF_SECTION)
    base_cols = np.arange(STRIP_MARGIN+12, w-STRIP_MARGIN-12)
    available = cv2.dilate((lows >= 0).astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
    candidates = []
    for slope in SLOPES:
        step = np.rint(slope*offsets).astype(int)
        exists = np.logical_and.reduce([available[np.ix_(base_rows+t, base_cols+d)]
                                        for t, d in zip(offsets, step, strict=True)])
        for row_id, col_id in np.argwhere(exists):
            center = int(base_cols[col_id])
            lines = base_rows[row_id]+offsets
            bank = center+step[:, None]+np.array([0, -1, 1])
            local = quality[lines[:, None], bank]
            local[:, 1:] -= .08
            x = bank[np.arange(len(lines)), local.argmax(axis=1)]
            lo, hi = lows[lines, x], highs[lines, x]
            if not (np.abs(np.diff(lo)) <= 2).all() or not (np.abs(np.diff(hi)) <= 2).all():
                continue
            right = np.mean(supported[lines, x], axis=0)
            if (right < np.array([.45, .70, .45])).any():
                continue
            strength = float(quality[lines, x].mean())
            locus = selection(axis, lines, lo, hi, kind, right.tolist())
            point = np.array([center, lines[len(lines)//2]])
            candidates.append((float(right.min())+.12*strength, point if axis == 'x' else point[::-1], locus))
    return candidates


def choose_real(rgb, disparity, support):
    lab = cv2.cvtColor(rgb.astype(np.float32)/255., cv2.COLOR_RGB2LAB)
    sites = []
    for kind in ('rod', 'print'):
        queue = [candidate for axis in ASPECTS for candidate in strips(disparity, support, lab, axis, kind)]
        consumed = []
        for priority, xy, locus in sorted(queue, key=lambda item: -item[0]):
            if any(np.linalg.norm(xy-c) < 37 for c in consumed):
                continue
            sites.append(locus)
            consumed.append(xy)
            if len(consumed) == CAP:
                break
    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    inputs = stereo_inputs(references=True)
    cv2.setNumThreads(1)
    output = stage('freeze', args.attempt)
    sources = [Path(__file__), TOOLS/'research_round18_20261120/scene.py',
               TOOLS/'research_round17_20261119/correspondences.py', TOOLS/'research_round11_20261119/assets.py',
               TOOLS/'research_round11_20261119/stereo.py']
    config = dict(working_shape=[H, W], section_margin=STRIP_MARGIN, sites_per_kind_cap=CAP,
                  layouts=16, slopes=SLOPES, widths=WIDTHS, min_right_support=[.45, .70, .45])
    with experiment(output, sources, inputs, config):
        roster = []
        for j in range(16):
            name = f'rail-{j+1:02}'
            rgb, k, sites = synthetic(j)
            np.savez_compressed(output/f'{name}.npz', rgb=rgb, k=k)
            roster.append(dict(scene=name, domain='synthetic', sites=sites))
        for name in SCENES:
            rgb, k, disparity, support = real_sample(name)
            sites = choose_real(rgb, disparity, support)
            np.savez_compressed(output/f'{name}.npz', rgb=rgb, k=k, disparity=disparity, support=support)
            roster.append(dict(scene=name, domain='stereo', sites=sites))
            print(name, dict(Counter(p['kind'] for p in sites)), flush=True)
        dump(output/'sites.json', roster)


if __name__ == '__main__':
    main()
