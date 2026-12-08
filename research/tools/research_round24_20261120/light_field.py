"""Evaluate side-view defocus on real calibrated views with an independent angular reference."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from assets import DATA, PROJECT, sha, write_json
from ebb import affine, linear

sys.path.insert(0, str(PROJECT / 'tools'))
from part3_development.focus_blur import render as gaussian
from research_round22_20261120.estimate import Layers, estimate
from research_round22_20261120.run import save_csv

OUT = PROJECT / 'outputs/part3/round24-20261120'
CENTER = 52
CALIBRATION = (51, 53, 31, 73)
SIDE = (50, 54, 49, 55, 48, 56)
CROP = (184, 189, 486, 317)
BOARD = (225, 144, 410, 201)
LEAVES = (463, 220, 557, 352)
OFFSETS = (-1., -.5, .5, 1.)
LUMA = np.float32((.2126, .7152, .0722))


def rect(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def decode(archive, name):
    return cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()


def unpack(path):
    with ZipFile(path) as archive:
        xml = ET.fromstring(archive.read(next(n for n in archive.namelist() if n.endswith('.xml'))))
        items = {int(node.attrib['src'].split('_')[1]): (node.attrib['src'], (float(node.attrib['u']), float(node.attrib['v'])))
                 for node in xml.findall('subaperture')}
        colors = {key: decode(archive, name) for key, (name, _) in items.items()}
    assert len(items) == 105 and len({i.shape for i in colors.values()}) == 1
    uv0 = np.asarray(items[CENTER][1])
    poses = {k: np.asarray(uv) - uv0 for k, (_, uv) in items.items()}
    return colors, poses


def flow(a, b, box):
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (a, b))
    mask = np.zeros(a.shape, np.uint8)
    mask[rect(box)] = 255
    p = cv2.goodFeaturesToTrack(a, maxCorners=220, qualityLevel=.006, minDistance=4, mask=mask)
    args = dict(winSize=(19, 19), maxLevel=3)
    q, status, error = cv2.calcOpticalFlowPyrLK(a, b, p, None, **args)
    r, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **args)
    keep = (status[:, 0] > 0) & (back[:, 0] > 0) & (error[:, 0] < 24) & (np.linalg.norm((r-p)[:, 0], axis=1) < .8)
    assert keep.sum() >= 12, int(keep.sum())
    return (q-p)[keep, 0], p[keep, 0]


def translate(array, dxdy):
    return cv2.warpAffine(array, np.float32([[1, 0, dxdy[0]], [0, 1, dxdy[1]]]),
                          (array.shape[1], array.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT101)


def gain_match(a, b):
    def points(image):
        return cv2.GaussianBlur(image, (0, 0), 1.2)[rect(BOARD)][::3, ::3].reshape(-1, 3)
    return affine(points(a), points(b))


def apply_affine(rgb, coef):
    return np.clip(rgb * coef[:, 0] + coef[:, 1], 0., 1.)


def radiometry(a, b, shift):
    aligned = translate(a, shift)
    coef = gain_match(aligned, b)
    out = apply_affine(a, coef)
    return out, 100 * float(np.mean(abs(translate(out, shift)[rect(BOARD)] - b[rect(BOARD)]), dtype=np.float64))


def aperture_ids():
    keys = [i for i in range(105) if i//21 != 2 and abs(i%21 - 10) <= 4 and i not in CALIBRATION]
    assert len(keys) == 34 and set(keys) == {104-k for k in keys}
    first, second = [], []
    for i in keys:
        if i < CENTER:
            group = first if (i//21 + i%21) % 2 == 0 else second
            group.extend((i, 104-i))
    assert set(first+second) == set(keys)
    return keys, first, second


def infer_alpha(center, sources, background_shifts, foreground_shifts, alignment=0.):
    by_layer = []
    for shifts in (background_shifts, foreground_shifts):
        errors = []
        for i in CALIBRATION:
            shifted = translate(sources[i], shifts[i] + np.array([alignment, 0.]))
            error = cv2.blur(abs(shifted-center).mean(axis=2), (3, 3))
            errors.append(error)
        by_layer.append(np.sort(np.stack(errors), axis=0)[:2].mean(axis=0))
    bg, fg = by_layer
    coverage = np.clip((bg-fg-.003) / .045, 0., 1.)
    return cv2.GaussianBlur(coverage, (0, 0), .65)


def manual_layers(rgb, alpha):
    depth = 3. / (1. + alpha)
    return estimate(rgb, depth, np.zeros(alpha.shape, dtype=np.int8), 1.5, 3., use_color=False)


def plant_mask(a, b):
    d = np.abs(a - b).mean(axis=2)
    mask = (cv2.GaussianBlur(d, (0, 0), .65) >= .042).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    return np.isin(lab, np.flatnonzero((stats[:, -1] >= 10) & (np.arange(n) > 0)))


def reference(views, shifts, selected):
    images = [translate(views[i], shifts[i])[rect(CROP)] for i in selected]
    return np.mean(images, axis=0, dtype=np.float64).astype(np.float32)


def layer_images(layers, backs, view_ids, front_shifts, back_shifts, focus):
    # At a layer's focal plane its screen offset is zero for every pupil sample.
    a = layers.coverage
    front_pm = a[..., None] * layers.front
    if focus == 'foreground':
        shifts = [front_shifts[i] - back_shifts[i] for i in view_ids]
        front_part, a_part = front_pm, a
        back_part = {k: np.mean([translate(b, s) for s in shifts], axis=0, dtype=np.float64) for k, b in backs.items()}
    else:
        shifts = [back_shifts[i] - front_shifts[i] for i in view_ids]
        front_part = np.mean([translate(front_pm, s) for s in shifts], axis=0, dtype=np.float64)
        a_part = np.mean([translate(a, s) for s in shifts], axis=0, dtype=np.float64)
        back_part = backs
    return {k: np.asarray(front_part + (1.-a_part[..., None])*b, dtype=np.float32) for k, b in back_part.items()}


def fuse_view(side, alpha, back_shift, front_shift, layers, offset=0.):
    alpha_in_side = translate(alpha, -front_shift)
    confidence = np.clip((.30-alpha_in_side) / .25, 0., 1.)
    shift = back_shift + np.array([offset, 0.])
    support = translate(confidence, shift)
    visible = translate(confidence[..., None]*side, shift) / np.maximum(support[..., None], 1.e-7)
    central_gate = np.clip((layers.coverage-.11) / .38, 0., 1.)
    strength = central_gate*support
    return layers.back + strength[..., None] * (visible-layers.back), strength


def regions_from(mask):
    y, x = np.indices(mask.shape)
    valid = (x >= 208) & (x < 461) & (y >= 211) & (y < 300)
    valid &= (y < 267) | ((x >= 359) & (x < 450))
    outside = distance_transform_edt(~mask)
    inside = distance_transform_edt(mask)
    return {key: region[rect(CROP)] for key, region in dict(valid=valid, near_background=valid & (outside >= 2) & (outside <= 10),
                mixed_edge_proxy=valid & (outside <= 2) & (inside <= 2)).items()}


def masked_mean(a, mask):
    return float(np.mean(a[mask], dtype=np.float64)) if mask.any() else None


def figures_arrays(plant, clean, common_file, destination):
    plant_img, positions = unpack(plant)
    clear_img, other_positions = unpack(clean)
    assert all(np.array_equal(uv, other_positions[i]) for i, uv in positions.items())
    pupil, set_a, set_b = aperture_ids()
    used = sorted(set((CENTER, *pupil, *CALIBRATION, *SIDE)))
    rgb, without, board_shifts, calibration, mask_per_view = {}, {}, {}, {}, {}
    center = linear(plant_img[CENTER])
    for i in used:
        motion, point = flow(plant_img[CENTER], plant_img[i], BOARD)
        shift = np.median(motion, axis=0)
        board_shifts[i] = shift
        left, right = linear(plant_img[i]), linear(clear_img[i])
        rgb[i], board_error = radiometry(left, center, shift)
        cross, _ = flow(plant_img[i], clear_img[i], BOARD)
        cross_shift = np.median(cross, axis=0)
        matching_clear, cross_error = radiometry(right, left, cross_shift)
        aligned_clear = translate(matching_clear, cross_shift)
        without[i] = apply_affine(aligned_clear, gain_match(translate(left, shift), center))
        mask_per_view[i] = plant_mask(rgb[i], without[i])
        calibration[i] = dict(id=i, role='pupil' if i in pupil else 'center' if i == CENTER else 'side' if i in SIDE else 'depth',
                              uv=positions[i].tolist(), board_shift_px=shift.tolist(), board_matches=len(point),
                              board_track_residual_px=float(np.median(np.linalg.norm(motion-shift, axis=1))),
                              board_color_error_pp=board_error, removal_shift_px=cross_shift.tolist(),
                              removal_color_error_pp=cross_error)
    estimates = []
    for i in CALIBRATION:
        motion, _ = flow(plant_img[CENTER], plant_img[i], LEAVES)
        relative = (motion-board_shifts[i]) @ positions[i] / (positions[i] @ positions[i])
        negative = relative[relative < -.10]
        assert len(negative) >= 12
        estimates.append(float(np.median(negative)))
    slope = float(np.median(estimates))
    front_shifts = {i: board_shifts[i] + slope*positions[i] for i in used}
    alpha_plant = infer_alpha(rgb[CENTER], rgb, board_shifts, front_shifts)
    alpha_clear = infer_alpha(without[CENTER], without, board_shifts, front_shifts)
    selection = regions_from(mask_per_view[CENTER])
    assert set(pupil).isdisjoint(set((CENTER, *CALIBRATION, *SIDE)))
    preview = dict(pupil=np.array(pupil), alpha=alpha_plant[rect(CROP)], true_plant=mask_per_view[CENTER][rect(CROP)],
                   clear_alpha=alpha_clear[rect(CROP)], input=rgb[CENTER][rect(CROP)], cleared=without[CENTER][rect(CROP)],
                   **{f'mask_{name}': val for name, val in selection.items()})
    scores, visibility = [], []
    for case, views, alpha in (('plants', rgb, alpha_plant), ('flat_control', without, alpha_clear)):
        layers = manual_layers(views[CENTER], alpha)
        cropped = Layers(layers.coverage[rect(CROP)], layers.front[rect(CROP)], layers.back[rect(CROP)])
        backgrounds = {('center_layers', CENTER): layers.back, ('clean_background', CENTER): without[CENTER]}
        masked_so = mask_per_view[CENTER] if case == 'plants' else np.zeros_like(alpha, dtype=bool)
        for i in SIDE:
            side, weight = fuse_view(views[i], alpha, board_shifts[i], front_shifts[i], layers)
            fill_in_side = translate(layers.back, -board_shifts[i])
            hidden_in_side = translate(masked_so.astype(np.float32), -board_shifts[i]) > .5
            withheld = np.where((hidden_in_side & ~mask_per_view[i])[..., None], fill_in_side, views[i]) if case == 'plants' else views[i]
            backgrounds['side', i] = side
            backgrounds['withheld', i], _ = fuse_view(withheld, alpha, board_shifts[i], front_shifts[i], layers)
            backgrounds['resample_same', i], _ = fuse_view(fill_in_side, alpha, board_shifts[i], front_shifts[i], layers)
            if i == common_file:
                for offset in OFFSETS:
                    backgrounds[f'offset_{offset:+g}', i], _ = fuse_view(views[i], alpha, board_shifts[i], front_shifts[i], layers, offset)
            if case == 'plants':
                target = selection['valid'] & mask_per_view[CENTER][rect(CROP)]
                visible = translate(distance_transform_edt(~mask_per_view[i]).astype(np.float32), board_shifts[i])[rect(CROP)] > 2.
                recovered = target & visible
                truth = without[CENTER][rect(CROP)]
                central_error = abs(cropped.back-truth).mean(axis=2)
                side_error = abs(side[rect(CROP)]-truth).mean(axis=2)
                observed_error = abs(translate(views[i], board_shifts[i])[rect(CROP)]-truth).mean(axis=2)
                visibility.append(dict(side_id=i, uv=positions[i].tolist(), positive_pixels=int(target.sum()), visible_pixels=int(recovered.sum()),
                                       visible_fraction=masked_mean(visible, target), active_update_fraction=masked_mean(weight[rect(CROP)]>.10, recovered),
                                       center_error_pp=100*masked_mean(central_error, recovered) if recovered.any() else None,
                                       side_error_pp=100*masked_mean(side_error, recovered) if recovered.any() else None,
                                       direct_side_pp=100*masked_mean(observed_error, recovered) if recovered.any() else None))
                if i == common_file:
                    preview['side_observed'] = views[i][rect(CROP)]
                    preview['side_warped'] = translate(views[i], board_shifts[i])[rect(CROP)]
                    preview['hidden_recovered'] = recovered
                    preview['estimated_back'] = cropped.back
                    preview['side_back'] = side[rect(CROP)]
        backgrounds = {key: b[rect(CROP)] for key, b in backgrounds.items() if key[0] != 'clean_background' or case == 'plants'}
        for focus, shifts in (('foreground', front_shifts), ('background', board_shifts)):
            refs = [reference(views, shifts, group) for group in (pupil, set_a, set_b)]
            gold, a, b = refs
            outputs = layer_images(cropped, backgrounds, pupil, front_shifts, board_shifts, focus)
            outputs['sharp', CENTER] = views[CENTER][rect(CROP)]
            if focus == 'foreground':
                offsets = np.stack([front_shifts[i] - board_shifts[i] for i in pupil])
                sigma = float(np.sqrt(np.mean(offsets**2)))
                outputs['project_gaussian', CENTER] = gaussian(views[CENTER][rect(CROP)], 3./(1.+alpha[rect(CROP)]), 1.5, sigma)
            base = abs(outputs['center_layers', CENTER]-gold).mean(axis=2)
            for (name, i), out in outputs.items():
                err = abs(out-gold).mean(axis=2)
                for label, selected in selection.items():
                    scores.append(dict(case=case, focus=focus, region=label, method=name, side_id=i,
                                       pixels=int(selected.sum()), mae_pct=100*masked_mean(err, selected),
                                       gain_pct=100*masked_mean(base-err, selected), new_large_error=masked_mean((err-base) >= .01, selected),
                                       split_reference_gap_pct=100*masked_mean(abs(a-b).mean(axis=2), selected)))
                if i in (CENTER, common_file) and name in ('center_layers', 'side', 'withheld', 'clean_background', 'project_gaussian'):
                    preview[f'{case}__{focus}__{name}'] = out
            preview[f'{case}__{focus}__reference'] = gold
            preview[f'{case}__{focus}__split_a'] = a
            preview[f'{case}__{focus}__split_b'] = b
    np.savez_compressed(destination/'cds.npz', **preview)
    save_csv(destination/'scores.csv', scores)
    save_csv(destination/'visibility.csv', visibility)
    write_json(destination/'geometry.json', dict(center=CENTER, side=SIDE, depth_views=CALIBRATION, pupil=pupil,
               split_a=set_a, split_b=set_b, crop=CROP, near_relative_slope=slope, near_slope_samples=estimates,
               calibration=list(calibration.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    destination = OUT/f'light-field-{args.attempt:03}'
    destination.mkdir(parents=True, exist_ok=False)
    with (DATA/'stanford.json').open(encoding='utf-8') as file:
        ledger = {row['case']: row for row in json.load(file)}
    p, b = [PROJECT/ledger[k]['path'] for k in ('cds', 'cds_without_plant')]
    assert sha(p) == ledger['cds']['sha256'] and sha(b) == ledger['cds_without_plant']['sha256']
    paths = [Path(__file__), Path(__file__).with_name('LIGHT_FIELD_PROTOCOL.md'), Path(__file__).with_name('ebb.py'),
             p, b, DATA/'stanford.json', PROJECT/'tools/research_round22_20261120/estimate.py',
             PROJECT/'tools/part3_development/focus_blur.py']
    run = dict(status='frozen', input_sha256={i.relative_to(PROJECT).as_posix(): sha(i) for i in paths})
    write_json(destination/'run.json', run)
    cv2.setNumThreads(1)
    figures_arrays(p, b, 50, destination)
    run.update(status='completed', output_sha256={i.relative_to(PROJECT).as_posix(): sha(i) for i in destination.iterdir()
                                                 if i.name != 'run.json'})
    write_json(destination/'run.json', run)


if __name__ == '__main__':
    main()
