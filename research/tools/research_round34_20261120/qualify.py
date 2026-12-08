"""Check aperture-pair focus agreement and set one blur strength per photo."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from optical_paths import bound, dump, experiment, load, stage, write_csv

SIGMAS = (0., .4, .6, .8, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 2.75,
          3., 3.5, 4., 4.5, 5., 5.5, 6.5, 8., 10.)
LUMA = np.float32([.2126, .7152, .0722])
SHIFT_LIMIT = 2
MAX_SIGMA = 5.5


def load_rgb(path, shape=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable photo: {path}')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if shape is not None:
        height, width = shape
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb


def linear(rgb_u8):
    rgb = rgb_u8.astype(np.float32) / 255.
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def region(image, rect, offset=(0, 0)):
    x0, y0, x1, y1 = rect
    dx, dy = offset
    return image[y0+dy:y1+dy, x0+dx:x1+dx]


def gaussian(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma else image


def band(image):
    gray = image @ LUMA
    return gray - gaussian(gray, 8.)


def blurred_bank(sharp):
    detail = band(sharp)
    return np.stack([gaussian(detail, sigma) for sigma in SIGMAS])


def correlations(vector, bank):
    actual = vector.ravel().astype(np.float64)
    actual -= actual.mean()
    candidates = bank.reshape(len(bank), -1).astype(np.float64)
    candidates -= candidates.mean(axis=1, keepdims=True)
    inner = np.einsum('ij,j->i', candidates, actual)
    denom = np.linalg.norm(candidates, axis=1) * np.linalg.norm(actual)
    return inner / np.maximum(denom, 1e-12)


def check_window(bank, target, rect, offsets):
    x0, y0, x1, y1 = rect
    patch_bank = bank[:, y0:y1, x0:x1]
    best = None
    for dx, dy in offsets:
        observed = region(target, rect, (dx, dy))
        matched = correlations(observed, patch_bank)
        idx = int(np.argmax(matched))
        score = float(matched[idx])
        if best is None or score > best['correlation']:
            best = dict(sigma=SIGMAS[idx], correlation=score, sharp_correlation=float(matched[0]),
                        detail_std=float(observed.std()), dx=dx, dy=dy)
    return best


def aligned_target(image, dx, dy):
    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    height, width = image.shape[:2]
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT_101)


def match_pair(sharp, optical, zones):
    detail = band(optical)
    bank = blurred_bank(sharp)
    offsets = sorted(((dx, dy) for dx in range(-SHIFT_LIMIT, SHIFT_LIMIT+1)
                      for dy in range(-SHIFT_LIMIT, SHIFT_LIMIT+1)), key=lambda point: abs(point[0])+abs(point[1]))
    far = check_window(bank, detail, zones['far'], offsets)
    offset = (far['dx'], far['dy'])
    click = check_window(bank, detail, zones['click'], [offset])
    check = check_window(bank, detail, zones['check'], [offset])
    strength = far['sigma']
    reasons = []
    if min(far['correlation'], click['correlation'], check['correlation']) < .85:
        reasons.append('patch_match')
    if strength < 1. or far['correlation'] - far['sharp_correlation'] < .01:
        reasons.append('background_blur')
    if click['sigma'] > max(.9, .35*strength):
        reasons.append('click_blur')
    if check['sigma'] < .8 or abs(check['sigma'] - strength) > max(.8, .35*strength):
        reasons.append('strength_not_replicated')
    if strength > MAX_SIGMA:
        reasons.append('outside_renderer_range')
    target_patch = region(optical, zones['far'], offset)
    proxy_patch = region(gaussian(sharp, strength), zones['far'])
    gains = np.clip(np.median((target_patch+.03)/(proxy_patch+.03), axis=(0, 1)), .67, 1.5)
    return dict(qualified=not reasons, reasons=reasons, strength=strength,
                offset=list(offset), color_gain=gains.tolist(), far=far, click=click, check=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--sharp-attempt', type=int, default=1)
    parser.add_argument('--lock-attempt', type=int, default=1)
    parser.add_argument('--reference-attempt', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sharp, lock, optical = [stage(name, getattr(args, f'{name}_attempt')) for name in ('sharp', 'lock', 'reference')]
    assert load(lock / 'run.json')['end'] < load(optical / 'run.json')['start']
    inputs = [*bound(sharp), *bound(lock), *bound(optical)]
    reference_ids = {item['id'] for item in load(optical / 'members.json')['files']}
    cases = load(lock / 'annotations.json')['marked']
    assert {case['id'] for case in cases} == reference_ids
    folder = stage('qualify', args.attempt)
    config = dict(sigma_grid=SIGMAS, integer_shift_limit=SHIFT_LIMIT, minimum_correlation=.85,
                  minimum_far_sigma=1., maximum_far_sigma=MAX_SIGMA,
                  note='5.5 px limits Gaussian-equivalent strength to the frozen 11 px disk/layer radius')
    with experiment(folder, [Path(__file__)], inputs, config):
        flat, full = [], []
        for case in cases:
            name = f'{case["id"]}.jpg'
            source = linear(load_rgb(sharp / name, case['shape']))
            target = linear(load_rgb(optical / name, case['shape']))
            fitted = match_pair(source, target, case['regions'])
            flat.append(dict(id=case['id'], thin=case['thin'], qualified=fitted['qualified'],
                             reasons='|'.join(fitted['reasons']), dx=fitted['offset'][0], dy=fitted['offset'][1],
                             sigma_fit=fitted['strength'], sigma_click=fitted['click']['sigma'],
                             sigma_check=fitted['check']['sigma'], corr_fit=fitted['far']['correlation'],
                             corr_click=fitted['click']['correlation'], corr_check=fitted['check']['correlation'],
                             far_correlation_gain=fitted['far']['correlation'] - fitted['far']['sharp_correlation']))
            full.append(dict(case, **fitted))
        write_csv(folder / 'qualification.csv', flat)
        dump(folder / 'parameters.json', full)
    print(f'{sum(row["qualified"] for row in full)}/{len(full)} aperture pairs qualified', flush=True)
    print('Qualified IDs:', [row['id'] for row in full if row['qualified']], flush=True)


if __name__ == '__main__':
    main()
