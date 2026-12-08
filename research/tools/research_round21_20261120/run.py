"""Freeze and run the mixed-pixel defocus experiment on continuous synthetic layers."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np

from optics import (FOCUSES, FOREGROUND, H, RADII, SUPERSAMPLE, W, Scene, cases,
                    known_depth_and_regions, lens_samples, precompute_scales, ray_image)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/part3_development'))
import dev_core

OUT = ROOT / 'outputs/part3/round21-20261120'
PRIOR = ROOT / 'outputs/part3/round20-20261120/DELIVERY_QA.json'
METHODS = ('hard_single_kernel', 'coverage_single_kernel', 'oracle_single_kernel',
           'layerwise', 'visibility_with_fill')
PICK = {'w1-p1-woven', 'w2-p2-tiles', 'w3-p3-woven'}
SHOW = 'w2-p2-tiles'


def doc(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): dev_core.legacy.sha(path) for path in paths}


def folder_for(attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'aperture-{attempt:03}'


def check_run(folder):
    rec = doc(folder / 'run.json')
    assert rec['status'] == 'completed'
    for part in ('source_sha256', 'input_sha256', 'output_sha256'):
        assert rec[part] == fingerprints(ROOT / p for p in rec[part])
    for key, digest in rec['source_sha256'].items():
        assert dev_core.legacy.sha(folder / 'source_snapshot' / key) == digest
    return rec


def plain_scores(rgb, ref, regions):
    return {name: float(np.mean(np.abs(rgb[mask] - ref[mask])) * 100) for name, mask in regions.items()}


def luma_std(rgb, mask):
    return float(np.std(rgb[mask] @ [.2126, .7152, .0722]))


def methods_outputs(scene, hard, alpha, group, front, back, samples, ref):
    alphas, backgrounds, composites = group
    stack = np.stack([composites[r] for r in RADII])
    index = np.argmin(np.abs(stack - ref).mean(axis=-1), axis=0)
    by_pixel = np.take_along_axis(stack, index[None, :, :, None], axis=0)[0]
    a, b = composites[abs(front)], composites[abs(back)]
    af = alphas[abs(front)]
    layerwise = scene.sensor(scene.compose(af, backgrounds[abs(back)]))
    estimated, _ = ray_image(scene, front, back, samples, 'nearest_visible')
    return dict(hard_single_kernel=np.where(hard[..., None], a, b),
                coverage_single_kernel=alpha[..., None] * a + (1 - alpha[..., None]) * b,
                oracle_single_kernel=by_pixel, layerwise=layerwise, visibility_with_fill=estimated)


def test_controls(scene, group, samples, pinhole):
    no_blur, _ = ray_image(scene, 0, 0, np.array([[0., 0.]]))
    linked, _ = ray_image(scene, 2.5, 2.5, samples)
    a, b, composite = group
    separately = scene.sensor(scene.compose(a[2.5], b[2.5]))
    return dict(pinhole_max=float(np.max(abs(no_blur - pinhole))),
                same_shift_single_max=float(np.max(abs(linked - composite[2.5]))),
                same_shift_independent_mae=float(100 * np.mean(abs(linked - separately))))


def main_cases(folder, roster, samples):
    stats, controls = [], []
    for spec in roster:
        scene = Scene(spec)
        hard, alpha, regions = known_depth_and_regions(scene)
        pinhole = scene.center_image()
        group = precompute_scales(scene, RADII, samples)
        a, b, composite = group
        assert np.array_equal(composite[0.], pinhole)
        controls.append(dict(case=spec['case'], **test_controls(scene, group, samples, pinhole)))
        visible_texture = (alpha == 0) & ~regions['edge_band']
        visible_texture[:7] = False
        visible_texture[-7:] = False
        visible_texture[:, :9] = False
        visible_texture[:, -9:] = False
        texture_scale = luma_std(pinhole, visible_texture)
        assert texture_scale > 0
        preview = dict(pinhole=pinhole, alpha=alpha, hard=hard, **{f'mask_{k}': v for k, v in regions.items()})
        for mode, (s_f, s_b) in FOCUSES.items():
            ref, foreground_alpha = ray_image(scene, s_f, s_b, samples)
            np.testing.assert_allclose(foreground_alpha, scene.sensor(a[abs(s_f)]), atol=.0025)
            data = methods_outputs(scene, hard, alpha, group, s_f, s_b, samples, ref)
            for owner, rgb in {**data, 'reference': ref}.items():
                errors = plain_scores(rgb, ref, regions)
                for region, value in errors.items():
                    assert np.isfinite(value)
                    stats.append(dict(**spec, focus=mode, method=owner, region=region, pixels=int(regions[region].sum()),
                                      mae_pct=value, luma_std_ratio=luma_std(rgb, visible_texture) / texture_scale,
                                      true_alpha_change_pct=float(100 * np.mean(abs(foreground_alpha[regions[region]] - alpha[regions[region]])))))
                if spec['case'] == SHOW:
                    preview[f'{mode}_{owner}'] = rgb
            if spec['case'] == SHOW:
                preview[f'{mode}_alpha'] = foreground_alpha
        if spec['case'] == SHOW:
            np.savez_compressed(folder / 'main_example.npz', **preview)
        print(f"{spec['case']}: main comparisons", flush=True)
    return stats, controls


def hidden_pairs(folder, roster, samples):
    reports = []
    for spec in roster:
        if spec['case'] not in PICK:
            continue
        scene = Scene(spec)
        hard, alpha, regions = known_depth_and_regions(scene)
        a, b = [scene.center_samples(name) for name in ('green', 'violet')]
        assert np.array_equal(a, b)
        pinhole = scene.sensor(a)
        np.testing.assert_array_equal(pinhole, scene.center_image('violet'))
        preview = dict(pinhole=pinhole, alpha=alpha, depth=np.where(hard, 1.5, 3.),
                       **{f'mask_{k}': v for k, v in regions.items()})
        for focus, (s_f, s_b) in {'pinhole': (0, 0), **FOCUSES}.items():
            rgb_a, rgb_b = [ray_image(scene, s_f, s_b, samples, name)[0] for name in ('green', 'violet')]
            difference = abs(rgb_a - rgb_b)
            if focus == 'pinhole':
                assert np.array_equal(rgb_a, rgb_b)
            else:
                assert np.any(difference > 0)
            for name, mask in regions.items():
                delta = difference[mask]
                mean = float(delta.mean() * 100)
                reports.append(dict(**spec, focus=focus, region=name, pixels=int(mask.sum()),
                                    same_center_subpixels=True, same_center_rgb=True, same_depth_and_alpha=True,
                                    reference_mae_pct=mean, any_method_lower_bound_pct=.5*mean,
                                    changed_over_1pp=int((np.max(delta, axis=1) > .01).sum()),
                                    largest_channel_pct=float(100*delta.max())))
            if spec['case'] == SHOW:
                preview[f'{focus}_green'], preview[f'{focus}_violet'] = rgb_a, rgb_b
        if spec['case'] == SHOW:
            np.savez_compressed(folder / 'hidden_example.npz', **preview)
        print(f"{spec['case']}: hidden-color pairs", flush=True)
    return reports


def summary(stats):
    results = []
    for focus in FOCUSES:
        for region in ('mixed', 'edge_band', 'background_edge'):
            true = [x for x in stats if x['focus'] == focus and x['region'] == region]
            signals = {name: [x for x in true if x['method'] == name] for name in (*METHODS, 'reference')}
            for method, records in signals.items():
                results.append(dict(focus=focus, region=region, method=method, cases=len(records),
                                    mean_mae_pct=float(np.mean([r['mae_pct'] for r in records])),
                                    median_mae_pct=float(np.median([r['mae_pct'] for r in records])),
                                    mean_luma_std_ratio=float(np.mean([r['luma_std_ratio'] for r in records])),
                                    mean_true_alpha_change_pct=float(np.mean([r['true_alpha_change_pct'] for r in records]))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    args = parser.parse_args()
    folder = folder_for(args.attempt)
    folder.mkdir(parents=True)
    receipt = folder / 'run.json'
    start = perf_counter()
    record = dict(status='running', started_utc=dev_core.stamp(), command=sys.argv, python=sys.executable,
                  numpy=np.__version__, opencv=cv2.__version__)
    dev_core.dump(receipt, record)
    try:
        assert doc(PRIOR)['status'] == 'passed'
        source = [HERE / name for name in ('PROTOCOL.md', 'optics.py', 'run.py')]
        source += [ROOT / 'tools' / name for name in ('part3_development/dev_core.py', 'part3/common.py', 'part2/evaluate_nyu.py')]
        record.update(source_sha256=fingerprints(source), input_sha256=fingerprints([PRIOR]))
        for path in source:
            target = folder / 'source_snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        dev_core.dump(receipt, record)
        roster = list(cases())
        samples = lens_samples()
        dev_core.dump(folder / 'roster.json', dict(lens=samples, supersample=SUPERSAMPLE, width=W, height=H,
                     layouts=roster, hidden_cases=sorted(PICK), front_rgb=FOREGROUND, focuses=FOCUSES))
        stats, controls = main_cases(folder, roster, samples)
        hidden = hidden_pairs(folder, roster, samples)
        sums = summary(stats)
        dev_core.csvout(folder / 'scores.csv', stats)
        dev_core.csvout(folder / 'controls.csv', controls)
        dev_core.csvout(folder / 'summary.csv', sums)
        dev_core.csvout(folder / 'hidden_pairs.csv', hidden)
        dev_core.dump(folder / 'result.json', dict(layouts=len(roster), focused_cases=len(roster)*len(FOCUSES),
                      score_rows=len(stats), hidden_rows=len(hidden), main_example=SHOW,
                      control_max_single=float(max(r['same_shift_single_max'] for r in controls)),
                      control_max_pinhole=float(max(r['pinhole_max'] for r in controls))))
        record.update(status='completed', output_sha256=fingerprints(p for p in folder.iterdir() if p.is_file() and p != receipt))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter()-start)
        dev_core.dump(receipt, record)
        print(f'{folder.name}: {record["status"]} in {record["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
