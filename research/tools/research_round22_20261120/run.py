"""Freeze inputs and score visible-layer defocus against a finite-aperture reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import cv2
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from part3_development.focus_blur import render as protected_gaussian
from research_round22_20261120.estimate import estimate
from research_round22_20261120.render import ESTIMATORS, hard_map, pupil_renders, traced_reference
from research_round22_20261120.scenes import (DEPTH, FOCUSES, Observation, ReplayedScene, Scene,
                                             center, label_samples, layouts, noisy_depth, optics, regions)

OUT = ROOT / 'outputs/part3/round22-20261120'
PRIOR = ROOT / 'outputs/part3/round21-20261120/aperture-001/roster.json'
RECEIPT = PRIOR.with_name('run.json')
QA21 = PRIOR.parents[1] / 'DELIVERY_QA.json'
SHOW = ('rod-w2-low-weave-curved', 'rod-w2-high-weave-curved', 'flat-w2-high-weave')
MAIN_CROP = (29, 12, 61, 36)
PAIR_CROP = (43, 19, 79, 47)
LUMA = np.float32([.2126, .7152, .0722])


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hashes(paths):
    receipts = {}
    for path in paths:
        with path.open('rb') as file:
            receipts[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(file, 'sha256').hexdigest()
    return receipts


def source_paths():
    return [HERE / name for name in ('PROTOCOL.md', 'scenes.py', 'estimate.py', 'render.py', 'run.py')] + [
        TOOLS / 'part3_development/focus_blur.py', TOOLS / 'research_round21_20261120/optics.py']


def roster():
    original = load_json(PRIOR)
    examples = [spec for spec in original['layouts'] if spec['case'] in original['hidden_cases']]
    return dict(layouts=[{**spec, 'seed': 3201000 + i * 2} for i, spec in enumerate(layouts())],
                hidden_layouts=[{**spec, 'seed': 3201900 + i * 2}
                                for i, spec in enumerate(examples)],
                pupil=original['lens'], focus=FOCUSES, depth=DEPTH, nominal_subsample=4, dense_subsample=8,
                main_crop=MAIN_CROP, pair_crop=PAIR_CROP, preview_cases=SHOW,
                allowed_labels={'near': 6, 'far': 12}, scene_sizes={'main': [90, 48], 'pair': [128, 72]})


def fraction(mask, denominator):
    return float(mask[denominator].mean()) if denominator.any() else None


def mae(a, b, mask):
    return float(100. * np.abs(a[mask] - b[mask]).mean(dtype=np.float64)) if mask.any() else None


def texture(rgb, mask):
    return float((rgb[mask] @ LUMA).std(dtype=np.float64)) if mask.any() else None


def estimator_inputs(scene, rgb, alpha, seed):
    labels = label_samples(scene, alpha)
    observations, estimates, hard = {}, {}, {}
    for i, key in enumerate(DEPTH):
        depth = noisy_depth(scene, key, seed + i)
        observations[key] = Observation(rgb, depth, labels)
        hard[key] = hard_map(depth, optics.NEAR, optics.FAR)
        for method in ESTIMATORS:
            marks = labels if method == 'rgbd_marked' else np.zeros_like(labels)
            estimates[key, method] = estimate(rgb, depth, marks, optics.NEAR, optics.FAR,
                                              use_color=method != 'depth_only')
    return observations, estimates, hard


def main_layout(spec, config, destination):
    cv2.setNumThreads(1)
    scene = Scene(spec, config['nominal_subsample'])
    rgb, alpha = center(scene)
    null_ref = traced_reference(scene, [(0., 0.)], (0., 0.)).astype(np.float32)
    zero_difference = float(np.abs(null_ref - rgb).max())
    assert zero_difference == 0.
    selections = regions(scene, alpha)
    observations, estimates, hard = estimator_inputs(scene, rgb, alpha, spec['seed'])
    labels = observations['mild'].labels
    assert np.all(alpha[labels == 1] == 1) and np.all(alpha[labels == -1] == 0)
    assert selections['mixed'].any() != spec['plane']
    if spec['plane']:
        assert not alpha.any() and not (labels == 1).any()
    details = {key: spec[key] for key in ('case', 'plane', 'width_px', 'contrast', 'texture', 'profile')}
    save_preview = spec['case'] in config['preview_cases']
    if save_preview:
        preview = dict(rgb=rgb, alpha=alpha, labels=labels, **{f'mask_{k}': v for k, v in selections.items()})
    score_rows, coverage_rows, exposure_rows, control_rows = [], [], [], []
    relevance = selections['edge_band']
    miss = (alpha >= .25) & relevance
    false = (alpha == 0) & relevance
    coverages = {key: layer.coverage for key, layer in estimates.items()}
    coverages.update({(key, 'hard_single'): mask.astype(np.float32) for key, mask in hard.items()})
    for (noise, method), a in coverages.items():
        marked = method == 'rgbd_marked'
        coverage_rows.append(dict(**details, noise=noise, method=method,
                                  near_clicks=int((labels == 1).sum()) if marked else 0,
                                  far_clicks=int((labels == -1).sum()) if marked else 0, edge_pixels=int(relevance.sum()),
                                  positive_pixels=int(miss.sum()), negative_pixels=int(false.sum()),
                                  edge_mae_pct=mae(a, alpha, relevance), mixed_mae_pct=mae(a, alpha, selections['mixed']),
                                  miss_rate=fraction(a < .25, miss), false_rate=fraction(a >= .25, false),
                                  mean_coverage=float(a[relevance].mean(dtype=np.float64))))
        if save_preview:
            preview[f'{noise}__{method}__alpha'] = a
            preview[f'{noise}__depth'] = observations[noise].depth

    input_texture = texture(rgb, selections['far'])
    pupil = np.asarray(config['pupil'])
    for focus, shifts in config['focus'].items():
        ref, ref_alpha, images, exact, predicted = pupil_renders(scene, rgb, alpha, hard, estimates, pupil, shifts)
        if focus == 'near_focus':
            for noise, input_data in observations.items():
                images[noise, 'project_gaussian'] = protected_gaussian(input_data.rgb, input_data.depth, optics.NEAR, 2.5)
        ref_texture = texture(ref, selections['far'])
        for noise, name in images:
            image = images[noise, name]
            if name == 'contour_v1_h1':
                np.testing.assert_allclose(image, ref, atol=3e-6, rtol=0.)
            if name == 'estimate_v0_h0':
                assert np.array_equal(image, images[noise, 'rgbd_marked'])
            if not np.isfinite(image).all() or image.min() < -3e-6 or image.max() > 1 + 3e-6:
                raise AssertionError((spec['case'], noise, name, 'invalid RGB'))
            ratio = texture(image, selections['far']) / input_texture
            for region, mask in selections.items():
                score_rows.append(dict(**details, noise=noise, focus=focus, method=name,
                                       region=region, pixels=int(mask.sum()), mae_pct=mae(image, ref, mask),
                                       far_texture_ratio=ratio, ref_far_texture_ratio=ref_texture / input_texture))
            if save_preview:
                preview[f'{noise}__{focus}__{name}'] = image
        for noise, exposure in predicted.items():
            for region, mask in selections.items():
                if not mask.any():
                    continue
                exposure_rows.append(dict(**details, noise=noise, focus=focus, region=region, pixels=int(mask.sum()),
                                          mean_actual=float(exact[mask].mean(dtype=np.float64)),
                                          mean_predicted=float(exposure[mask].mean(dtype=np.float64)),
                                          mae_pct=mae(exposure, exact, mask),
                                          exposed_recall=fraction(exposure >= .10, mask & (exact >= .10)),
                                          exposed_precision=fraction(exact >= .10, mask & (exposure >= .10))))
            if spec['plane']:
                assert not exact.any() and not ref_alpha.any()
            if save_preview:
                preview[f'{noise}__{focus}__exposure'] = exposure
        control_rows.append(dict(case=spec['case'], focus=focus, zero_aperture_max=zero_difference,
                                 oracle_max_difference=max(float(np.max(np.abs(images[n, 'contour_v1_h1'] - ref)))
                                                           for n in observations),
                                 reference_alpha_mean=float(ref_alpha.mean(dtype=np.float64)),
                                 reference_exposure_mean=float(exact.mean(dtype=np.float64))))
        if save_preview:
            preview.update({f'{focus}__reference': ref, f'{focus}__reference_alpha': ref_alpha,
                            f'{focus}__actual_exposure': exact})

    if save_preview:
        np.savez_compressed(destination / f"{spec['case']}.npz", **preview)
    return score_rows, coverage_rows, exposure_rows, control_rows


def hidden_pair(spec, config, destination):
    cv2.setNumThreads(1)
    scene = ReplayedScene(spec, config['nominal_subsample'])
    a, b = ('green', 'violet')
    rgb_a, alpha = center(scene, a)
    rgb_b, alpha_b = center(scene, b)
    np.testing.assert_array_equal(alpha, alpha_b)
    visible = ~scene.occupancy(0., 0.)
    np.testing.assert_array_equal(scene.background(0., 0., a)[visible], scene.background(0., 0., b)[visible])
    obs_a, estimates, hard = estimator_inputs(scene, rgb_a, alpha, spec['seed'])
    obs_b, again, _ = estimator_inputs(scene, rgb_b, alpha_b, spec['seed'])
    for noise in obs_a:
        for field in ('rgb', 'depth', 'labels'):
            np.testing.assert_array_equal(getattr(obs_a[noise], field), getattr(obs_b[noise], field))
    for key in again:
        for field in ('coverage', 'front', 'back'):
            np.testing.assert_array_equal(getattr(again[key], field), getattr(estimates[key], field))
    for hidden in (a, b):
        np.testing.assert_array_equal(traced_reference(scene, [(0., 0.)], (0., 0.), hidden).astype(np.float32), rgb_a)
    keep = spec['case'] == config['hidden_layouts'][1]['case']
    selections = {key: mask for key, mask in regions(scene, alpha).items() if key != 'far'}
    if keep:
        preview = dict(rgb=rgb_a, alpha=alpha, labels=obs_a['mild'].labels,
                       **{f'mask_{k}': val for k, val in selections.items()})
    pupil = np.asarray(config['pupil'])
    rows = []
    difference = np.float32(optics.HIDDEN[a]) - np.float32(optics.HIDDEN[b])
    # They have identical estimated fields. The invisible color enters only the reference and oracle variants.
    for focus, shifts in config['focus'].items():
        ref_a, _, images, exact, exposure = pupil_renders(scene, rgb_a, alpha, hard, estimates, pupil, shifts, a)
        ref_b = traced_reference(scene, pupil, shifts, b)
        closure = float(np.max(np.abs(ref_a - ref_b - exact[..., None] * difference)))
        assert closure < 4e-6
        for noise in obs_a:
            same = images[noise, 'rgbd_marked']
            for region, mask in selections.items():
                gap = mae(ref_a, ref_b, mask)
                error_a, error_b = mae(same, ref_a, mask), mae(same, ref_b, mask)
                assert (error_a + error_b) / 2. + 1.e-7 >= gap / 2.
                rows.append(dict(case=spec['case'], width_px=spec['width_px'], focus=focus, noise=noise,
                                 region=region, pixels=int(mask.sum()), ref_gap_pct=gap, lower_bound_pct=gap / 2.,
                                 error_a_pct=error_a, error_b_pct=error_b, pair_error_pct=(error_a + error_b) / 2.,
                                 actual_exposure=float(exact[mask].mean(dtype=np.float64)),
                                 predicted_exposure=float(exposure[noise][mask].mean(dtype=np.float64)),
                                 exposure_mae_pct=mae(exposure[noise], exact, mask), max_exposure_closure=closure))
            if keep:
                preview[f'{noise}__{focus}__rgbd_marked'] = same
                preview[f'{noise}__{focus}__exposure'] = exposure[noise]
        if keep:
            preview.update({f'{focus}__green': ref_a, f'{focus}__violet': ref_b,
                            f'{focus}__actual_exposure': exact})
    if keep:
        np.savez_compressed(destination / 'hidden_pair.npz', **preview)
    return rows


def dense_pupil():
    v, u = np.meshgrid(np.arange(-20, 21) / 20.5, np.arange(-20, 21) / 20.5, indexing='ij')
    mask = u*u + v*v <= 1.
    return np.column_stack((u[mask], v[mask]))


def refine(config, destination):
    pupil = dense_pupil()
    low_main, = [spec for spec in config['layouts'] if spec['case'] == config['preview_cases'][0]]
    cases = ((low_main, Scene, config['main_crop'], f"{low_main['case']}.npz", 'reference'),
             (config['hidden_layouts'][1], ReplayedScene, config['pair_crop'], 'hidden_pair.npz', 'green'))
    rows = []
    for spec, kind, window, name, field in cases:
        scene = kind(spec, config['dense_subsample'], window)
        left, top, right, bottom = window
        window_slice = np.s_[top:bottom, left:right]
        with np.load(destination / name, allow_pickle=False) as data:
            for focus, shifts in config['focus'].items():
                dense = traced_reference(scene, pupil, shifts, field if field == 'green' else 'actual')
                dense_b = traced_reference(scene, pupil, shifts, 'violet') if field == 'green' else None
                nominal = data[f'{focus}__{field}'][window_slice]
                for region in ('mixed', 'background_edge'):
                    mask = data[f'mask_{region}'][window_slice]
                    baseline = data[f'stress__{focus}__rgbd_marked'][window_slice]
                    row = dict(case=spec['case'], focus=focus, region=region, pixels=int(mask.sum()),
                               nominal_dense_difference_pct=mae(nominal, dense, mask),
                               estimated_vs_dense_pct=mae(baseline, dense, mask))
                    if dense_b is not None:
                        row['nominal_pair_gap_pct'] = mae(nominal, data[f'{focus}__violet'][window_slice], mask)
                        row['dense_pair_gap_pct'] = mae(dense, dense_b, mask)
                    else:
                        for method in ('hard_single', 'coverage_v0_h0', 'contour_v0_h0', 'contour_v1_h0'):
                            row[f'{method}_vs_dense_pct'] = mae(data[f'stress__{focus}__{method}'][window_slice], dense, mask)
                    rows.append(row)
    return dict(aperture_points=len(pupil), supersample=config['dense_subsample'], rows=rows)


def summarize(score, cover, exposure):
    def group(rows, dimensions, metrics):
        buckets = {}
        for row in rows:
            key = tuple(row[name] for name in dimensions)
            buckets.setdefault(key, []).append(row)
        table = []
        for key, members in buckets.items():
            entry = dict(zip(dimensions, key))
            for name in metrics:
                values = [row[name] for row in members if row[name] is not None]
                entry[name] = float(np.mean(values)) if values else None
                entry[f'{name}_cases'] = len(values)
            table.append(entry)
        return table

    score_metrics = ('mae_pct', 'far_texture_ratio', 'ref_far_texture_ratio')
    cover_metrics = ('edge_mae_pct', 'mixed_mae_pct', 'miss_rate', 'false_rate', 'mean_coverage')
    return dict(renderer=group(score, ('plane', 'noise', 'focus', 'region', 'method'), score_metrics),
                coverage=group(cover, ('plane', 'noise', 'method'), cover_metrics),
                by_width_and_contrast=group(cover, ('plane', 'noise', 'width_px', 'contrast', 'method'), cover_metrics),
                exposure=group(exposure, ('plane', 'noise', 'focus', 'region'),
                               ('mean_actual', 'mean_predicted', 'mae_pct', 'exposed_recall', 'exposed_precision')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1 or args.workers < 1:
        parser.error('attempt and workers must be positive')
    destination = OUT / f'layers-{args.attempt:03}'
    record = destination / 'run.json'
    if not destination.exists():
        destination.mkdir(parents=True)
        save_json(destination / 'roster.json', roster())
        sources = source_paths()
        for path in sources:
            copy = destination / 'source_snapshot' / path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
        state = dict(status='frozen', created_utc=datetime.now(timezone.utc).isoformat(),
                     source_sha256=hashes(sources), input_sha256=hashes([PRIOR, RECEIPT, QA21, destination / 'roster.json']))
        save_json(record, state)
    state = load_json(record)
    if state['status'] != 'frozen':
        parser.error('reuse a frozen attempt or select a new attempt number')
    for name in ('source_sha256', 'input_sha256'):
        if hashes(ROOT / item for item in state[name]) != state[name]:
            raise RuntimeError(f'frozen {name} changed')
    if args.freeze_only:
        print(f'Frozen {destination.name} with 48 main layouts and 3 hidden pairs.', flush=True)
        return

    config = load_json(destination / 'roster.json')
    started = time.perf_counter()
    state.update(status='running', command=sys.argv, python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                 opencv=cv2.__version__, workers=args.workers, started_utc=datetime.now(timezone.utc).isoformat())
    save_json(record, state)
    try:
        score, coverage, exposure, controls = [], [], [], []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(main_layout, spec, config, destination) for spec in config['layouts']]
            for spec, future in zip(config['layouts'], jobs):
                a, b, c, d = future.result()
                score.extend(a)
                coverage.extend(b)
                exposure.extend(c)
                controls.extend(d)
                print(f"{spec['case']}: scored", flush=True)
            paired = []
            hidden_layouts = config['hidden_layouts']
            for spec, result in zip(hidden_layouts, pool.map(hidden_pair, hidden_layouts,
                                                            [config] * len(hidden_layouts),
                                                            [destination] * len(hidden_layouts))):
                paired.extend(result)
                print(f"{spec['case']}: paired", flush=True)
        for name, table in (('scores', score), ('coverage', coverage), ('exposure', exposure),
                            ('controls', controls), ('hidden_pairs', paired)):
            save_csv(destination / f'{name}.csv', table)
        save_json(destination / 'summary.json', summarize(score, coverage, exposure))
        save_json(destination / 'dense.json', refine(config, destination))
        state.update(status='completed', seconds=time.perf_counter() - started,
                     finished_utc=datetime.now(timezone.utc).isoformat(),
                     output_sha256=hashes(sorted(p for p in destination.iterdir() if p.is_file() and p != record)))
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save_json(record, state)


if __name__ == '__main__':
    main()
