"""Rebuild aperture renders and check dense integration, controls, and receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from optics import FOCUSES, FOREGROUND, H, HIDDEN, PITCH, RADII, TEXTURES, W
from run import METHODS, OUT, PICK, ROOT, SHOW, check_run, dev_core, doc, fingerprints, folder_for, rows

HERE = Path(__file__).resolve().parent
REGIONS = ('mixed', 'edge_band', 'background_edge')
TEXTURE_LUMA = np.array([.2126, .7152, .0722])


def near(a, b, tol=2e-6):
    np.testing.assert_allclose(a, b, atol=tol, rtol=1e-6)


def grid(spec, factor, crop=(0, 0, W, H)):
    l, t, r, b = crop
    return dict(x=np.float32(l + (np.arange((r - l) * factor) + .5) / factor - .5)[None],
                y=np.float32(t + (np.arange((b - t) * factor) + .5) / factor - .5)[:, None],
                crop=crop, k=factor, spec=spec)


def render_fields(g, shifts):
    """Direct radiance evaluation for a batch of pupil directions."""
    spec = g['spec']
    x, y = g['x'], g['y']
    sx, sy = shifts.T[:, :, None, None]
    delta = x - spec['phase_px'] - spec['slope'] * (y - (H - 1) / 2)
    p = delta[None] + (sx - spec['slope'] * sy)
    return x[None] + sx, y[None] + sy, p - PITCH * np.floor((p + PITCH / 2) / PITCH)


def integrate(values, g):
    l, t, r, b = g['crop']
    k = g['k']
    return values.reshape(b - t, k, r - l, k, *values.shape[2:]).mean(axis=(1, 3), dtype=np.float64)


def audit_masks(g):
    _, _, p = render_fields(g, np.zeros((1, 2)))
    alpha = integrate((abs(p[0]) < g['spec']['width_px'] / 2).astype(float), g)
    a, b = np.meshgrid(np.arange(W), np.arange(H))
    v = a - g['spec']['phase_px'] - g['spec']['slope'] * (b - (H - 1) / 2)
    dist = abs(v - PITCH * np.floor((v + PITCH / 2) / PITCH))
    half = g['spec']['width_px'] / 2
    valid = (a >= 9) & (a < W - 9) & (b >= 7) & (b < H - 7)
    regions = dict(mixed=valid & (alpha > 0) & (alpha < 1), edge_band=valid & (dist <= half + 6),
                   background_edge=valid & (alpha == 0) & (dist <= half + 3))
    return dist < half, alpha, regions, valid & (alpha == 0) & (dist > half + 6)


def audit_render(g, pupil, *, hidden=None):
    half = g['spec']['width_px'] / 2
    base, waves = TEXTURES[g['spec']['texture']]
    rad = None
    count = 0
    while len(batch := list(islice(pupil, 8))):
        rays = np.array(batch, dtype=np.float64 if g['k'] >= 8 else np.float32)
        a = abs(render_fields(g, rays[:, 0])[2]) < half
        x, y, delta = render_fields(g, rays[:, 1])
        masked = abs(delta) < half
        if hidden == 'nearest_visible':
            offset = np.where(delta >= 0, half + .001, -half - .001) - delta
            x = x + np.where(masked, offset, 0.)
        c = np.zeros((*a.shape, 3), dtype=np.float32)
        c[...] = base
        for fx, fy, shift, weight in waves:
            wave = np.sin(fx * x + fy * y + shift)
            c += wave[..., None] * np.float32(weight)
        if hidden in HIDDEN:
            c[masked] = HIDDEN[hidden]
        emitted = np.where(a[..., None], FOREGROUND, c)
        total = np.sum(emitted, axis=0, dtype=np.float64)
        rad = total if rad is None else rad + total
        count += len(rays)
    return integrate(rad / count, g)


def refocus(g, offsets, front, back, hidden=None):
    return audit_render(g, ((front * p, back * p) for p in offsets), hidden=hidden)


def layerwise_audit(g, offsets, front, back):
    spec = g['spec']
    half = spec['width_px'] / 2
    total = 0
    summed = 0
    base, waves = TEXTURES[spec['texture']]
    for i in range(0, len(offsets), 8):
        block = offsets[i:i + 8]
        _, _, af = render_fields(g, front * block)
        total += (abs(af) < half).sum(axis=0, dtype=float)
        x, y, _ = render_fields(g, back * block)
        channels = np.zeros((*af.shape, 3), dtype=np.float32)
        channels[...] = base
        for fx, fy, phi, weight in waves:
            channels += np.sin(fx * x + fy * y + phi)[..., None] * np.float32(weight)
        summed += channels.sum(axis=0, dtype=float)
    alpha = total[..., None] / len(offsets)
    return integrate(alpha * FOREGROUND + (1 - alpha) * summed / len(offsets), g)


def exact_masks(g, offsets, scale):
    occupancy = 0
    half = g['spec']['width_px'] / 2
    for i in range(0, len(offsets), 8):
        block = offsets[i:i + 8]
        occupancy += np.sum(abs(render_fields(g, scale * block)[2]) < half, axis=0)
    return integrate(occupancy / len(offsets), g)


def review_layout(spec, pupil, index, control):
    g = grid(spec, 4)
    hard, alpha, regions, far_texture = audit_masks(g)
    center = refocus(g, np.zeros((1, 2)), 0, 0)
    scale0 = np.std(center[far_texture] @ TEXTURE_LUMA)
    by_r = {r: refocus(g, pupil, r, r) for r in RADII}
    same = refocus(g, pupil, 2.5, 2.5)
    near(float(control['pinhole_max']), 0)
    near(float(control['same_shift_single_max']), 0)
    independently = layerwise_audit(g, pupil, 2.5, 2.5)
    near(float(control['same_shift_independent_mae']), 100 * np.mean(abs(same - independently)), tol=.002)
    examples = dict(pinhole=center, alpha=alpha, hard=hard, **{f'mask_{k}': v for k, v in regions.items()})
    for focus, (front, back) in FOCUSES.items():
        actual = refocus(g, pupil, front, back)
        z, b = by_r[abs(front)], by_r[abs(back)]
        s = np.array(list(by_r.values()))
        winner = np.argmin(np.abs(s - actual).mean(axis=-1), axis=0)
        gy, gx = np.indices(winner.shape)
        fits = [np.where(hard[..., None], z, b), alpha[..., None] * z + (1-alpha[..., None]) * b,
                s[winner, gy, gx], layerwise_audit(g, pupil, front, back),
                refocus(g, pupil, front, back, 'nearest_visible'), actual]
        aperture_alpha = exact_masks(g, pupil, front)
        for method, image in zip((*METHODS, 'reference'), fits, strict=True):
            for name, mask in regions.items():
                score = index[focus, method, name]
                assert int(score['pixels']) == mask.sum()
                near(float(score['mae_pct']), 100 * np.mean(abs(image[mask] - actual[mask])), tol=.008)
                near(float(score['luma_std_ratio']), np.std(image[far_texture] @ TEXTURE_LUMA) / scale0, tol=.0015)
                near(float(score['true_alpha_change_pct']), 100 * np.mean(abs(aperture_alpha[mask] - alpha[mask])), tol=.007)
            if spec['case'] == SHOW:
                examples[f'{focus}_{method}'] = image
        if spec['case'] == SHOW:
            examples[f'{focus}_alpha'] = aperture_alpha
    return examples if spec['case'] == SHOW else None


def dense_disk():
    coords = np.arange(-20, 21) / 20.5
    u, v = np.meshgrid(coords, coords)
    inside = u*u + v*v <= 1
    return np.column_stack((u[inside], v[inside]))


def convergence(folder, verified, pupil):
    # Center a fixed 36 × 28 crop on two nearby rods. Check the dense and nominal integrals there.
    window = (43, 19, 79, 47)
    crop = np.s_[19:47, 43:79]
    nominal, dense = grid(verified, 4, window), grid(verified, 8, window)
    refined = dense_disk()
    with np.load(folder / 'main_example.npz', allow_pickle=False) as saved:
        mixed = saved['mask_mixed'][crop]
        band = saved['mask_edge_band'][crop]
        outputs = []
        for focus, (a, b) in FOCUSES.items():
            ordinary = saved[f'{focus}_reference'][crop]
            exact = refocus(dense, refined, a, b)
            approx = refocus(nominal, pupil, a, b)
            near(np.mean(abs(approx - ordinary)), 0, tol=3e-5)
            outputs.append(dict(focus=focus, pixels=int(band.sum()), edge_mae_pct=float(100*np.mean(abs(exact[band]-ordinary[band]))),
                                mixed_mae_pct=float(100*np.mean(abs(exact[mixed]-ordinary[mixed]))),
                                layer_vs_nominal_mixed_pct=float(100*np.mean(abs(saved[f'{focus}_layerwise'][crop][mixed]-ordinary[mixed]))),
                                layer_vs_refined_mixed_pct=float(100*np.mean(abs(saved[f'{focus}_layerwise'][crop][mixed]-exact[mixed])))))
    return outputs, len(refined)


def hidden_audit(folder, spec, offsets):
    g = grid(spec, 4)
    _, _, regions, _ = audit_masks(g)
    values = []
    all_rows = {(r['focus'], r['region']): r for r in rows(folder / 'hidden_pairs.csv') if r['case'] == spec['case']}
    for focus, (a, b) in {'pinhole': (0, 0), **FOCUSES}.items():
        pupil = offsets if focus != 'pinhole' else np.zeros((1, 2))
        left, right = [refocus(g, pupil, a, b, color) for color in ('green', 'violet')]
        if focus == 'pinhole':
            assert np.array_equal(left, right)
        for key, mask in regions.items():
            record = all_rows.pop((focus, key))
            delta = abs(left[mask] - right[mask])
            near(float(record['reference_mae_pct']), 100 * delta.mean(), tol=.001)
            near(float(record['any_method_lower_bound_pct']), 50 * delta.mean(), tol=.001)
            near(float(record['largest_channel_pct']), 100 * delta.max(), tol=.13)
            assert int(record['pixels']) == mask.sum()
        if spec['case'] == SHOW:
            with np.load(folder / 'hidden_example.npz', allow_pickle=False) as saved:
                for shade, image in (('green', left), ('violet', right)):
                    near(np.mean(abs(image - saved[f'{focus}_{shade}'])), 0, tol=.00005)
        values.append(focus)
    assert not all_rows
    return len(values) * len(regions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', default=1, type=int)
    args = parser.parse_args()
    folder = folder_for(args.attempt)
    check_run(folder)
    roster = doc(folder / 'roster.json')
    pupil = np.asarray(roster['lens'])
    assert pupil.shape == (128, 2) and np.linalg.norm(pupil, axis=1).max() < 1
    assert roster['hidden_cases'] == sorted(PICK) and roster['supersample'] == 4
    score_rows = rows(folder / 'scores.csv')
    controls = {r['case']: r for r in rows(folder / 'controls.csv')}
    def reproduce(spec):
        index = {(r['focus'], r['method'], r['region']): r for r in score_rows if r['case'] == spec['case']}
        assert len(index) == 54
        example = review_layout(spec, pupil, index, controls[spec['case']])
        if example:
            with np.load(folder / 'main_example.npz', allow_pickle=False) as saved:
                assert set(example) == set(saved.files)
                for key, image in example.items():
                    if image.dtype == bool:
                        np.testing.assert_array_equal(image, saved[key])
                    elif 'oracle_single_kernel' not in key:
                        near(np.mean(abs(image - saved[key])), 0, tol=.0002)
        print(f"Rebuilt {spec['case']}", flush=True)
        return hidden_audit(folder, spec, pupil) if spec['case'] in PICK else 0

    with ThreadPoolExecutor(2) as pool:
        checked_hidden = sum(pool.map(reproduce, roster['layouts']))
    for row in rows(folder / 'summary.csv'):
        record = [r for r in score_rows if all(r[k] == row[k] for k in ('focus', 'region', 'method'))]
        errors = [float(r['mae_pct']) for r in record]
        assert len(errors) == int(row['cases']) == 18
        for key, value in dict(mean_mae_pct=np.mean(errors), median_mae_pct=np.median(errors),
                               mean_luma_std_ratio=np.mean([float(r['luma_std_ratio']) for r in record]),
                               mean_true_alpha_change_pct=np.mean([float(r['true_alpha_change_pct']) for r in record])).items():
            near(float(row[key]), value)
    example, = [s for s in roster['layouts'] if s['case'] == SHOW]
    refinement, pupil_count = convergence(folder, example, pupil)
    original = ROOT/'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    old = doc(original / 'QA.json')
    assert old['status'] == 'passed' and old['sample_count'] == 654
    for name, field in (('FROZEN_PLAN.json','plan_sha256'), ('RESULTS.json','result_sha256')):
        assert dev_core.legacy.sha(original/name) == old[field]
    result = dict(status='passed', utc=dev_core.stamp(), run=folder.name, layouts=len(roster['layouts']),
                  independently_reproduced_scores=len(score_rows), hidden_rows=checked_hidden,
                  dense_aperture_points=pupil_count, dense_supersample=8, refinement_crop=refinement,
                  original_654_receipts_verified=True, receipts=fingerprints([folder/'run.json', Path(__file__).resolve()]))
    dev_core.dump(OUT/'DELIVERY_QA.json', result)
    print(f"Verified {len(score_rows)} method scores, {checked_hidden} paired scores and dense integration.")


if __name__ == '__main__':
    main()
