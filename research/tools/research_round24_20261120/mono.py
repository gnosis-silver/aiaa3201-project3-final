"""Check how much of the real side-view gain survives monocular coverage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from assets import DATA, PROJECT, sha, write_json
from infer import CHECKPOINT, FIXED_RUN, REPOSITORY
from light_field import (BOARD, CENTER, CROP, LEAVES, SIDE, apply_affine, fuse_view, gain_match, layer_images,
                         linear, masked_mean, plant_mask, radiometry, rect, translate, unpack)
from research_round22_20261120.estimate import Layers, estimate
from research_round22_20261120.run import save_csv

OUT = PROJECT / 'outputs/part3/round24-20261120'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--light-attempt', default=1, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = OUT / f'mono-{args.attempt:03}'
    folder.mkdir(parents=True, exist_ok=False)
    source = OUT / f'light-field-{args.light_attempt:03}'
    run_file = source / 'run.json'
    previous = json.loads(run_file.read_text(encoding='utf-8'))
    assert previous['status'] == 'completed'
    for kind in ('input_sha256', 'output_sha256'):
        for path, digest in previous[kind].items():
            assert sha(PROJECT / path) == digest
    config = json.loads((source/'geometry.json').read_text())
    p, q = (DATA/'stanford'/f'{n}.zip' for n in ('cds', 'cds_without_plant'))
    model_source = json.loads(FIXED_RUN.read_text(encoding='utf-8'))
    model_commit = subprocess.check_output(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], text=True).strip()
    assert model_commit == model_source['model_commit']
    inputs = [run_file, Path(__file__), Path(__file__).with_name('MONO_PROTOCOL.md'),
              CHECKPOINT/'config.json', CHECKPOINT/'model.safetensors', p, q]
    record = dict(status='frozen', model_commit=model_commit,
                  input_sha256={x.relative_to(PROJECT).as_posix(): sha(x) for x in inputs})
    for path in (CHECKPOINT/'config.json', CHECKPOINT/'model.safetensors'):
        key = path.relative_to(PROJECT).as_posix()
        assert record['input_sha256'][key] == model_source['input_sha256'][key]
    write_json(folder/'run.json', record)

    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    sys.path.insert(0, str(REPOSITORY))
    from unidepth.models import UniDepthV2
    model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
    plant, poses = unpack(p)
    clear, _ = unpack(q)
    raw = linear(plant[CENTER])
    board_shifts = {r['id']: np.asarray(r['board_shift_px']) for r in config['calibration']}
    remove_shifts = {r['id']: np.asarray(r['removal_shift_px']) for r in config['calibration']}
    front = {i: board_shifts[i] + config['near_relative_slope']*poses[i] for i in board_shifts}
    ids = (CENTER, *SIDE)
    frames, missing, masks = {}, {}, {}
    for i in ids:
        left, right = linear(plant[i]), linear(clear[i])
        frames[i], _ = radiometry(left, raw, board_shifts[i])
        paired, _ = radiometry(right, left, remove_shifts[i])
        missing[i] = apply_affine(translate(paired, remove_shifts[i]), gain_match(translate(left, board_shifts[i]), raw))
        masks[i] = plant_mask(frames[i], missing[i])
    with np.load(source/'cds.npz', allow_pickle=False) as original:
        samples = {k: original[k] for k in original.files if (k.startswith('mask_') or k.startswith('true_')
                                                            or k.startswith('plants__') or k.startswith('flat_control__'))}
        np.testing.assert_array_equal(frames[CENTER][rect(CROP)], original['input'])
    regions = {key[5:]: val for key, val in samples.items() if key.startswith('mask_')}

    rows, hidden_rows, summaries = [], [], []
    preview = dict(masks=masks[CENTER][rect(CROP)], clean_color=missing[CENTER][rect(CROP)])
    for tag, code, views in (('plants', plant[CENTER], frames), ('flat_control', clear[CENTER], missing)):
        with torch.inference_mode():
            result = model.infer(torch.from_numpy(code).permute(2, 0, 1))
            depth = result['depth'][0, 0].float().cpu().numpy()
        assert np.isfinite(depth).all() and (depth > 0).all()
        z_near, z_far = np.percentile(depth[rect(LEAVES)], 25), np.median(depth[rect(BOARD)])
        fallback = z_near >= .95*z_far
        if fallback:
            z_near, z_far = np.percentile(depth, (10, 90))
        layers = estimate(views[CENTER], depth, np.zeros(depth.shape, np.int8), z_near, z_far)
        crop = rect(CROP)
        selected = layers.coverage[crop]
        summaries.append(dict(case=tag, near_m=float(z_near), far_m=float(z_far), fallback_to_percentiles=bool(fallback),
                              alpha_plant_mean=masked_mean(selected, regions['valid'] & samples['true_plant']),
                              alpha_control_mean=masked_mean(selected, regions['near_background'])))
        preview[f'{tag}__depth'], preview[f'{tag}__alpha'] = depth[crop], selected
        cropped = Layers(selected, layers.front[crop], layers.back[crop])
        backs = {('center_layers', CENTER): cropped.back}
        for i in SIDE:
            merged, weight = fuse_view(views[i], layers.coverage, board_shifts[i], front[i], layers)
            backs['side', i] = merged[crop]
            if tag == 'plants':
                source_mask = translate(masks[CENTER].astype(np.float32), -board_shifts[i]) > .5
                fill = translate(layers.back, -board_shifts[i])
                withheld = np.where((source_mask & ~masks[i])[..., None], fill, views[i])
                pooled, _ = fuse_view(withheld, layers.coverage, board_shifts[i], front[i], layers)
                backs['withheld', i] = pooled[crop]
                test = regions['valid'] & samples['true_plant']
                distance = distance_transform_edt(~masks[i]).astype(np.float32)
                test &= translate(distance, board_shifts[i])[crop] > 2
                reference = missing[CENTER][crop]
                hidden_rows.append(dict(side_id=i, pixels=int(test.sum()),
                                        center_error=100*masked_mean(np.abs(cropped.back-reference).mean(axis=2), test),
                                        side_error=100*masked_mean(np.abs(merged[crop]-reference).mean(axis=2), test),
                                        active_fraction=masked_mean(weight[crop]>.10, test)))
        for focus in ('foreground', 'background'):
            outputs = layer_images(cropped, backs, config['pupil'], front, board_shifts, focus)
            for ref in ('reference', 'split_a', 'split_b'):
                golden = samples[f'{tag}__{focus}__{ref}']
                base = np.abs(golden - outputs['center_layers', CENTER]).mean(axis=2)
                for (method, side), rgb in outputs.items():
                    err = np.abs(golden-rgb).mean(axis=2)
                    for reg, mask in regions.items():
                        rows.append(dict(case=tag, focus=focus, reference=ref, region=reg, method=method, side_id=side, pixels=int(mask.sum()),
                                         mae_pct=100*masked_mean(err, mask), gain_pct=100*masked_mean(base-err, mask),
                                         new_large_error=masked_mean((err-base) >= .01, mask)))
                    if ref == 'reference' and side in (50, 52, 54):
                        preview[f'{tag}__{focus}__{method}__{side}'] = rgb
    save_csv(folder/'scores.csv', rows)
    save_csv(folder/'visibility.csv', hidden_rows)
    write_json(folder/'depth_diagnostics.json', summaries)
    np.savez_compressed(folder/'cds-mono.npz', **preview)
    record.update(status='completed', output_sha256={t.relative_to(PROJECT).as_posix(): sha(t) for t in folder.iterdir()
                                                    if t.name != 'run.json'})
    write_json(folder/'run.json', record)


if __name__ == '__main__':
    main()
