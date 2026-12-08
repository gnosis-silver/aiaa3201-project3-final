"""Replay pinned DAv2 and VDA on the exact synthetic RGB arrays."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from scene import FAR, FRAMES, HOLD, MODES, array_hash

ROOT = Path(__file__).resolve().parents[2]
VDA_REPO = ROOT / 'sources/repositories/video-depth-anything'
DA_REPO = ROOT / 'sources/repositories/depth-anything-v2-pilot'
VDA_WEIGHTS = ROOT / 'sources/checkpoints/vda-small/video_depth_anything_vits.pth'
DA_WEIGHTS = ROOT / 'sources/checkpoints/depth-anything-v2-small-pilot/depth_anything_v2_vits.pth'
VDA_MANIFEST = ROOT / 'outputs/part2/manifests/part2b_run_manifest.json'
DA_MANIFEST = ROOT / 'outputs/part3/pilots-20261110/dav2-assets.json'
INPUT_SIZE = 280
OWNERS = ('DAv2', 'VDA')


def model_receipts(fingerprints):
    models = {}
    resources = [VDA_MANIFEST, DA_MANIFEST, VDA_WEIGHTS, DA_WEIGHTS]
    hashes = fingerprints(resources)
    for name, repo, weights, manifest, commit_field in (
        ('DAv2', DA_REPO, DA_WEIGHTS, DA_MANIFEST, 'code_ref'),
        ('VDA', VDA_REPO, VDA_WEIGHTS, VDA_MANIFEST, 'repository_commit'),
    ):
        prefix = ['git', '-C', str(repo)]
        commit = subprocess.check_output([*prefix, 'rev-parse', 'HEAD'], text=True).strip()
        worktree = subprocess.check_output([*prefix, 'status', '--porcelain', '--untracked-files=all'], text=True)
        assert all(line.startswith('?? ') and '/__pycache__/' in line and line.endswith('.pyc')
                   for line in worktree.splitlines()), worktree
        recorded = json.loads(manifest.read_text(encoding='utf-8-sig'))
        weight_key = weights.relative_to(ROOT).as_posix()
        assert commit == recorded[commit_field] and hashes[weight_key] == recorded['checkpoint_sha256']
        models[name] = dict(repository=repo.relative_to(ROOT).as_posix(), commit=commit, weights=weight_key,
                            sha256=hashes[weight_key])
    return models, hashes


def original_models():
    import torch
    from torchvision.transforms import Compose

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the fixed-checkpoint replay')
    torch.set_num_threads(2)
    sys.path[:0] = [str(VDA_REPO), str(DA_REPO)]
    from depth_anything_v2.dpt import DepthAnythingV2
    from video_depth_anything.video_depth import INFER_LEN, VideoDepthAnything
    from video_depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

    assert INFER_LEN == FRAMES
    config = dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    da = DepthAnythingV2(**config)
    vda = VideoDepthAnything(**config, metric=False)
    for model, weights in ((da, DA_WEIGHTS), (vda, VDA_WEIGHTS)):
        model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'), strict=True)
        model.cuda().eval()
    preprocess = Compose([
        Resize(width=INPUT_SIZE, height=INPUT_SIZE, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]),
        PrepareForNet(),
    ])
    return da, vda, preprocess


def run_models(rgb, da, vda, preprocess, image_cache, independent=False):
    import torch
    from torch.nn.functional import interpolate

    start = perf_counter()
    maps = []
    for frame in rgb:
        key = array_hash(frame)
        if independent or key not in image_cache:
            bgr = np.ascontiguousarray(frame[..., ::-1])
            result = da.infer_image(bgr, input_size=INPUT_SIZE)
            if not independent:
                image_cache[key] = result
        else:
            result = image_cache[key]
        maps.append(result)
    da_out = np.stack(maps)
    da_seconds = perf_counter() - start
    window = np.stack([preprocess({'image': frame.astype(np.float32) / 255.})['image'] for frame in rgb])
    tensor = torch.from_numpy(window).unsqueeze(0).cuda()
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        result = vda.forward(tensor)
    assert result.shape[:2] == (1, FRAMES)
    vda_out = interpolate(result[0, :, None].float(), size=rgb.shape[1:3], mode='bilinear', align_corners=True)
    vda_out = vda_out[:, 0].cpu().numpy()
    vda_seconds = perf_counter() - start
    outputs = dict(DAv2=da_out, VDA=vda_out)
    assert all(value.shape == rgb.shape[:-1] and value.dtype == np.float32 and np.isfinite(value).all()
               for value in outputs.values())
    times = dict(DAv2=da_seconds, VDA=vda_seconds)
    return outputs, dict(model_window_shape=list(tensor.shape), seconds=times)


def surfaces(values, masks):
    return np.array([np.median(depth[mask]) for depth, mask in zip(values, masks, strict=True)])


def positive_log_ratio(first, last):
    if min(first, last) <= 0:
        return None
    return float(np.log(last / first))


def score_clip(case, mode, regions, travel, predictions):
    far = FAR - travel
    near = FAR - case['gap_m'] - travel
    reference = 1 / near - 1 / far
    rows, endpoints = [], []
    for owner, values in predictions.items():
        q_far = surfaces(values, regions == 1)
        q_near = surfaces(values, regions == 2)
        contrasts = q_near - q_far
        initial, last = float(np.median(contrasts[:HOLD])), float(np.median(contrasts[-HOLD:]))
        score = positive_log_ratio(initial, last)
        key = dict(case=case['case'], appearance=case['appearance'], gap_m=case['gap_m'], mode=mode, model=owner)
        endpoints.append(dict(**key, first_contrast=initial, last_contrast=last, contrast_log_ratio=score,
                              contrast_percent_change=100 * (np.exp(score) - 1) if score is not None else None,
                              order_correct_frames=int(np.sum(contrasts > 0)),
                              true_log_ratio=positive_log_ratio(reference[0], reference[-1])))
        rows.extend(dict(**key, frame=i, near_output=q_near[i], far_output=q_far[i], contrast=contrasts[i],
                         near_z_m=near[i], far_z_m=far[i], true_contrast_per_m=reference[i])
                    for i in range(FRAMES))
    return rows, endpoints


def summary(endpoints):
    groups = defaultdict(list)
    for row in endpoints:
        groups[(row['model'], row['gap_m'])].append(row)
    results = []
    for (model, gap), rows in sorted(groups.items()):
        by_key = {(r['case'], r['mode']): r for r in rows}
        pairs = [(by_key[case, 'zoom'], by_key[case, 'push']) for case in sorted({r['case'] for r in rows})]
        z_valid = [z for z, _ in pairs if z['contrast_log_ratio'] is not None]
        p_valid = [p for _, p in pairs if p['contrast_log_ratio'] is not None]
        scored = [(z, p) for z, p in pairs if z['contrast_log_ratio'] is not None and p['contrast_log_ratio'] is not None]
        results.append(dict(model=model, gap_m=gap, pairs=len(pairs), scoreable_pairs=len(scored),
                            zoom_scoreable=len(z_valid), push_scoreable=len(p_valid),
                            push_higher=sum(p['contrast_log_ratio'] > z['contrast_log_ratio'] for z, p in scored),
                            median_zoom_change_pct=np.median([r['contrast_percent_change'] for r in z_valid]) if z_valid else None,
                            median_push_change_pct=np.median([r['contrast_percent_change'] for r in p_valid]) if p_valid else None,
                            median_push_minus_zoom_log=np.median([p['contrast_log_ratio'] - z['contrast_log_ratio']
                                                               for z, p in scored]) if scored else None,
                            zoom_stable_10pct=sum(abs(r['contrast_percent_change']) <= 10 for r in z_valid),
                            push_grows_over_10pct=sum(r['contrast_percent_change'] > 10 for r in p_valid),
                            push_true_change_pct=100 * (np.exp(pairs[0][1]['true_log_ratio']) - 1)))
    return results


def replay(folder, frozen, write_csv):
    import torch

    output = folder / 'predictions'
    output.mkdir()
    da, vda, preprocess = original_models()
    torch.cuda.reset_peak_memory_stats()
    identities, trajectories, endpoints, calls = [], [], [], []
    with torch.inference_mode():
        for case in json.loads((frozen / 'clips.json').read_text(encoding='utf-8')):
            if not case['replay']:
                continue
            maps = {}
            cache = {}
            single = case['gap_m'] is None
            for mode in MODES:
                meta = case['files'][mode]
                with np.load(frozen / 'clips' / meta['path'], allow_pickle=False) as source:
                    rgb, regions, travel = source['rgb'], source['regions'], source['travel_m']
                assert array_hash(rgb) == meta['rgb_sha256']
                values, call = run_models(rgb, da, vda, preprocess, cache, independent=single)
                calls.append(dict(case=case['case'], mode=mode, **call))
                np.savez_compressed(output / meta['path'], **values)
                maps[mode] = values
                if not single:
                    frame_rows, clip_rows = score_clip(case, mode, regions, travel, values)
                    trajectories.extend(frame_rows)
                    endpoints.extend(clip_rows)
            for owner in OWNERS:
                zoom, push = [maps[mode][owner] for mode in MODES]
                dif = np.abs(zoom[:HOLD] - push[:HOLD])
                maximum = float(np.max(np.abs(zoom - push)))
                if owner == 'DAv2':
                    assert dif.max() == 0
                identities.append(dict(case=case['case'], model=owner, identical_prefix=bool(dif.max() == 0),
                                       prefix_max_abs=float(dif.max()), full_max_abs=maximum,
                                       zoom_output_sha256=array_hash(zoom), push_output_sha256=array_hash(push)))
            print(f"{case['case']}: both models, 2 x {FRAMES} frames", flush=True)
    write_csv(folder / 'model_frames.csv', trajectories)
    write_csv(folder / 'model_endpoints.csv', endpoints)
    write_csv(folder / 'output_identities.csv', identities)
    result = summary(endpoints)
    write_csv(folder / 'model_summary.csv', result)
    return dict(pairs=len(identities) // len(OWNERS), calls=calls, model_frames=len(trajectories),
                model_input_short_edge=INPUT_SIZE, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), max_allocated_bytes=torch.cuda.max_memory_allocated(),
                model_summary=result, identical_rgb_control=[r for r in identities if r['case'] == 'single'])
