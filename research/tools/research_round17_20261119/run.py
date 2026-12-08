"""Run the frozen binocular length experiment in numbered stages."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np

from correspondences import (ROOT, SCENES, TOOLS, dev_core, document, fingerprints,
                             freeze, geometry_inputs, read_rgb, scene_files)

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs/part3/round17-20261119'
REPOSITORY = ROOT / 'sources/repositories/unidepth'
CHECKPOINT = ROOT / 'sources/checkpoints/unidepth-v2-vits14'
MODEL_MANIFEST = ROOT / 'outputs/part2/manifests/part2a_run_manifest.json'
FORMAL = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
SHARED_CODE = [TOOLS / path for path in (
    'research_round11_20261119/assets.py', 'research_round11_20261119/stereo.py',
    'research_round10_20261119/geometry.py', 'research_round10_20261119/nyu.py',
    'research_20261118/protocol.py', 'part3_development/dev_core.py',
    'part3_continuation/calibration_models.py', 'part3/common.py', 'part2/evaluate_nyu.py',
)]


def run_path(stage, attempt):
    if attempt < 1:
        raise ValueError('Attempt must be positive')
    return OUTPUT / f'{stage}-{attempt:03}'


def checked_run(folder):
    receipt = folder / 'run.json'
    record = document(receipt)
    if record['status'] != 'completed':
        raise ValueError(f'Incomplete run {folder}')
    expected = record['output_sha256']
    if expected != fingerprints(ROOT / path for path in expected):
        raise ValueError(f'Output has changed under {folder}')
    protocol = HERE / 'PROTOCOL.md'
    if record['source_sha256'][protocol.relative_to(ROOT).as_posix()] != dev_core.legacy.sha(protocol):
        raise ValueError(f'Protocol has changed since {folder}')
    return {**expected, **fingerprints([receipt])}


def model_inputs():
    manifest = document(MODEL_MANIFEST)
    formal = document(FORMAL / 'FROZEN_PLAN.json')
    prefix = ['git', '-C', str(REPOSITORY)]
    commit = subprocess.check_output([*prefix, 'rev-parse', 'HEAD'], text=True).strip()
    changes = subprocess.check_output([*prefix, 'status', '--porcelain'], text=True).strip()
    assert commit == manifest['repository_commit'] and not changes
    files = [CHECKPOINT / 'config.json', CHECKPOINT / 'model.safetensors']
    for file, key in zip(files, ('checkpoint_config', 'checkpoint'), strict=True):
        assert dev_core.legacy.sha(file) == formal['inputs'][key]['sha256']
    return commit, fingerprints([MODEL_MANIFEST, FORMAL / 'FROZEN_PLAN.json', *files])


def infer(folder, frozen):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for official UniDepthV2 inference')
    sys.path.insert(0, str(REPOSITORY))
    from unidepth.models import UniDepthV2
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

    model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
    assert not hasattr(model, 'resolution_level')
    constraints = model.shape_constraints
    predicted = folder / 'depth'
    predicted.mkdir()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    frozen_scenes = {r['scene']: r for r in document(frozen / 'result.json')['scenes']}
    for scene in SCENES:
        for view in (0, 1):
            path = scene_files(scene)[f'im{view}.png']
            rgb = read_rgb(path)
            shape = rgb.shape[:2]
            scene_meta = frozen_scenes[scene]
            assert shape == (scene_meta['height'], scene_meta['width'])
            tensor = torch.from_numpy(rgb).permute(2, 0, 1)
            padding, padded_shape = get_paddings(shape, constraints['ratio_bounds'])
            _, internal_shape = get_resize_factor(padded_shape, [constraints['pixels_min'], constraints['pixels_max']])
            torch.cuda.synchronize()
            started = perf_counter()
            with torch.inference_mode():
                output = model.infer(tensor)
                depth = output['depth'][0, 0].float().cpu().numpy()
                assert torch.equal(output['depth'], output['points'][:, -1:])
            torch.cuda.synchronize()
            assert depth.shape == shape and np.isfinite(depth).all() and (depth > 0).all()
            np.save(predicted / f'{scene}-{view}.npy', depth, allow_pickle=False)
            rows.append(dict(scene=scene, view=view, rgb_path=path.relative_to(ROOT).as_posix(),
                             rgb_shape=list(rgb.shape), depth_shape=list(depth.shape), dtype=str(depth.dtype),
                             pad_left_right_top_bottom=list(padding), model_input_shape=list(internal_shape),
                             min_m=float(depth.min()), max_m=float(depth.max()), seconds=perf_counter() - started))
            print(f'{scene}/{view} {depth.shape}, {depth.min():.3f}–{depth.max():.3f} m', flush=True)
            del output, depth
    return dict(views=rows, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), model_api='infer(rgb), axial depth, default resolution',
                camera_input=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'infer', 'score'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    parser.add_argument('--infer-attempt', type=int, default=1)
    args = parser.parse_args()
    folder = run_path(args.stage, args.attempt)
    folder.mkdir(parents=True)
    receipt = folder / 'run.json'
    start = perf_counter()
    record = dict(status='running', stage=args.stage, started_utc=dev_core.stamp(), command=sys.argv,
                  python=sys.executable, numpy=np.__version__, opencv=cv2.__version__)
    dev_core.dump(receipt, record)
    try:
        source = [HERE / name for name in ('PROTOCOL.md', 'correspondences.py', 'run.py')] + SHARED_CODE
        if args.stage == 'score':
            source.append(HERE / 'measure.py')
        record['source_sha256'] = fingerprints(source)
        for path in source:
            backup = folder / 'source_snapshot' / path.relative_to(ROOT)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, backup)
        actual = geometry_inputs()
        frozen = run_path('freeze', args.freeze_attempt)
        if args.stage != 'freeze':
            actual.update(checked_run(frozen))
        if args.stage == 'infer':
            commit, model_hashes = model_inputs()
            record['model_commit'] = commit
            actual.update(model_hashes)
        if args.stage == 'score':
            inferred = run_path('infer', args.infer_attempt)
            actual.update(checked_run(inferred))
            freeze_key = (frozen / 'run.json').relative_to(ROOT).as_posix()
            assert document(inferred / 'run.json')['input_sha256'][freeze_key] == actual[freeze_key]
        record['input_sha256'] = actual
        dev_core.dump(receipt, record)
        if args.stage == 'freeze':
            result = freeze(folder)
        elif args.stage == 'infer':
            result = infer(folder, frozen)
        else:
            from measure import score
            result = score(folder, frozen, inferred)
        dev_core.dump(folder / 'result.json', result)
        files = [path for path in folder.iterdir() if path.is_file() and path != receipt]
        files.extend(sorted((folder / 'depth').glob('*.npy')))
        record.update(status='completed', output_sha256=fingerprints(files))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter() - start)
        dev_core.dump(receipt, record)
        print(f'{folder.name}: {record["status"]} in {record["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
