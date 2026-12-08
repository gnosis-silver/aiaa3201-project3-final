"""Run the pinned UniDepthV2 checkpoint with automatic or supplied intrinsics."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from records import FORMAL, PROJECT, digest, load, running, stage_folder, bound, dump

CHECKPOINT = PROJECT / 'sources/checkpoints/unidepth-v2-vits14'
REPOSITORY = PROJECT / 'sources/repositories/unidepth'
MANIFEST = PROJECT / 'outputs/part2/manifests/part2a_run_manifest.json'
MODES = ('auto', 'given')


def predict_one(model, rgb, matrix):
    import torch

    image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
    camera = None if matrix is None else torch.tensor(matrix, dtype=torch.float32)
    result = model.infer(image, camera=camera)
    depth = result['depth'][0, 0].float().cpu().numpy()
    points = result['points'][0].float().cpu().numpy()
    assert np.array_equal(points[2], depth)
    assert np.isfinite(points).all() and (depth > 0.).all()
    estimated = result['intrinsics'][0].float().cpu().numpy()
    assert estimated.shape == (3, 3) and np.isfinite(estimated).all()
    return depth, np.linalg.norm(points, axis=0), estimated


def estimate(model, rgb, calibration, repeat):
    results = {}
    for mode in MODES:
        matrices = [None] * len(rgb) if mode == 'auto' else calibration
        outputs = [predict_one(model, image, k) for image, k in zip(rgb, matrices, strict=True)]
        for field, arrays in zip(('z', 'radius', 'k'), zip(*outputs, strict=True), strict=True):
            results[f'{mode}_{field}'] = np.stack(arrays)
        if repeat:
            results[f'{mode}_repeat'] = predict_one(model, rgb[0], matrices[0])[0]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--input-attempt', type=int, default=1)
    parser.add_argument('--input', choices=('render', 'capture', 'virtual'), required=True)
    args = parser.parse_args()
    source = stage_folder(args.input, args.input_attempt)
    target = stage_folder(f'{args.input}-depth', args.attempt)
    pinned = load(FORMAL / 'FROZEN_PLAN.json')['inputs']
    paths = [CHECKPOINT / name for name in ('config.json', 'model.safetensors')]
    for path, key in zip(paths, ('checkpoint_config', 'checkpoint'), strict=True):
        assert digest(path) == pinned[key]['sha256']
    git = ['git', '-C', str(REPOSITORY)]
    commit = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == load(MANIFEST)['repository_commit']
    assert not subprocess.check_output([*git, 'status', '--porcelain'], text=True).strip()
    inputs = [*bound(source), MANIFEST, FORMAL / 'FROZEN_PLAN.json', *paths]
    source_paths = [Path(__file__), REPOSITORY / 'unidepth/models/unidepthv2/unidepthv2.py']
    with running(target, source_paths, inputs, dict(source=source.name, commit=commit, modes=MODES)):
        os.environ['HF_HUB_OFFLINE'] = '1'
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        assert not hasattr(model, 'resolution_level')
        runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
        runtime['model_inputs'] = 0
        for path in sorted(source.glob('*.npz')):
            with np.load(path, allow_pickle=False) as arrays:
                result = estimate(model, arrays['rgb'], arrays['intrinsics'], repeat=args.input == 'render')
            np.savez_compressed(target / path.name, **result)
            count = result['auto_z'].shape[0]
            runtime['model_inputs'] += len(MODES) * (count + (args.input == 'render'))
            print(path.stem, count, flush=True)
        dump(target / 'runtime.json', runtime)


if __name__ == '__main__':
    main()
