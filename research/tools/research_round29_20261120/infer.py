"""Reuse pinned predictions when the RGB is identical and infer the new views."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from records import FORMAL, PROJECT, R28, TOOLS, bound, digest, dump, load, running, stage_folder
from research_round28_20261120.predict import CHECKPOINT, MANIFEST, REPOSITORY, predict_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'capture'))
    parser.add_argument('--input-attempt', type=int, default=1)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    source = stage_folder(args.stage, args.input_attempt)
    cache, earlier = (R28/'render-depth-001', R28/'render-001') if args.stage == 'geometry' else (
        R28/'capture-depth-001', R28/'capture-001')
    model = [CHECKPOINT/p for p in ('config.json', 'model.safetensors')]
    pinned = load(FORMAL/'FROZEN_PLAN.json')['inputs']
    for path, key in zip(model, ('checkpoint_config', 'checkpoint'), strict=True):
        assert digest(path) == pinned[key]['sha256']
    git = ['git', '-C', str(REPOSITORY)]
    commit = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == load(MANIFEST)['repository_commit']
    assert not subprocess.check_output([*git, 'status', '--porcelain'], text=True).strip()
    files = [*bound(source), *bound(cache), *bound(earlier), *model, MANIFEST, FORMAL/'FROZEN_PLAN.json']
    sources = [Path(__file__), TOOLS/'research_round28_20261120/predict.py',
               REPOSITORY/'unidepth/models/unidepthv2/unidepthv2.py']
    target = stage_folder(f'{args.stage}-depth', args.attempt)
    with running(target, sources, files, dict(source=source.name, mode='automatic intrinsics', commit=commit)):
        os.environ['HF_HUB_OFFLINE'] = '1'
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        net = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        assert not hasattr(net, 'resolution_level')
        inferred, reused = 0, 0
        for path in sorted(source.glob('*.npz')):
            with np.load(path, allow_pickle=False) as arrays:
                rgb = arrays['rgb']
                cached = arrays['round28_views'] if args.stage == 'geometry' else (
                    np.arange(len(rgb)) if (cache/path.name).exists() else np.empty(0, dtype=int))
            count = len(cached)
            values = []
            if count:
                with (
                    np.load(earlier/path.name, allow_pickle=False) as original,
                    np.load(cache/path.name, allow_pickle=False) as predicted,
                ):
                    np.testing.assert_array_equal(rgb[:count], original['rgb'][cached])
                    values.extend(predicted['auto_z'][cached])
                reused += count
            for image in rgb[count:]:
                values.append(predict_one(net, image, None)[0])
                inferred += 1
            depth = np.stack(values)
            assert depth.shape == rgb.shape[:3] and np.isfinite(depth).all() and (depth > 0.).all()
            np.save(target/f'{path.stem}.npy', depth, allow_pickle=False)
            print(path.stem, len(rgb) - count, 'new', count, 'cached', flush=True)
        dump(target/'runtime.json', dict(inferred=inferred, reused=reused, torch=str(torch.__version__),
                                        gpu=torch.cuda.get_device_name()))


if __name__ == '__main__':
    main()
