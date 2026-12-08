"""Cache frozen UniDepthV2 predictions for the sharp EBB photos only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from assets import DATA, PROJECT, sha, write_json

OUT = PROJECT / 'outputs/part3/round24-20261120'
REPOSITORY = PROJECT / 'sources/repositories/unidepth'
CHECKPOINT = PROJECT / 'sources/checkpoints/unidepth-v2-vits14'
FIXED_RUN = PROJECT / 'outputs/part3/round17-20261119/infer-001/run.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    dest = OUT / f'depth-{args.attempt:03}'
    dest.mkdir(parents=True, exist_ok=False)
    import json
    baseline = json.loads(FIXED_RUN.read_text(encoding='utf-8'))
    commit = subprocess.check_output(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], text=True).strip()
    assert not subprocess.check_output(['git', '-C', str(REPOSITORY), 'status', '--porcelain'], text=True).strip()
    assert commit == baseline['model_commit']
    entries = [CHECKPOINT / n for n in ('config.json', 'model.safetensors')]
    metadata = {p.relative_to(PROJECT).as_posix(): sha(p) for p in entries}
    assert all(baseline['input_sha256'][p] == digest for p, digest in metadata.items())
    receipt = dict(status='running', commit=commit, checkpoint=metadata, output_height=384,
                   code_sha256=sha(Path(__file__)), protocol_sha256=sha(Path(__file__).with_name('EBB_PROTOCOL.md')),
                   source_sha256=sha(DATA / 'ebb_subset.json'))
    write_json(dest / 'run.json', receipt)
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    sys.path.insert(0, str(REPOSITORY))
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
    sources = sorted((DATA / 'ebb/validation/original').glob('*.jpg'), key=lambda p: int(p.stem))
    assert len(sources) == 50
    outputs = []
    for path in sources:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > 1650:
            scale = 1650/max(h, w)
            rgb = cv2.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            result = model.infer(torch.from_numpy(rgb).permute(2, 0, 1))
            depth = result['depth'][0, 0].float().cpu().numpy()
        shape = (round(w*384/h), 384)
        depth = cv2.resize(depth, shape, interpolation=cv2.INTER_AREA)
        assert np.isfinite(depth).all() and (depth > 0).all()
        output = dest / f'{path.stem}.npy'
        np.save(output, depth, allow_pickle=False)
        outputs.append(dict(id=path.stem, image_sha256=sha(path), prediction_sha256=sha(output), shape=depth.shape))
        print(f'EBB {path.stem}: {depth.shape}', flush=True)
    receipt.update(status='completed', samples=outputs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    write_json(dest / 'run.json', receipt)


if __name__ == '__main__':
    main()
