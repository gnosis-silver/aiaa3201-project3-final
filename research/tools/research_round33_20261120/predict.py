"""Run the frozen model on integer translations of a fixed encoder-sized canvas."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import warnings

import cv2
import numpy as np

from phase_paths import CHECKPOINT, FORMAL, MANIFEST, REPOSITORY, bound_run, digest, dump, experiment, load, stage


PATCH = 14
PHASES = (-3, -1, 0, 3, 7)
CYCLES = (-14, 0, 14)
PADS = ('reflect', 'edge')
CANVASES = (378, 616), (532, 868)
AUTO_SCENES = frozenset(('rail-02', 'rail-07', 'rail-13', 'curule1', 'ladder1', 'skiboots1'))


def pad_image(rgb, dx, dy, fill, high=False):
    h, w = rgb.shape[:2]
    height, width = CANVASES[int(high)]
    if h > w:
        height, width = width, height
    resized = rgb
    if high:
        nh, nw = round(h*1.4), round(w*1.4)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rh, rw = resized.shape[:2]
    top = (height-rh)//2+dy
    left = (width-rw)//2+dx
    bottom, right = height-rh-top, width-rw-left
    assert min(top, left, bottom, right) >= 0
    pad = ((top, bottom), (left, right), (0, 0))
    return np.pad(resized, pad, mode=fill), (left, top, rw, rh)


def k_at(k, box, rgb):
    old_h, old_w = rgb.shape[:2]
    left, top, w, h = box
    sx, sy = w/old_w, h/old_h
    translated = k.copy()
    translated[0, 0] *= sx
    translated[1, 1] *= sy
    translated[0, 2] = sx*(k[0, 2]+.5)-.5+left
    translated[1, 2] = sy*(k[1, 2]+.5)-.5+top
    return translated


class Runner:
    def __init__(self, model, torch, model_module):
        self.model = model
        self.torch = torch
        self.get_paddings = model_module.get_paddings
        self.get_resize_factor = model_module.get_resize_factor
        self.seen = None
        self.measure = Counter()
        self.handle = model.pixel_encoder.register_forward_pre_hook(self.encoder_input)

    def encoder_input(self, _, args):
        self.seen = tuple(args[0].shape[-2:])

    def __call__(self, rgb, k, dx, dy, fill, mode, high=False):
        image, box = pad_image(rgb, dx, dy, fill, high)
        shape = image.shape[:2]
        pads, after = self.get_paddings(shape, self.model.shape_constraints['ratio_bounds'])
        bounds = self.model.shape_constraints
        resize, model_size = self.get_resize_factor(after, (bounds['pixels_min'], bounds['pixels_max']))
        assert pads == (0, 0, 0, 0) and resize == 1. and model_size == shape
        left, top, w, h = box
        if not high:
            np.testing.assert_array_equal(rgb, image[top:top+h, left:left+w])
        adjusted = k_at(k, box, rgb)
        torch = self.torch
        camera = None if mode == 'auto' else torch.tensor(adjusted, dtype=torch.float32)
        tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        self.seen = None
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            result = self.model.infer(tensor, camera=camera)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        assert self.seen == shape
        raw = result['depth'][0, 0].float().cpu().numpy()
        direct = raw[top:top+h, left:left+w].copy()
        assert direct.shape == (h, w) and np.isfinite(direct).all() and (direct > 0.).all()
        if high:
            direct = cv2.resize(direct, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        estimated = result['intrinsics'][0].float().cpu().numpy()
        self.measure[str(shape)] += 1
        return direct, seconds, adjusted, estimated


def predict_scene(runner, rgb, k, quads, auto):
    arrays = {}
    x0 = pad_image(rgb, 0, 0, 'reflect')[1][0]
    core = np.empty((len(quads), len(PADS), len(CYCLES), len(PHASES), *rgb.shape[:2]), np.float32)
    timing = np.empty(core.shape[:-2])
    k_readback = np.empty((*timing.shape, 3, 3))
    for idx, axis in enumerate(quads):
        for j, fill in enumerate(PADS):
            for a, cycle in enumerate(CYCLES):
                for b, phase in enumerate(PHASES):
                    shift = cycle+phase
                    dx, dy = (shift, 0) if axis == 'x' else (0, shift)
                    result, elapsed, supplied, estimated = runner(rgb, k, dx, dy, fill, 'given')
                    assert abs(supplied[0, 2] - (k[0, 2]+x0+dx)) < 1.e-10
                    core[idx, j, a, b], timing[idx, j, a, b] = result, elapsed
                    k_readback[idx, j, a, b] = estimated
    hi, elapsed, _, _ = runner(rgb, k, 0, 0, 'reflect', 'given', high=True)
    arrays.update(depth=core, timing=timing, k_readback=k_readback, high=hi, high_seconds=elapsed,
                  axes=np.asarray(quads))
    if auto:
        alternate = np.empty((len(quads), 2, len(PHASES), *rgb.shape[:2]), np.float32)
        for idx, axis in enumerate(quads):
            for a, cycle in enumerate((0, 14)):
                for b, phase in enumerate(PHASES):
                    shift = cycle+phase
                    dx, dy = (shift, 0) if axis == 'x' else (0, shift)
                    alternate[idx, a, b], *_ = runner(rgb, k, dx, dy, 'reflect', 'auto')
        arrays['auto'] = alternate
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frozen = stage('freeze', args.freeze_attempt)
    roster = load(frozen/'sites.json')
    model_files = [CHECKPOINT / file for file in ('config.json', 'model.safetensors')]
    pin = load(FORMAL/'FROZEN_PLAN.json')['inputs']
    for file, key in zip(model_files, ('checkpoint_config', 'checkpoint'), strict=True):
        assert digest(file) == pin[key]['sha256']
    command = ['git', '-C', str(REPOSITORY)]
    commit = subprocess.check_output([*command, 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == load(MANIFEST)['repository_commit']
    assert not subprocess.check_output([*command, 'status', '--porcelain'], text=True).strip()
    inputs = [*bound_run(frozen), *model_files, MANIFEST, FORMAL/'FROZEN_PLAN.json']
    model_source = REPOSITORY/'unidepth/models'
    sources = [Path(__file__), model_source/'unidepthv2/unidepthv2.py', model_source/'backbones/dinov2.py']
    target = stage('inference', args.attempt)
    config = dict(freeze=frozen.name, commit=commit, phases=PHASES, cycles=CYCLES, fill=PADS,
                  standard_shape=CANVASES[0], high_shape=CANVASES[1], auto_subset=sorted(AUTO_SCENES))
    with experiment(target, sources, inputs, config):
        os.environ['HF_HUB_OFFLINE'] = '1'
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2
        from unidepth.models.unidepthv2 import unidepthv2

        warnings.filterwarnings('ignore', message='!! self.resolution_level not set, using default bounds !!')
        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        assert not hasattr(model, 'resolution_level')
        stride = tuple(model.pixel_encoder.patch_embed.proj.stride)
        assert stride == (PATCH, PATCH)
        runner = Runner(model, torch, unidepthv2)
        active = [row for row in roster if row['sites']]
        with np.load(frozen/f'{active[0]["scene"]}.npz', allow_pickle=False) as source:
            base, intr = source['rgb'], source['k']
        for high in (False, True):
            runner(base, intr, 0, 0, 'reflect', 'given', high)
        confirmation, *_ = runner(base, intr, 0, 0, 'reflect', 'given')
        duplicate, *_ = runner(base, intr, 0, 0, 'reflect', 'given')
        drift = float(np.abs(confirmation-duplicate).max())
        assert drift <= 1.e-5
        for row in active:
            name = row['scene']
            with np.load(frozen/f'{name}.npz', allow_pickle=False) as data:
                rgb, k = data['rgb'], data['k']
            results = predict_scene(runner, rgb, k, ('x', 'y'), name in AUTO_SCENES)
            np.testing.assert_array_equal(results['depth'][0, :, 1, 2], results['depth'][1, :, 1, 2])
            np.savez_compressed(target/f'{name}.npz', **results)
            print(name, len(row['sites']), 'sites', sum(runner.measure.values()), 'inferences so far', flush=True)
        dump(target/'runtime.json', dict(torch=str(torch.__version__), cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0), observed_canvas_counts=dict(runner.measure), stride=list(stride),
             repeated_depth_max_m=drift, logical_replays=sum(runner.measure.values())-4))


if __name__ == '__main__':
    main()
