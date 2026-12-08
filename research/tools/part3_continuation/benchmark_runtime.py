"""Measure fixed runtime modules using already exported development fixtures.

No dataset/GT access or parameter choice. Times exclude file decoding and
foundation networks, with explicit exceptions for optical-flow computation.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'

import argparse
import ctypes
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from core import OUT, ROOT, start, finish, fail, dump, sha
from calibration_models import apply
from application_render import render, choose_point
from joint_pipeline import compose
from stereo_runtime import complete_risk
from structure_refine import inference
from video_runtime import fuse, RECOMMENDED
from video_innovation_runtime import fuse_innovation
from video_continue import flow_pair, SOURCE


def memory_peak():
    if os.name != 'nt':
        return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in [
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    handle = get_process()
    if not get_memory(handle, ctypes.byref(value), value.cb):
        return None
    return int(value.PeakWorkingSetSize)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--calibration-model', type=Path, required=True)
    ap.add_argument('--name', default='runtime-benchmark-001')
    ap.add_argument('--repetitions', type=int, default=5)
    args = ap.parse_args()
    args.calibration_model = args.calibration_model.resolve()
    if args.repetitions < 3:
        raise ValueError('At least three measured repetitions required')
    cv2.setNumThreads(2)
    folder, meta = start(args.name, 'root', dict(
        calibration_model=str(args.calibration_model),
        calibration_model_sha256=sha(args.calibration_model),
        warmups=1, repetitions=args.repetitions, numerical_threads=2,
        input_scope='exported development fixtures and two specified video frames',
        no_GT_decoding=True, no_model_selection=True))
    try:
        inputs = []
        def load(path):
            path = Path(path)
            inputs.append(path)
            if path.suffix == '.npy':
                return np.load(path, allow_pickle=False)
            if path.suffix == '.json':
                return json.loads(path.read_text(encoding='utf-8'))
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError('Unreadable exported RGB fixture')
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fixture = OUT/'root-validation-002/inputs'
        image, depth, guide = [load(fixture/name) for name in ['image.png', 'depth.npy', 'relative.npy']]
        cal = load(args.calibration_model)
        cal = cal.get('model', cal)
        app = load(OUT/'models/application_continued_002.json')['config']
        structure = load(OUT/'models/structure_recommended.json')['config']
        st = OUT/'root-cli-001/inputs'
        simage, disparity, relative, trusted, stereo_cal = [load(st/name) for name in
            ['image.png', 'disparity.npy', 'relative.npy', 'trusted.npy', 'calibration.json']]
        stereo_config = load(OUT/'models/stereo_risk_recommended.json')['config']
        point = choose_point(depth)
        focus = float(depth[point[1], point[0]])
        innovation_config = load(OUT/'models/temporal_innovation.json')['config']
        jobs = dict(
            calibration=dict(shape=list(depth.shape), input='RGB + existing metric prediction',
                excluded='UniDepth inference', call=lambda: apply(depth, cal, image)),
            application=dict(shape=list(depth.shape), input='RGB + existing metric prediction + click',
                excluded='UniDepth inference; automatic point search outside timed section',
                call=lambda: render(image.astype(np.float32)/255, depth, focus, 16., app, point)),
            structure=dict(shape=list(depth.shape), input='RGB + metric prediction + DAv2 guide',
                excluded='UniDepth and DAv2 inference',
                call=lambda: inference(image, depth, guide, structure)),
            stereo=dict(shape=list(disparity.shape), input='RGB + disparity + relative guide + trusted mask',
                excluded='SGBM, consistency-mask production and DAv2 inference',
                call=lambda: complete_risk(simage, disparity, relative, trusted.astype(bool), stereo_cal, stereo_config)[0]))
        if cal['family'] == 'joint':
            jobs['calibration_and_application'] = dict(shape=list(depth.shape),
                input='RGB + original metric prediction + click + two fixed models',
                excluded='UniDepth inference',
                call=lambda: compose(image, depth, cal, app, 16., point)[0])
        capture = cv2.VideoCapture(str(SOURCE))
        frames = []
        for _ in range(2):
            ok, bgr = capture.read()
            if not ok:
                raise IOError('Unable to decode the fixed first two source frames')
            frames.append(bgr)
        capture.release()
        inputs.append(SOURCE)
        for method in ['dav2', 'vda']:
            path = OUT/'video-003'/f'{method}_raw.npy'
            inputs.append(path)
            arr = np.load(path, mmap_mode='r', allow_pickle=False)
            current, previous = np.array(arr[1]), np.array(arr[0])
            h, w = current.shape
            gray = [cv2.cvtColor(cv2.resize(f, (w,h)), cv2.COLOR_BGR2GRAY) for f in frames]
            def temporal(cur=current, prev=previous, first=gray[0], second=gray[1]):
                mx, my, visible, confidence = flow_pair(first, second)
                warped = cv2.remap(prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                return fuse(cur, warped, visible, confidence, RECOMMENDED)
            jobs[method+'_flow_and_temporal'] = dict(shape=list(current.shape),
                input='fixed-coordinate consecutive relative depths + RGB pair',
                excluded='depth-network inference, fixed-coordinate preparation and video decoding',
                call=temporal)
            def temporal_innovation(cur=current, prev=previous, first=gray[0], second=gray[1]):
                mx, my, visible, confidence = flow_pair(first, second)
                # At the first transition, fused previous and raw previous are
                # the same initial state; the API supports separate later ones.
                warped = cv2.remap(prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                return fuse_innovation(cur, warped, warped, visible, confidence, **innovation_config)
            jobs[method+'_flow_and_innovation'] = dict(shape=list(current.shape),
                input='fixed-coordinate relative depth pair + RGB pair + previous raw state',
                excluded='depth-network inference, fixed-coordinate preparation and video decoding',
                call=temporal_innovation)
        fingerprints = {str(p.relative_to(ROOT)): sha(p) for p in set(inputs)}
        results = {}
        for name, job in jobs.items():
            call = job['call']
            warm = call()
            reference = hashlib.sha256(warm.tobytes()).hexdigest()
            wall, cpu = [], []
            for _ in range(args.repetitions):
                c0, t0 = time.process_time(), time.perf_counter()
                output = call()
                wall.append(time.perf_counter()-t0)
                cpu.append(time.process_time()-c0)
                assert hashlib.sha256(output.tobytes()).hexdigest() == reference
            results[name] = dict(shape=job['shape'], input=job['input'], excluded=job['excluded'],
                median_seconds=float(np.median(wall)), min_seconds=float(min(wall)),
                max_seconds=float(max(wall)), median_process_CPU_seconds=float(np.median(cpu)),
                repetitions=args.repetitions, output_sha256=reference)
        assert all(sha(ROOT/p) == digest for p,digest in fingerprints.items())
        result = dict(runtime=results, input_sha256=fingerprints, original_inputs_unchanged=True,
            CPU=platform.processor(), platform=platform.platform(),
            numerical_threads=2, peak_process_working_set_bytes=memory_peak(),
            GPU_used_by_this_process=False, no_GT_or_dataset_decode=True,
            limits='One exported fixture per module, first video pair per native resolution; '
                   'timing is illustrative, not an all-image speed benchmark. '
                   'Process peak includes all imports/fixtures; it is not per-model GPU memory.')
        finish(folder, meta, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception:
        fail(folder, meta)
        raise


if __name__ == '__main__':
    main()
