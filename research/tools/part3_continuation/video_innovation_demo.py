"""Render frozen temporal alternatives, with no new inference, tuning or GT."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import json
import cv2
import numpy as np

from core import ROOT, OUT, start, finish, fail, sha
from video_continue import SOURCE, tile
from video_application_demo import render


def check_video(path):
    capture = cv2.VideoCapture(str(path))
    count = 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape == (300, 1920, 3)
        count += 1
    capture.release()
    assert count == 70 and abs(fps-24) < 1e-6
    return dict(decoded_frames=count, fps=fps, shape=[300, 1920, 3])


def main():
    cv2.setNumThreads(1)
    paths = [SOURCE, OUT/'models/temporal_bounded.json', OUT/'models/temporal_innovation.json']
    for model in ['dav2', 'vda']:
        paths += [OUT/'video-003'/f'{model}_raw.npy',
                  OUT/'video-003'/f'{model}_bounded_edge003.npy',
                  OUT/'video-innovation-001'/f'{model}_innovation.npy']
    fingerprints = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    folder, meta = start('video-innovation-demo-001', 'video', dict(
        source='fixed raw, bounded and innovation outputs; no new method evaluation',
        input_sha256=fingerprints, depth_colors='inferno, same normalized [0,1] for all variants',
        fps=24, frames=70, no_GT=True, no_tuning=True,
        application='fixed normalized inverse-depth focus .55, width .03, sigma12 native pixels',
        claim_limit='ordinary playback comparison, no established visible flicker or human preference'))
    try:
        outputs, stills = {}, []
        for model in ['dav2', 'vda']:
            arrays = [np.load(OUT/'video-003'/f'{model}_raw.npy', mmap_mode='r', allow_pickle=False),
                      np.load(OUT/'video-003'/f'{model}_bounded_edge003.npy', mmap_mode='r', allow_pickle=False),
                      np.load(OUT/'video-innovation-001'/f'{model}_innovation.npy', mmap_mode='r', allow_pickle=False)]
            assert len(arrays[0]) == 70 and all(a.shape == arrays[0].shape for a in arrays)
            h, w = arrays[0].shape[1:]
            destinations = {kind: folder/f'{model}_{kind}.mp4' for kind in ['depth', 'application']}
            writers = {kind: cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24,
                                            (1920, 300)) for kind, path in destinations.items()}
            assert all(writer.isOpened() for writer in writers.values())
            capture = cv2.VideoCapture(str(SOURCE))
            for t in range(70):
                ok, frame = capture.read()
                assert ok
                rgb = cv2.resize(frame, (w, h))
                depths = [np.array(a[t]) for a in arrays]
                assert all(np.isfinite(a).all() for a in depths)
                color = [cv2.applyColorMap(np.uint8(np.clip(a, 0, 1)*255), cv2.COLORMAP_INFERNO)
                         for a in depths]
                effects = [render(rgb, a)[0] for a in depths]
                names = ['Original depth', 'Bounded: stronger stability', 'Innovation: protect response']
                prefix = tile(rgb, f'{model} RGB, frame {t:02d}, 24 FPS')
                sheets = {kind: np.hstack([prefix] + [tile(a, label) for a, label in zip(values, names)])
                          for kind, values in [('depth', color), ('application', effects)]}
                for kind, sheet in sheets.items():
                    writers[kind].write(sheet)
                    if t in [20, 40, 69]:
                        path = folder/f'{model}_{kind}_{t:02d}.jpg'
                        assert cv2.imwrite(str(path), sheet)
                        stills.append(str(path.relative_to(ROOT)))
                if t % 35 == 0:
                    print(json.dumps(dict(model=model, done=t+1, total=70)), flush=True)
            assert not capture.read()[0]
            capture.release()
            for writer in writers.values():
                writer.release()
            outputs[model] = {kind: dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                                          **check_video(path)) for kind, path in destinations.items()}
            del arrays, depths, effects, color
        assert all(sha(ROOT/p) == digest for p, digest in fingerprints.items())
        finish(folder, meta, dict(videos=outputs, stills=stills, input_sha256=fingerprints,
            original_inputs_unchanged=True, no_new_selection_or_accuracy_claim=True,
            limits='Different native resolutions are evaluated separately. Display tiles resize both '
                   'to 480x270; this is for playback, not cross-model quantitative ranking. '
                   'No amplification, frame interpolation or per-frame depth normalization.'))
        print(json.dumps(dict(completed=True, outputs=outputs)), flush=True)
    except Exception:
        fail(folder, meta)
        raise


if __name__ == '__main__':
    main()
