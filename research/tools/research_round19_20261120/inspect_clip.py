"""Run the RGB-only estimator on a native-size 32-frame clip."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from fixtures import FRAMES, HEIGHT, WIDTH
from motion_fit import blind_scores, decision, endpoint_tracks
from run import checked_run, doc, folder_for


def read_rgb(path):
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            return archive['rgb']
    with_frames = cv2.VideoCapture(str(path))
    frames = []
    try:
        for _ in range(FRAMES + 1):
            ok, frame = with_frames.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        with_frames.release()
    return np.array(frames, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--calibration-attempt', type=int, default=1)
    parser.add_argument('--focal-ratio', type=float, help='Optional independent final / initial focal length in pixels')
    args = parser.parse_args()
    focal = args.focal_ratio
    if focal is not None and (not math.isfinite(focal) or focal <= 0):
        parser.error('focal ratio must be finite and positive')
    rgb = read_rgb(args.clip)
    if rgb.shape != (FRAMES, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        parser.error(f'expected {FRAMES} uint8 RGB frames at {WIDTH} x {HEIGHT}, got {rgb.shape} {rgb.dtype}')
    calibration = folder_for('calibration', args.calibration_attempt)
    checked_run(calibration)
    threshold = doc(calibration / 'result.json')['thresholds']['automatic']
    cv2.setNumThreads(2)
    track, _ = endpoint_tracks(rgb)
    fits, evidence = blind_scores(track)
    fit = {key: value for key, value in fits['automatic'].items() if key != 'membership'}
    decision_record = decision(fit['score'], fit['slow'], 'automatic', threshold, focal if focal is not None else 1.)
    if focal is None:
        decision_record['external_focal_trigger'] = None
    print(json.dumps(dict(**fit, **decision_record, threshold=threshold, known_focal_ratio=focal,
                          full_tracks=len(track), radial_tracks=int(evidence['radial'].sum())), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
