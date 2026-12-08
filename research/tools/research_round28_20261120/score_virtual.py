"""Measure repeatability on virtually rotated photographs at a fixed optical center."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from camera_math import in_camera, project
from predict import MODES
from records import HERE, TOOLS, bound, dump, load, running, stage_folder, write_csv
from score import geometry_errors, group_medians, norm, sample_prediction
from virtual_capture import ANGLES


def compare_views(source, output, meta):
    grid, world = source['xy'], source['xyz']
    anchors = source['calibration']
    evaluate = ~anchors
    distance = norm(world[evaluate])
    k = source['intrinsics'][0]
    rows = []
    for mode in MODES:
        p0, _ = sample_prediction(output, mode, 0, grid, k, np.eye(3), 0.)
        for j, angle in enumerate(ANGLES[1:], 1):
            rotation = source['rotations'][j]
            physical = in_camera(world, rotation, 0.)
            projected = project(physical, k)
            p1, _ = sample_prediction(output, mode, j, projected, k, rotation, 0.)
            scale = float(np.exp(np.median(np.log(p0[anchors, 2]) - np.log(p1[anchors, 2]))))
            raw = geometry_errors(p1[evaluate] - p0[evaluate], distance)
            scaled = geometry_errors(p1[evaluate] * scale - p0[evaluate], distance)
            aligned_ref = geometry_errors(p1[evaluate] * scale - world[evaluate], distance)
            rows.append(dict(**meta, mode=mode, angle=angle, n=int(evaluate.sum()), anchors=int(anchors.sum()),
                             **raw, scale=scale, fitted_pct=scaled['median_pct'],
                             aligned_reference_pct=aligned_ref['median_pct']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--virtual-attempt', type=int, default=2)
    parser.add_argument('--depth-attempt', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    virtual = stage_folder('virtual', args.virtual_attempt)
    estimates = stage_folder('virtual-depth', args.depth_attempt)
    inputs = [*bound(virtual), *bound(estimates)]
    assert load(estimates / 'configuration.json')['source'] == virtual.name
    sources = [Path(__file__), HERE / 'score.py', HERE / 'camera_math.py', HERE / 'predict.py',
               HERE / 'virtual_capture.py', HERE / 'VIRTUAL_CAPTURE.md', HERE / 'capture.py',
               HERE / 'synthetic.py', TOOLS / 'research_round18_20261120/scene.py',
               TOOLS / 'research_round20_20261120/measure.py', TOOLS / 'research_round19_20261120/motion_fit.py']
    folder = stage_folder('virtual-score', args.attempt)
    with running(folder, sources, inputs, dict(virtual=virtual.name, depth=estimates.name)):
        results = []
        for meta in load(virtual / 'scenes.json'):
            filename = f"{meta['clip']}.npz"
            with (
                np.load(virtual / filename, allow_pickle=False) as source,
                np.load(estimates / filename, allow_pickle=False) as output,
            ):
                results.extend(compare_views(source, output, meta))
        write_csv(folder / 'virtual.csv', results)
        dump(folder / 'summary.json', group_medians(results, ('mode',), ('median_cm', 'median_pct',
                                                                         'fitted_pct', 'aligned_reference_pct')))


if __name__ == '__main__':
    main()
