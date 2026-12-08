"""Hold measurement count fixed and move all anchors onto the target plane."""

import argparse
from pathlib import Path

import numpy as np

from workspace import CAMERA, EVAL, GEOMETRY, GEOMETRY_DEPTH, TRIANGLE
from workspace import dump, experiment, load, parent_inputs, stage_folder, write_csv
from camera_math import bilinear
from research_round29_20261120.evaluate import scale_to
from score import CameraPair, anchor_geometry, choose_anchors
from summarize import group, median


COUNT = 8
METHODS = ('raw', 'outside', 'on_surface')


def compare(data, scene, maps):
    view = next(row['view'] for row in scene['views'] if (row['motion'], row['baseline_m']) == ('lateral', .20))
    uv, z = data['uv'][[0, view]], data['z'][[0, view]]
    designated, labels = data['anchor'], data['labels']
    pair = CameraPair(uv, data['k'], data['rotation'][view], data['center'][view], maps[[0, view]], z,
                      np.ones(len(labels), bool))
    pred = bilinear(maps[0], uv[0])
    truth = z[0]
    for label in np.unique(labels):
        plane = labels == label
        test = plane & ~designated
        row = dict(case=scene['case'], surface=int(label), count=COUNT, test_points=int(test.sum()),
                   raw=float(100. * np.mean(np.abs(pred[test] / truth[test] - 1.))))
        for name, permitted in (('outside', ~plane), ('on_surface', plane)):
            indices, depths, predictions = anchor_geometry(pair, designated & permitted)
            selected = choose_anchors(len(indices), COUNT)['compact']
            scale = scale_to(predictions[0, selected], depths[0, selected])
            row[f'{name}_indices'] = ' '.join(map(str, indices[selected]))
            row[name] = float(100. * np.mean(np.abs(scale * pred[test] / truth[test] - 1.)))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    inputs = parent_inputs([(GEOMETRY, ('roster.json', '*.npz')), (GEOMETRY_DEPTH, ('*.npy',))])
    sources = [Path(__file__), Path(__file__).with_name('SURFACE_CONTROL.md'), CAMERA, TRIANGLE, EVAL]
    sources.extend(Path(__file__).with_name(name) for name in ('score.py', 'summarize.py'))
    with experiment(stage_folder('same-surface', args.attempt), sources, inputs, dict(count=COUNT)):
        output = stage_folder('same-surface', args.attempt)
        rows = []
        for scene in load(GEOMETRY / 'roster.json'):
            case = scene['case']
            maps = np.load(GEOMETRY_DEPTH / f'{case}.npy', allow_pickle=False)
            with np.load(GEOMETRY / f'{case}.npz', allow_pickle=False) as data:
                rows.extend(compare(data, scene, maps))
        layouts = group(rows, 'case')
        aggregate = {method: median(np.mean([row[method] for row in surfaces]) for surfaces in layouts.values())
                     for method in METHODS}
        by_plane = {kind: {method: median(row[method] for row in surfaces) for method in METHODS}
                    for (kind,), surfaces in group(rows, 'surface').items()}
        wins = sum(row['on_surface'] < row['outside'] for row in rows)
        write_csv(output / 'paired.csv', rows)
        dump(output / 'summary.json', dict(surfaces=len(rows), layouts=len(layouts), local_wins=wins,
                                           metrics=aggregate, by_plane=by_plane))
        print('Paired surfaces:', len(rows), 'same-surface lower error:', wins, flush=True)


if __name__ == '__main__':
    main()
