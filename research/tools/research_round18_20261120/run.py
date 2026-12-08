"""Run and bind the geometry and fixed-checkpoint replay stages."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np

from geometry import analyse_rgb, experiment_grid, freeze_scene
from scene import MODES, case_specs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/part3_development'))
import dev_core

OUTPUT = ROOT / 'outputs/part3/round18-20261120'


def doc(path):
    import json

    return json.loads(path.read_text(encoding='utf-8-sig'))


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): dev_core.legacy.sha(path) for path in paths}


def stage_path(stage, attempt):
    if attempt <= 0:
        raise ValueError('Run numbers start at 1')
    return OUTPUT / f'{stage}-{attempt:03}'


def checked_outputs(folder):
    record = doc(folder / 'run.json')
    assert record['status'] == 'completed'
    files = record['output_sha256']
    assert fingerprints(ROOT / name for name in files) == files
    protocol, = [key for key in record['source_sha256'] if key.endswith('/PROTOCOL.md')]
    assert dev_core.legacy.sha(ROOT / protocol) == record['source_sha256'][protocol]
    return {**files, **fingerprints([folder / 'run.json'])}


def paired_rgb_summary(rows):
    summary = []
    gaps = sorted({r['gap_m'] for r in rows if r['gap_m'] is not None})
    for gap in gaps:
        selected = [r for r in rows if r['gap_m'] == gap]
        by_key = {(r['case'], r['mode']): r for r in selected}
        pairs = [(by_key[case, 'zoom'], by_key[case, 'push']) for case in sorted({r['case'] for r in selected})]
        valid = [(a, b) for a, b in pairs if all(r['differential_log'] is not None for r in (a, b))]
        deltas = [b['differential_log'] - a['differential_log'] for a, b in valid]
        far_deltas = [np.log(b['far_scale'] / a['far_scale']) for a, b in valid]
        summary.append(dict(gap_m=gap, pairs=len(pairs), paired_tracks=len(valid),
                            push_higher=sum(delta > 0 for delta in deltas),
                            median_zoom_log=np.median([a['differential_log'] for a, _ in valid]) if valid else None,
                            median_push_log=np.median([b['differential_log'] for _, b in valid]) if valid else None,
                            median_paired_difference_log=np.median(deltas) if valid else None,
                            median_far_only_absolute_difference_log=np.median(np.abs(far_deltas)) if valid else None))
    return summary


def geometry_stage(folder):
    clips = folder / 'clips'
    clips.mkdir()
    manifest, measurements, tracks = [], [], []
    for spec in case_specs():
        case, sequences = freeze_scene(clips, spec)
        manifest.append(case)
        rows, points = analyse_rgb(spec, sequences)
        measurements.extend(rows)
        tracks.extend(points)
        print(f"{spec['case']}: RGB equality {len(case['equal_rgb_frames'])}/32", flush=True)
    grid = experiment_grid()
    dev_core.dump(folder / 'clips.json', manifest)
    dev_core.csvout(folder / 'simulation.csv', grid)
    dev_core.csvout(folder / 'rgb_estimates.csv', measurements)
    dev_core.csvout(folder / 'rgb_tracks.csv', tracks)
    return dict(pairs=len(manifest), clips=len(MODES) * len(manifest), model_pairs=sum(r['replay'] for r in manifest),
                geometry_conditions=len(grid), tracked_rows=len(tracks), rgb_by_gap=paired_rgb_summary(measurements))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'replay'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--geometry-attempt', type=int, default=1)
    args = parser.parse_args()
    folder = stage_path(args.stage, args.attempt)
    folder.mkdir(parents=True)
    receipt = folder / 'run.json'
    start = perf_counter()
    record = dict(status='running', stage=args.stage, started_utc=dev_core.stamp(), command=sys.argv,
                  python=sys.executable, numpy=np.__version__, opencv=cv2.__version__)
    dev_core.dump(receipt, record)
    try:
        sources = [HERE / name for name in ('PROTOCOL.md', 'run.py', 'scene.py', 'geometry.py')]
        sources.extend(ROOT / 'tools' / name for name in ('part3_development/dev_core.py', 'part3/common.py', 'part2/evaluate_nyu.py'))
        if args.stage == 'replay':
            sources.append(HERE / 'models.py')
        record['source_sha256'] = fingerprints(sources)
        for path in sources:
            target = folder / 'source_snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        cv2.setNumThreads(2)
        if args.stage == 'geometry':
            dev_core.dump(receipt, record)
            result = geometry_stage(folder)
        else:
            from models import model_receipts, replay

            frozen = stage_path('geometry', args.geometry_attempt)
            record['input_sha256'] = checked_outputs(frozen)
            model_info, resources = model_receipts(fingerprints)
            record['models'] = model_info
            record['input_sha256'].update(resources)
            dev_core.dump(receipt, record)
            result = replay(folder, frozen, dev_core.csvout)
        dev_core.dump(folder / 'result.json', result)
        outputs = [path for path in folder.iterdir() if path.is_file() and path != receipt]
        for directory in ('clips', 'predictions'):
            outputs.extend(sorted((folder / directory).glob('*.npz')))
        record.update(status='completed', output_sha256=fingerprints(outputs))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter() - start)
        dev_core.dump(receipt, record)
        print(f'{folder.name}: {record["status"]} in {record["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
