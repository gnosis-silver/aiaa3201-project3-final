"""Run one isolated experiment stage; preserve earlier attempts."""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import time
import traceback
from pathlib import Path

from protocol import OUTPUT, ROOT, SEED, dev_core, event, fingerprints

STAGES = {
    'prepare': ('nyu_experiments', 'prepare'),
    'nyu': ('nyu_experiments', 'first_pass'),
    'crop': ('crop_experiment', 'first_pass'),
    'video': ('video_experiment', 'first_pass'),
    'stereo': ('stereo_experiment', 'first_pass'),
    'nyu-expand': ('nyu_experiments', 'expanded'),
    'stereo-expand': ('stereo_experiment', 'expanded'),
    'crop-expand': ('crop_experiment', 'expanded'),
    'stereo-stress': ('stereo_experiment', 'fixed_anchor_stress'),
    'video-evidence': ('video_experiment', 'evidence_check'),
    'video-cue': ('video_experiment', 'matched_cue_check'),
    'card-structure': ('nyu_experiments', 'card_structure'),
    'examples': ('research_examples', 'main'),
    'reviewed-figures': ('research_examples', 'reviewed_figures'),
    'plane-audit': ('plane_audit', 'prepare_review'),
    'plane-reviewed': ('plane_audit', 'evaluate_review'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--prepared', type=Path, default=OUTPUT / 'prepare-002')
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error('attempt numbers start at one')
    path = OUTPUT / f'{args.stage}-{args.attempt:03}'
    path.mkdir(parents=True, exist_ok=False)
    module_name, entry = STAGES[args.stage]
    code = list(Path(__file__).resolve().parent.glob('*.py'))
    snapshot = path / 'source_snapshot'
    snapshot.mkdir()
    for item in code:
        shutil.copyfile(item, snapshot / item.name)
    status = dict(stage=args.stage, status='running', pid=os.getpid(), seed=SEED,
                  started_utc=dev_core.stamp(), source_sha256=fingerprints(code),
                  prepared=(args.prepared.resolve().relative_to(ROOT).as_posix()),
                  evaluation_scope='development, trainQ or synthetic only')
    dev_core.dump(path / 'run.json', status)
    start = time.perf_counter()
    try:
        module = importlib.import_module(module_name)
        result = getattr(module, entry)(path, args.prepared)
        dev_core.dump(path / 'result.json', result)
        status['status'] = 'completed'
    except BaseException:
        status.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=dev_core.stamp(), elapsed_s=time.perf_counter() - start)
        dev_core.dump(path / 'run.json', status)
        event(args.stage, status=status['status'], elapsed_s=status['elapsed_s'])


if __name__ == '__main__':
    main()
