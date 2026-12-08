"""Run an isolated third-round experiment with an append-only attempt directory."""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS / name) for name in ("research_20261118", "research_directions_20261118")]
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT / "outputs/part3/round3-20261118"
STAGES = {
    "pair-geometry": ("pairs", "evaluate_geometry"),
    "pair-selection": ("pairs", "evaluate_selection"),
    "calibration": ("coefficients", "evaluate"),
    "crop-cards": ("thin_cards", "evaluate"),
    "narrow-cards": ("thin_cards", "evaluate_narrow"),
    "stereo-holdout": ("holdout", "evaluate"),
    "video-events": ("video_events", "evaluate"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--geometry-run", default="pair-geometry-001")
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt numbers must be positive")
    run = OUTPUT / f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    files = list(HERE.glob("*.py"))
    files += [TOOLS / parent / (name + ".py") for parent, names in {
        "research_20261118": ("protocol", "crop_experiment", "nyu_experiments", "stereo_experiment"),
        "research_directions_20261118": ("right_view", "crop_camera"),
        "part3": ("common", "stereo_pilots"),
        "part2": ("evaluate_nyu",),
        "part3_development": ("dev_core", "stereo_complete", "stereo_develop"),
        "part3_continuation": ("calibration_models", "core", "structure_refine", "structure_continue",
                               "stereo_runtime", "video_runtime"),
    }.items() for name in names]
    for file in files:
        snapshot = run / "source_snapshot" / file.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, snapshot)
    record = dict(stage=args.stage, status="running", pid=os.getpid(),
                  source_sha256=fingerprints(files), command=sys.argv, started_utc=dev_core.stamp(),
                  scope="NYU development, Middlebury trainQ, or synthetic/stored video")
    dev_core.dump(run / "run.json", record)
    start = time.perf_counter()
    try:
        module, name = STAGES[args.stage]
        result = getattr(importlib.import_module(module), name)(run, args)
        dev_core.dump(run / "result.json", result)
        record.update(status="completed")
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=time.perf_counter() - start)
        dev_core.dump(run / "run.json", record)
        event(args.stage, status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
