"""Run one stage of the follow-up experiments in a numbered evidence directory."""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research_20261118"))
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT / "outputs/part3/directions-20261118"
STAGES = {
    "oracle": ("oracle", "evaluate"),
    "right-view": ("right_view", "evaluate"),
    "crop-camera": ("crop_camera", "evaluate"),
    "crop-holdout": ("crop_camera", "evaluate_holdout"),
    "natural-stereo": ("natural_stereo", "evaluate"),
    "right-mono": ("right_view", "evaluate_monocular"),
    "right-restoration": ("right_view", "evaluate_restoration"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--camera-run", type=Path, default=OUTPUT / "crop-camera-004")
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("--attempt must be positive")
    run = OUTPUT / f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True, exist_ok=False)
    source = list(HERE.glob("*.py")) + list((HERE.parent / "research_20261118").glob("*.py"))
    source += [
        ROOT / "tools/part3/common.py",
        ROOT / "tools/part2/evaluate_nyu.py",
        ROOT / "tools/part3_development/dev_core.py",
        ROOT / "tools/part3_development/stereo_develop.py",
        ROOT / "tools/part3_development/stereo_complete.py",
        ROOT / "tools/part3_continuation/stereo_runtime.py",
        ROOT / "tools/part3_continuation/calibration_models.py",
    ]
    for item in source:
        copy = run / "source_snapshot" / item.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, copy)
    status = {
        "stage": args.stage,
        "status": "running",
        "started_utc": dev_core.stamp(),
        "command": sys.argv,
        "source_sha256": fingerprints(source),
        "scope": "NYU development, Middlebury trainQ, or synthetic inputs",
    }
    dev_core.dump(run / "run.json", status)
    start = time.perf_counter()
    try:
        module, function = STAGES[args.stage]
        result = getattr(importlib.import_module(module), function)(run, args)
        dev_core.dump(run / "result.json", result)
        status["status"] = "completed"
    except BaseException:
        status.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=dev_core.stamp(), elapsed_s=time.perf_counter() - start)
        dev_core.dump(run / "run.json", status)
        event(args.stage, status=status["status"], elapsed_s=status["elapsed_s"])


if __name__ == "__main__":
    main()
