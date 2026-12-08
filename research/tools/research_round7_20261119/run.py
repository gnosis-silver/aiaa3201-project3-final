"""Append-only stages for the stereo vote reliability study."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import shutil
import sys
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS/name) for name in ("research_20261118", "research_round5_20261118",
                                           "research_round6_20261119", "part3")]
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT/"outputs/part3/round7-20261119"
FIFTH = ROOT/"outputs/part3/round5-20261118"
SIXTH = ROOT/"outputs/part3/round6-20261119"
STAGES = ("assets", "train-predict", "mobile-predict", "train-score", "mobile-score")


def snapshot(run, stage):
    files = [*sorted(HERE.glob("*.py")), HERE/"PROTOCOL.md"]
    if stage != "assets":
        files.extend(TOOLS/path for path in (
            "research_20261118/protocol.py", "research_20261118/stereo_experiment.py",
            "research_20261118/nyu_experiments.py", "research_round5_20261118/stereo_inputs.py",
            "research_round5_20261118/stereo_audit.py", "research_round6_20261119/transfer.py",
            "research_round6_20261119/score.py", "part3_development/dev_core.py",
            "part3_development/stereo_develop.py", "part3_development/stereo_complete.py",
            "part3_continuation/stereo_runtime.py", "part3_continuation/calibration_models.py",
            "part3/stereo_pilots.py", "part3/local_pilots.py", "part3/common.py", "part2/evaluate_nyu.py",
        ))
    for source in files:
        target = run/"source_snapshot"/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    hashes = fingerprints(files)
    if stage != "assets":
        from aiaa3201_depth import common, part1_stereo
        for module in (common, part1_stereo):
            file = Path(module.__file__)
            target = f"team_{file.name}"
            shutil.copyfile(file, run/"source_snapshot"/target)
            hashes[target] = dev_core.legacy.sha(file)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--assets-attempt", type=int, default=1)
    parser.add_argument("--prediction-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.assets_attempt, args.prediction_attempt) < 1:
        parser.error("attempt numbers must be positive")
    run = OUTPUT/f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    record = dict(stage=args.stage, status="running", started_utc=dev_core.stamp(), pid=os.getpid(), command=sys.argv)
    dev_core.dump(run/"run.json", record)
    start = perf_counter()
    try:
        if args.stage != "assets":
            import stereo_experiment
        record["source_sha256"] = snapshot(run, args.stage)
        assets = OUTPUT/f"assets-{args.assets_attempt:03}"
        if args.stage == "assets":
            from assets import acquire
            result = acquire(run)
        elif args.stage.endswith("-predict"):
            from predict import evaluate
            result = evaluate(run, args.stage.split("-")[0], FIFTH, SIXTH, assets)
        else:
            from score_votes import evaluate
            mode = args.stage.split("-")[0]
            result = evaluate(run, mode, OUTPUT/f"{mode}-predict-{args.prediction_attempt:03}", FIFTH, SIXTH, assets)
        dev_core.dump(run/"result.json", result)
        record["status"] = "completed"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter()-start)
        dev_core.dump(run/"run.json", record)
        event(args.stage, status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
