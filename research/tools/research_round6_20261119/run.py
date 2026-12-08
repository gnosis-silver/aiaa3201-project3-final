"""Run a numbered hole-transfer experiment using the prior stereo cache."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS / name) for name in ("research_20261118", "research_round5_20261118")]
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT/"outputs/part3/round6-20261119"
PREVIOUS = ROOT/"outputs/part3/round5-20261118"
INPUTS = PREVIOUS/"stereo-inputs-002"
AUDIT = PREVIOUS/"stereo-audit-002"


def snapshot(run):
    files = [*sorted(HERE.glob("*.py")), HERE/"PROTOCOL.md"]
    files.extend(TOOLS/path for path in (
        "research_20261118/protocol.py", "research_20261118/stereo_experiment.py",
        "research_20261118/nyu_experiments.py", "research_round5_20261118/stereo_inputs.py",
        "research_round5_20261118/stereo_audit.py", "part3_development/dev_core.py",
        "part3_development/stereo_develop.py", "part3_development/stereo_complete.py",
        "part3_continuation/stereo_runtime.py", "part3_continuation/calibration_models.py",
        "part3/common.py", "part2/evaluate_nyu.py",
    ))
    for source in files:
        target = run/"source_snapshot"/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    from aiaa3201_depth import common
    source = Path(common.__file__)
    shutil.copyfile(source, run/"source_snapshot/team_common.py")
    return {**fingerprints(files), "team_common.py": dev_core.legacy.sha(source)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score", "controls", "offset-predict", "offset-score"))
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--prediction-attempt", type=int, default=1)
    parser.add_argument("--offset-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.prediction_attempt, args.offset_attempt) < 1:
        parser.error("attempt numbers must be positive")
    run = OUTPUT/f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    record = dict(stage=args.stage, status="running", pid=os.getpid(), command=sys.argv,
                  started_utc=dev_core.stamp())
    dev_core.dump(run/"run.json", record)
    start = perf_counter()
    try:
        from transfer import predict
        record["source_sha256"] = snapshot(run)
        prediction = OUTPUT/f"predict-{args.prediction_attempt:03}"
        if args.stage == "predict":
            result = predict(run, INPUTS, AUDIT)
        elif args.stage == "score":
            from score import evaluate
            result = evaluate(run, INPUTS, AUDIT, prediction)
        elif args.stage == "controls":
            from controls import evaluate
            result = evaluate(run, INPUTS, prediction)
        elif args.stage == "offset-predict":
            from offset import predict_offset
            result = predict_offset(run, INPUTS, prediction)
        else:
            from offset import evaluate_offset
            result = evaluate_offset(run, INPUTS, prediction, OUTPUT/f"offset-predict-{args.offset_attempt:03}")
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
