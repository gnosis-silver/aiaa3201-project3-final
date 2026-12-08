"""Run a numbered stereo research stage under the local project."""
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
sys.path[:0] = [str(TOOLS / folder) for folder in ("research_20261118", "research_directions_20261118")]
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT / "outputs/part3/round5-20261118"
import os
TEAM_READER = (Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4])) / "src/aiaa3201_depth/common.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stereo-inputs", "stereo-audit"))
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--input-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.input_attempt) < 1:
        parser.error("attempt numbers must be positive")
    run = OUTPUT / f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    sources = [*HERE.glob("*.py"), HERE/"PROTOCOL.md"]
    sources.extend(TOOLS/filename for filename in (
        "research_20261118/protocol.py", "research_20261118/stereo_experiment.py",
        "research_20261118/nyu_experiments.py",
        "part3_continuation/stereo_runtime.py", "part3_continuation/calibration_models.py",
        "part3_continuation/core.py", "part3_development/stereo_develop.py",
        "part3_development/dev_core.py", "part3_development/stereo_complete.py",
        "part3/common.py", "part3/stereo_pilots.py", "part2/evaluate_nyu.py",
    ))
    for source in sources:
        destination = run/"source_snapshot"/source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    shutil.copyfile(TEAM_READER, run/"source_snapshot/team_common.py")
    bindings = fingerprints(sources)
    bindings["team_common.py"] = dev_core.legacy.sha(TEAM_READER)
    record = dict(stage=args.stage, status="running", pid=os.getpid(), command=sys.argv,
                  started_utc=dev_core.stamp(), source_sha256=bindings)
    dev_core.dump(run/"run.json", record)
    start = perf_counter()
    try:
        if args.stage == "stereo-inputs":
            from stereo_inputs import build
            result = build(run)
        else:
            from stereo_audit import evaluate
            result = evaluate(run, OUTPUT/f"stereo-inputs-{args.input_attempt:03}")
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
