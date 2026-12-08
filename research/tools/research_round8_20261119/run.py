"""Versioned coordinate selection and scoring for the single-reading study."""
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
sys.path.insert(0, str(TOOLS/"research_20261118"))
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT/"outputs/part3/round8-20261119"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sites", "score", "followup"))
    parser.add_argument("--attempt", required=True, type=int)
    parser.add_argument("--sites-attempt", type=int, default=1)
    parser.add_argument("--score-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.sites_attempt, args.score_attempt) < 1:
        parser.error("attempt numbers must be positive")
    run = OUTPUT/f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    files = [*sorted(HERE.glob("*.py")), HERE/"PROTOCOL.md"]
    files.extend(TOOLS/path for path in (
        "research_20261118/protocol.py", "research_20261118/nyu_experiments.py",
        "part3_development/dev_core.py", "part3_continuation/calibration_models.py",
        "part3/common.py", "part2/evaluate_nyu.py",
    ))
    record = dict(stage=args.stage, pid=os.getpid(), started_utc=dev_core.stamp(), status="running", command=sys.argv)
    dev_core.dump(run/"run.json", record)
    start = perf_counter()
    try:
        for source in files:
            target = run/"source_snapshot"/source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        record["source_sha256"] = fingerprints(files)
        if args.stage == "sites":
            from sites import freeze
            result = freeze(run)
        elif args.stage == "score":
            from score import evaluate
            result = evaluate(run, OUTPUT/f"sites-{args.sites_attempt:03}")
        else:
            from followup import evaluate
            result = evaluate(run, OUTPUT/f"sites-{args.sites_attempt:03}", OUTPUT/f"score-{args.score_attempt:03}")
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
