"""Run separate fit and scoring attempts for the fixed NYUv2 reading."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

from experiment import OUTPUT, ROOT, TOOLS, dev_core, event, fingerprints, fit, score

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--fit-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.fit_attempt) < 1:
        parser.error("attempt numbers must be positive")
    attempt = OUTPUT/f"{args.stage}-{args.attempt:03}"
    attempt.mkdir(parents=True)
    start = perf_counter()
    run = dict(stage=args.stage, status="running", started_utc=dev_core.stamp(), pid=os.getpid(),
               command=sys.argv, python=sys.executable)
    dev_core.dump(attempt/"run.json", run)
    try:
        paths = [HERE/name for name in ("run.py", "experiment.py", "PROTOCOL.md")]
        paths.extend(TOOLS/path for path in (
            "research_round8_20261119/score.py", "research_round8_20261119/sites.py", "research_20261118/protocol.py",
            "part3/common.py", "part3_development/dev_core.py", "part3_continuation/calibration_models.py", "part2/evaluate_nyu.py",
        ))
        for path in paths:
            target = attempt/"source_snapshot"/path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        run["source_sha256"] = fingerprints(paths)
        if args.stage == "fit":
            result = fit(attempt)
        else:
            result = score(attempt, OUTPUT/f"fit-{args.fit_attempt:03}")
        dev_core.dump(attempt/"result.json", result)
        run["output_sha256"] = fingerprints(sorted(p for p in attempt.iterdir() if p.is_file() and p.name != "run.json"))
        run["status"] = "completed"
    except BaseException:
        run.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        run.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter()-start)
        dev_core.dump(attempt/"run.json", run)
        event(args.stage, status=run["status"], elapsed_s=run["elapsed_s"])


if __name__ == "__main__":
    main()
