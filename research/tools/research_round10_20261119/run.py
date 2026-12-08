"""Run new attempts of the controlled and NYUv2 placement experiments."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

from nyu import ROOT, TOOLS, dev_core, event, fingerprints, freeze, score

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT/"outputs/part3/round10-20261119"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "queries", "score"))
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--queries-attempt", type=int, default=1)
    parser.add_argument("--synthetic-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.queries_attempt, args.synthetic_attempt) < 1:
        parser.error("attempt numbers must be positive")
    out = OUTPUT/f"{args.stage}-{args.attempt:03}"
    out.mkdir(parents=True)
    start = perf_counter()
    run = dict(status="running", stage=args.stage, started_utc=dev_core.stamp(), pid=os.getpid(),
               command=sys.argv, python=sys.executable)
    dev_core.dump(out/"run.json", run)
    try:
        paths = [HERE/name for name in ("run.py", "geometry.py", "synthetic.py", "nyu.py", "PROTOCOL.md")]
        paths.extend(TOOLS/path for path in ("research_20261118/protocol.py", "part3/common.py", "part3_development/dev_core.py",
                                            "part3_continuation/calibration_models.py", "part2/evaluate_nyu.py"))
        for path in paths:
            copy = out/"source_snapshot"/path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
        run["source_sha256"] = fingerprints(paths)
        if args.stage == "synthetic":
            from synthetic import evaluate
            result = evaluate(out)
        elif args.stage == "queries":
            result = freeze(out)
        else:
            result = score(out, OUTPUT/f"queries-{args.queries_attempt:03}", OUTPUT/f"synthetic-{args.synthetic_attempt:03}")
        dev_core.dump(out/"result.json", result)
        run["output_sha256"] = fingerprints(sorted(p for p in out.iterdir() if p.is_file() and p.name != "run.json"))
        run["status"] = "completed"
    except BaseException:
        run.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        run.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter()-start)
        dev_core.dump(out/"run.json", run)
        event(args.stage, status=run["status"], elapsed_s=run["elapsed_s"])


if __name__ == "__main__":
    main()
