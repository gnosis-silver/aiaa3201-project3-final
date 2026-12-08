"""Replay the cached calibration on a frozen NYUv2 two-point experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

from experiment import HERE, INPUT_QUERIES, OUTPUT, ROOT, cohort, freeze, nyu, score, synthetic
from report import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt must be positive")
    folder = OUTPUT / f"length-{args.attempt:03}"
    folder.mkdir(parents=True)
    log = dict(status="running", started_utc=nyu.dev_core.stamp(), command=sys.argv, python=sys.executable)
    log_path = folder / "run.json"
    nyu.dev_core.dump(log_path, log)
    started = perf_counter()
    try:
        sources = [HERE / name for name in ("PROTOCOL.md", "experiment.py", "run.py", "report.py")]
        sources += [ROOT / "tools" / path for path in (
            "research_round10_20261119/nyu.py", "research_round10_20261119/geometry.py",
            "research_20261118/protocol.py", "part3_development/dev_core.py", "part3/common.py",
            "part3_continuation/calibration_models.py", "part2/evaluate_nyu.py",
        )]
        for path in sources:
            target = folder / "source_snapshot" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        log["source_sha256"] = nyu.fingerprints(sources)

        query_receipt = nyu.document(INPUT_QUERIES.with_name("result.json"))
        bound = nyu.fingerprints([INPUT_QUERIES, INPUT_QUERIES.with_name("result.json")])
        assert bound[INPUT_QUERIES.relative_to(ROOT).as_posix()] == query_receipt["queries_sha256"]
        camera, images = cohort()
        bound.update(nyu.inputs([row["id"] for row in images]))
        assert all(bound[key] == expected for key, expected in query_receipt["input_sha256"].items())
        log["input_sha256"] = bound
        nyu.dev_core.dump(log_path, log)

        synthetic(folder, camera)
        records = freeze(folder, camera, images)
        nyu.event("two_point_roster_frozen", scenes=len(images), pairs=len(records))
        statistics = score(folder, camera, images, records)
        statistics.update(write(folder, records))
        nyu.dev_core.dump(folder/"result.json", statistics)
        log["output_sha256"] = nyu.fingerprints(
            sorted(path for path in folder.iterdir() if path.is_file() and path != log_path)
        )
        log["status"] = "completed"
    except BaseException:
        log.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        log.update(ended_utc=nyu.dev_core.stamp(), elapsed_s=perf_counter()-started)
        nyu.dev_core.dump(log_path, log)
        nyu.event("round15_length", status=log["status"], elapsed_s=log["elapsed_s"])


if __name__ == "__main__":
    main()
