"""Run the fourth-round real-image and clip experiments in numbered directories."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from time import perf_counter
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PREVIOUS = ("research_20261118", "research_directions_20261118", "research_round3_20261118")
sys.path[:0] = [str(TOOLS / folder) for folder in PREVIOUS]
from protocol import ROOT, dev_core, event, fingerprints

OUTPUT = ROOT / "outputs/part3/round4-20261118"
STAGES = ("nyu-sites", "nyu-cards", "course-labels", "course-events")


def previous_run(parser, argument, stage, default):
    name = argument or default
    if not name.startswith(stage + "-") or not name.rsplit("-", 1)[-1].isdigit():
        parser.error(f"expected a {stage}-NNN run name")
    return OUTPUT / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--sites-run")
    parser.add_argument("--labels-run")
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt must be positive")
    sites = previous_run(parser, args.sites_run, "nyu-sites", "nyu-sites-001")
    labels = previous_run(parser, args.labels_run, "course-labels", "course-labels-001")
    run = OUTPUT / f"{args.stage}-{args.attempt:03}"
    run.mkdir(parents=True)
    files = {p for p in HERE.glob("*.py") if p.name != "verify.py"}
    if args.stage.startswith("course"):
        files.add(HERE / "course_track.json")
    reused = {
        "research_20261118": ("protocol", "crop_experiment", "nyu_experiments", "stereo_experiment"),
        "research_directions_20261118": ("crop_camera", "right_view"),
        "research_round3_20261118": ("thin_cards", "video_events"),
        "part3": ("common", "stereo_pilots"),
        "part2": ("evaluate_nyu", "compare_video_depth"),
        "part3_development": ("dev_core", "stereo_complete", "stereo_develop"),
        "part3_continuation": ("calibration_models", "core", "structure_refine", "structure_continue",
                               "stereo_runtime", "video_runtime"),
    }
    files.update(TOOLS / parent / f"{name}.py" for parent, names in reused.items() for name in names)
    for file in sorted(files):
        snapshot = run / "source_snapshot" / file.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, snapshot)
    record = dict(stage=args.stage, status="running", pid=os.getpid(), started_utc=dev_core.stamp(),
                  command=sys.argv, source_sha256=fingerprints(sorted(files)))
    start = perf_counter()
    dev_core.dump(run / "run.json", record)
    try:
        if args.stage.startswith("nyu"):
            import nyu_cards
            result = nyu_cards.select_sites(run) if args.stage == "nyu-sites" else nyu_cards.evaluate(run, sites)
        else:
            import course_events
            if args.stage == "course-labels":
                result = course_events.freeze_labels(run, HERE / "course_track.json")
            else:
                result = course_events.evaluate(run, labels)
        dev_core.dump(run / "result.json", result)
        record["status"] = "completed"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter() - start)
        dev_core.dump(run / "run.json", record)
        event(args.stage, status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
