"""Run the paired synthetic study or the frozen real-scene score evaluation."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOLS = ROOT / "tools"
sys.path[:0] = [str(TOOLS / "research_round11_20261119"),
                str(TOOLS / "research_20261118"),
                str(TOOLS / "research_round10_20261119")]

from protocol import dev_core, document, event, fingerprints

OUTPUT = ROOT / "outputs/part3/round14-20261119"
ROUND11 = ROOT / "outputs/part3/round11-20261119"
ROUND12_TOOLS = TOOLS / "research_round12_20261119"
ROUND12_RUN = ROOT / "outputs/part3/round12-20261119/synthetic-002"
SOURCE_PATHS = [HERE / name for name in ("PROTOCOL.md", "run.py", "score_geometry.py", "synthetic.py",
                                          "real.py", "analyze.py", "verify.py")]
SOURCE_PATHS += [
    TOOLS / path for path in (
        Path("research_round12_20261119/geometry.py"),
        Path("research_round12_20261119/synthetic.py"),
        Path("research_round11_20261119/assets.py"),
        Path("research_round11_20261119/stereo.py"),
        Path("research_round10_20261119/geometry.py"),
        Path("research_round10_20261119/nyu.py"),
        Path("research_20261118/protocol.py"),
        Path("part3_continuation/calibration_models.py"),
        Path("part3_development/dev_core.py"),
        Path("part3/common.py"),
        Path("part2/evaluate_nyu.py"),
    )
]


def load_owned(name: str):
    path = HERE / f"{name}.py"
    spec = spec_from_file_location(f"round14_{name}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def input_paths(stage: str):
    if stage == "synthetic":
        return [ROUND12_RUN / "result.json", ROUND12_RUN / "run.json",
                ROUND12_TOOLS / "PROTOCOL.md", ROUND12_TOOLS / "synthetic.py"]
    assets = ROOT / "sources/datasets/middlebury-mobile-2021"
    paths = [
        ROUND11 / "queries-004/queries.json", ROUND11 / "queries-004/result.json", ROUND11 / "queries-004/run.json",
        ROUND11 / "assets-002/assets.json", ROUND11 / "assets-002/result.json", ROUND11 / "assets-002/run.json",
        ROUND11 / "score-006/paired_views.csv", ROUND11 / "score-006/per_view.csv",
        ROUND11 / "score-006/result.json", ROUND11 / "score-006/run.json",
        ROUND11 / "DELIVERY_QA.json", ROUND12_RUN / "result.json", ROUND12_RUN / "run.json",
        ROOT / "sources/web-evidence/2026-11-19-middlebury-mobile-right-disparity.md",
    ]
    for scene in ("artroom1", "bandsaw1", "chess1", "curule1", "ladder1", "octogons1",
                  "pendulum1", "podium1", "skates1", "skiboots1", "traproom1"):
        paths.extend((assets / scene / "disp0.pfm", assets / scene / "calib.txt"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("synthetic", "real"), required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt number must be positive")
    if args.stage == "real":
        synthetic_run = OUTPUT / f"synthetic-{args.attempt:03}/run.json"
        if not synthetic_run.is_file() or document(synthetic_run)["status"] != "completed":
            raise ValueError("Complete the synthetic stage for this attempt before real-scene scoring")
    folder = OUTPUT / f"{args.stage}-{args.attempt:03}"
    folder.mkdir(parents=True)
    record = dict(status="running", stage=args.stage, pid=os.getpid(), started_utc=dev_core.stamp(),
                  python=sys.executable, command=sys.argv)
    dev_core.dump(folder / "run.json", record)
    started = perf_counter()
    try:
        sources = sorted(set(SOURCE_PATHS))
        inputs = sorted(set(input_paths(args.stage)))
        for path in sources + inputs:
            if not path.is_file():
                raise FileNotFoundError(path)
        for source in sources:
            target = folder / "source_snapshot" / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        record["source_sha256"] = fingerprints(sources)
        record["input_sha256"] = fingerprints(inputs)

        result = load_owned(args.stage).evaluate(folder)
        result["input_sha256"] = record["input_sha256"]
        dev_core.dump(folder / "result.json", result)
        outputs = sorted(path for path in folder.iterdir() if path.is_file() and path.name != "run.json")
        record["output_sha256"] = fingerprints(outputs)
        record["status"] = "completed"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter()-started)
        dev_core.dump(folder / "run.json", record)
        event("round14_stage", run_stage=args.stage, status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
