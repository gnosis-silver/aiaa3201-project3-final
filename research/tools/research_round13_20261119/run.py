"""Score first-view geometry at the 11 already observed right-camera poses."""
from __future__ import annotations

import argparse
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROUND11 = TOOLS / "research_round11_20261119"
ROUND10 = TOOLS / "research_round10_20261119"
sys.path[:0] = [str(ROUND11), str(TOOLS / "research_20261118"), str(ROUND10)]

from protocol import ROOT, dev_core, document, event, fingerprints
from assets import ASSETS, SCENES, decode_pfm, parse_header
from stereo import calibration, depth_from_disparity
from geometry import Box, Camera

spec = spec_from_file_location("round13_geometry", TOOLS / "research_round12_20261119" / "geometry.py")
round12_geometry = module_from_spec(spec)
sys.modules[spec.name] = round12_geometry
spec.loader.exec_module(round12_geometry)

QUERIES = ROOT / "outputs/part3/round11-20261119/queries-004"
ASSET_RUN = ROOT / "outputs/part3/round11-20261119/assets-002"
SCORE11 = ROOT / "outputs/part3/round11-20261119/score-006"
OUTPUT = ROOT / "outputs/part3/round13-20261119"
TOLERANCES = (0.02, 0.05)

SOURCE_PATHS = [
    HERE / name for name in ("PROTOCOL.md", "run.py", "analyze.py", "verify.py")
]
SOURCE_PATHS += [
    TOOLS / name for name in (
        Path("research_round12_20261119/geometry.py"),
        Path("research_round11_20261119/assets.py"),
        Path("research_round11_20261119/stereo.py"),
        Path("research_round10_20261119/geometry.py"),
        Path("research_20261118/protocol.py"),
        Path("research_round10_20261119/nyu.py"),
        Path("part3_development/dev_core.py"),
        Path("part3/common.py"),
        Path("part3_development/stereo_develop.py"),
    )
]


def load_owned(name: str):
    path = HERE / f"{name}.py"
    owned_spec = spec_from_file_location(f"round13_{name}", path)
    module = module_from_spec(owned_spec)
    sys.modules[owned_spec.name] = module
    owned_spec.loader.exec_module(module)
    return module


def csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def tol_key(value: float) -> str:
    return f"{value:.2f}"


def validate_calibration(actual: dict, expected: dict, width: int, height: int, path: Path) -> dict:
    if (actual["left"].width, actual["left"].height) != (width, height):
        declared = (actual["left"].width, actual["left"].height)
        if sorted(declared) != sorted((width, height)):
            raise ValueError(f"Calibration/raster mismatch for {path}: {declared} vs {(width, height)}")
        actual["left"] = replace(actual["left"], width=width, height=height)
        actual["right"] = replace(actual["right"], width=width, height=height)
    cameras = expected["cameras"]
    for actual_camera, expected_camera in zip((actual["left"], actual["right"]), cameras, strict=True):
        for field in ("fx", "fy", "cx", "cy", "width", "height"):
            if not np.isclose(getattr(actual_camera, field), expected_camera[field], rtol=0.0, atol=1e-9):
                raise ValueError(f"Frozen camera mismatch {path}: {field}")
    if not np.isclose(actual["baseline_m"], expected["baseline_m"], rtol=0.0, atol=1e-12):
        raise ValueError(f"Frozen baseline mismatch {path}")
    return actual


def camera_view(camera: Camera, center: tuple[float, float, float], label: str, radius: float):
    return round12_geometry.View(
        np.asarray(center, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        camera.fx,
        camera.fy,
        camera.cx,
        camera.cy,
        camera.width,
        camera.height,
        label,
        radius,
        0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt number must be positive")

    query_run = QUERIES
    assets_run = ASSET_RUN
    score_run = SCORE11
    for folder in (query_run, assets_run, score_run):
        if document(folder / "run.json")["status"] != "completed":
            raise ValueError(f"Input run is incomplete: {folder}")

    frozen = document(query_run / "queries.json")
    queries = {(item["scene"], int(item["query_id"])): item for item in frozen["boxes"]}
    if len(queries) != 891 or set({scene for scene, _ in queries}) != set(SCENES):
        raise ValueError("Expected 891 frozen queries across the 11 registered scenes")
    if any(sum(scene == name for scene, _ in queries) != 81 for name in SCENES):
        raise ValueError("Each scene must have the same 81 frozen poses")

    paired_path = score_run / "paired_views.csv"
    per_view_path = score_run / "per_view.csv"
    paired_rows = csv_rows(paired_path)
    per_view_rows = csv_rows(per_view_path)
    paired = {
        (row["scene"], int(row["query_id"]), float(row["tolerance_m"])): row
        for row in paired_rows
    }
    views = {
        (row["scene"], int(row["query_id"]), float(row["tolerance_m"]), row["view"]): row
        for row in per_view_rows
    }
    if len(paired) != 1782 or len(views) != 3564:
        raise ValueError("Round 11 frozen state ledgers have unexpected row counts")

    folder = OUTPUT / f"observed-right-{args.attempt:03}"
    folder.mkdir(parents=True)
    record = dict(status="running", stage="observed_right_geometry_score", pid=os.getpid(),
                  started_utc=dev_core.stamp(), python=sys.executable, command=sys.argv)
    dev_core.dump(folder / "run.json", record)
    started = perf_counter()
    try:
        sources = [*SOURCE_PATHS]
        inputs = [
            query_run / "queries.json", query_run / "result.json", query_run / "run.json",
            assets_run / "assets.json", assets_run / "result.json", assets_run / "run.json",
            score_run / "paired_views.csv", score_run / "per_view.csv", score_run / "result.json",
            score_run / "run.json", ROOT / "outputs/part3/round11-20261119/DELIVERY_QA.json",
        ]
        for scene in SCENES:
            scene_dir = ASSETS / scene
            inputs.extend((scene_dir / "disp0.pfm", scene_dir / "disp1.pfm", scene_dir / "calib.txt"))
        sources = sorted(set(sources))
        inputs = sorted(set(inputs))
        for source in sources:
            if not source.is_file():
                raise FileNotFoundError(source)
            target = folder / "source_snapshot" / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        record["source_sha256"] = fingerprints(sources)
        record["input_sha256"] = fingerprints(inputs)

        results = []
        image_calibrations = {item["scene"]: item for item in frozen["images"]}
        for scene in SCENES:
            scene_dir = ASSETS / scene
            left_disparity, left_header = decode_pfm((scene_dir / "disp0.pfm").read_bytes())
            right_width, right_height, _ = parse_header((scene_dir / "disp1.pfm").read_bytes())[:3]
            height, width = left_disparity.shape
            if (left_header["width"], left_header["height"]) != (width, height):
                raise ValueError(f"PFM header mismatch for {scene}/disp0.pfm")
            if (right_width, right_height) != (width, height):
                raise ValueError(f"PFM header mismatch for {scene}/disp1.pfm")
            calib = validate_calibration(
                calibration(scene_dir / "calib.txt"), image_calibrations[scene], width, height,
                scene_dir / "calib.txt",
            )
            left_view = camera_view(calib["left"], (0.0, 0.0, 0.0), "left_reference", 0.0)
            right_view = camera_view(calib["right"], (calib["baseline_m"], 0.0, 0.0),
                                     "observed_right", calib["baseline_m"])
            left_depth = depth_from_disparity(left_disparity, calib)

            for query_id in range(81):
                pose = queries[(scene, query_id)]
                box = Box(tuple(pose["box"]["low"]), tuple(pose["box"]["high"]))
                right_box = Box(tuple(pose["right_box"]["low"]), tuple(pose["right_box"]["high"]))
                projected_box = Box(
                    tuple(value - calib["baseline_m"] if index == 0 else value
                          for index, value in enumerate(box.low)),
                    tuple(value - calib["baseline_m"] if index == 0 else value
                          for index, value in enumerate(box.high)),
                )
                for actual, expected in zip((projected_box.low, projected_box.high),
                                            (right_box.low, right_box.high), strict=True):
                    if not np.allclose(actual, expected, rtol=0.0, atol=1e-12):
                        raise ValueError(f"Right box pose mismatch for {scene}/{query_id}")

                for tolerance in TOLERANCES:
                    pair = paired[(scene, query_id, tolerance)]
                    left_state = views[(scene, query_id, tolerance, "left")]["supported_state"]
                    right_state = views[(scene, query_id, tolerance, "right")]["supported_state"]
                    if pair["left_state"] != left_state or pair["right_state"] != right_state:
                        raise ValueError(f"Frozen paired/per-view state mismatch for {scene}/{query_id}/{tolerance}")
                    if not np.isclose(float(pair["tolerance_m"]), tolerance, atol=1e-12):
                        raise ValueError(f"Tolerance mismatch for {scene}/{query_id}")

                    score = round12_geometry.plan_score(
                        left_view, left_depth, box, right_view, margin=tolerance, splat_radius=3
                    )
                    left_stats = views[(scene, query_id, tolerance, "left")]
                    right_stats = views[(scene, query_id, tolerance, "right")]
                    rays = int(right_stats["supported_rays"])
                    invalid = int(right_stats["supported_invalid_pixels"])
                    right_known = rays - invalid
                    new_hit = pair["left_unknown_right_hit"] == "True"
                    new_clear = pair["left_unknown_right_clear"] == "True"
                    results.append(dict(
                        scene=scene,
                        query_id=query_id,
                        size_name=pose["size_name"],
                        center_depth_m=pose["center_depth_m"],
                        baseline_m=calib["baseline_m"],
                        tolerance_m=tolerance,
                        predicted_unoccluded_fraction=score["score"],
                        predicted_total_rays=score["predicted_rays"],
                        predicted_blocked_rays=score["predicted_blocked"],
                        left_occluder_points=score["source_occluder_points"],
                        left_state=left_state,
                        right_state=right_state,
                        left_unknown_right_resolved=pair["left_unknown_right_resolved"],
                        new_collision=new_hit,
                        new_clear=new_clear,
                        right_reference_valid_fraction=right_known / rays if rays else 0.0,
                        right_reference_valid_rays=right_known,
                        right_query_rays=rays,
                        left_reference_hit_pixels=int(left_stats["supported_hit_pixels"]),
                        left_reference_invalid_pixels=int(left_stats["supported_invalid_pixels"]),
                    ))
            event("observed_right_scored", scene=scene, poses=81)

        expected_keys = {(scene, query_id, tolerance) for scene, query_id in queries for tolerance in TOLERANCES}
        result_keys = {(row["scene"], row["query_id"], row["tolerance_m"]) for row in results}
        if result_keys != expected_keys or len(results) != 1782:
            raise ValueError("Scored rows do not match the frozen query/tolerance roster")
        dev_core.csvout(folder / "per_pose.csv", results)
        result = dict(
            scene_count=len(SCENES),
            poses_per_scene=81,
            pose_count=len(queries),
            tolerance_count=len(TOLERANCES),
            scored_rows=len(results),
            source_depth="left disp0 structural-light reference depth only",
            outcome="right supported state from frozen round 11 reference ledger",
            actual_right_pose="calibrated parallel camera translated by baseline_m",
            input_sha256=record["input_sha256"],
        )
        dev_core.dump(folder / "result.json", result)
        record["output_sha256"] = fingerprints([folder / "per_pose.csv", folder / "result.json"])
        record["status"] = "completed"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(), elapsed_s=perf_counter() - started)
        dev_core.dump(folder / "run.json", record)
        event("round13_observed_right", status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
