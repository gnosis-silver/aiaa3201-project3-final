"""Evaluate frozen task-specific scores at the 11 observed real right cameras."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import score_geometry
from assets import ASSETS, SCENES, decode_pfm
from stereo import calibration, depth_from_disparity
from geometry import Camera

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
base_geometry = score_geometry.base_geometry

QUERY_DIR = ROOT / "outputs/part3/round11-20261119/queries-004"
SCORE_RUN = ROOT / "outputs/part3/round11-20261119/score-006"
TOLERANCES = (.02, .05)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def camera_view(camera, center, label, baseline):
    return base_geometry.View(np.asarray(center, dtype=np.float64), np.eye(3, dtype=np.float64),
                              camera.fx, camera.fy, camera.cx, camera.cy,
                              camera.width, camera.height, label, baseline, 0.0)


def evaluate(output_folder: Path):
    frozen = read_json(QUERY_DIR / "queries.json")
    queries = {(row["scene"], int(row["query_id"])): row for row in frozen["boxes"]}
    images = {row["scene"]: row for row in frozen["images"]}
    predictions = []
    for scene in SCENES:
        scene_dir = ASSETS / scene
        disparity, header = decode_pfm((scene_dir / "disp0.pfm").read_bytes())
        height, width = disparity.shape
        if header["width"] != width or header["height"] != height:
            raise ValueError(f"Left PFM header mismatch for {scene}")
        calib = calibration(scene_dir / "calib.txt")
        if (calib["left"].width, calib["left"].height) != (width, height):
            if sorted((calib["left"].width, calib["left"].height)) != sorted((width, height)):
                raise ValueError(f"Calibration/raster mismatch for {scene}")
            calib["left"] = Camera(calib["left"].fx, calib["left"].fy, calib["left"].cx,
                                   calib["left"].cy, width, height)
            calib["right"] = Camera(calib["right"].fx, calib["right"].fy, calib["right"].cx,
                                    calib["right"].cy, width, height)
        expected_cameras = images[scene]["cameras"]
        for actual, expected in zip((calib["left"], calib["right"]), expected_cameras, strict=True):
            for name in ("fx", "fy", "cx", "cy", "width", "height"):
                if not np.isclose(getattr(actual, name), expected[name], rtol=0.0, atol=1e-9):
                    raise ValueError(f"Frozen calibration mismatch {scene}/{name}")
        baseline = calib["baseline_m"]
        if not np.isclose(baseline, images[scene]["baseline_m"], rtol=0.0, atol=1e-12):
            raise ValueError(f"Frozen baseline mismatch for {scene}")
        left_depth = depth_from_disparity(disparity, calib)
        source_view = camera_view(calib["left"], (0.0, 0.0, 0.0), "left_reference", 0.0)
        observed_right = camera_view(calib["right"], (baseline, 0.0, 0.0), "observed_right", baseline)
        projected_depth = score_geometry.reprojected_depth(
            score_geometry.measured_points(source_view, left_depth), observed_right
        )

        for query_id in range(81):
            pose = queries[(scene, query_id)]
            box = base_geometry.Box(tuple(pose["box"]["low"]), tuple(pose["box"]["high"]))
            right_box = base_geometry.Box(tuple(pose["right_box"]["low"]), tuple(pose["right_box"]["high"]))
            expected_box = base_geometry.Box(
                (box.low[0]-baseline, box.low[1], box.low[2]),
                (box.high[0]-baseline, box.high[1], box.high[2]),
            )
            if not np.allclose(expected_box.low, right_box.low, rtol=0.0, atol=1e-12) or not np.allclose(
                expected_box.high, right_box.high, rtol=0.0, atol=1e-12
            ):
                raise ValueError(f"Frozen right box mismatch for {scene}/{query_id}")
            source_coverage = score_geometry.source_valid_fraction(left_depth, source_view, box)
            for tolerance in TOLERANCES:
                components = score_geometry.prediction_scores(
                    source_view, left_depth, box, observed_right, projected_depth, tolerance
                )
                predictions.append(dict(
                    scene=scene,
                    query_id=query_id,
                    size_name=pose["size_name"],
                    center_depth_m=pose["center_depth_m"],
                    baseline_m=baseline,
                    tolerance_m=tolerance,
                    **components,
                    first_view_valid_fraction=source_coverage,
                ))
        print(f"scored {scene} 81 poses", flush=True)

    pairs = {
        (row["scene"], int(row["query_id"]), float(row["tolerance_m"])): row
        for row in read_csv(SCORE_RUN / "paired_views.csv")
    }
    views = {
        (row["scene"], int(row["query_id"]), float(row["tolerance_m"]), row["view"]): row
        for row in read_csv(SCORE_RUN / "per_view.csv")
    }
    results = []
    for prediction in predictions:
        key = (prediction["scene"], prediction["query_id"], prediction["tolerance_m"])
        pair = pairs[key]
        left = views[(*key, "left")]
        right = views[(*key, "right")]
        left_state, right_state = pair["left_state"], pair["right_state"]
        if left_state != left["supported_state"] or right_state != right["supported_state"]:
            raise ValueError(f"Frozen paired/per-view state mismatch for {key}")
        right_rays = int(right["supported_rays"])
        if prediction["target_rays"] != right_rays:
            raise ValueError(f"Prediction and reference footprint size differ for {key}")
        left_unknown = left_state == "unknown"
        results.append(dict(
            **prediction,
            right_reference_valid_fraction=1-int(right["supported_invalid_pixels"])/right_rays,
            right_clear_evidence_fraction=int(right["supported_clear_pixels"])/right_rays,
            right_hit_evidence_fraction=int(right["supported_hit_pixels"])/right_rays,
            left_state=left_state,
            right_state=right_state,
            left_unknown=left_unknown,
            new_collision=left_unknown and right_state == "hit",
            new_clear=left_unknown and right_state == "clear",
        ))

    target = output_folder / "real_per_pose.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return dict(scenes=len(SCENES), poses_per_scene=81, pose_count=len(queries),
                tolerances=list(TOLERANCES), rows=len(results),
                scoring_source="left disp0 structural-light reference depth only",
                outcomes="frozen round 11 paired-view state ledger")
