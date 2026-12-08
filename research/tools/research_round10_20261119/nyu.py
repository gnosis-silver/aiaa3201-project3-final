"""Freeze camera-space queries and compare NYUv2 first-surface decisions."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS/"research_20261118"))

from protocol import CI, DATA, DEVELOPMENT, ROOT, current_depth, cv_tables, dev_core, document, event, fingerprints, scene_sample
from geometry import Box, Camera, CLEAR, HIT, STATES, UNKNOWN, evidence, footprint

import h5py
import numpy as np

ROUND8 = ROOT/"outputs/part3/round8-20261119"
CAMERA_SOURCE = ROOT/"sources/repositories/unidepth/unidepth/datasets/nyuv2.py"
CAMERA_COMMIT = "8d8cfe4c7ee15297099983607febf0d4f32eb3d6"
CAMERA_SHA256 = "3196294c7e8dc14ba75b391530cc8d561ab4bf2f115d667b9755d37b88c377ca"
CROP = (CI[0].start, CI[0].stop, CI[1].start, CI[1].stop)
SIZES = {"small": (.28, .22, .24), "large": (.48, .36, .36)}
Z_LEVELS = (1.25, 1.8, 2.5, 3.3, 4.5)
XS = (140, 230, 320, 410, 500)
YS = (140, 240, 360)
TOLERANCES = (.02, .05)
SOURCES = ("reference", "sensor", "unidepth", "calibrated")


def read_camera():
    tree = ast.parse(CAMERA_SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NYUv2Depth")
    assignment = next(node for node in cls.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "CAM_INTRINSIC" for t in node.targets))
    k = np.array(ast.literal_eval(assignment.value.values[0].args[0]))
    assert np.array_equal(k[2], [0., 0., 1.]) and k[0, 1] == k[1, 0] == 0.
    return Camera(float(k[0,0]), float(k[1,1]), float(k[0,2]), float(k[1,2]), 640, 480)


def fixed_boxes(camera):
    accepted = []
    for (size_name, size), z, v, u in product(SIZES.items(), Z_LEVELS, YS, XS):
        box = Box.centered(camera.at_depth(u, v, z), size)
        area = footprint(camera, box, CROP)
        if not area.fully_visible:
            continue
        rows, cols = area.center
        assert area.inside[rows, cols]
        accepted.append(dict(query_id=len(accepted), size_name=size_name, size_m=size,
                             u=u, v=v, center_depth_m=z, box=asdict(box), rays=int(area.inside.sum())))
    return accepted


def inputs(images):
    prior_dir = ROUND8/"score-001"
    prior = document(prior_dir/"result.json")["input_sha256"]
    known_inputs = (prior_dir/"result.json", ROUND8/"DELIVERY_QA.json", CAMERA_SOURCE)
    retained = {k: v for k,v in prior.items() if not k.endswith(".npy")}
    for i in images:
        path = (DEVELOPMENT/"raw_predictions"/f"{i:04}.npy").relative_to(ROOT).as_posix()
        retained[path] = prior[path]
    current = fingerprints([*(ROOT/path for path in retained), *known_inputs])
    assert all(current[k] == v for k,v in retained.items())
    qa = document(known_inputs[1])
    assert qa["status"] == "passed"
    assert current[known_inputs[0].relative_to(ROOT).as_posix()] == qa["published_sha256"][known_inputs[0].relative_to(ROOT).as_posix()]
    assert current[CAMERA_SOURCE.relative_to(ROOT).as_posix()] == CAMERA_SHA256
    return current


def freeze(out):
    ids, scenes, folds, _, _ = cv_tables()
    chosen = scene_sample(ids, scenes, folds, len({scenes[i] for i in ids}))
    dev_core.legacy.assert_development(chosen)
    assert len(chosen) == len({scenes[i] for i in chosen}) == 249
    receipt = inputs(chosen)
    camera = read_camera()
    boxes = fixed_boxes(camera)
    roster = sorted(chosen)
    queries = dict(camera=asdict(camera), camera_source=dict(commit=CAMERA_COMMIT, file=CAMERA_SOURCE.relative_to(ROOT).as_posix(),
                                                              sha256=CAMERA_SHA256), observation_crop=CROP,
                   tolerances_m=TOLERANCES, boxes=boxes,
                   images=[dict(id=i, scene=scenes[i], fold=folds[i]) for i in roster])
    dev_core.dump(out/"queries.json", queries)
    return dict(input_sha256=receipt, images=len(roster), scenes=len(roster), boxes_per_image=len(boxes),
                queries_sha256=dev_core.legacy.sha(out/"queries.json"))


def score(out, frozen, synthetic):
    synth = document(synthetic/"result.json")
    assert all(synth[key] for key in ("geometry_checked", "identical_occluded_observations", "identical_subpixel_observations"))
    assert document(synthetic/"run.json")["status"] == "completed"
    frozen_run = document(frozen/"run.json")
    assert frozen_run["status"] == "completed"
    declared = document(frozen/"result.json")
    queries_path = frozen/"queries.json"
    assert dev_core.legacy.sha(queries_path) == declared["queries_sha256"]
    queries = document(queries_path)
    ids = [img["id"] for img in queries["images"]]
    dev_core.legacy.assert_development(ids)
    receipt = inputs(ids)
    assert receipt == declared["input_sha256"]
    receipt.update(fingerprints([queries_path, frozen/"result.json", frozen/"run.json", synthetic/"result.json", synthetic/"run.json"]))
    _, scenes, folds, models, history = cv_tables()
    assert len(ids) == len({scenes[i] for i in ids}) == declared["scenes"] == 249
    camera = Camera(**queries["camera"])
    areas = [footprint(camera, Box(**q["box"]), CROP) for q in queries["boxes"]]
    assert all(area.fully_visible and area.inside.sum() == q["rays"] for area,q in zip(areas, queries["boxes"], strict=True))
    rows, same_ray_rows = [], []
    with h5py.File(DATA, "r") as data:
        for count, img in enumerate(queries["images"], 1):
            i, scene, fold = (img[key] for key in ("id", "scene", "fold"))
            assert scene == scenes[i] and fold == folds[i]
            rgb = data["images"][i].transpose(2,1,0) if models[str(fold)]["risk_strict"].get("requires_rgb") else None
            raw = dev_core.legacy.pred(i)
            corrected, _ = current_depth(raw, i, folds, models, rgb)
            adjusted = np.clip(corrected, .001, 10.)
            filled, sensor = data["depths"][i].T, data["rawDepths"][i].T
            full_stats = dev_core.legacy.evaluate_image(adjusted, filled)
            assert all(abs(full_stats[k]-float(history[i][k])) < 1e-12 for k in ("AbsRel", "RMSE", "delta1"))
            depths = (filled, sensor, np.clip(raw, .001, 10.), adjusted)
            for entry, area in zip(queries["boxes"], areas, strict=True):
                identity = dict(id=i, scene=scene, fold=fold, query_id=entry["query_id"], size_name=entry["size_name"],
                                u=entry["u"], v=entry["v"], center_depth_m=entry["center_depth_m"])
                for eps in TOLERANCES:
                    item = {}
                    for source, depth in zip(SOURCES, depths, strict=True):
                        stats, inside, through = evidence(depth, area, eps, sensor_support=source == "sensor")
                        item[source] = (stats, inside, through)
                        rows.append(dict(**identity, tolerance_m=eps, source=source, **stats))
                    ref, ref_hit, ref_clear = item["reference"]
                    support, sensor_hit, sensor_clear = item["sensor"]
                    supported = ref_hit & sensor_hit
                    block = bool(np.any(supported[:-1,:-1] & supported[1:,:-1] & supported[:-1,1:] & supported[1:,1:]))
                    both_clear = ref["state"] == support["state"] == CLEAR
                    record = dict(**identity, tolerance_m=eps, shared_hit_pixels=int(supported.sum()),
                                  shared_hit_block_2x2=block, shared_clear=both_clear)
                    for source in ("unidepth", "calibrated"):
                        _, matched, passed = item[source]
                        record[f"{source}_hit_on_supported"] = int((matched & supported).sum())
                        record[f"{source}_clear_on_supported"] = int((passed & supported).sum())
                    same_ray_rows.append(record)
            if count % 40 == 0:
                event("nyu_placements_scored", images=count)
    dev_core.csvout(out/"per_placement.csv", rows)
    dev_core.csvout(out/"sensor_agreement.csv", same_ray_rows)
    return dict(input_sha256=receipt, images=len(ids), boxes_per_image=len(areas), tolerance_count=len(TOLERANCES),
                rows=len(rows), paired_support_rows=len(same_ray_rows), previous_calibration_scores_verified=True)
