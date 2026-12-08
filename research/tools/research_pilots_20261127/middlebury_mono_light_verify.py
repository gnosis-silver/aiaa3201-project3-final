"""Recompute the published metric and edge scores from the Middlebury light case maps."""

import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

import cv2
import numpy as np


STAGE = "middlebury-mono-light"
KEYS = ("scene", "camera", "condition", "reference")
ARMS = ("original", "alternate", "global_render", "global_compensated", "local_edit")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def table(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {tuple(row[k] for k in fields): row for row in rows}
    assert len(out) == len(rows), path
    return out


def assert_close(record, key, value):
    assert isclose(float(record[key]), float(value), rel_tol=0, abs_tol=1e-9), (record, key, value)


def edges(depth, valid):
    logged = np.log(np.where(valid, depth, 1).astype(np.float64))
    return tuple(np.where(a & b, np.diff(logged, axis=axis), 0) for axis, a, b in
                 ((1, valid[:, :-1], valid[:, 1:]), (0, valid[:-1], valid[1:])))


def edge_scores(depth_edges, expected, cfg):
    radius = cfg["edge_tolerance_px"]
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    wanted, produced, matched, found = 0, 0, 0, 0
    for truth, pred in zip(expected, depth_edges, strict=True):
        for sign in (-1, 1):
            baseline = truth * sign >= np.log(cfg["edge_ratio"])
            current = pred * sign >= np.log(cfg["edge_ratio"])
            base_close = cv2.dilate(baseline.astype(np.uint8), kernel).astype(bool)
            pred_close = cv2.dilate(current.astype(np.uint8), kernel).astype(bool)
            wanted += int(baseline.sum())
            produced += int(current.sum())
            matched += int(np.count_nonzero(current & base_close))
            found += int(np.count_nonzero(baseline & pred_close))
    assert wanted > 0
    return dict(reference_edges=wanted, sensor_confirmed_edges=wanted, predicted_edges=produced,
                correct_predicted_edges=matched, found_reference_edges=found,
                found_sensor_confirmed_edges=found, recall=found / wanted)


def masks(target, links, archived, cfg):
    valid = np.isfinite(target)
    edge_pixels = np.zeros(target.shape, dtype=bool)
    horiz, vert = [np.abs(gradient) >= np.log(cfg["edge_ratio"]) for gradient in links]
    edge_pixels[:, 1:] |= horiz
    edge_pixels[:, :-1] |= horiz
    edge_pixels[1:, :] |= vert
    edge_pixels[:-1, :] |= vert
    span = 2 * cfg["edge_tolerance_px"] + 1
    band = cv2.dilate(edge_pixels.astype(np.uint8), np.ones((span, span), np.uint8)).astype(bool) & valid
    groups = dict(all=valid, under_2m=valid & (target < 2), above_4m=valid & (target >= 4),
                  boundary_band=band, interior=valid & ~band)
    groups["2_to_4m"] = valid & ~(groups["under_2m"] | groups["above_4m"])
    groups.update({label.removeprefix("mask_"): valid & archived[label] for label in archived.files if label.startswith("mask_")})
    return valid, groups


def check_case(archive, scene, meta, scores, boundary, cfg):
    mask = archive["mask_far_from_edit"]
    yy, xx = np.indices(mask.shape)
    x0, y0, x1, y1 = meta["photometry"]["patch_box_xyxy"]
    nearest_x, nearest_y = np.clip(xx, x0, x1 - 1), np.clip(yy, y0, y1 - 1)
    np.testing.assert_array_equal(mask, (xx - nearest_x) ** 2 + (yy - nearest_y) ** 2 >= cfg["outside_patch_margin_px"] ** 2)
    assert meta["photometry"]["unchanged_far_from_edit_rgb"] and not (mask & archive["mask_local_changed"]).any()
    assert mask.sum() == meta["photometry"]["unchanged_distant_rgb_pixels"]
    assert meta["registration"]["p95_original_grid_px"] <= cfg["registration_p95_px"]
    assert meta["registration"]["inliers"] >= cfg["registration_inliers"]
    a, b = [archive[f"reference_{name}"] for name in ("weighted", "nearest")]
    both = np.isfinite(a) & np.isfinite(b)
    equal_counts = {"weighted": np.isfinite(a).sum(), "nearest": np.isfinite(b).sum()}
    for name, count in equal_counts.items():
        assert count == meta["projection"][f"right_{name}_support"]
    assert both.sum() == meta["projection"]["common_right_support"]
    assert_close(meta["projection"], "right_reference_difference_p95_cm", np.quantile(np.abs(a[both] - b[both]), .95) * 100)
    for reference in ("weighted", "nearest"):
        target = archive[f"reference_{reference}"]
        links = edges(target, np.isfinite(target))
        valid, zones = masks(target, links, archive, cfg)
        for camera in ("auto", "registered"):
            baseline = archive[f"{camera}_original"].astype(np.float64)
            for condition in ARMS:
                p = archive[f"{camera}_{condition}"].astype(np.float64)
                identity = (scene, camera, condition, reference)
                received = boundary.pop(identity)
                score = edge_scores(edges(p, valid), links, cfg)
                for key, value in score.items():
                    assert_close(received, key, value)
                full_change = np.log(p) - np.log(baseline)
                avg = float(np.sum(full_change[valid]) / valid.sum())
                for area, chosen in zones.items():
                    row = scores.pop((*identity, area))
                    count = int(chosen.sum())
                    assert count == int(row["pixels"])
                    assert_close(row, "scale_pct", 100 * np.expm1(avg))
                    if count >= cfg["minimum_region_pixels"]:
                        t, q = target[chosen], p[chosen]
                        dm = q - t
                        change = full_change[chosen]
                        values = dict(absrel=np.sum(np.abs(dm) / t) / count, mae_cm=np.sum(np.abs(dm)) * 100 / count,
                                      signed_cm=np.sum(dm) * 100 / count,
                                      rms_log=np.linalg.norm(change) / np.sqrt(count),
                                      rms_after_scale=np.linalg.norm(change - avg) / np.sqrt(count))
                        for key, value in values.items():
                            assert_close(row, key, value)
                    else:
                        assert all(row[key] == "" for key in ("absrel", "mae_cm", "signed_cm", "rms_log", "rms_after_scale"))


def reproject_reference(dataset, scene, archive, receipt, cfg):
    files = {name: dataset / block / scene / name for block, name in (
        ("data", "calib.txt"), ("gt", "disp0GT.pfm"), ("gt", "mask0nocc.png"),
    )}
    root_key = "sources/datasets/middlebury-pilot"
    for path in files.values():
        assert receipt["input_sha256"][f"{root_key}/{path.relative_to(dataset).as_posix()}"] == sha(path)
    c = dict(line.split("=", 1) for line in files["calib.txt"].read_text(encoding="utf-8").splitlines() if "=" in line)
    width, height = int(c["width"]), int(c["height"])
    focal = float(c["cam0"].lstrip("[").split()[0])
    numerator = focal * (float(c["baseline"]) / 1000)
    offset = float(c["doffs"])
    magic, size, scale, body = files["disp0GT.pfm"].read_bytes().split(b"\n", 3)
    assert magic == b"Pf" and tuple(map(int, size.split())) == (width, height) and float(scale) != 0.
    d = np.frombuffer(body, dtype="<f4" if float(scale) < 0 else ">f4").reshape(height, width)[::-1].astype(np.float64)
    visibility = cv2.imread(str(files["mask0nocc.png"]), cv2.IMREAD_GRAYSCALE)
    yy, xx = np.where(np.isfinite(d) & (d > 0) & np.isin(visibility, [128, 255]))
    dz = d[yy, xx]
    coordinate = xx - dz
    low = np.floor(coordinate).astype(int)
    high = low + 1
    tests = {"weighted": (np.stack((low, high)), np.stack((high - coordinate, coordinate - low))),
             "nearest": (np.rint(coordinate).astype(int)[None], np.ones((1, len(coordinate))))}
    for name, (col, weights) in tests.items():
        branch, src = np.where((col >= 0) & (col < width) & (weights > 1e-6))
        positions = yy[src] * width + col[branch, src]
        order = np.lexsort((-dz[src], positions))
        pos, sample = positions[order], src[order]
        weight = weights[branch, src][order]
        groups, starts, counts = np.unique(pos, return_index=True, return_counts=True)
        front = np.repeat(dz[sample[starts]], counts)
        allow = (visibility[yy[sample], xx[sample]] == 255) & (front - dz[sample] <= cfg["reference_surface_disagreement_px"])
        mass = np.add.reduceat(weight * allow, starts)
        sum_d = np.add.reduceat(weight * allow * dz[sample], starts)
        covered = mass >= cfg["reference_minimum_splat_weight"]
        out = np.full((height, width), np.nan)
        out.ravel()[groups[covered]] = numerator / (sum_d[covered] / mass[covered] + offset)
        out[(out < .001) | (out > 10)] = np.nan
        np.testing.assert_allclose(archive[f"reference_{name}"], out, atol=1e-10, rtol=0)
    return 2


def verify(run, spec, dataset):
    cfg = read(spec)[STAGE]
    receipt = read(run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == STAGE
    assert receipt["source_sha256"][f"tools/research_pilots_20261127/{spec.name}"] == sha(spec)
    for path, digest in receipt["output_sha256"].items():
        assert sha(run / Path(path).name) == digest, path
    results = read(run / "result.json")
    score_rows, edge_rows = table(run / "metric-scores.csv", (*KEYS, "area")), table(run / "boundary-scores.csv", KEYS)
    counts = len(score_rows), len(edge_rows)
    assert results["inference_calls"] == len(cfg["pairs"]) * len(ARMS) * 2
    assert results["fixed_camera_rays_checked"] == len(cfg["pairs"]) * len(ARMS)
    projections = 0
    for scene, variant in cfg["pairs"].items():
        record = results["cases"][scene]
        assert record["alternate"] == variant
        with np.load(run / f"{scene}-score.npz", allow_pickle=False) as archive:
            check_case(archive, scene, record, score_rows, edge_rows, cfg)
            if dataset is not None:
                projections += reproject_reference(dataset, scene, archive, receipt, cfg)
    assert not score_rows and not edge_rows
    return dict(status="verified", scenes=len(results["cases"]), checked_score_rows=counts[0],
                checked_boundary_rows=counts[1], raw_reference_maps_recomputed=projections, run_sha256=sha(run / "run.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("middlebury_mono_light_spec.json"))
    parser.add_argument("--dataset", type=Path, help="optionally reproject the right references from the local trainQ files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.run, args.spec, args.dataset), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
