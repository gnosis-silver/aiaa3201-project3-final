"""Freeze image point pairs and measure their 3D lengths from axial depth."""
from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research_round10_20261119"))
import nyu

ROOT = nyu.ROOT
OUTPUT = ROOT / "outputs/part3/round15-20261119"
ROUND10 = ROOT / "outputs/part3/round10-20261119"
INPUT_QUERIES = ROUND10 / "queries-001/queries.json"
CLASSES = ("near_planar", "depth_step")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def candidate_pairs():
    ymin, ymax, xmin, xmax = nyu.CROP
    pairs = []
    for v, u, axis, separation in product(
        range(80, 417, 48), range(80, 561, 48), ("horizontal", "vertical"), (24, 72, 144)
    ):
        end_u = u + (separation if axis == "horizontal" else 0)
        end_v = v + (separation if axis == "vertical" else 0)
        if end_u + 2 < xmax and end_v + 2 < ymax:
            assert u - 2 >= xmin and v - 2 >= ymin
            pairs.append(dict(pair_id=len(pairs), axis=axis, separation_px=separation,
                              u_a=u, v_a=v, u_b=end_u, v_b=end_v))
    return pairs


def sampling_grid(pairs):
    start = np.array([(row["u_a"], row["v_a"]) for row in pairs])
    end = np.array([(row["u_b"], row["v_b"]) for row in pairs])
    step = (end-start)//24
    perp = (step[:, ::-1] > 0).astype(np.intp)
    line = start[:, None, :] + np.arange(25)[None, :, None]*step[:, None, :]
    strips = line[:, :, None, :] + np.arange(-2, 3)[None, None, :, None]*perp[:, None, None, :]
    dv, du = np.mgrid[-2:3, -2:3].reshape(2, -1)
    neighborhoods = np.stack((start, end), axis=1)[:, :, None, :] + np.column_stack((du, dv))
    return strips, neighborhoods


def classify(reference, strips, neighborhoods):
    strip_depth = reference[strips[..., 1], strips[..., 0]].astype(np.float64)
    valid_line = nyu.dev_core.legacy.valid_gt(strip_depth).all(axis=(1, 2))
    safe_strip = np.where(valid_line[:, None, None], strip_depth, 1.0)
    along = np.linspace(-1, 1, 25)[None, :, None]
    across_strip = np.arange(-2, 3)[None, None, :]
    inverse = 1 / safe_strip
    plane = (
        inverse.mean(axis=(1, 2), keepdims=True)
        + (inverse*along).mean(axis=(1, 2), keepdims=True)/np.mean(along**2)*along
        + (inverse*across_strip).mean(axis=(1, 2), keepdims=True)/np.mean(across_strip**2)*across_strip
    )
    with np.errstate(divide="ignore"):
        planar_depth = np.where(plane > 0, 1/plane, np.inf)
    plane_residual = np.max(np.abs(safe_strip - planar_depth), axis=(1, 2))
    median = np.median(safe_strip, axis=2)
    jump = np.diff(median, axis=1)
    greatest = np.argmax(np.abs(jump), axis=1)
    index = np.arange(len(strips))
    strongest = jump[index, greatest]
    secondary = np.partition(np.abs(jump), -2, axis=1)[:, -2]
    strong_view = (safe_strip[index, greatest+1] - safe_strip[index, greatest])*np.sign(strongest[:, None])
    difference = safe_strip[:, -1, 2] - safe_strip[:, 0, 2]
    endpoint_depth = reference[neighborhoods[..., 1], neighborhoods[..., 0]].astype(np.float64)
    endpoint_valid = nyu.dev_core.legacy.valid_gt(endpoint_depth).all(axis=(1, 2))
    smooth_endpoint = (np.ptp(endpoint_depth, axis=2) <= .08).all(axis=1)
    planar = valid_line & endpoint_valid & smooth_endpoint & (plane_residual <= .03) & (np.abs(strongest) <= .08)
    across = (
        valid_line & endpoint_valid & smooth_endpoint & (np.abs(difference) >= .25)
        & (greatest >= 4) & (greatest <= 19) & (secondary <= .08)
        & (strongest*np.sign(difference) >= np.maximum(.18, .60*np.abs(difference)))
        & (np.sum(strong_view >= .12, axis=1) >= 4)
    )
    assert not np.any(planar & across)
    return valid_line, planar, across


def cohort():
    depth_source = nyu.document(INPUT_QUERIES)
    camera = nyu.read_camera()
    assert vars(camera) == depth_source["camera"]
    assert tuple(depth_source["observation_crop"]) == nyu.CROP
    cohort = depth_source["images"]
    assert len(cohort) == len({row["scene"] for row in cohort}) == 249
    nyu.dev_core.legacy.assert_development([row["id"] for row in cohort])
    return camera, cohort


def freeze(folder, camera, images):
    pairs = candidate_pairs()
    strips, neighborhoods = sampling_grid(pairs)
    records = []
    counts = []
    with h5py.File(nyu.DATA, "r") as data:
        assert data["depths"].shape[1:] == (camera.width, camera.height)
        for image in images:
            reference = data["depths"][image["id"]].T
            valid, planar, across = classify(reference, strips, neighborhoods)
            for index in np.flatnonzero(planar | across):
                records.append(dict(**image, group=CLASSES[0] if planar[index] else CLASSES[1],
                                    **pairs[index]))
            counts.append(dict(**image, candidates=len(pairs), invalid_reference=int((~valid).sum()),
                               near_planar=int(planar.sum()), depth_step=int(across.sum()),
                               other=int((valid & ~(planar | across)).sum())))
    nyu.dev_core.csvout(folder / "pair_roster.csv", records)
    nyu.dev_core.csvout(folder / "selection_counts.csv", counts)
    frozen = nyu.fingerprints([folder / "pair_roster.csv", folder / "selection_counts.csv"])
    nyu.dev_core.dump(folder / "freeze.json", dict(
        camera=vars(camera), sampled_images=len(images), candidates_per_image=len(pairs),
        selected=len(records), selection_inputs="NYUv2 filled reference and fixed image roster",
        cohort_sha256=nyu.fingerprints([INPUT_QUERIES]), output_sha256=frozen,
    ))
    return records


def rays(camera, u, v):
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    return np.stack(((u-camera.cx)/camera.fx, (v-camera.cy)/camera.fy, np.ones_like(u)), axis=-1)


def measure(ray_a, ray_b, z_a, z_b, estimate_a, estimate_b):
    """Exact signed length-error contributions from the two endpoint shifts."""
    reference = z_b[..., None]*ray_b - z_a[..., None]*ray_a
    estimated = estimate_b[..., None]*ray_b - estimate_a[..., None]*ray_a
    reference_length = np.linalg.norm(reference, axis=-1)
    estimated_length = np.linalg.norm(estimated, axis=-1)
    direction = (estimated+reference) / (estimated_length+reference_length)[..., None]
    error_a, error_b = estimate_a-z_a, estimate_b-z_b
    ray_a_projection = np.sum(ray_a*direction, axis=-1)
    ray_b_projection = np.sum(ray_b*direction, axis=-1)
    signed_a = -error_a*ray_a_projection
    signed_b = error_b*ray_b_projection
    common = (error_a+error_b)*.5*(ray_b_projection-ray_a_projection)
    differential = (error_b-error_a)*.5*(ray_b_projection+ray_a_projection)
    assert np.allclose(signed_a+signed_b, estimated_length-reference_length, rtol=0, atol=1e-12)
    assert np.allclose(common+differential, estimated_length-reference_length, rtol=0, atol=1e-12)
    return dict(
        length=estimated_length, reference_length=reference_length, signed_error=estimated_length-reference_length,
        endpoint_a=signed_a, endpoint_b=signed_b, common=common, differential=differential,
    )


def synthetic(folder, camera):
    planar = (np.array((-.10, 0, 2.0)), np.array((.10, 0, 2.0)))
    stepped = (np.array((-.10, 0, 2.0)), np.array((.15, .05, 3.0)))
    rows = []
    for name, (a, b), (ea, eb) in (
        ("plane_same_sign", planar, (.08, .08)),
        ("plane_opposite_signs", planar, (.08, -.08)),
        ("step_common_error", stepped, (.16, .16)),
        ("step_smaller_errors", stepped, (.04, -.04)),
    ):
        pixels = camera.project(np.stack((a, b)))
        qa, qb = rays(camera, pixels[:, 0], pixels[:, 1])
        actual = float(np.linalg.norm(a-b))
        measured = measure(qa, qb, a[2], b[2], a[2]+ea, b[2]+eb)
        assert abs(measured["reference_length"] - actual) < 1e-13
        rows.append(dict(case=name, u_a=pixels[0, 0], v_a=pixels[0, 1], u_b=pixels[1, 0], v_b=pixels[1, 1],
                         ref_a=a[2], ref_b=b[2], axial_error_a=ea, axial_error_b=eb, true_length=actual,
                         **{key: float(value) for key, value in measured.items()}))
    assert abs(rows[0]["signed_error"]) < abs(rows[1]["signed_error"])
    assert abs(rows[2]["signed_error"]) < abs(rows[3]["signed_error"])
    nyu.dev_core.csvout(folder / "synthetic.csv", rows)


def score(folder, camera, images, records):
    by_image = {image["id"]: [] for image in images}
    for row in records:
        by_image[row["id"]].append(row)
    _, scenes, folds, models, history = nyu.cv_tables()
    max_metric_delta = 0.0
    with h5py.File(nyu.DATA, "r") as data:
        for number, image in enumerate(images, 1):
            i = image["id"]
            assert scenes[i] == image["scene"] and folds[i] == image["fold"]
            rows = by_image[i]
            assert not models[str(folds[i])]["risk_strict"].get("requires_rgb")
            reference = data["depths"][i].T
            sensor = data["rawDepths"][i].T
            source = nyu.dev_core.legacy.pred(i)
            corrected, _ = nyu.current_depth(source, i, folds, models)
            calibrated = np.clip(corrected, .001, 10.)
            original = np.clip(source, .001, 10.)
            evaluated = nyu.dev_core.legacy.evaluate_image(calibrated, reference)
            delta = max(abs(evaluated[key] - float(history[i][key])) for key in ("AbsRel", "RMSE", "delta1"))
            assert delta < 1e-12, (i, delta)
            max_metric_delta = max(max_metric_delta, delta)
            for end in ("a", "b"):
                u = np.array([row[f"u_{end}"] for row in rows], dtype=int)
                v = np.array([row[f"v_{end}"] for row in rows], dtype=int)
                for row, ref, raw, start, finish in zip(
                    rows, reference[v, u], sensor[v, u], original[v, u], calibrated[v, u], strict=True
                ):
                    row.update({f"reference_{end}": float(ref), f"sensor_{end}": float(raw) if np.isfinite(raw) else None,
                                f"original_{end}": float(start), f"calibrated_{end}": float(finish)})
            if number % 50 == 0:
                nyu.event("two_point_endpoints", images=number, total=len(images))

    ray_a, ray_b = [rays(camera, [row[f"u_{end}"] for row in records], [row[f"v_{end}"] for row in records])
                    for end in ("a", "b")]
    points = {field: np.array([row[field] for row in records], dtype=np.float64)
              for field in ("reference_a", "reference_b", "sensor_a", "sensor_b",
                            "original_a", "original_b", "calibrated_a", "calibrated_b")}
    support = np.ones(len(records), dtype=bool)
    for end in ("a", "b"):
        support &= nyu.dev_core.legacy.valid_gt(points[f"sensor_{end}"])
        support &= np.abs(points[f"sensor_{end}"] - points[f"reference_{end}"]) <= .03

    for ref, use in (("reference", np.ones(len(records), dtype=bool)), ("sensor", support)):
        z_a, z_b = [points[f"{ref}_{end}"][use] for end in ("a", "b")]
        target_rows = [row for row, included in zip(records, use, strict=True) if included]
        for method in ("original", "calibrated"):
            estimate_a, estimate_b = [points[f"{method}_{end}"][use] for end in ("a", "b")]
            result = measure(ray_a[use], ray_b[use], z_a, z_b, estimate_a, estimate_b)
            for index, row in enumerate(target_rows):
                row[f"{ref}_length_m"] = float(result["reference_length"][index])
                keys = ("length", "signed_error", "endpoint_a", "endpoint_b", "common", "differential")
                for key in keys:
                    row[f"{ref}_{method}_{key}_m"] = float(result[key][index])
    for row, included in zip(records, support, strict=True):
        row["sensor_support"] = bool(included)
    # Use a common deterministic column order even when the first pair has no raw support.
    fields = list(dict.fromkeys(field for row in records for field in row))
    with (folder / "per_pair.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return dict(images=len(images), pairs=len(records), raw_supported=int(support.sum()),
                max_prior_metric_delta=max_metric_delta)
