"""Freeze static, continuously supported TUM segments and sample cached metric depths."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from tum_video_calibration import native_coordinates, sample, sampling_patch, schedules
from tum_video_calibration_inputs import OUT, SPEC as CALIBRATION_SPEC
from tum_video_geometry import continuous, geometry_match, grid_points, world_points
from tum_video_inputs import SPEC as GEOMETRY_SPEC
from camera_math import rays
from tum_ruler import score


STAGE = "tum-ruler"
SPEC = Path(__file__).with_name("tum_ruler_spec.json")


def selected_frames(rgb_times, sensor_times, requested, maximum_skew):
    frames = []
    previous_time = -np.inf
    for index in requested:
        for candidate in (index, index - 1, index + 1):
            sensor_time = sensor_times[candidate]
            if sensor_time > previous_time and abs(sensor_time - rgb_times[candidate]) <= maximum_skew:
                frames.append(candidate)
                previous_time = sensor_time
                break
        else:
            return None
    return np.array(frames)


def tracks(sensor, camera, rotations, centers, stride, cfg):
    support = [continuous(z, cfg) for z in sensor]
    seed_uv = grid_points(support[0], stride)
    first_z, world = world_points(0, seed_uv, sensor, camera, rotations, centers)
    case = (seed_uv, first_z, world)
    width = sensor.shape[-1]
    lookup = np.full(sensor[0].size, -1, dtype=int)
    lookup[seed_uv[:, 1] * width + seed_uv[:, 0]] = np.arange(len(seed_uv))
    uv = np.full((len(sensor), len(seed_uv), 2), np.nan)
    sensor_z = np.full(uv.shape[:2], np.nan)
    pose_z = sensor_z.copy()
    uv[0], sensor_z[0], pose_z[0] = seed_uv, first_z, first_z
    for frame in range(1, len(sensor)):
        matched, _ = geometry_match(case, 0, frame, sensor, support, camera, rotations, centers, cfg)
        x, y = matched["first_uv"].astype(int).T
        ids = lookup[y * width + x]
        assert (ids >= 0).all() and len(set(ids)) == len(ids)
        uv[frame, ids] = matched["last_uv"]
        sensor_z[frame, ids] = matched["sensor_z"]
        pose_z[frame, ids] = matched["pose_z"]
    common = np.isfinite(sensor_z).all(axis=0)
    return uv[:, common], sensor_z[:, common], pose_z[:, common], len(seed_uv)


def select_pairs(uv, point_rays, sensor_z, cfg, rng):
    xyz = point_rays * sensor_z[..., None]
    left, right = np.triu_indices(len(xyz[0]), 1)
    seed = np.linalg.norm(xyz[0, left] - xyz[0, right], axis=1)
    pixel_span = np.linalg.norm(uv[0, left] - uv[0, right], axis=1)
    lo, hi = cfg["reference_length_m"]
    eligible = (seed >= lo) & (seed <= hi) & (pixel_span >= cfg["source_minimum_pixel_span"])
    left, right, seed = (values[eligible] for values in (left, right, seed))
    axial = np.abs(sensor_z[0, left] - sensor_z[0, right]) / seed
    observed = np.linalg.norm(xyz[:, left] - xyz[:, right], axis=-1)
    max_delta = np.max(np.abs(observed[1:] - seed), axis=0)
    verified = max_delta <= np.maximum(cfg["reference_agreement_m"], cfg["reference_agreement_fraction"] * seed)
    domains = {"lateral": axial <= cfg["lateral_max_axial_fraction"],
               "axial": axial >= cfg["axial_min_axial_fraction"]}
    groups, counts = {}, {}
    for label, region in domains.items():
        indices = np.flatnonzero(verified & region)
        counts[label] = len(indices)
        used, pairs = set(), []
        for i in rng.permutation(indices):
            a, b = left[i], right[i]
            if a in used or b in used:
                continue
            pairs.append((a, b))
            used.update((a, b))
            if len(pairs) == cfg["maximum_pairs_per_clip_and_orientation"]:
                break
        groups[label] = np.array(pairs, dtype=int).reshape(-1, 2)
    return groups, counts


def clip_samples(origin, prediction, frames, model, cfg, geometry, calibration_cfg, rng):
    camera = origin["camera"]
    rotations, centers = origin["camera_to_world"][frames], origin["position"][frames]
    sensor = origin["sensor"][frames].astype(np.float32) / 5000.0
    uv, sensor_z, pose_z, seed_count = tracks(sensor, camera, rotations, centers, cfg["seed_grid_stride_px"], geometry)
    point_rays = rays(uv, camera)
    groups, counts = select_pairs(uv, point_rays, sensor_z, cfg, rng)
    pairs = np.concatenate(list(groups.values()))
    tracked_uv = np.swapaxes(uv[:, pairs], 0, 1)
    samples = {"frame_indices": np.broadcast_to(frames, (len(pairs), len(frames))), "uv": tracked_uv,
               "rays": np.swapaxes(point_rays[:, pairs], 0, 1), "sensor": sensor_z[:, pairs].transpose(1, 0, 2),
               "pose": pose_z[:, pairs].transpose(1, 0, 2),
               "orientation": np.repeat(list(groups), [len(p) for p in groups.values()]),
               "rotation": np.broadcast_to(rotations, (len(pairs), *rotations.shape)),
               "center": np.broadcast_to(centers, (len(pairs), *centers.shape))}
    scale = prediction["native_to_track"]
    np.testing.assert_allclose(scale @ prediction["native_intrinsics"], camera, atol=1e-12, rtol=0)
    values = prediction["auto"][frames]
    coefficients = schedules(values, model, calibration_cfg)["per_frame"]
    raw, corrected = [], []
    for i, maps in enumerate(values):
        pixels = native_coordinates(tracked_uv[:, i].reshape(-1, 2), scale)
        patch = sampling_patch(maps, pixels, model["base"])
        raw.append(sample(patch).reshape(-1, 2))
        corrected.append(sample(patch, coefficients[i]).reshape(-1, 2))
    samples.update(raw=np.stack(raw, axis=1), strict003=np.stack(corrected, axis=1))
    return samples, dict(seed_points=seed_count, continuously_supported_points=uv.shape[1],
                         candidate_lateral=counts["lateral"], candidate_axial=counts["axial"],
                         lateral=len(groups["lateral"]), axial=len(groups["axial"]))


def main():
    cfg = document(SPEC)[STAGE]
    geometry_doc = document(GEOMETRY_SPEC)
    geometry = geometry_doc["tum-video-truth"]
    max_skew = geometry_doc["tum-video-inputs"]["maximum_rgb_depth_skew_s"]
    calibration_cfg = document(CALIBRATION_SPEC)["tum-video-calibration"]
    original = OUT / f"tum-video-inputs-{cfg['rgbd_attempt']:03d}"
    prediction = OUT / f"tum-video-calibration-inputs-{cfg['prediction_attempt']:03d}"
    roster_path = original / "roster.json"
    roster = document(roster_path)
    plan = document(FORMAL / "FROZEN_PLAN.json")
    assert plan["primary_method"] == "strict003"
    frozen = next(entry for entry in plan["methods"] if entry["id"] == "strict003")
    model_path = ROOT / frozen["source"]
    correction = document(model_path)["model"]
    assert correction["family"] == "joint" and not correction["requires_rgb"]
    files = {folder: [folder / f"{row['clip']}.npz" for row in roster] for folder in (original, prediction)}
    inputs = [roster_path, model_path, *[p for stage, caches in files.items() for p in (stage / "run.json", *caches)]]
    dependencies = [CALIBRATION_SPEC, GEOMETRY_SPEC, *[Path(sys.modules[name].__file__) for name in (
        "camera_math", "calibration_models", "tum_video_calibration", "tum_video_geometry", "tum_ruler")]]
    rng = np.random.default_rng(cfg["seed"])
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert bound[frozen["source"]] == frozen["sha256"]
        for stage, caches in files.items():
            past = document(stage / "run.json")
            assert past["status"] == "completed"
            for path in caches:
                key = path.relative_to(ROOT).as_posix()
                assert past["output_sha256"][key] == bound[key], key
        all_samples, coverage = defaultdict(list), []
        for row in roster:
            clip = row["clip"]
            identity = {key: row[key] for key in ("clip", "sequence", "kind")}
            with np.load(original / f"{clip}.npz", allow_pickle=False) as source:
                times = source["rgb_times"]
                frames = selected_frames(times, source["sensor_times"], cfg["frame_indices"], max_skew)
                if frames is None:
                    coverage.append(dict(**identity, eligible=False, reason="not enough distinct sensor frames"))
                    continue
                with np.load(prediction / f"{clip}.npz", allow_pickle=False) as preds:
                    samples, counts = clip_samples(source, preds, frames, correction, cfg, geometry, calibration_cfg, rng)
            coverage.append(dict(**identity, eligible=True, frames=" ".join(map(str, frames)),
                                 duration_s=times[frames[-1]] - times[frames[0]], **counts))
            for key, array in identity.items():
                all_samples[key].append(np.full(len(samples["orientation"]), array))
            for key, array in samples.items():
                all_samples[key].append(array)
        bundle = {key: np.concatenate(arrays) for key, arrays in all_samples.items()}
        np.savez_compressed(folder / "samples.npz", **bundle)
        dev_core.csvout(folder / "coverage.csv", coverage)
        score(bundle, cfg, folder)


if __name__ == "__main__":
    main()
