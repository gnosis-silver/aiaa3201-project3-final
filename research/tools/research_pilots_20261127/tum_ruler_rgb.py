"""Track frozen ruler endpoints from RGB and sample metric predictions at the tracked positions."""

from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from tum_flow_chain import SPEC as FLOW_SPEC, dense_edge, walk
from tum_flow_rematch import SPEC as CONTRAST_SPEC, normalize_contrast
from tum_ruler_rgb_scores import TRACKERS, score
from tum_ruler_samples import SPEC as RULER_SPEC
from tum_video_calibration import native_coordinates, sample, sampling_patch, schedules
from tum_video_calibration_inputs import OUT, SPEC as CALIBRATION_SPEC
from tum_video_geometry import bilinear, continuous
from tum_video_inputs import SPEC as GEOMETRY_SPEC
from camera_math import rays


STAGE = "tum-ruler-rgb"
SPEC = Path(__file__).with_name("tum_ruler_rgb_spec.json")


def track_rgb(rgb, initial, offsets, flow, contrast):
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    standardized = [normalize_contrast(frame, contrast) for frame in gray]
    steps = range(len(gray))
    paths, failures, reasons = [], [], []
    for images in (gray, standardized):
        fields = {(i, i + 1): dense_edge(gray[i], gray[i + 1], images[i], images[i + 1])[0]
                  for i in range(len(gray) - 1)}
        positions, gates, _ = walk(initial, steps, fields, flow)
        had_failure = (gates != 0).any(axis=0)
        first = np.argmax(gates != 0, axis=0)
        paths.append(positions[offsets].transpose(1, 0, 2))
        failures.append(np.where(had_failure, first + 1, -1))
        reasons.append(gates[first, np.arange(len(initial))])
    return np.stack(paths), np.stack(failures), np.stack(reasons)


def sensor_at_points(z, points, cfg):
    support = continuous(z, cfg)
    x, y = np.floor(points).astype(int).T
    connected = support[y, x] & support[y, x + 1] & support[y + 1, x] & support[y + 1, x + 1]
    observed = np.full(len(points), np.nan)
    observed[connected] = bilinear(z, points[connected])
    return observed


def sample_clip(origin, prediction, frames, pair_uv, correction, cfgs):
    flow, contrast, geometry, calibration_cfg = cfgs
    first, last = frames[[0, -1]]
    offsets = frames - first
    initial, inverse = np.unique(pair_uv[:, 0].reshape(-1, 2), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1, 2)
    paths, failures, reasons = track_rgb(origin["rgb"][first:last + 1], initial, offsets, flow, contrast)
    camera = origin["camera"]
    scale = prediction["native_to_track"]
    np.testing.assert_allclose(scale @ prediction["native_intrinsics"], camera, atol=1e-12, rtol=0)
    native = prediction["auto"][frames]
    coefficients = schedules(native, correction, calibration_cfg)["per_frame"]
    depth = origin["sensor"][frames].astype(np.float32) / 5000
    measured = np.full((*paths.shape[:-1], 3), np.nan)
    active = (failures[:, :, None] < 0) | (failures[:, :, None] > offsets)
    assert np.isfinite(paths[active]).all()
    for tracker in range(len(TRACKERS)):
        for t, frame in enumerate(native):
            use = active[tracker, :, t]
            uv = paths[tracker, use, t]
            if not len(uv):
                continue
            patch = sampling_patch(frame, native_coordinates(uv, scale), correction["base"])
            measured[tracker, use, t, 0] = sample(patch)
            measured[tracker, use, t, 1] = sample(patch, coefficients[t])
            measured[tracker, use, t, 2] = sensor_at_points(depth[t], uv, geometry)
    by_pair = paths[:, inverse].swapaxes(2, 3)
    by_pair_depth = measured[:, inverse].swapaxes(2, 3)
    return dict(track_uv=by_pair, track_rays=rays(by_pair, camera), failure=failures[:, inverse],
                reason=reasons[:, inverse], pred_raw=by_pair_depth[..., 0],
                pred_strict003=by_pair_depth[..., 1], sensor_at_track=by_pair_depth[..., 2])


def verify_source(path, receipt, bound):
    key = path.relative_to(ROOT).as_posix()
    assert receipt["output_sha256"][key] == bound[key], key


def main():
    settings = document(SPEC)[STAGE]
    ruler = OUT / f"tum-ruler-{settings['ruler_attempt']:03d}"
    source_ruler = ruler / "source_snapshot" / RULER_SPEC.name
    if not source_ruler.is_file():
        source_ruler = RULER_SPEC
    ruler_cfg = document(source_ruler)["tum-ruler"]
    prediction = OUT / f"tum-video-calibration-inputs-{ruler_cfg['prediction_attempt']:03d}"
    original = OUT / f"tum-video-inputs-{ruler_cfg['rgbd_attempt']:03d}"
    previous = ruler / "samples.npz"
    with np.load(previous, allow_pickle=False) as sample_data:
        parent = dict(sample_data)
    clips = np.unique(parent["clip"])
    plan = document(FORMAL / "FROZEN_PLAN.json")
    assert plan["primary_method"] == "strict003"
    method = next(row for row in plan["methods"] if row["id"] == "strict003")
    correction_path = ROOT / method["source"]
    correction = document(correction_path)["model"]
    geometry = document(GEOMETRY_SPEC)["tum-video-truth"]
    flow = document(FLOW_SPEC)["tum-flow-chain"]
    contrast = document(CONTRAST_SPEC)["tum-flow-rematch"]
    calibration_cfg = document(CALIBRATION_SPEC)["tum-video-calibration"]
    files = {root: [root / f"{clip}.npz" for clip in clips] for root in (original, prediction)}
    arrays = [previous, source_ruler, ruler / "run.json", correction_path,
              *[p for root, sources in files.items() for p in (root / "run.json", *sources)]]
    dependencies = [FLOW_SPEC, CONTRAST_SPEC, CALIBRATION_SPEC, GEOMETRY_SPEC,
                    *[Path(sys.modules[name].__file__) for name in (
                        "tum_flow_chain", "tum_flow_rematch", "tum_video_geometry", "tum_video_calibration",
                        "calibration_models", "camera_math", "tum_ruler", "tum_ruler_rgb_scores")]]
    with run(STAGE, Path(__file__), arrays, dependencies, SPEC) as (out, study):
        bound = document(out / "run.json")["input_sha256"]
        assert bound[method["source"]] == method["sha256"]
        earlier = document(ruler / "run.json")
        assert earlier["status"] == "completed"
        verify_source(previous, earlier, bound)
        assert earlier["source_sha256"][RULER_SPEC.relative_to(ROOT).as_posix()] == bound[source_ruler.relative_to(ROOT).as_posix()]
        for root, sources in files.items():
            receipt = document(root / "run.json")
            assert receipt["status"] == "completed"
            for path in sources:
                verify_source(path, receipt, bound)
        tracked = {}
        for clip in clips:
            ids = np.flatnonzero(parent["clip"] == clip)
            times = np.unique(parent["frame_indices"][ids], axis=0)
            assert len(times) == 1
            with np.load(original / f"{clip}.npz", allow_pickle=False) as origin, \
                 np.load(prediction / f"{clip}.npz", allow_pickle=False) as prediction_cache:
                extract = sample_clip(origin, prediction_cache, times[0], parent["uv"][ids], correction,
                                      (flow, contrast, geometry, calibration_cfg))
            for name, values in extract.items():
                if name not in tracked:
                    tracked[name] = np.empty((len(TRACKERS), len(parent["clip"]), *values.shape[2:]), dtype=values.dtype)
                tracked[name][:, ids] = values
            print(f"{clip}: {len(ids)} frozen endpoint pairs", flush=True)
        np.testing.assert_array_equal(tracked["track_uv"][:, :, 0], np.broadcast_to(parent["uv"][:, 0], tracked["track_uv"][:, :, 0].shape))
        for source in ("raw", "strict003"):
            old = parent[source][:, 0]
            np.testing.assert_allclose(tracked[f"pred_{source}"][:, :, 0], np.broadcast_to(old, (len(TRACKERS), *old.shape)), rtol=0, atol=1e-12)
        np.savez_compressed(out / "tracked-samples.npz", **tracked)
        score(parent, tracked, study, ruler_cfg, out)


if __name__ == "__main__":
    main()
