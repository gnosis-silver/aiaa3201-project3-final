"""Test whether real future RGB helps eight-frame VDA on a fixed target and reference."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from stereo_local_scores import write_csv
from tum_vda_future_scores import SPEC, STAGE, arms, write_scores
from tum_vda_hard_cut import MANIFEST, load_vda
from tum_vda_short import forward, prepare, target_maps
from tum_video_geometry import (continuous, geometry_match, grid_points, in_camera, partition_at_first,
                                screen_projection, world_points)
from tum_video_inputs import OUT, SPEC as TUM_SPEC
from tum_video_review import sample
from vda_windows import CHECKPOINT, MODEL_SOURCES, REPO, model_transform
from video_region_motion import sensor_edge_band
from video_region_motion_scores import SPEC as EDGE_SPEC


def window_orders(first, target, source_length, cfg):
    window = cfg["window_length"]
    orders = {}
    for wait in (0, *cfg["future_frames"]):
        codes = list(range(target + wait + 1 - window, target + wait + 1))
        assert 0 <= codes[0] <= first < target <= codes[-1] < source_length
        slots = [codes.index(frame) for frame in (first, target)]
        order = dict(source_frames=codes, encoding_positions=codes, target_slots=slots)
        if wait == 0:
            orders["history"] = order
        else:
            orders[f"real{wait}"] = order
            orders[f"pad{wait}"] = {**order, "source_frames": [min(frame, target) for frame in codes]}
    return orders


def prepare_points(frame, coords, sensor, cameras, geo):
    z, world = world_points(frame, coords, sensor, *cameras)
    parity = partition_at_first(world, *cameras, sensor.shape[1:], geo)
    return coords, z, world, parity


def revealed_at_target(first, target, sensor, target_support, cameras, cfg, geo):
    camera, rotations, centers = cameras
    stride = cfg["reveal_stride_px"]
    pixels, z, world, parity = prepare_points(target, grid_points(target_support, stride), sensor, cameras, geo)
    earlier = in_camera(world, rotations[first], centers[first])
    height, width = target_support.shape
    previous_uv, inside = screen_projection(earlier, camera, width, height, 2.)
    eligible = np.flatnonzero(inside & (parity == 1))
    x, y = np.floor(previous_uv[eligible]).astype(np.intp).T
    taps = sensor[first, y[:, None] + [0, 0, 1, 1], x[:, None] + [0, 1, 0, 1]].astype(float)
    previous_z = earlier[eligible, 2]
    lo, hi = geo["sensor_range_m"]
    valid = ((taps >= lo) & (taps <= hi)).all(axis=1)
    margin = np.maximum(cfg["occlusion_margin_m"], cfg["occlusion_margin_relative"] * previous_z)
    blocked = valid & ((previous_z[:, None] - taps) >= margin[:, None]).all(axis=1)
    rows = eligible[blocked]
    samples = np.column_stack((pixels[rows], z[rows], previous_uv[rows], earlier[rows, 2], taps[blocked]))
    return samples, dict(reveal_target_candidates=int((parity == 1).sum()),
                         reveal_previous_in_image=len(eligible), reveal_previous_measured=int(valid.sum()))


def reference(case, sensors, times, cameras, cfg, geo, edge_cfg):
    first, target = case["first"], case["target"]
    if not np.isfinite(times[[first, target]]).all() or times[first] >= times[target]:
        return dict(status="unpaired_depth"), None
    support = {frame: continuous(sensors[frame], geo) for frame in (first, target)}
    fit_uv, fit_z, _, fit_parity = prepare_points(first, grid_points(support[first], geo["fit_stride"]), sensors, cameras, geo)
    fit = np.column_stack((fit_uv, fit_z))[fit_parity == 0]
    if len(fit) < 250:
        return dict(status="insufficient_fit_points", fit_points=len(fit)), None
    start = prepare_points(first, grid_points(support[first], geo["track_stride"]), sensors, cameras, geo)
    seed = tuple(a[start[-1] == 1] for a in start[:-1])
    tracks, coverage = geometry_match(seed, first, target, sensors, support, *cameras, geo)
    if coverage["checked_points"] < geo["minimum_points_per_pair"]:
        return dict(status="insufficient_tracks", fit_points=len(fit), **coverage), None
    u0, u1 = tracks["first_uv"], tracks["last_uv"]
    x0, y0 = u0.T
    x1, y1 = np.rint(u1).astype(np.intp).T
    a, b = [sensor_edge_band(sensors[frame], edge_cfg, geo["sensor_range_m"]) for frame in (first, target)]
    near = a[y0, x0] | b[y1, x1]
    paired_points = np.column_stack((u0, u1, *(tracks[field] for field in ("first_z", "pose_z", "sensor_z", "back_error")), near))
    revealed, blocking_coverage = revealed_at_target(first, target, sensors, support[target], cameras, cfg, geo)
    assert not (set(map(tuple, fit[:, :2])) & set(map(tuple, u0)))
    return (dict(status="scored", fit_points=len(fit), near_edge_points=int(near.sum()), revealed_points=len(revealed),
                 sensor_skew_ms=(1000. * (times[[first, target]] - np.asarray(case["rgb_pair_times"]))).tolist(),
                 **coverage, **blocking_coverage), (fit, paired_points, revealed))


def read_maps(output, order, shape, padded):
    from torch.nn.functional import interpolate

    slots = [*order["target_slots"], output.shape[1] - 1] if padded else order["target_slots"]
    chosen = output[0, slots, None].float()
    maps = interpolate(chosen, size=shape, mode="bilinear", align_corners=True)[:, 0].cpu().numpy()
    assert maps.shape == (len(slots), *shape) and np.isfinite(maps).all()
    return maps


def read_samples(maps, ref):
    a, b = maps
    fit, tracks, revealed = ref
    fx, fy = fit[:, :2].astype(np.intp).T
    tx, ty = tracks[:, :2].astype(np.intp).T
    rx, ry = revealed[:, :2].astype(np.intp).T
    return a[fy, fx], np.column_stack((a[ty, tx], sample(b, tracks[:, 2:4]))), b[ry, rx]


def run_case(model, encoders, transformed, item, size, shape, ref, rng, replay):
    results, runtime, repeated = {}, [], []
    for index, arm in enumerate(rng.permutation(list(item["orders"])).tolist()):
        order = item["orders"][arm]
        prediction, stats = forward(model, encoders, transformed, order)
        padded = arm.startswith("pad")
        maps = read_maps(prediction, order, shape, padded)
        if replay:
            np.testing.assert_array_equal(maps[:2], target_maps(prediction, shape, order))
        del prediction
        if replay:
            prediction, _ = forward(model, encoders, transformed, order)
            alternate = read_maps(prediction, order, shape, padded)
            np.testing.assert_array_equal(maps, alternate)
            repeated.append(dict(case=item["case"], input_size=size, arm=arm, maps=len(maps), exact=True))
            del prediction
        results[arm] = read_samples(maps[:2], ref)
        if padded:
            results[f"{arm}_tail"] = read_samples(maps[[0, 2]], ref)
        wait = item["wait_ms"][arm[4:]] if arm.startswith("real") else 0.
        runtime.append(dict(case=item["case"], input_size=size, arm=arm, order=index + 1, wait_ms=wait, **stats))
    return results, runtime, repeated


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    geo = document(TUM_SPEC)["tum-video-truth"]
    edge_cfg = document(EDGE_SPEC)["video-region-motion"]
    bank = OUT / f"tum-video-inputs-{cfg['input_attempt']:03d}"
    bank_receipt = document(bank / "run.json")
    roster = document(bank / "roster.json")
    assert bank_receipt["status"] == "completed" and len(roster) == cfg["clip_count"]
    clip_paths = [bank / f"{row['clip']}.npz" for row in roster]
    model_record = document(MANIFEST)
    git = ["git", "-C", str(REPO)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    assert commit == model_record["repository_commit"]
    assert not subprocess.check_output([*git, "diff", "HEAD", "--name-only"], text=True).strip()
    tracked = {name for name in subprocess.check_output([*git, "ls-files"], text=True).splitlines()}
    assert not subprocess.check_output([*git, "ls-files", "--others", "--exclude-standard", "--", "*.py"], text=True).strip()
    modules = ("protocol", "tum_vda_hard_cut", "tum_vda_short", "tum_video_geometry", "tum_video_review",
               "camera_math", "vda_windows", "video_region_motion", "tum_vda_future_scores", "stereo_local_scores")
    sources = [*(Path(sys.modules[name].__file__) for name in modules), *MODEL_SOURCES,
               *(REPO / name for name in sorted(tracked) if name.endswith(".py") and name.startswith("video_depth_anything/"))]
    inputs = [bank / "run.json", bank / "roster.json", *clip_paths, MANIFEST, CHECKPOINT, TUM_SPEC, EDGE_SPEC]
    with run(STAGE, Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")["input_sha256"]
        for path in (bank / "roster.json", *clip_paths):
            key = path.relative_to(ROOT).as_posix()
            assert receipt[key] == bank_receipt["output_sha256"][key]
        assert receipt[CHECKPOINT.relative_to(ROOT).as_posix()] == model_record["checkpoint_sha256"]
        assert torch.cuda.is_available()
        model = load_vda()
        from video_depth_anything.motion_module.motion_module import PositionalEncoding

        encoders = [module for module in model.modules() if isinstance(module, PositionalEncoding)]
        assert len(encoders) == 8 and all(module.pe.shape[1] == 32 and not module.training for module in encoders)
        originals = [id(module.pe) for module in encoders]
        torch.cuda.empty_cache()
        rng = np.random.default_rng(cfg["order_seed"])
        cases, timing, replays, evidence, clips = [], [], [], {}, []
        warmed, checked = set(), set()
        transforms = {size: model_transform(size) for size in cfg["input_sizes"]}
        with torch.inference_mode():
            for row, path in zip(roster, clip_paths, strict=True):
                with np.load(path, allow_pickle=False) as packet:
                    rgb, stamp, depth_times = (packet[key] for key in ("rgb", "rgb_times", "sensor_times"))
                    sensor = packet["sensor"].astype(np.float32) / 5000.
                    cameras = tuple(packet[name] for name in ("camera", "camera_to_world", "position"))
                assert len(rgb) == len(sensor) == 32 and np.all(np.diff(stamp) > 0.)
                clips.append(dict(clip=row["clip"], rgb_sha256=array_digest(rgb), rgb_times=stamp.tolist(),
                                  working_hw=list(rgb.shape[1:3])))
                targets = []
                for target in cfg["targets"]:
                    first = target - cfg["reference_lag"]
                    name = f"{row['clip']}__{first}-{target}"
                    item = dict(case=name, **{field: row[field] for field in ("clip", "sequence", "kind")}, first=first,
                                target=target, rgb_pair_times=stamp[[first, target]].tolist(),
                                wait_ms={str(k): float(1000. * (stamp[target + k] - stamp[target])) for k in cfg["future_frames"]},
                                orders=window_orders(first, target, len(rgb), cfg))
                    diag, ref = reference(item, sensor, depth_times, cameras, cfg, geo, edge_cfg)
                    item.update(diag)
                    cases.append(item)
                    if ref is not None:
                        targets.append((item, ref))
                        evidence.update({f"{name}__{suffix}": values for suffix, values in zip(("fit", "tracks", "revealed"), ref, strict=True)})
                for size, transform in transforms.items():
                    if not targets:
                        continue
                    frames = prepare(rgb, transform)
                    if size not in warmed:
                        warm, _ = forward(model, encoders, frames, targets[0][0]["orders"]["history"])
                        del warm
                        warmed.add(size)
                    for item, ref in targets:
                        key = row["sequence"], size
                        values, trace, repeat = run_case(model, encoders, frames, item, size, rgb.shape[1:3], ref, rng, key not in checked)
                        checked.add(key)
                        assert [id(module.pe) for module in encoders] == originals
                        timing.extend(trace)
                        replays.extend(repeat)
                        for field, suffix in enumerate(("fit_prediction", "track_prediction", "reveal_prediction")):
                            evidence[f"{item['case']}__{size}_{suffix}"] = np.stack([values[arm][field] for arm in arms(cfg)])
                print(f"{row['clip']}: {len(targets)}/{len(cfg['targets'])} paired targets", flush=True)
        dev_core.dump(folder / "cases.json", dict(config=cfg, geometry=geo, edge_config=edge_cfg, arms=arms(cfg), clips=clips, cases=cases,
                      inference=dict(model_commit=commit, model_sha256=model_record["checkpoint_sha256"], device=torch.cuda.get_device_name(),
                                     cuda=torch.version.cuda, torch=str(torch.__version__), numpy=np.__version__, encoders=len(encoders))))
        np.savez_compressed(folder / "point-reads.npz", **evidence)
        write_csv(folder / "runtime.csv", timing)
        write_csv(folder / "replay-checks.csv", replays)
        write_scores(folder, folder)


if __name__ == "__main__":
    main()
