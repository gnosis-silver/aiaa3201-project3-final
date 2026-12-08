"""Test neighboring TUM depth observations at withheld and naturally missing target pixels."""

import hashlib
from pathlib import Path, PurePosixPath
import sys
import tarfile

import cv2
import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import CI
from tum_camera_inputs import ARCHIVE_RECEIPT, CAMERAS, OUT, SHAPE, SOURCE_NOTE
from tum import associations, match_input, metadata
from tum_shared_frames import CHECKPOINT, MANIFEST, REPOSITORY, boot, predictions, read_csv, score
from tum_strength_inputs import verify_receipt
from tum_hole_geometry import candidates, native_rays, regions, sample_grid
from tum_hole_scores import SPEC, STAGE, write_scores


HERE = Path(__file__).resolve().parent


def choose_sources(rows, time, stamps, eligible, cfg):
    ids = []
    elapsed = stamps - time
    for distance, slack in zip(cfg["pair_offsets_s"], cfg["pair_offset_slack_s"], strict=True):
        for direction in (-1, 1):
            gap = abs(elapsed - direction * distance)
            good = np.flatnonzero(eligible & (gap <= slack) & (elapsed * direction > 0))
            ids.append(int(good[np.argmin(gap[good])]) if len(good) else None)
    nonempty = [item for item in ids if item is not None]
    assert len(set(nonempty)) == len(nonempty)
    return [dict(file=rows[index][1], time=rows[index][0], offset_s=float(elapsed[index]), depth_index=index)
            if index is not None else None for index in ids]


def pose_plan(sequence, targets, cfg):
    files = metadata(sequence)
    depths = associations(files["depth.txt"])
    time, centers, rotations, valid_pose, assoc = match_input(depths, depths, files["groundtruth.txt"])
    assert assoc == depths
    by_name = {name: i for i, (_, name) in enumerate(depths)}
    output = []
    for target in targets:
        idx = by_name[target["depth_file"]]
        assert time[idx] == target["depth_time"]
        sources = choose_sources(depths, time[idx], time, valid_pose, cfg) if valid_pose[idx] else [None] * 4
        target_pt = dict(**target, target_has_pose=bool(valid_pose[idx]), target_depth_index=idx, sources=sources)
        output.append(target_pt)
    return output, centers, rotations, hashlib.sha256(files["groundtruth.txt"]).hexdigest()


def decode_inputs(archive, sequence, rows):
    names = {row[k] for row in rows for k in ("rgb_file", "depth_file")}
    names.update(source["file"] for row in rows for source in row["sources"] if source is not None)
    for value in names:
        name = PurePosixPath(value)
        assert len(name.parts) == 2 and name.parts[0] in ("rgb", "depth") and name.suffix == ".png"
    remaining = {f"rgbd_dataset_{sequence}/{name}": name for name in names}
    rgb, depths, hashes = {}, {}, {}
    with tarfile.open(archive, "r|gz", bufsize=2 << 20) as stream:
        for item in stream:
            name = remaining.pop(item.name, None)
            if name is None:
                continue
            assert item.isfile() and 0 < item.size < 8 * 1024**2
            data = stream.extractfile(item).read()
            hashes[name] = hashlib.sha256(data).hexdigest()
            buffer = np.frombuffer(data, dtype=np.uint8)
            if name.startswith("rgb/"):
                color = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                assert color.shape == (*SHAPE, 3)
                rgb[name] = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            else:
                sensor = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
                assert sensor.dtype == np.uint16 and sensor.shape == SHAPE
                depths[name] = sensor
            if not remaining:
                break
    assert not remaining
    return rgb, depths, hashes


def comparison_input(row, centers, rotations, maps):
    zero = np.zeros(SHAPE, dtype=np.uint16)
    ids = [row["target_depth_index"]]
    source_depth = []
    for item in row["sources"]:
        ids.append(item["depth_index"] if item is not None else row["target_depth_index"])
        source_depth.append(maps[item["file"]] if item is not None else zero)
    if not row["target_has_pose"]:
        # An unbracketed target remains in the coverage denominator with no candidate.
        return np.stack(source_depth), np.zeros((5, 3)), np.tile(np.eye(3), (5, 1, 1))
    return np.stack(source_depth), centers[ids], rotations[ids]


def check_old(estimates, sensor, row, previous, common, cfg):
    header = row["sequence"], row["frame"]
    old = previous[header]
    assert all(row[k] == old[k] for k in ("rgb_file", "depth_file"))
    reference = sensor[CI].astype(np.float32) / np.float32(5000)
    keep = (.001 <= reference) & (reference <= 10.)
    assert int(keep.sum()) == int(old["eval_pixels"])
    differences = {}
    for name in ("raw", "strict003"):
        value = score(estimates[name][CI], reference, keep)["absrel"]
        expected = float(old[f"{name}_absrel"])
        gap = abs(value - expected)
        assert gap <= cfg["old_score_tolerance"], (header, name, gap)
        if (*header, name) in common:
            earlier = common[*header, name]
            assert int(earlier["pixels"]) == int(keep.sum())
            assert abs(value - float(earlier["absrel"])) <= cfg["old_score_tolerance"]
        differences[name] = gap
    return differences


def run_recording(sequence, archive, rows, old_members, model, correction, previous, common, uv, cfg):
    frames, centers, poses, gt_hash = pose_plan(sequence, rows, cfg)
    rgb, sensor, hashes = decode_inputs(archive, sequence, frames)
    (fx, fy, cx, cy), coeffs = CAMERAS[sequence.split("_")[0]]
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    distortion = np.array(coeffs)
    rays = native_rays(SHAPE, camera, distortion)
    sampled = []
    case = None
    x, y = uv.T
    for row, member in zip(frames, old_members, strict=True):
        target_read = sensor[row["depth_file"]]
        for kind in ("rgb", "depth"):
            assert hashes[row[f"{kind}_file"]] == member[f"{kind}_member_sha256"]
        left, centers_5, poses_5 = comparison_input(row, centers, poses, sensor)
        projected, visible, copy = candidates(left, centers_5, poses_5, camera, distortion, rays, uv, cfg)
        estimates = predictions(model, rgb[row["rgb_file"]], correction)
        row["prior_absrel_difference"] = check_old(estimates, target_read, row, previous, common, cfg)
        for index, source in enumerate(row["sources"], start=1):
            if source is not None:
                source["png_sha256"] = hashes[source["file"]]
                source["translation_m"] = float(np.linalg.norm(centers_5[index] - centers_5[0]))
        sampled.append(dict(target=target_read[y, x], projected=projected, visible=visible, copy=copy,
                            predictions=np.column_stack([estimates[key][y, x] for key in ("raw", "strict003")]),
                            regions=regions(target_read, uv, cfg)))
        if case is None and all(item is not None for item in row["sources"]):
            case = dict(target=target_read, source=left, rotations=poses_5, positions=centers_5,
                        camera=camera, distortion=distortion, frame=np.int32(row["frame"]))
    assert case is not None, sequence
    print(f"{sequence}: {len(frames)} targets, {sum(all(row['sources']) for row in frames)} four-source frames", flush=True)
    return sampled, frames, case, gt_hash


def main():
    cfg = document(SPEC)[STAGE]
    assert cfg["crop_yx"] == [CI[0].start, CI[0].stop, CI[1].start, CI[1].stop]
    cv2.setNumThreads(2)
    prepared = OUT / f"tum-camera-inputs-{cfg['target_attempt']:03d}"
    earlier = OUT / f"tum-shared-frames-{cfg['shared_attempt']:03d}"
    strengths = OUT / f"tum-strength-inputs-{cfg['strength_input_attempt']:03d}"
    roster, member_file = (prepared / name for name in ("roster.json", "source_members.json"))
    shared_table = earlier / "per-frame.csv"
    previous_table = strengths / "frame-inputs.csv"
    previous = {(row["sequence"], int(row["frame"])): row for row in read_csv(previous_table)}
    common = {(row["sequence"], int(row["frame"]), row["method"]): row for row in read_csv(shared_table)
              if (row["image_grid"], row["reference"], row["region"]) == ("native", "partner", "all")
              and row["method"] in ("raw", "strict003")}
    assert len(previous) == 96 and len(common) == 144
    records, hashes = document(roster), document(member_file)
    archive_details = document(ARCHIVE_RECEIPT)["archives"]
    archives = {name: ROOT / archive_details[name]["path"] for name in cfg["sequences"]}
    frozen = document(FORMAL / "FROZEN_PLAN.json")
    entry = next(row for row in frozen["methods"] if row["id"] == "strict003")
    correction_path = ROOT / entry["source"]
    checkpoint = [CHECKPOINT / name for name in ("model.safetensors", "config.json")]
    parents = ((prepared, [roster, member_file]), (earlier, [shared_table]), (strengths, [previous_table]))
    inputs = [ARCHIVE_RECEIPT, SOURCE_NOTE, *(p for d, fs in parents for p in (d / "run.json", *fs)),
              *archives.values(), *checkpoint, MANIFEST, correction_path]
    code = [Path(sys.modules[name].__file__) for name in ("tum_camera_inputs", "tum", "measure", "tum_shared_frames", "tum_strength_inputs",
             "nyu", "protocol", "calibration_models", "tum_hole_geometry", "tum_hole_scores", "camera_math")]
    code.extend(REPOSITORY / "unidepth/models/unidepthv2" / p for p in ("unidepthv2.py", "decoder.py"))
    with run(STAGE, Path(__file__), inputs, code, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        for parent, files in parents:
            verify_receipt(bound, parent / "run.json", files)
        for name in cfg["sequences"]:
            item = archive_details[name]
            assert bound[item["path"]] == item["sha256"]
        assert entry["sha256"] == bound[entry["source"]]
        for file, name in zip(checkpoint, ("checkpoint", "checkpoint_config"), strict=True):
            assert bound[file.relative_to(ROOT).as_posix()] == frozen["inputs"][name]["sha256"]
        model, commit = boot(CHECKPOINT)
        correction = document(correction_path)["model"]
        uv = sample_grid(cfg)
        sampled, frames, cases, poses = [], [], {}, {}
        for sequence in cfg["sequences"]:
            assert len(records[sequence]) == cfg["target_frames_per_sequence"]
            chunk, plan, case, pose_sha = run_recording(sequence, archives[sequence], records[sequence], hashes[sequence],
                                                    model, correction, previous, common, uv, cfg)
            sampled.extend(chunk)
            frames.extend(plan)
            cases.update({f"{sequence}__{k}": v for k, v in case.items()})
            poses[sequence] = pose_sha
        np.savez_compressed(folder / "sampled-points.npz", uv=uv, **{key: np.stack([row[key] for row in sampled]) for key in sampled[0]})
        np.savez_compressed(folder / "geometry-cases.npz", **cases)
        dev_core.dump(folder / "source-frames.json", dict(frames=frames, raw_depth_scale=5000, pose_table_sha256=poses,
                      model_commit=commit, prior_sensor_model_scores_checked=len(frames) * 2,
                      prior_shared_frame_model_scores_checked=len(common),
                      maximum_prior_absrel_delta=max(max(row["prior_absrel_difference"].values()) for row in frames)))
        write_scores(folder, folder, cfg)


if __name__ == "__main__":
    main()
