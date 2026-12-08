"""Freeze timestamp-stratified, native-resolution TUM RGB-D evaluation inputs."""

from pathlib import Path, PurePosixPath
import hashlib
import sys
import tarfile

from pilot_io import ROOT, TOOLS, dev_core, document, fingerprints, run

import cv2
import numpy as np

sys.path.append(str(TOOLS / "research_round20_20261120"))
from measure import CAMERAS
from tum import associations, closest


SPECIFICATION = Path(__file__).with_name("tum_camera_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
ARCHIVE_RECEIPT = ROOT / "sources/datasets/tum-rgbd-motion-2026-11-20/downloads.json"
SOURCE_NOTE = ROOT / "sources/web-evidence/2026-11-20-tum-rgbd-camera-motion.md"
PRIOR_ROSTER = ROOT / "outputs/part3/round20-20261120/freeze-001/pose_roster.json"
SHAPE = (480, 640)


def read_tables(archive, sequence):
    names = {f"rgbd_dataset_{sequence}/{signal}.txt": signal for signal in ("rgb", "depth")}
    tables = {}
    with tarfile.open(archive, "r|gz", bufsize=2 << 20) as stream:
        for member in stream:
            if member.name not in names:
                continue
            assert member.isfile() and member.size < 8 * 1024**2
            tables[names[member.name]] = associations(stream.extractfile(member).read())
            if len(tables) == len(names):
                break
    assert set(tables) == {"rgb", "depth"}
    return tables


def choose_frames(sequence, tables, cfg, earlier):
    rgb, depth = (tables[key] for key in ("rgb", "depth"))
    depth_times = [t for t, _ in depth]
    matched = []
    for t, name in rgb:
        dt, dname = depth[closest(depth_times, t)]
        if abs(t - dt) <= cfg["maximum_rgb_depth_skew_s"]:
            matched.append((t, name, dt, dname))
    first, last = matched[0][0], matched[-1][0]
    n = cfg["time_blocks_per_recording"]
    fractions = cfg["target_fractions"]
    step = (last - first) / n
    rows, used_depths = [], set()
    for block in range(n):
        for slot, fraction in enumerate(fractions):
            begin = first + (block + slot / len(fractions)) * step
            end = first + (block + (slot + 1) / len(fractions)) * step
            target = first + (block + fraction) * step
            pool = [item for item in matched if begin <= item[0] < end and item[3] not in used_depths]
            if not pool:
                raise ValueError(f"No matched timestamps in {sequence}, block {block}, slot {slot}")
            t, name, dt, dname = min(pool, key=lambda item: (abs(item[0] - target), abs(item[0] - item[2]), item[0]))
            used_depths.add(dname)
            rows.append(dict(sequence=sequence, block=block, slot=slot, frame=len(rows), target_time=target,
                             rgb_time=t, rgb_file=name, depth_time=dt, depth_file=dname, skew_s=abs(t - dt),
                             rgb_seen_in_motion_roster=name in earlier))
    assert len({r["rgb_file"] for r in rows}) == len(used_depths) == len(rows) == n * len(fractions)
    return rows, dict(rgb_available=len(rgb), depth_available=len(depth), matched_candidates=len(matched),
                      overlap_duration_s=last - first, selected=len(rows),
                      old_rgb_matches=sum(r["rgb_seen_in_motion_roster"] for r in rows),
                      max_skew_ms=max(r["skew_s"] for r in rows) * 1000)


def selected_images(archive, sequence, rows):
    files = {}
    for row in rows:
        for kind in ("rgb", "depth"):
            file = PurePosixPath(row[f"{kind}_file"])
            assert len(file.parts) == 2 and file.parts[0] == kind and file.suffix == ".png"
            files[f"rgbd_dataset_{sequence}/{file}"] = row["frame"], kind
    colors = np.empty((len(rows), *SHAPE, 3), dtype=np.uint8)
    depths = np.empty((len(rows), *SHAPE), dtype=np.uint16)
    member_hashes = [dict() for _ in rows]
    with tarfile.open(archive, "r|gz", bufsize=2 << 20) as stream:
        for member in stream:
            target = files.pop(member.name, None)
            if target is None:
                continue
            index, kind = target
            assert member.isfile() and 0 < member.size < 8 * 1024**2
            raw = stream.extractfile(member).read()
            member_hashes[index][f"{kind}_member_sha256"] = hashlib.sha256(raw).hexdigest()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR if kind == "rgb" else cv2.IMREAD_UNCHANGED)
            assert image is not None
            if kind == "rgb":
                assert image.shape == (*SHAPE, 3)
                colors[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                assert image.shape == SHAPE and image.dtype == np.uint16
                depths[index] = image
            if not files:
                break
    assert not files, list(files)
    return colors, depths, member_hashes


def rectify(sequence, images, depth):
    (fx, fy, cx, cy), distortion = CAMERAS[sequence.split("_")[0]]
    camera = np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1)), dtype=np.float64)
    if any(distortion):
        maps = cv2.initUndistortRectifyMap(camera, np.array(distortion), None, camera, SHAPE[::-1], cv2.CV_32FC1)
        images = np.stack([cv2.remap(im, *maps, cv2.INTER_LINEAR) for im in images])
        depth = np.stack([cv2.remap(z, *maps, cv2.INTER_NEAREST) for z in depth])
    return images, depth, camera


def main():
    cfg = document(SPECIFICATION)["tum-camera-inputs"]
    metadata = document(ARCHIVE_RECEIPT)["archives"]
    previous = document(PRIOR_ROSTER)
    archives = {sequence: ROOT / metadata[sequence]["path"] for sequence in cfg["sequences"]}
    inputs = [ARCHIVE_RECEIPT, SOURCE_NOTE, PRIOR_ROSTER, *archives.values()]
    source_files = [Path(sys.modules[key].__file__) for key in ("measure", "tum", "protocol")]
    with run("tum-camera-inputs", Path(__file__), inputs, source_files, SPECIFICATION) as (folder, cfg):
        actual = document(folder / "run.json")["input_sha256"]
        for sequence, path in archives.items():
            record = metadata[sequence]
            assert path.stat().st_size == record["bytes"] and actual[record["path"]] == record["sha256"]
        roster, result = {}, {}
        for sequence, archive in archives.items():
            earlier = {row["rgb_file"] for clip in previous if clip["sequence"] == sequence for row in clip["frames"]}
            roster[sequence], result[sequence] = choose_frames(sequence, read_tables(archive, sequence), cfg, earlier)
            print(f"Locked {sequence}: {len(roster[sequence])} timestamp pairs", flush=True)
        dev_core.dump(folder / "roster.json", roster)
        source_members = {}
        for sequence, archive in archives.items():
            rgb, depth, member_hashes = selected_images(archive, sequence, roster[sequence])
            rgb, depth, camera = rectify(sequence, rgb, depth)
            np.savez_compressed(folder / f"{sequence}.npz", rgb=rgb, depth_uint16=depth, input_camera=camera)
            source_members[sequence] = member_hashes
            result[sequence]["input_camera"] = camera
            print(f"Prepared {sequence}: aligned {SHAPE[1]} by {SHAPE[0]}", flush=True)
        dev_core.dump(folder / "source_members.json", source_members)
        dev_core.dump(folder / "result.json", dict(sequences=result, total_frames=sum(v["selected"] for v in result.values()),
                      scope="Four locally registered TUM RGB-D recordings. Match by timestamps only. F1 RGB and depth "
                            "are remapped to the same rectified grid; F3 is supplied rectified. No poses used in selection."))


if __name__ == "__main__":
    main()
