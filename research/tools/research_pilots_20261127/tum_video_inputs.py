"""Bind prior TUM clip RGB and recover synchronized sensor frames from local archives."""

from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import tarfile

from pilot_io import ROOT, dev_core, document, run
from tum_camera_inputs import ARCHIVE_RECEIPT, OUT, PRIOR_ROSTER, SOURCE_NOTE, read_tables
from measure import H, W, camera_for, read_images
from tum import closest

import cv2
import numpy as np


SPEC = Path(__file__).with_name("tum_video_spec.json")
PREVIOUS = PRIOR_ROSTER.parent


def associate(clips, archives, max_skew):
    pairs = {}
    for seq, path in archives.items():
        listed = read_tables(path, seq)["depth"]
        stamps = [time for time, _ in listed]
        for clip in clips:
            if clip["sequence"] != seq:
                continue
            association = []
            for index, row in enumerate(clip["frames"]):
                t, name = listed[closest(stamps, row["rgb_time"])]
                if abs(t - row["rgb_time"]) <= max_skew:
                    association.append(dict(index=index, time=t, file=name))
            known = {r["index"]: r for r in association}
            assert all(known[r["index"]] == r for r in clip["depths"])
            pairs[clip["clip"]] = association
    return pairs


def load_measured(archive, seq, filenames, maps):
    keys = {f"rgbd_dataset_{seq}/{name}": name for name in filenames}
    decoded, hashes = {}, {}
    with tarfile.open(archive, "r|gz", bufsize=2 << 20) as bundle:
        for member in bundle:
            name = keys.pop(member.name, None)
            if name is None:
                continue
            assert member.isfile() and 0 < member.size < 8 * 1024**2
            raw = bundle.extractfile(member).read()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            raw = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            assert raw.dtype == np.uint16 and raw.shape == (480, 640)
            decoded[name] = cv2.remap(raw, *maps, cv2.INTER_NEAREST)
            if not keys:
                break
    assert not keys, keys
    return decoded, hashes


def write_sequence(folder, seq, clips, table, archive):
    k, maps = camera_for(seq)
    targets = {r["file"] for clip in clips for r in table[clip["clip"]]}
    depths, hashes = load_measured(archive, seq, targets, maps)
    roster, repeats = [], 0
    for clip in clips:
        name, fs = clip["clip"], clip["frames"]
        rgb, endpoints, known_k = read_images(clip, PREVIOUS / "native_inputs" / seq)
        assert np.array_equal(k, known_k) and rgb.shape == (len(fs), H, W, 3)
        z = np.zeros((len(fs), H, W), dtype=np.uint16)
        measured_times = np.full(len(fs), np.nan)
        for row in table[name]:
            frame = row["index"]
            z[frame], measured_times[frame] = depths[row["file"]], row["time"]
            if frame in endpoints:
                assert np.array_equal(z[frame].astype(float) / 5000., endpoints[frame])
                repeats += 1
        np.savez_compressed(folder / f"{name}.npz", rgb=rgb, sensor=z, sensor_times=measured_times, camera=k,
                            rgb_times=[r["rgb_time"] for r in fs], position=[r["pos_world_m"] for r in fs],
                            camera_to_world=[r["camera_to_world"] for r in fs])
        skew = np.abs(measured_times - [r["rgb_time"] for r in fs])
        roster.append({**{field: clip[field] for field in ("clip", "kind", "category", "sequence", "axial_m", "lateral_m", "end_rotation_deg")},
                       "frames": len(fs), "depth_frames": int(np.isfinite(skew).sum()),
                       "duplicate_depth_assignments": int(np.isfinite(skew).sum() - len(set(measured_times[np.isfinite(skew)]))),
                       "max_rgb_depth_skew_ms": float(np.nanmax(skew) * 1000), "associated": table[name]})
    return roster, hashes, repeats


def main():
    clips = document(PRIOR_ROSTER)
    archives_info = document(ARCHIVE_RECEIPT)["archives"]
    by_sequence = defaultdict(list)
    for clip in clips:
        by_sequence[clip["sequence"]].append(clip)
    archives = {seq: ROOT / archives_info[seq]["path"] for seq in by_sequence}
    legacy_receipt = PREVIOUS / "run.json"
    sources = [Path(sys.modules[k].__file__) for k in ("tum_camera_inputs", "measure", "tum", "protocol")]
    rgb_and_prior_depth = sorted({PREVIOUS / "native_inputs" / c["sequence"] / r[k] for c in clips for k, records in
                                  (("rgb_file", c["frames"]), ("file", c["depths"])) for r in records})
    inputs = [PRIOR_ROSTER, legacy_receipt, SOURCE_NOTE, ARCHIVE_RECEIPT, *archives.values(), *rgb_and_prior_depth]
    with run("tum-video-inputs", Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        recorded = document(legacy_receipt)
        assert recorded["status"] == "completed"
        current = document(folder / "run.json")["input_sha256"]
        assert all(current[p.relative_to(ROOT).as_posix()] == recorded["output_sha256"][p.relative_to(ROOT).as_posix()]
                   for p in (PRIOR_ROSTER, *rgb_and_prior_depth))
        assert all(current[r["path"]] == r["sha256"] for seq, r in archives_info.items() if seq in archives)
        assert len(clips) == cfg["expected_clips"] and all(len(c["frames"]) == cfg["expected_frames_per_clip"] for c in clips)
        associations = associate(clips, archives, cfg["maximum_rgb_depth_skew_s"])
        output, hashes, endpoints = [], {}, 0
        for seq, items in by_sequence.items():
            seq_rows, hashes[seq], checks = write_sequence(folder, seq, items, associations, archives[seq])
            output.extend(seq_rows)
            endpoints += checks
            print(f"{seq}: {len(items)} clips and {sum(row['depth_frames'] for row in seq_rows)} synchronized depths", flush=True)
        assert endpoints == sum(len(c["depths"]) for c in clips)
        dev_core.dump(folder / "roster.json", output)
        dev_core.dump(folder / "source_depth_members.json", hashes)
        dev_core.dump(folder / "result.json", dict(clips=len(clips), recordings=len(by_sequence), rgb_frames=sum(r["frames"] for r in output),
                      associated_depth_frames=sum(r["depth_frames"] for r in output), repeated_assignments=sum(r["duplicate_depth_assignments"] for r in output),
                      reproduced_previous_depth_assignments=endpoints, grid_hw=[H, W],
                      scope="Same 21 clips as the earlier motion experiment. Additional depth images matched by timestamps alone. "
                            "Preserve original RGB frame order, calibrated working grid, and recorded pose for each original RGB timestamp."))


if __name__ == "__main__":
    main()
