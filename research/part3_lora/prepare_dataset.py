"""Build a compact mmap RGB-D dataset for UniDepth LoRA training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np


TUM_RUNS = {
    "fr1/xyz": (
        "fr1_xyz_full",
        "rgbd_dataset_freiburg1_xyz",
    ),
    "fr1/desk": (
        "fr1_desk_full",
        "rgbd_dataset_freiburg1_desk",
    ),
    "fr3/structure_texture_near": (
        "fr3_structure_texture_near_full",
        "rgbd_dataset_freiburg3_structure_texture_near",
    ),
    "fr3/walking_xyz": (
        "fr3_walking_xyz_full",
        "rgbd_dataset_freiburg3_walking_xyz",
    ),
    "fr3/structure_notexture_near": (
        "fr3_structure_notexture_near_dev",
        "rgbd_dataset_freiburg3_structure_notexture_near",
    ),
    "fr3/nostructure_texture_near_withloop": (
        "fr3_nostructure_texture_near_withloop_dev",
        "rgbd_dataset_freiburg3_nostructure_texture_near_withloop",
    ),
}


def read_image(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode: {path}")
    return image


def evenly_spaced_indices(count: int, limit: int) -> np.ndarray:
    if count <= limit:
        return np.arange(count)
    return np.linspace(0, count - 1, limit, dtype=int)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nyu-mat", type=Path, required=True)
    parser.add_argument("--nyu-folds", type=Path, required=True)
    parser.add_argument("--tum-report", type=Path, required=True)
    parser.add_argument("--tum-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=462)
    parser.add_argument("--width", type=int, default=616)
    parser.add_argument("--tum-frames-per-sequence", type=int, default=120)
    args = parser.parse_args()
    if args.height % 14 or args.width % 14:
        parser.error("height and width must be divisible by DINOv2 patch size 14")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    with args.nyu_folds.open(encoding="utf-8") as handle:
        nyu_rows = list(csv.DictReader(handle))
    records: list[tuple[str, str, str]] = [
        (
            f"nyu/{int(row['id']):04d}",
            f"nyu_fold_{int(row['fold'])}",
            "nyu",
        )
        for row in nyu_rows
    ]
    for sequence, (run_name, _) in TUM_RUNS.items():
        with (
            args.tum_report / "runs" / run_name / "per_frame_metrics.csv"
        ).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        selected = evenly_spaced_indices(
            len(rows), args.tum_frames_per_sequence
        )
        records.extend(
            (
                f"{sequence}/{rows[int(index)]['frame']}",
                f"tum_{sequence}",
                "tum",
            )
            for index in selected
        )

    count = len(records)
    image_path = args.output / "images.npy"
    depth_path = args.output / "depths.npy"
    images = np.lib.format.open_memmap(
        image_path,
        mode="w+",
        dtype=np.uint8,
        shape=(count, 3, args.height, args.width),
    )
    depths = np.lib.format.open_memmap(
        depth_path,
        mode="w+",
        dtype=np.float16,
        shape=(count, args.height, args.width),
    )
    groups = []
    names = []
    domains = []
    tum_metadata = {}
    for sequence, (run_name, sequence_directory) in TUM_RUNS.items():
        with (
            args.tum_report / "runs" / run_name / "per_frame_metrics.csv"
        ).open(encoding="utf-8") as handle:
            tum_metadata[sequence] = list(csv.DictReader(handle))

    nyu_index = 0
    tum_record_offsets = {
        sequence: 0 for sequence in TUM_RUNS
    }
    with h5py.File(args.nyu_mat, "r") as nyu:
        for output_index, (name, group, domain) in enumerate(records):
            if domain == "nyu":
                sample_id = int(name.split("/")[1])
                rgb = nyu["images"][sample_id].transpose(2, 1, 0)
                depth = nyu["depths"][sample_id].T.astype(np.float32)
                if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
                    raise RuntimeError(f"Unexpected NYU shape for {name}")
                rgb = cv2.resize(
                    rgb,
                    (args.width, args.height),
                    interpolation=cv2.INTER_AREA,
                )
                depth = cv2.resize(
                    depth,
                    (args.width, args.height),
                    interpolation=cv2.INTER_NEAREST,
                )
                nyu_index += 1
            else:
                sequence, frame_text = name.rsplit("/", 1)
                run_name, sequence_directory = TUM_RUNS[sequence]
                metadata = tum_metadata[sequence][int(frame_text)]
                sequence_root = args.tum_data / sequence_directory
                rgb_bgr = read_image(
                    sequence_root / metadata["rgb_file"],
                    cv2.IMREAD_COLOR,
                )
                depth_raw = read_image(
                    sequence_root / metadata["depth_file"],
                    cv2.IMREAD_UNCHANGED,
                )
                rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
                depth = depth_raw.astype(np.float32) / 5000.0
                rgb = cv2.resize(
                    rgb,
                    (args.width, args.height),
                    interpolation=cv2.INTER_AREA,
                )
                depth = cv2.resize(
                    depth,
                    (args.width, args.height),
                    interpolation=cv2.INTER_NEAREST,
                )
                print(
                    f"[tum] {sequence}: "
                    f"{tum_record_offsets[sequence] + 1}/"
                    f"{args.tum_frames_per_sequence}",
                    flush=True,
                )
                tum_record_offsets[sequence] += 1
            images[output_index] = np.transpose(rgb, (2, 0, 1))
            depths[output_index] = depth.astype(np.float16)
            groups.append(group)
            names.append(name)
            domains.append(domain)
            if (output_index + 1) % 100 == 0:
                print(f"[dataset] {output_index + 1}/{count}", flush=True)
    images.flush()
    depths.flush()
    del images, depths
    (args.output / "groups.txt").write_text(
        "\n".join(groups) + "\n",
        encoding="utf-8",
    )
    (args.output / "names.txt").write_text(
        "\n".join(names) + "\n",
        encoding="utf-8",
    )
    (args.output / "domains.txt").write_text(
        "\n".join(domains) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "frames": count,
        "height": args.height,
        "width": args.width,
        "tum_frames_per_sequence": args.tum_frames_per_sequence,
        "groups": sorted(set(groups)),
        "domains": sorted(set(domains)),
        "rgb_layout": "NCHW uint8 RGB",
        "depth_layout": "N,H,W float16 metres",
        "nyu_mat_sha256": sha256(args.nyu_mat),
        "nyu_folds_sha256": sha256(args.nyu_folds),
        "images_bytes": image_path.stat().st_size,
        "depths_bytes": depth_path.stat().st_size,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
