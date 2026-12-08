"""Validate and visually compare DAv2 and VDA predictions on one source video.

The script is deliberately conservative:

* it verifies the source video and frame IDs before pairing predictions;
* it keeps the two raw prediction arrays unchanged;
* it normalizes each model only for display over the whole clip;
* it reports missing metadata as a warning (or an error with --strict);
* it never treats relative-depth values as metric depth or computes an
  accuracy score for the video, which has no depth ground truth.

Supported DAv2 input forms are a single .npy/.npz file or a directory of
per-frame .npy/.npz files.  A temporal array may be T x H x W or H x W x T.
For an .npz file, use --dav2-key when the file contains more than one array.
The frame order must also be documented with `frame_ids` in the archive or a
CSV manifest; otherwise the script labels positional pairing as an assumption.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_sha256(left: str, right: str) -> bool:
    return left.strip().lower() == right.strip().lower()


def read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def infer_metadata_path(path: Path) -> Path | None:
    candidates: list[Path]
    if path.is_dir():
        candidates = [path / "run.json", path / "metadata.json", path / "manifest.json"]
    else:
        candidates = [path.with_name("run.json"), path.with_name("metadata.json")]
    return next((candidate for candidate in candidates if candidate.exists()), None)


def infer_frame_manifest(path: Path) -> Path | None:
    folder = path if path.is_dir() else path.parent
    candidates = [folder / "frame_manifest.csv", folder / "frames.csv"]
    return next((candidate for candidate in candidates if candidate.exists()), None)


def read_manifest_frame_ids(path: Path | None) -> list[int] | None:
    if path is None or not path.exists():
        return None
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return None
        id_column = next((name for name in ("source_frame_id", "frame_id") if name in reader.fieldnames), None)
        if id_column is None:
            raise ValueError(f"Frame manifest must have source_frame_id or frame_id column: {path}")
        try:
            return [int(row[id_column]) for row in reader]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid frame ID in manifest: {path}") from exc


def numeric_stem(path: Path) -> int | None:
    match = re.fullmatch(r"(?:frame[_-]?)?(\d+)", path.stem, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def load_array(path: Path, key: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Load one temporal prediction array and preserve provenance details."""
    if path.is_dir():
        files = sorted(
            [item for item in path.iterdir() if item.suffix.lower() in {".npy", ".npz"}],
            key=lambda item: (numeric_stem(item) is None, numeric_stem(item) or 0, item.name),
        )
        if not files:
            raise ValueError(f"No .npy/.npz prediction files found in {path}")
        frame_ids = [numeric_stem(item) for item in files]
        if any(frame_id is None for frame_id in frame_ids):
            raise ValueError("Per-frame prediction filenames must contain numeric frame IDs")
        frames: list[np.ndarray] = []
        source_files: list[str] = []
        for item in files:
            frame, _ = load_array(item, key=key)
            frame = np.asarray(frame)
            if frame.ndim == 3 and frame.shape[0] == 1:
                frame = frame[0]
            if frame.ndim != 2:
                raise ValueError(f"Per-frame file is not 2-D: {item} has shape {frame.shape}")
            frames.append(frame.astype(np.float32, copy=False))
            source_files.append(item.name)
        array = np.stack(frames, axis=0)
        return array, {"kind": "directory", "files": source_files, "frame_ids": frame_ids}

    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, allow_pickle=False)), {"kind": "npy", "path": str(path)}
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Unsupported prediction file: {path}")
    with np.load(path, allow_pickle=False) as archive:
        keys = list(archive.files)
        if key is None:
            preferred = [name for name in ("depths", "depth", "prediction", "predictions") if name in keys]
            if len(keys) == 1:
                key = keys[0]
            elif len(preferred) == 1:
                key = preferred[0]
            else:
                raise ValueError(f"Multiple arrays in {path}; pass --dav2-key. Keys: {keys}")
        if key not in archive.files:
            raise KeyError(f"Array key {key!r} not found in {path}; keys: {keys}")
        frame_id_key = next((name for name in ("source_frame_ids", "frame_ids") if name in keys), None)
        frame_ids = archive[frame_id_key].astype(np.int64).tolist() if frame_id_key else None
        return np.asarray(archive[key]), {
            "kind": "npz",
            "path": str(path),
            "key": key,
            "keys": keys,
            "frame_ids": frame_ids,
        }


def normalize_temporal(array: np.ndarray, frame_count: int, label: str) -> tuple[np.ndarray, str]:
    value = np.asarray(array)
    value = np.squeeze(value)
    if value.ndim != 3:
        raise ValueError(f"{label} must be a temporal 3-D array after squeeze; got {value.shape}")
    if value.shape[0] == frame_count:
        return value.astype(np.float32, copy=False), "T,H,W"
    if value.shape[-1] == frame_count:
        return np.moveaxis(value, -1, 0).astype(np.float32, copy=False), "H,W,T->T,H,W"
    raise ValueError(f"{label} has no temporal axis of length {frame_count}: {value.shape}")


def video_info(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {path}")
    frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if frames <= 0 or width <= 0 or height <= 0 or fps <= 0:
        raise RuntimeError(f"Invalid source-video metadata: {frames=}, {width=}, {height=}, {fps=}")
    return {"frames": frames, "width": width, "height": height, "fps": fps}


def read_video_frames(path: Path, expected: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while len(frames) < expected:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != expected:
        raise RuntimeError(f"Decoded {len(frames)} frames from {path}; expected {expected}")
    return frames


def finite_stats(array: np.ndarray, label: str) -> dict[str, Any]:
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains NaN or infinity")
    lower = float(array.min())
    upper = float(array.max())
    if not upper > lower:
        raise ValueError(f"{label} is constant ({lower})")
    return {"min": lower, "max": upper, "mean": float(array.mean()), "dtype": str(array.dtype)}


def metadata_video_hash(meta: dict[str, Any] | None) -> str | None:
    if not meta:
        return None
    for key in ("video_sha256", "source_video_sha256"):
        value = meta.get(key)
        if isinstance(value, str):
            return value
    source_video = meta.get("source_video")
    if isinstance(source_video, dict):
        for key in ("sha256", "video_sha256"):
            value = source_video.get(key)
            if isinstance(value, str):
                return value
    return None


def render_depth(depth: np.ndarray, lower: float, upper: float, invert: bool) -> np.ndarray:
    values = depth.astype(np.float32, copy=False)
    if invert:
        values = upper + lower - values
    gray = np.clip((values - lower) / (upper - lower) * 255.0, 0.0, 255.0).astype(np.uint8)
    # OpenCV's inferno is used for a dependency-light, deterministic display.
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def panel(frame: np.ndarray, title: str, width: int, height: int) -> np.ndarray:
    image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(image, (0, 0), (width - 1, height - 1), (240, 240, 240), 1)
    cv2.rectangle(image, (0, 0), (width, 32), (0, 0, 0), -1)
    cv2.putText(image, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def make_triptych(rgb: np.ndarray, dav2: np.ndarray, vda: np.ndarray, frame_id: int, width: int) -> np.ndarray:
    height = round(width * 9 / 16)
    result = np.concatenate(
        [
            panel(rgb, f"RGB | source frame {frame_id}", width, height),
            panel(dav2, "DAv2 | display only", width, height),
            panel(vda, "VDA | display only", width, height),
        ],
        axis=1,
    )
    footer = np.zeros((28, result.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        footer,
        "Both predictions are relative depth; colors are fixed over the full clip per model.",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([result, footer], axis=0)


def parse_keyframes(value: str, frame_count: int) -> list[int]:
    if value.strip().lower() == "default":
        requested = [0, 14, 28, 42, 56, frame_count - 1]
    else:
        requested = [int(item.strip()) for item in value.split(",") if item.strip()]
    result = []
    for item in requested:
        if item < 0 or item >= frame_count:
            raise ValueError(f"Keyframe {item} is outside 0..{frame_count - 1}")
        if item not in result:
            result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--vda-npz", type=Path, required=True)
    parser.add_argument("--dav2", type=Path, required=True, help="DAv2 .npy/.npz file or per-frame directory")
    parser.add_argument("--dav2-key", default=None)
    parser.add_argument("--dav2-metadata", type=Path, default=None)
    parser.add_argument("--dav2-frame-manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel-width", type=int, default=480)
    parser.add_argument("--keyframes", default="default", help="Comma-separated source IDs or 'default'")
    parser.add_argument("--invert-dav2", action="store_true", help="Invert DAv2 only for display; raw data is unchanged")
    parser.add_argument("--strict", action="store_true", help="Fail when DAv2 metadata is missing or hash is not documented")
    parser.add_argument("--validate-only", action="store_true", help="Validate and write metadata without rendering video/images")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    source = video_info(args.source_video)
    source_hash = sha256(args.source_video)
    if source["frames"] != 70:
        raise ValueError(f"Expected the accepted clip to contain 70 frames; got {source['frames']}")
    frames = read_video_frames(args.source_video, source["frames"])

    with np.load(args.vda_npz, allow_pickle=False) as archive:
        if "depths" not in archive.files:
            raise KeyError(f"VDA archive has no 'depths' key: {archive.files}")
        vda = np.asarray(archive["depths"])
    vda, vda_axis = normalize_temporal(vda, source["frames"], "VDA")
    vda_stats = finite_stats(vda, "VDA")

    dav2_raw, dav2_input = load_array(args.dav2, args.dav2_key)
    dav2, dav2_axis = normalize_temporal(dav2_raw, source["frames"], "DAv2")
    dav2_stats = finite_stats(dav2, "DAv2")

    vda_meta_path = args.vda_npz.parent / "run.json"
    vda_meta = read_json(vda_meta_path)
    dav2_meta_path = args.dav2_metadata or infer_metadata_path(args.dav2)
    dav2_meta = read_json(dav2_meta_path)
    frame_manifest_path = args.dav2_frame_manifest or infer_frame_manifest(args.dav2)
    vda_hash = metadata_video_hash(vda_meta)
    dav2_hash = metadata_video_hash(dav2_meta)
    warnings: list[str] = []
    if vda_hash and not same_sha256(vda_hash, source_hash):
        raise ValueError(f"VDA metadata video hash does not match source: {vda_hash} != {source_hash}")
    if not dav2_hash:
        warnings.append("DAv2 metadata does not document a video SHA-256 hash")
    elif not same_sha256(dav2_hash, source_hash):
        raise ValueError(f"DAv2 metadata video hash does not match source: {dav2_hash} != {source_hash}")
    meta_ids = None
    if dav2_meta:
        meta_ids = dav2_meta.get("source_frame_ids", dav2_meta.get("frame_ids"))
    ids = dav2_input.get("frame_ids") or meta_ids or read_manifest_frame_ids(frame_manifest_path)
    if ids is None:
        warnings.append("DAv2 source-frame IDs are not explicit; array order is assumed to be 0..69")
    elif ids != list(range(source["frames"])):
        raise ValueError(f"DAv2 source-frame IDs are not exactly 0..69 in order: {ids}")
    if args.strict and warnings:
        raise ValueError("; ".join(warnings))

    keyframes = parse_keyframes(args.keyframes, source["frames"])
    metadata: dict[str, Any] = {
        "status": "validated_with_warnings" if warnings else "validated",
        "source_video": {
            "path": str(args.source_video),
            "sha256": source_hash,
            **source,
            "frame_ids": list(range(source["frames"])),
        },
        "vda": {
            "path": str(args.vda_npz),
            "metadata_path": str(vda_meta_path) if vda_meta_path.exists() else None,
            "shape": list(vda.shape),
            "axis_interpretation": vda_axis,
            **vda_stats,
        },
        "dav2": {
            "input": dav2_input,
            "metadata_path": str(dav2_meta_path) if dav2_meta_path else None,
            "frame_manifest_path": str(frame_manifest_path) if frame_manifest_path else None,
            "source_frame_ids": ids,
            "frame_ids_verified": ids is not None,
            "shape": list(dav2.shape),
            "axis_interpretation": dav2_axis,
            **dav2_stats,
        },
        "pairing": {"frame_ids": list(range(source["frames"])), "count": source["frames"]},
        "display": {
            "palette": "inferno",
            "vda_normalization": {"min": vda_stats["min"], "max": vda_stats["max"], "scope": "whole clip"},
            "dav2_normalization": {"min": dav2_stats["min"], "max": dav2_stats["max"], "scope": "whole clip", "inverted": args.invert_dav2},
            "keyframes": keyframes,
            "raw_arrays_unchanged": True,
        },
        "warnings": warnings,
        "interpretation_boundary": "No metric accuracy claim: the supplied video has no depth ground truth.",
    }
    (args.output / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if args.validate_only:
        print(json.dumps(metadata, indent=2))
        return

    lower_vda, upper_vda = vda_stats["min"], vda_stats["max"]
    lower_dav2, upper_dav2 = dav2_stats["min"], dav2_stats["max"]
    keyframe_dir = args.output / "keyframes"
    keyframe_dir.mkdir(exist_ok=True)
    panels: dict[int, np.ndarray] = {}
    for frame_id in range(source["frames"]):
        dav2_color = render_depth(dav2[frame_id], lower_dav2, upper_dav2, args.invert_dav2)
        vda_color = render_depth(vda[frame_id], lower_vda, upper_vda, False)
        triptych = make_triptych(frames[frame_id], dav2_color, vda_color, frame_id, args.panel_width)
        if frame_id in keyframes:
            panels[frame_id] = triptych
            cv2.imwrite(str(keyframe_dir / f"frame_{frame_id:04d}.png"), triptych)

    video_path = args.output / "rgb_dav2_vda_comparison.mp4"
    first = next(iter(panels.values()), None)
    if first is None:
        first = make_triptych(
            frames[0],
            render_depth(dav2[0], lower_dav2, upper_dav2, args.invert_dav2),
            render_depth(vda[0], lower_vda, upper_vda, False),
            0,
            args.panel_width,
        )
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), source["fps"], (first.shape[1], first.shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {video_path}")
    try:
        for frame_id in range(source["frames"]):
            dav2_color = render_depth(dav2[frame_id], lower_dav2, upper_dav2, args.invert_dav2)
            vda_color = render_depth(vda[frame_id], lower_vda, upper_vda, False)
            triptych = make_triptych(frames[frame_id], dav2_color, vda_color, frame_id, args.panel_width)
            writer.write(triptych)
    finally:
        writer.release()
    metadata["outputs"] = {"video": str(video_path), "keyframes": [str(keyframe_dir / f"frame_{i:04d}.png") for i in keyframes]}
    (args.output / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
