"""Prepare sparse RGB-depth-mask views from ETH3D laser scans."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
DEFAULT_SCENES = ("office", "pipes", "meadow")


def long_path(path: Path) -> str:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return source


def read_text(path: Path) -> str:
    with open(long_path(path), encoding="utf-8") as handle:
        return handle.read()


def read_ply_metadata(path: Path) -> tuple[dict[str, tuple[str, str]], int, int]:
    with open(long_path(path), "rb") as handle:
        header_lines = []
        while True:
            line = handle.readline()
            if not line:
                raise RuntimeError(f"Missing PLY end_header: {path}")
            text = line.decode("ascii").strip()
            header_lines.append(text)
            if text == "end_header":
                offset = handle.tell()
                break
    properties = {}
    vertex_count = 0
    in_vertex = False
    for line in header_lines:
        if line.startswith("element vertex "):
            vertex_count = int(line.split()[-1])
            in_vertex = True
            continue
        if line.startswith("element ") and not line.startswith("element vertex "):
            in_vertex = False
        if in_vertex and line.startswith("property "):
            parts = line.split()
            if len(parts) == 3:
                properties[parts[2]] = (parts[1], parts[2])
    return properties, vertex_count, offset


def read_scan_points(path: Path) -> np.ndarray:
    properties, count, offset = read_ply_metadata(path)
    required = {"x", "y", "z"}
    if not required.issubset(properties):
        raise RuntimeError(f"PLY lacks x/y/z: {path}")
    dtype_fields = []
    for name, (dtype_name, _) in properties.items():
        dtype = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "float64": "<f8",
        }.get(dtype_name)
        if dtype is None:
            raise RuntimeError(f"Unsupported PLY property {dtype_name}")
        dtype_fields.append((name, dtype))
    dtype = np.dtype(dtype_fields)
    vertices = np.memmap(
        long_path(path),
        dtype=dtype,
        mode="r",
        offset=offset,
        shape=(count,),
    )
    return np.stack(
        [vertices["x"], vertices["y"], vertices["z"]],
        axis=1,
    ).astype(np.float32)


def read_alignment(path: Path) -> dict[str, np.ndarray]:
    text = read_text(path)
    result = {}
    pattern = re.compile(
        r'<MLMesh label="([^"]+)"[^>]*>.*?<MLMatrix44>(.*?)</MLMatrix44>',
        flags=re.DOTALL,
    )
    for match in pattern.finditer(text):
        label = Path(match.group(1)).name
        values = np.fromstring(match.group(2), sep=" ", dtype=np.float64)
        if values.size != 16:
            raise RuntimeError(f"Invalid 4x4 transform in {path}")
        result[label] = values.reshape(4, 4)
    return result


def read_colmap_images(
    path: Path,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    lines = read_text(path).splitlines()
    images = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 10 or not fields[0].isdigit():
            continue
        qvec = np.asarray([float(value) for value in fields[1:5]])
        tvec = np.asarray([float(value) for value in fields[5:8]])
        w, x, y, z = qvec / np.linalg.norm(qvec)
        rotation = np.asarray(
            [
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - w * z),
                    2 * (x * z + w * y),
                ],
                [
                    2 * (x * y + w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - w * x),
                ],
                [
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )
        images.append((fields[9], rotation, tvec))
    return images


def read_camera(path: Path) -> tuple[int, int, float, float, float, float]:
    for line in read_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) >= 8 and fields[1] == "PINHOLE":
            width = int(fields[2])
            height = int(fields[3])
            fx, fy, cx, cy = (float(value) for value in fields[4:8])
            return width, height, fx, fy, cx, cy
    raise RuntimeError(f"No PINHOLE camera in {path}")


def evenly_spaced_indices(count: int, maximum: int) -> list[int]:
    if count <= maximum:
        return list(range(count))
    return sorted(
        {
            int(index)
            for index in np.linspace(0, count - 1, maximum, dtype=int)
        }
    )


def project_points(
    vertices: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    width: int,
    height: int,
    source_width: int,
    source_height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    depth = np.full((height, width), np.inf, dtype=np.float32)
    scale_x = width / source_width
    scale_y = height / source_height
    for start in range(0, len(vertices), 1_000_000):
        points = vertices[start : start + 1_000_000]
        camera_points = (
            points @ rotation.T.astype(np.float32)
            + translation.astype(np.float32)
        )
        z = camera_points[:, 2]
        valid = np.isfinite(z) & (z > 0.05) & (z < 80.0)
        if not valid.any():
            continue
        camera_points = camera_points[valid]
        z = z[valid]
        px = (fx * camera_points[:, 0] / z + cx) * scale_x
        py = (fy * camera_points[:, 1] / z + cy) * scale_y
        inside = (
            (px >= 0)
            & (px < width)
            & (py >= 0)
            & (py < height)
        )
        if not inside.any():
            continue
        indices = (
            py[inside].astype(np.int32) * width
            + px[inside].astype(np.int32)
        )
        np.minimum.at(depth.reshape(-1), indices, z[inside])
    return depth


def save_contact_panel(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    label: str,
) -> np.ndarray:
    visualization = np.zeros_like(depth, dtype=np.float32)
    visualization[mask] = depth[mask]
    valid = visualization[mask]
    if valid.size:
        low, high = np.percentile(valid, [2, 98])
        normalized = np.clip(
            (visualization - low) / max(high - low, 1e-8),
            0,
            1,
        )
    else:
        normalized = np.zeros_like(visualization)
    color = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    color[~mask] = 0
    pair = np.concatenate((rgb, color), axis=1)
    cv2.rectangle(pair, (0, pair.shape[0] - 28), (pair.shape[1], pair.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        pair,
        label,
        (8, pair.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return pair


def save_contact_grid(panels: list[np.ndarray], path: Path) -> None:
    if not panels:
        return
    columns = 2
    rows = (len(panels) + columns - 1) // columns
    blank = np.zeros_like(panels[0])
    padded = panels + [blank] * (rows * columns - len(panels))
    horizontal_rows = [
        np.concatenate(padded[index : index + columns], axis=1)
        for index in range(0, len(padded), columns)
    ]
    cv2.imwrite(str(path), np.concatenate(horizontal_rows, axis=0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eth3d-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views-per-scene", type=int, default=10)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest_rows = []
    scene_records = []
    contact_panels = []

    for scene in args.scenes:
        scene_contact_panels = []
        scene_root = args.eth3d_root / scene
        source_width, source_height, fx, fy, cx, cy = read_camera(
            scene_root / "dslr_calibration_undistorted" / "cameras.txt"
        )
        images = read_colmap_images(
            scene_root / "dslr_calibration_undistorted" / "images.txt"
        )
        transforms = read_alignment(
            scene_root / "dslr_scan_eval" / "scan_alignment.mlp"
        )
        scans = []
        for scan_name, transform in transforms.items():
            points = read_scan_points(
                scene_root / "dslr_scan_eval" / scan_name
            )
            homogeneous = np.concatenate(
                (points, np.ones((len(points), 1), dtype=np.float32)),
                axis=1,
            )
            scans.append((homogeneous @ transform.T.astype(np.float32))[:, :3])
        all_points = np.concatenate(scans, axis=0)
        occluder_points = read_scan_points(
            scene_root / "occlusion" / "splats.ply"
        )
        selected = evenly_spaced_indices(
            len(images),
            args.views_per_scene,
        )
        for image_index in selected:
            image_name, rotation, translation = images[image_index]
            image_path = scene_root / "images" / image_name
            encoded = np.fromfile(
                "\\\\?\\" + str(image_path.resolve()),
                dtype=np.uint8,
            )
            rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if rgb is None:
                raise RuntimeError(f"Cannot decode {image_path}")
            rgb = cv2.resize(
                rgb,
                (args.width, args.height),
                interpolation=cv2.INTER_AREA,
            )
            sparse_depth = project_points(
                all_points,
                rotation,
                translation,
                args.width,
                args.height,
                source_width,
                source_height,
                fx,
                fy,
                cx,
                cy,
            )
            occlusion = project_points(
                occluder_points,
                rotation,
                translation,
                args.width,
                args.height,
                source_width,
                source_height,
                fx,
                fy,
                cx,
                cy,
            )
            mask = np.isfinite(sparse_depth)
            projected_pixels = np.flatnonzero(mask)
            occluded = (
                np.isfinite(occlusion.reshape(-1)[projected_pixels])
                & (
                    occlusion.reshape(-1)[projected_pixels]
                    < sparse_depth.reshape(-1)[projected_pixels] - 0.02
                )
            )
            mask.reshape(-1)[projected_pixels[occluded]] = False
            depth = np.where(mask, sparse_depth, 0.0).astype(np.float16)
            if mask.sum() < 500:
                continue
            stem = Path(image_name).stem
            target = args.output / scene
            target.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target / f"{stem}.png"), rgb)
            np.savez_compressed(
                target / f"{stem}.npz",
                depth=depth,
                mask=mask.astype(np.uint8),
            )
            manifest_rows.append(
                {
                    "scene": scene,
                    "image_id": Path(image_name).stem,
                    "image": str(Path(scene) / f"{stem}.png"),
                    "depth": str(Path(scene) / f"{stem}.npz"),
                    "valid_pixels": int(mask.sum()),
                    "valid_fraction": float(mask.mean()),
                }
            )
            contact_panels.append(
                save_contact_panel(
                    rgb,
                    depth.astype(np.float32),
                    mask,
                    f"{scene}/{stem} | valid={mask.mean() * 100:.1f}%",
                )
            )
            scene_contact_panels.append(contact_panels[-1])
        save_contact_grid(
            scene_contact_panels,
            args.output / f"contact_sheet_{scene}.jpg",
        )
        scene_records.append(
            {
                "scene": scene,
                "available_images": len(images),
                "selected_images": sum(
                    row["scene"] == scene for row in manifest_rows
                ),
                "scan_points": int(len(all_points)),
                "occlusion_vertices": int(len(occluder_points)),
            }
        )
        del scans, all_points, occluder_points

    with (args.output / "frame_manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    if contact_panels:
        save_contact_grid(
            contact_panels[:9],
            args.output / "contact_sheet.jpg",
        )
    metadata = {
        "version": "eth3d-gate-external-2026-12-02-v1",
        "scenes": scene_records,
        "frames": len(manifest_rows),
        "target_size": [args.width, args.height],
        "depth_units": "metres",
        "gt_construction": (
            "laser scans transformed by scan_alignment.mlp and projected "
            "through COLMAP world-to-camera poses; occlusion splats reject "
            "points behind the projected occlusion proxy"
        ),
        "model_results_used": False,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
