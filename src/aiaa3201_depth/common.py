"""Shared utilities for data, calibration, visualization, and metrics."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


INVALID_COLOR_BGR = (255, 0, 255)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_pfm(path: Path) -> np.ndarray:
    """Read a Middlebury PFM disparity map and return H x W x C float32."""
    with path.open("rb") as handle:
        magic = handle.readline().strip()
        if magic == b"PF":
            channels = 3
        elif magic == b"Pf":
            channels = 1
        else:
            raise ValueError(f"Unsupported PFM magic {magic!r}: {path}")
        dimensions = handle.readline().split()
        if len(dimensions) != 2:
            raise ValueError(f"Invalid PFM dimensions in {path}")
        width, height = map(int, dimensions)
        scale = float(handle.readline())
        endian = "<" if scale < 0 else ">"
        count = width * height * channels
        data = np.frombuffer(handle.read(count * 4), dtype=endian + "f4")
        if data.size != count:
            raise ValueError(
                f"Incomplete PFM payload: expected {count}, got {data.size}"
            )
        # PFM rows are stored bottom-to-top.
        return np.flipud(data.reshape(height, width, channels)).copy()


def parse_middlebury_calibration(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    camera_match = re.search(r"cam0=\[([^]]+)\]", text)
    if not camera_match:
        raise ValueError(f"cam0 missing from {path}")
    camera = np.fromstring(
        camera_match.group(1).replace(";", " "), sep=" ", dtype=np.float64
    )
    if camera.size != 9:
        raise ValueError(f"Unexpected cam0 matrix in {path}")
    camera = camera.reshape(3, 3)

    result: dict[str, Any] = {
        "focal_px": float(camera[0, 0]),
        "cx_px": float(camera[0, 2]),
        "cy_px": float(camera[1, 2]),
        "cam0": camera.tolist(),
    }
    numeric_keys = (
        "doffs",
        "baseline",
        "width",
        "height",
        "ndisp",
        "isint",
        "vmin",
        "vmax",
        "dyavg",
        "dymax",
    )
    for key in numeric_keys:
        match = re.search(rf"^{key}=([-+0-9.eE]+)$", text, re.MULTILINE)
        if match:
            result[key] = float(match.group(1))
    required = {"doffs", "baseline", "width", "height", "ndisp"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing {sorted(missing)} in {path}")
    return result


def image_to_bgr(image: np.ndarray, color: bool = True) -> np.ndarray:
    if color:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 image, got {image.shape}")
        return image
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Expected grayscale image, got {image.shape}")


def colorize_scalar(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    colormap: int = cv2.COLORMAP_TURBO,
    invalid_color: tuple[int, int, int] = INVALID_COLOR_BGR,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    normalized = np.zeros(values.shape, dtype=np.uint8)
    if vmax <= vmin:
        raise ValueError(f"Invalid visualization range {vmin}..{vmax}")
    scaled = (values - vmin) / (vmax - vmin)
    normalized[valid] = np.clip(scaled[valid] * 255.0, 0, 255).astype(np.uint8)
    image = cv2.applyColorMap(normalized, colormap)
    image[~valid] = invalid_color
    return image


def add_label(image: np.ndarray, text: str, height: int = 28) -> np.ndarray:
    bar = np.full((height, image.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        bar,
        text,
        (8, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, image])


def resize_for_sheet(image: np.ndarray, target_width: int = 300) -> np.ndarray:
    scale = target_width / image.shape[1]
    target_height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (target_width, target_height), cv2.INTER_AREA)


def metrics_summary(per_scene: list[dict[str, Any]]) -> dict[str, Any]:
    if not per_scene:
        raise ValueError("No scene metrics to summarize")
    common_pixels = sum(item["common_pixels"] for item in per_scene)
    gt_pixels = sum(item["valid_gt_pixels"] for item in per_scene)
    abs_error_sum = sum(item["absolute_error_sum_px"] for item in per_scene)
    squared_error_sum = sum(item["squared_error_sum_px2"] for item in per_scene)
    valid_fractions = [item["valid_prediction_fraction"] for item in per_scene]
    maes = [item["mae_px"] for item in per_scene]
    return {
        "scene_count": len(per_scene),
        "macro_mean_mae_px": float(np.mean(maes)),
        "micro_mae_px": float(abs_error_sum / common_pixels),
        "micro_rmse_px": float(np.sqrt(squared_error_sum / common_pixels)),
        "macro_mean_valid_prediction_fraction": float(np.mean(valid_fractions)),
        "micro_valid_prediction_fraction": float(common_pixels / gt_pixels),
        "common_pixels": int(common_pixels),
        "valid_gt_pixels": int(gt_pixels),
    }
