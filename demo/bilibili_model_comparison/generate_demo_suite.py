"""Generate Part III qualitative demos from short Bilibili clips.

For each clip this script compares:
  original RGB | Base UniDepth | Raw rank-4 LoRA | Center-half

It also writes a fixed-range temporal depth-distribution map. Bilibili clips
have no depth ground truth, so these outputs are qualitative only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


CLIP_IDS = (
    "bili_city_walk",
    "bili_snow_night",
    "bili_train_window",
    "bili_mountain_walk",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--clip-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--infer-width", type=int, default=640)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    selected = [entry for entry in entries if entry.get("id") in CLIP_IDS]
    if len(selected) != len(CLIP_IDS):
        found = {entry["id"] for entry in selected}
        missing = sorted(set(CLIP_IDS) - found)
        raise RuntimeError(f"Missing manifest entries: {missing}")
    order = {name: index for index, name in enumerate(CLIP_IDS)}
    return sorted(selected, key=lambda entry: order[entry["id"]])


def read_video(path: Path, max_frames: int) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 24.0
    frames: list[np.ndarray] = []
    while not max_frames or len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded: {path}")
    return frames, fps


def infer(model, rgb_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    with torch.inference_mode():
        outputs = model.infer(tensor)
        depth = outputs["depth"].detach().float().cpu().numpy().squeeze()
    if not np.isfinite(depth).all():
        raise RuntimeError("UniDepth returned a non-finite depth map")
    return np.clip(depth, 0.001, 10.0).astype(np.float32)


def center_half(base: np.ndarray, lora: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = base.shape
    yy, xx = np.indices(base.shape)
    valid = (
        np.isfinite(base)
        & np.isfinite(lora)
        & (base > 0.001)
        & (lora > 0.001)
    )
    center = (
        (yy >= height // 4)
        & (yy < 3 * height // 4)
        & (xx >= width // 4)
        & (xx < 3 * width // 4)
        & valid
    )
    if not center.any():
        return base.copy(), 0.0
    scale = float(
        np.median(
            np.clip(
                np.log(lora[center] / base[center]),
                -0.3,
                0.3,
            )
        )
    )
    prediction = np.exp(
        np.log(base)
        + 0.5 * (np.log(lora) - scale - np.log(base))
    )
    return np.clip(prediction, 0.001, 10.0).astype(np.float32), scale


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    low = math.log(0.1)
    high = math.log(10.0)
    normalized = (np.log(np.clip(depth, 0.1, 10.0)) - low) / (high - low)
    gray = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    near = np.clip(normalized, 0, 1)[..., None]
    scientific = np.clip(
        np.array([40, 40, 245], dtype=np.float32)[None, None, :] * near
        + np.array([35, 15, 25], dtype=np.float32)[None, None, :],
        0,
        255,
    ).astype(np.uint8)
    return cv2.addWeighted(colored, 0.45, scientific, 0.55, 0.0)


def fit_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    image_height, image_width = image.shape[:2]
    scale = min(width / image_width, height / image_height)
    resized_width = max(1, round(image_width * scale))
    resized_height = max(1, round(image_height * scale))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    panel[top : top + resized_height, left : left + resized_width] = resized
    return panel


def labeled_panel(
    image_bgr: np.ndarray,
    title: str,
    width: int,
    height: int,
) -> np.ndarray:
    panel = fit_panel(image_bgr, width, height)
    cv2.rectangle(panel, (0, 0), (width - 1, 42), (15, 15, 15), -1)
    cv2.putText(
        panel,
        title,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return panel


def make_composite(
    original: np.ndarray,
    base: np.ndarray,
    lora: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    panels = (
        labeled_panel(original, "Original RGB", 960, 540),
        labeled_panel(colorize_depth(base), "Base UniDepth", 960, 540),
        labeled_panel(colorize_depth(lora), "Raw rank-4 LoRA", 960, 540),
        labeled_panel(colorize_depth(center), "Center-half LoRA", 960, 540),
    )
    return np.vstack(
        (
            np.hstack(panels[:2]),
            np.hstack(panels[2:]),
        )
    )


def write_video(path: Path, frames, fps: float) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (1920, 1080),
        fps=fps,
        codec="libx264",
        quality=7,
        pix_fmt_out="yuv420p",
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for frame_bgr in frames:
            writer.send(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()


def depth_histogram(depth: np.ndarray) -> np.ndarray:
    small = cv2.resize(depth, (160, 90), interpolation=cv2.INTER_AREA)
    counts, _ = np.histogram(
        small,
        bins=64,
        range=(0.1, 10.0),
        density=False,
    )
    return counts.astype(np.float64) / max(float(small.size), 1.0)


def plot_timeline(
    path: Path,
    histograms: dict[str, np.ndarray],
    fps: float,
    title: str,
) -> None:
    names = ("base", "raw_lora", "center_half")
    labels = ("Base UniDepth", "Raw rank-4 LoRA", "Center-half")
    edges = np.geomspace(0.1, 10.0, 65)
    times = np.arange(next(iter(histograms.values())).shape[0]) / fps
    vmax = max(float(values.max()) for values in histograms.values())
    vmax = max(vmax, 1e-8)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(14, 9),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for axis, name, label in zip(axes, names, labels, strict=True):
        matrix = histograms[name]
        axis.pcolormesh(
            np.r_[times, times[-1] + 1.0 / fps],
            edges,
            matrix.T,
            shading="auto",
            cmap="magma",
            vmin=0,
            vmax=vmax,
        )
        axis.set_yscale("log")
        axis.set_ylabel("Depth (m)")
        axis.set_title(label, loc="left", fontsize=11)
        axis.grid(False)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle(
        f"{title}\nTemporal metric-depth distribution; common color scale",
        fontsize=14,
    )
    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(vmin=0, vmax=vmax), cmap="magma"),
        ax=axes,
        shrink=0.82,
    )
    colorbar.set_label("Pixel fraction per depth bin")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def contact_sheet(
    path: Path,
    samples: list[dict[str, np.ndarray]],
) -> None:
    columns = ("original", "base", "raw_lora", "center_half")
    labels = ("Original", "Base", "Raw LoRA", "Center-half")
    sheet = np.zeros((len(samples) * 300, len(columns) * 480, 3), dtype=np.uint8)
    for row, sample in enumerate(samples):
        for column, (name, label) in enumerate(zip(columns, labels, strict=True)):
            image = sample[name]
            if name != "original":
                image = colorize_depth(image)
            panel = labeled_panel(image, label, 480, 300)
            top = row * 300
            left = column * 480
            sheet[top : top + 300, left : left + 480] = panel
    cv2.imwrite(str(path), sheet)


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)

    sys.path.insert(0, str(args.unidepth_repo.resolve()))
    sys.path.insert(0, str(args.adapter.parents[2]))
    from lora_utils import (
        inject_lora,
        load_lora_state_dict,
        set_eval_mode,
        set_lora_enabled,
    )
    from unidepth.models import UniDepthV2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this demo suite")
    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to("cuda")
    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    config = payload["config"]
    inject_lora(
        model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config["dropout"]),
        last_blocks=int(config["last_blocks"]),
    )
    load_lora_state_dict(model, payload["lora"])
    set_eval_mode(model)

    summaries = []
    contacts = []
    suite_started = time.perf_counter()
    for entry in manifest:
        clip_path = args.clip_root / entry["output"]
        frames, fps = read_video(clip_path, args.frames)
        histograms = {
            "base": [],
            "raw_lora": [],
            "center_half": [],
        }
        deltas = []
        scales = []
        contact_sample = None
        started = time.perf_counter()

        def generated_frames():
            nonlocal contact_sample
            for index, frame in enumerate(frames):
                infer_frame = frame
                if args.infer_width and frame.shape[1] > args.infer_width:
                    infer_width = args.infer_width
                    infer_height = round(frame.shape[0] * infer_width / frame.shape[1])
                    infer_frame = cv2.resize(
                        frame,
                        (infer_width, infer_height),
                        interpolation=cv2.INTER_AREA,
                    )
                set_lora_enabled(model, False)
                base = infer(model, infer_frame)
                set_lora_enabled(model, True)
                lora = infer(model, infer_frame)
                center, scale = center_half(base, lora)
                delta = float(np.mean(np.abs(np.log(lora / base))))
                deltas.append(delta)
                scales.append(scale)
                histograms["base"].append(depth_histogram(base))
                histograms["raw_lora"].append(depth_histogram(lora))
                histograms["center_half"].append(depth_histogram(center))
                if index == min(30, len(frames) - 1):
                    contact_sample = {
                        "original": frame.copy(),
                        "base": base.copy(),
                        "raw_lora": lora.copy(),
                        "center_half": center.copy(),
                    }
                composite = make_composite(frame, base, lora, center)
                if (index + 1) % 10 == 0 or index + 1 == len(frames):
                    elapsed = time.perf_counter() - started
                    print(
                        f"[{entry['id']}] {index + 1}/{len(frames)} "
                        f"elapsed={elapsed:.1f}s "
                        f"mean_delta={np.mean(deltas):.4f}",
                        flush=True,
                    )
                yield composite

        video_path = args.output / f"{entry['id']}_comparison.mp4"
        write_video(video_path, generated_frames(), fps)
        matrix = {
            name: np.stack(values).astype(np.float32)
            for name, values in histograms.items()
        }
        np.savez_compressed(
            args.output / f"{entry['id']}_depth_histograms.npz",
            fps=np.float32(fps),
            edge_m=np.geomspace(0.1, 10.0, 65).astype(np.float32),
            **matrix,
        )
        timeline_path = args.output / f"{entry['id']}_depth_timeline.png"
        plot_timeline(
            timeline_path,
            matrix,
            fps,
            entry["id"].replace("_", " ").title(),
        )
        contacts.append(contact_sample)
        elapsed = time.perf_counter() - started
        summaries.append(
            {
                "id": entry["id"],
                "source_url": entry.get("source_url"),
                "bvid": entry.get("bvid"),
                "source_start": entry.get("start"),
                "frames": len(frames),
                "fps": fps,
                "seconds": len(frames) / fps,
                "inference_width": args.infer_width,
                "comparison_video": video_path.name,
                "depth_timeline": timeline_path.name,
                "mean_absolute_log_depth_difference": float(np.mean(deltas)),
                "median_center_log_scale": float(np.median(scales)),
                "elapsed_seconds": elapsed,
            }
        )

    contact_sheet(args.output / "suite_contact_sheet.jpg", contacts)
    summary = {
        "scope": "qualitative video demo; no metric-depth ground truth",
        "methods": [
            "Base UniDepthV2-Small",
            "Raw rank-4 LoRA",
            "Center-half",
        ],
        "fixed_log_depth_range_m": [0.1, 10.0],
        "clips": summaries,
        "suite_elapsed_seconds": time.perf_counter() - suite_started,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
