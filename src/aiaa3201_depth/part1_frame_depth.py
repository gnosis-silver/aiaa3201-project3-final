from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

from .common import add_label, colorize_scalar, sha256_file, write_json


APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOWNLOAD_ROOT = APP_ROOT / "external"


def read_video(
    path: Path, frame_limit: int
) -> tuple[list[np.ndarray], float, dict[str, Any]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    while len(frames) < frame_limit:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        frames.append(frame_bgr)
    capture.release()
    if not frames:
        raise ValueError("No frames decoded")
    return (
        frames,
        fps,
        {
            "declared_frame_count": declared_frames,
            "decoded_frame_count": len(frames),
            "fps": fps,
            "frame_size_wh": [width, height],
            "duration_seconds": len(frames) / fps,
            "requested_first_n_frames": frame_limit,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Depth Anything V2-Small independently on video frames and save "
            "relative depth with one fixed normalization over the full clip."
        )
    )
    parser.add_argument("--download-root", type=Path, default=DEFAULT_DOWNLOAD_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=APP_ROOT / "outputs" / "part1" / "frame_depth",
    )
    parser.add_argument("--frame-limit", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument(
        "--precision",
        choices=["fp32", "amp-fp16"],
        default="fp32",
    )
    args = parser.parse_args()

    import torch

    video_path = args.download_root / "video" / "davis_rollercoaster.mp4"
    repo = args.download_root / "repos" / "Depth-Anything-V2"
    checkpoint = (
        args.download_root / "checkpoints" / "depth_anything_v2_vits.pth"
    )
    for required in (video_path, repo, checkpoint):
        if not required.exists():
            raise FileNotFoundError(required)

    sys.path.insert(0, str(repo))
    from depth_anything_v2.dpt import DepthAnythingV2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_config = {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    }
    model = DepthAnythingV2(**model_config)
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    frames, fps, video_info = read_video(video_path, args.frame_limit)
    output_root = args.output_root
    rgb_root = output_root / "rgb"
    vis_root = output_root / "depth_vis"
    rgb_root.mkdir(parents=True, exist_ok=True)
    vis_root.mkdir(parents=True, exist_ok=True)

    depths: list[np.ndarray] = []
    frame_times: list[dict[str, Any]] = []
    total_start = time.perf_counter()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    for index, frame_bgr in enumerate(frames):
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            if args.precision == "amp-fp16" and device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    depth = model.infer_image(frame_bgr, input_size=args.input_size)
            else:
                depth = model.infer_image(frame_bgr, input_size=args.input_size)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != frame_bgr.shape[:2]:
            raise ValueError(
                f"Frame {index}: depth shape {depth.shape} != RGB {frame_bgr.shape[:2]}"
            )
        if not np.isfinite(depth).all():
            raise ValueError(f"Frame {index}: non-finite depth output")
        depths.append(depth)
        frame_times.append(
            {
                "frame": index,
                "inference_seconds": elapsed,
                "min": float(depth.min()),
                "max": float(depth.max()),
                "mean": float(depth.mean()),
            }
        )
        cv2.imwrite(str(rgb_root / f"frame_{index:04d}.png"), frame_bgr)
        print(f"[frame depth] {index + 1:02d}/{len(frames)}", flush=True)

    total_elapsed = time.perf_counter() - total_start
    depth_stack = np.stack(depths, axis=0)
    finite = np.isfinite(depth_stack)
    global_low, global_high = np.percentile(depth_stack[finite], [1, 99])
    if global_high <= global_low:
        raise ValueError("Degenerate global depth normalization range")

    comparison_video_path = output_root / "frame_depth_comparison.mp4"
    writer = imageio.get_writer(
        str(comparison_video_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    try:
        for index, (frame_bgr, depth) in enumerate(zip(frames, depths, strict=True)):
            rgb_panel = add_label(frame_bgr, f"RGB frame {index:04d}")
            depth_vis = colorize_scalar(
                depth,
                np.isfinite(depth),
                vmin=float(global_low),
                vmax=float(global_high),
                colormap=cv2.COLORMAP_INFERNO,
            )
            depth_panel = add_label(
                depth_vis,
                "Depth Anything V2-Small: relative depth, global fixed scale",
            )
            comparison_bgr = np.hstack([rgb_panel, depth_panel])
            cv2.imwrite(
                str(vis_root / f"frame_{index:04d}.png"),
                depth_vis,
            )
            writer.append_data(cv2.cvtColor(comparison_bgr, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()

    np.save(output_root / "depth_relative_raw.npy", depth_stack)
    with (output_root / "frame_timings.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=[
                "frame",
                "inference_seconds",
                "min",
                "max",
                "mean",
            ],
        )
        writer_csv.writeheader()
        writer_csv.writerows(frame_times)

    peak_vram_gb = None
    if device == "cuda":
        peak_vram_gb = float(torch.cuda.max_memory_allocated() / 1024**3)
        properties = torch.cuda.get_device_properties(0)
        gpu_name = properties.name
        gpu_vram_gb = float(properties.total_memory / 1024**3)
    else:
        gpu_name = None
        gpu_vram_gb = None

    metadata = {
        "part": "Part 1: frame-wise monocular baseline",
        "model": "Depth Anything V2-Small",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "encoder": "vits",
        "input_size": args.input_size,
        "precision": args.precision,
        "device": device,
        "gpu": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "video": str(video_path),
        "video_sha256": sha256_file(video_path),
        "video_metadata": video_info,
        "output_depth_shape": list(depth_stack.shape),
        "depth_quantity": (
            "Model-relative depth score; not metric. No camera, video, or test "
            "ground-truth scale alignment was applied."
        ),
        "visualization_normalization": {
            "scope": "entire clip",
            "method": "global percentile",
            "percentiles": [1, 99],
            "vmin": float(global_low),
            "vmax": float(global_high),
            "colormap": "INFERNO",
            "per_frame_normalization": False,
        },
        "total_seconds": total_elapsed,
        "mean_seconds_per_frame": float(total_elapsed / len(frames)),
        "peak_vram_gb": peak_vram_gb,
        "raw_output": str(output_root / "depth_relative_raw.npy"),
        "comparison_video": str(comparison_video_path),
    }
    write_json(output_root / "run_metadata.json", metadata)
    write_json(output_root / "frame_times.json", frame_times)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(
        f"Processed {len(frames)} frames at {fps:.2f} fps; "
        f"{total_elapsed:.2f}s total, peak VRAM={peak_vram_gb:.3f} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
