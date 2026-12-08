"""Run the unmodified upstream VDA inference API and preserve raw outputs/metadata."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=8)
    parser.add_argument("--max-res", type=int, default=640)
    parser.add_argument("--input-size", type=int, default=518)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this runner")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.repository.resolve()))
    from video_depth_anything.video_depth import VideoDepthAnything
    from utils.dc_utils import read_video_frames, save_video

    meta = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "repository_commit": subprocess.check_output(["git", "-C", str(args.repository), "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint_sha256": sha256(args.checkpoint),
        "video_sha256": sha256(args.video),
        "unit": "relative depth",
        "precision": "upstream FP16 autocast",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "status": "started",
    }
    meta_path = args.output / "run.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    cap = cv2.VideoCapture(str(args.video))
    meta["source_video"] = {
        "reported_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
    }
    cap.release()
    frames, fps = read_video_frames(str(args.video), args.max_len, -1, args.max_res)
    meta["decoded_frame_count"] = len(frames)
    meta["requested_frame_count"] = args.max_len
    meta["inference_rgb_shape"] = list(frames.shape)
    if len(frames) < args.max_len:
        meta["source_length_warning"] = "Source clip ends before requested max_len; no frames were duplicated or fabricated."
    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            depths, output_fps = model.infer_video_depth(frames, fps, input_size=args.input_size, device="cuda", fp32=False)
        torch.cuda.synchronize()
        meta["inference_seconds"] = time.perf_counter() - start
        meta["seconds_per_frame"] = meta["inference_seconds"] / len(frames)
        meta["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
        if depths.shape[0] != len(frames) or not np.isfinite(depths).all():
            raise ValueError(f"Invalid VDA output: {depths.shape}")
        if float(depths.max()) <= float(depths.min()):
            raise ValueError("VDA prediction is constant")
        np.savez_compressed(args.output / "raw_depths.npz", depths=depths)
        meta["raw_shape"] = list(depths.shape)
        meta["raw_dtype"] = str(depths.dtype)
        meta["display_normalization"] = {"palette": "inferno", "min": float(depths.min()), "max": float(depths.max()), "scope": "whole clip"}
        save_video(frames, str(args.output / "rgb.mp4"), fps=output_fps)
        # Upstream depth rendering uses removed matplotlib.cm.get_cmap.
        # Render separately through the maintained API; raw predictions are unchanged.
        import matplotlib
        palette = matplotlib.colormaps["inferno"]
        lower, upper = float(depths.min()), float(depths.max())
        depth_colors = (palette((depths - lower) / (upper - lower))[..., :3] * 255).astype(np.uint8)
        save_video(depth_colors, str(args.output / "relative_depth.mp4"), fps=output_fps)
        with (args.output / "frame_manifest.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["source_frame_id", "timestamp_seconds", "raw_file", "npz_index"])
            writer.writerows((i, i / fps, "raw_depths.npz", i) for i in range(len(frames)))
        # Static inspection frame; normalization is exactly the whole-clip normalization above.
        colors = matplotlib.colormaps["inferno"]((depths[0] - depths.min()) / (depths.max() - depths.min()))[..., :3]
        vis = (colors * 255).astype(np.uint8)
        combined = np.concatenate([frames[0], vis], axis=1)
        cv2.imwrite(str(args.output / "first_frame_rgb_depth.png"), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        meta["status"] = "passed"
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
        raise
    finally:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
