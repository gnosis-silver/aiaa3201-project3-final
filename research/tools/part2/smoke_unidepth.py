"""Use the official bundled demo RGB to validate installation, not as NYUv2 evidence."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.repository.resolve()))
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(str(args.checkpoint.resolve())).cuda().eval()
    rgb = np.asarray(Image.open(args.repository / "assets/demo/rgb.png").convert("RGB"))
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        result = model.infer(tensor)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    raw = result["depth"].detach().float().cpu().numpy().squeeze()
    if raw.ndim != 2 or not np.isfinite(raw).all() or raw.max() <= raw.min():
        raise ValueError("Invalid raw depth")
    np.save(args.output / "raw_depth_m.npy", raw)
    from matplotlib import colormaps
    display = colormaps["inferno"]((raw - raw.min()) / (raw.max() - raw.min()))[..., :3]
    Image.fromarray((display * 255).astype(np.uint8)).save(args.output / "depth_visualization.png")
    record = {"status": "passed", "purpose": "installation smoke on upstream bundled demo, not NYUv2 quantitative evaluation", "shape": list(raw.shape), "dtype": str(raw.dtype), "min_m": float(raw.min()), "max_m": float(raw.max()), "seconds": elapsed, "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "input": "RGB only; official infer() and default shape bounds/FP16 autocast"}
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
