"""Extract pooled UniDepth encoder embeddings for gate-development frames."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--tum-root", type=Path, required=True)
    parser.add_argument("--bonn-root", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    data = np.load(args.data, allow_pickle=False)
    groups = np.asarray(data["groups"])
    domains = np.asarray(data["domains"])
    sequences = np.asarray(data["sequences"])
    frames = np.asarray(data["frames"])
    rows = {}
    for manifest in args.manifest:
        with manifest.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["sequence"], int(row["frame"]))
                if key in rows:
                    raise RuntimeError(f"Duplicate manifest frame {key}")
                rows[key] = row

    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device).eval()
    captured = {}

    def capture(_module, _inputs, output):
        captured["output"] = output

    handle = model.pixel_encoder.register_forward_hook(capture)
    output = np.lib.format.open_memmap(
        args.output / "visual_embeddings.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(groups), 768),
    )
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index, (sequence, domain, frame) in enumerate(
            zip(sequences, domains, frames)
        ):
            key = (str(sequence), int(frame))
            if key not in rows:
                raise KeyError(f"Missing manifest frame {key}")
            row = rows[key]
            root = args.tum_root if domain == "tum" else args.bonn_root / "sequences"
            rgb = read_image(
                root / str(sequence) / row["rgb_file"],
                cv2.IMREAD_COLOR,
            )
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
            model.infer(tensor)
            features, tokens = captured["output"]
            cls_token = tokens[-1].detach().float().reshape(-1)
            spatial = (
                features[-1]
                .detach()
                .float()
                .mean(dim=(1, 2))
                .reshape(-1)
            )
            vector = torch.cat((cls_token, spatial), dim=0).cpu().numpy()
            cls_part = vector[:384]
            spatial_part = vector[384:]
            vector[:384] /= max(float(np.linalg.norm(cls_part)), 1e-8)
            vector[384:] /= max(float(np.linalg.norm(spatial_part)), 1e-8)
            output[index] = vector.astype(np.float16)
            if (index + 1) % 50 == 0 or index + 1 == len(groups):
                print(f"[embedding] {index + 1}/{len(groups)}", flush=True)
    handle.remove()
    output.flush()
    del output
    metadata = {
        "frames": len(groups),
        "dimension": 768,
        "layout": "384 normalized CLS + 384 normalized spatial mean",
        "source_encoder": "UniDepthV2-Small pixel_encoder",
        "last_token_layer": 11,
        "gt_used": False,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
