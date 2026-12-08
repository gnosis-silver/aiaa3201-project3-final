from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "h5py",
    "scipy",
    "opencv-python",
    "huggingface-hub",
    "timm",
    "xformers",
    "decord",
)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    record: dict[str, object] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: package_version(name) for name in PACKAGES},
    }

    try:
        import torch

        record["torch_cuda_build"] = torch.version.cuda
        record["cuda_available"] = torch.cuda.is_available()
        record["gpu_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            record["gpu_name"] = torch.cuda.get_device_name(0)
            record["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
            test = torch.randn((1024, 1024), device="cuda")
            record["cuda_matmul_checksum"] = float((test @ test.T).mean().item())
            record["cuda_test"] = "passed"
            record["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(0)
        else:
            record["cuda_test"] = "unavailable"
    except Exception as exc:
        record["torch_error"] = f"{type(exc).__name__}: {exc}"

    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
        record["nvidia_smi"] = output.stdout.strip()
    except Exception as exc:
        record["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"

    text = json.dumps(record, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
