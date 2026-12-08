"""Download the external repositories, datasets, and checkpoints for Project 3.

Large assets are intentionally excluded from Git. They are placed under
``external/`` by default and can be downloaded again with this script.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_ROOT = APP_ROOT / "external"

REPOSITORIES = {
    "Depth-Anything-V2": "https://github.com/DepthAnything/Depth-Anything-V2.git",
    "Video-Depth-Anything": (
        "https://github.com/DepthAnything/Video-Depth-Anything.git"
    ),
    "UniDepth": "https://github.com/lpiccinelli-eth/UniDepth.git",
}

DOWNLOADS = {
    "middlebury_data": {
        "dest": "data/middlebury/MiddEval3-data-Q.zip",
        "sha256": "A1411F283B523541E0D2E8B3A1DD6618974A0E539AEA0122490791A041FFFC09",
        "urls": [
            "https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip",
        ],
    },
    "middlebury_gt": {
        "dest": "data/middlebury/MiddEval3-GT0-Q.zip",
        "sha256": "489B6A4015951A3C865AA54C0F37DCB648B5D0EFAD8019264E22499CEF35CA45",
        "urls": [
            "https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip",
        ],
    },
    "da2_small": {
        "dest": "checkpoints/depth_anything_v2_vits.pth",
        "sha256": "715FADE13BE8F229F8A70CC02066F656F2423A59EFFD0579197BBF57860E1378",
        "urls": [
            "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth",
            "https://hf-mirror.com/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth",
        ],
    },
    "vda_small": {
        "dest": "checkpoints/video_depth_anything_vits.pth",
        "sha256": "13379300B739E659F076A59D52E9801BD8D38C541A7E71F73BBCA4DCFB013609",
        "urls": [
            "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth",
            "https://hf-mirror.com/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth",
        ],
    },
    "unidepth_config": {
        "dest": "checkpoints/unidepth-v2-vits14/config.json",
        "sha256": "ECC1F898690DEBE387D10329CCA5D9D66A0A447CE83C3A2A7AE3673C7CE43CFE",
        "urls": [
            "https://huggingface.co/lpiccinelli/unidepth-v2-vits14/resolve/main/config.json",
            "https://hf-mirror.com/lpiccinelli/unidepth-v2-vits14/resolve/main/config.json",
        ],
    },
    "unidepth_weights": {
        "dest": "checkpoints/unidepth-v2-vits14/model.safetensors",
        "sha256": "93705CB3295DD7476B44911B8A55F5215BF74E8D5ECCD27CECDB1B338270A648",
        "urls": [
            "https://huggingface.co/lpiccinelli/unidepth-v2-vits14/resolve/main/model.safetensors",
            "https://hf-mirror.com/lpiccinelli/unidepth-v2-vits14/resolve/main/model.safetensors",
        ],
    },
    "nyu_depth": {
        "dest": "data/nyu/nyu_depth_v2_labeled.mat",
        "sha256": "2D724B0C0AB358AA1CE5DF855E5BD14A2279AB7202EFE22F32A30D612DCB86AA",
        "urls": [
            "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
        ],
        "large": True,
    },
    "nyu_splits": {
        "dest": "data/nyu/splits.mat",
        "sha256": "6E081404491A8BFBA2F066BEAA9713EF6046F9007AA5F799F2A350506A580CEE",
        "urls": [
            "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat",
        ],
    },
    "rollercoaster": {
        "dest": "video/davis_rollercoaster.mp4",
        "sha256": "7268CBECD9806A1E90A416DE50DC02E50B4AE01428D5971837CF679DD0C87CB8",
        "urls": [
            "https://github.com/DepthAnything/Video-Depth-Anything/raw/refs/heads/main/assets/example_videos/davis_rollercoaster.mp4",
        ],
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def file_matches(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and sha256_file(path) == expected_sha256.upper()


def download(
    urls: list[str],
    destination: Path,
    expected_sha256: str,
    force: bool = False,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not force and file_matches(destination, expected_sha256):
        print(f"[skip] verified {destination}")
        return

    part_path = destination.with_name(destination.name + ".part")
    errors: list[str] = []
    for url in urls:
        for attempt in range(1, 4):
            try:
                existing = part_path.stat().st_size if part_path.exists() else 0
                headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
                    )
                }
                if existing:
                    headers["Range"] = f"bytes={existing}-"
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    status = getattr(response, "status", 200)
                    mode = "ab" if existing and status == 206 else "wb"
                    if mode == "wb":
                        existing = 0
                    total_header = response.headers.get("Content-Length")
                    total = int(total_header) + existing if total_header else None
                    print(
                        f"[download] {destination.name} "
                        f"({existing / 1024**2:.1f} MB already present)"
                    )
                    last_report = time.time()
                    with part_path.open(mode) as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                            existing += len(chunk)
                            if time.time() - last_report >= 2:
                                if total:
                                    percent = 100.0 * existing / total
                                    print(
                                        f"  {existing / 1024**2:.1f}/"
                                        f"{total / 1024**2:.1f} MB "
                                        f"({percent:.1f}%)",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"  {existing / 1024**2:.1f} MB",
                                        flush=True,
                                    )
                                last_report = time.time()
                actual = sha256_file(part_path)
                if actual != expected_sha256.upper():
                    raise ValueError(
                        f"SHA256 mismatch for {destination.name}: "
                        f"expected {expected_sha256}, got {actual}"
                    )
                os.replace(part_path, destination)
                print(f"[ok] {destination}")
                return
            except (OSError, ValueError, urllib.error.URLError) as exc:
                errors.append(f"{url} attempt {attempt}: {exc}")
                print(f"[retry] {exc}", file=sys.stderr)
                time.sleep(attempt * 2)

    raise RuntimeError(
        f"Could not download {destination.name}:\n" + "\n".join(errors)
    )


def clone_repositories(asset_root: Path, force: bool) -> None:
    repo_root = asset_root / "repos"
    repo_root.mkdir(parents=True, exist_ok=True)
    for name, url in REPOSITORIES.items():
        destination = repo_root / name
        if destination.is_dir() and not force:
            print(f"[skip] repository exists: {destination}")
            continue
        if destination.exists():
            raise FileExistsError(
                f"Repository path exists but is not reusable: {destination}. "
                "Move it or use a clean external directory."
            )
        subprocess.run(
            ["git", "clone", "--depth", "1", url, str(destination)],
            check=True,
        )


def extract_middlebury(asset_root: Path) -> None:
    data_zip = asset_root / "data" / "middlebury" / "MiddEval3-data-Q.zip"
    gt_zip = asset_root / "data" / "middlebury" / "MiddEval3-GT0-Q.zip"
    data_destination = asset_root / "data" / "middlebury" / "data"
    gt_destination = asset_root / "data" / "middlebury" / "ground_truth"
    if not (data_destination / "MiddEval3" / "trainingQ").is_dir():
        print(f"[extract] {data_zip.name}")
        with zipfile.ZipFile(data_zip) as archive:
            archive.extractall(data_destination)
    if not (gt_destination / "MiddEval3" / "trainingQ").is_dir():
        print(f"[extract] {gt_zip.name}")
        with zipfile.ZipFile(gt_zip) as archive:
            archive.extractall(gt_destination)


def install_repo_checkpoints(asset_root: Path) -> None:
    copies = {
        "repos/Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth": (
            "checkpoints/depth_anything_v2_vits.pth"
        ),
        "repos/Video-Depth-Anything/checkpoints/video_depth_anything_vits.pth": (
            "checkpoints/video_depth_anything_vits.pth"
        ),
    }
    for relative_destination, relative_source in copies.items():
        source = asset_root / relative_source
        destination = asset_root / relative_destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
            print(f"[copy] {source.name} -> {destination}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument(
        "--skip-repos", action="store_true", help="Do not git clone model repos."
    )
    parser.add_argument(
        "--skip-middlebury", action="store_true", help="Skip Middlebury downloads."
    )
    parser.add_argument(
        "--skip-nyu", action="store_true", help="Skip the 2.8 GB NYU dataset."
    )
    parser.add_argument(
        "--skip-models", action="store_true", help="Skip model checkpoints."
    )
    parser.add_argument(
        "--force", action="store_true", help="Redownload files even if verified."
    )
    args = parser.parse_args()
    asset_root = args.asset_root.resolve()
    asset_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_repos:
        clone_repositories(asset_root, args.force)

    for name, spec in DOWNLOADS.items():
        if args.skip_middlebury and name.startswith("middlebury"):
            continue
        if args.skip_nyu and name.startswith("nyu"):
            continue
        if args.skip_models and (
            name.startswith("da2")
            or name.startswith("vda")
            or name.startswith("unidepth")
        ):
            continue
        download(
            spec["urls"],
            asset_root / spec["dest"],
            spec["sha256"],
            force=args.force,
        )

    if not args.skip_middlebury:
        extract_middlebury(asset_root)
    if not args.skip_repos and not args.skip_models:
        install_repo_checkpoints(asset_root)

    print("\nAssets are ready under:")
    print(f"  {asset_root}")
    print("\nNext:")
    print("  python -m pip install -e .")
    print("  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_part1.ps1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
