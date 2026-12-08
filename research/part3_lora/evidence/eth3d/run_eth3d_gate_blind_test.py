"""Freeze and evaluate the v4 risk gate on independent ETH3D views."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
import torch

from gate_features import TemporalVisualRiskGate, log_interpolate_depth
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


METHODS = ("base", "raw_lora", "center_half", "gate")
EXPECTED_SCENES = ("office", "pipes", "meadow")


def native_path(path: Path) -> str:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return source


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(native_path(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_image(path: Path, flags: int) -> np.ndarray:
    encoded = np.fromfile(native_path(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def load_npz(path: Path) -> dict[str, np.ndarray]:
    source = native_path(path)
    with np.load(source, allow_pickle=False) as payload:
        return {
            "depth": payload["depth"].astype(np.float32),
            "mask": payload["mask"].astype(np.uint8),
        }


def read_manifest(path: Path) -> list[dict[str, str]]:
    with open(native_path(path), encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pool_embedding(captured: dict) -> np.ndarray:
    features, tokens = captured["output"]
    cls_token = tokens[-1].detach().float().reshape(-1)
    spatial = features[-1].detach().float().mean(dim=(1, 2)).reshape(-1)
    vector = torch.cat((cls_token, spatial), dim=0).cpu().numpy()
    vector[:384] /= max(float(np.linalg.norm(vector[:384])), 1e-8)
    vector[384:] /= max(float(np.linalg.norm(vector[384:])), 1e-8)
    return vector.astype(np.float32)


def infer(model, rgb_bgr: np.ndarray, captured: dict | None = None):
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    with torch.inference_mode():
        outputs = model.infer(tensor)
        depth = outputs["depth"].detach().float().cpu().numpy().squeeze()
        confidence = outputs.get("confidence")
        if confidence is not None:
            confidence = (
                confidence.detach().float().cpu().numpy().squeeze()
            )
    if not np.isfinite(depth).all():
        raise RuntimeError("Invalid UniDepth depth output")
    embedding = pool_embedding(captured) if captured is not None else None
    return (
        np.clip(depth, 0.001, 10.0).astype(np.float32),
        confidence,
        embedding,
    )


def center_prediction(base: np.ndarray, lora: np.ndarray):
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
        return base.copy(), math.nan
    scale = float(
        np.median(
            np.clip(
                np.log(lora[center] / base[center]),
                -0.3,
                0.3,
            )
        )
    )
    prediction = np.clip(
        np.exp(
            np.log(base)
            + 0.5 * (np.log(lora) - scale - np.log(base))
        ),
        0.001,
        10.0,
    ).astype(np.float32)
    return prediction, scale


def frame_metrics(prediction, truth, valid):
    pred = prediction[valid].astype(np.float64)
    target = truth[valid].astype(np.float64)
    if not target.size:
        return {
            "pixels": 0,
            "AbsRel": math.nan,
            "RMSE": math.nan,
            "MAE": math.nan,
            "delta1": math.nan,
            "signed_bias": math.nan,
        }
    error = pred - target
    ratio = np.maximum(pred / target, target / pred)
    return {
        "pixels": int(target.size),
        "AbsRel": float(np.mean(np.abs(error) / target)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }


def empty_sums() -> dict[str, float]:
    return {
        "frames": 0,
        "pixels": 0.0,
        "absrel_sum": 0.0,
        "squared_sum": 0.0,
        "absolute_sum": 0.0,
        "delta1_count": 0.0,
        "signed_sum": 0.0,
    }


def add_sums(accumulator: dict[str, float], metrics: dict[str, float]) -> None:
    if metrics["pixels"] == 0:
        return
    pixels = float(metrics["pixels"])
    accumulator["frames"] += 1
    accumulator["pixels"] += pixels
    accumulator["absrel_sum"] += metrics["AbsRel"] * pixels
    accumulator["squared_sum"] += metrics["RMSE"] ** 2 * pixels
    accumulator["absolute_sum"] += metrics["MAE"] * pixels
    accumulator["delta1_count"] += metrics["delta1"] * pixels
    accumulator["signed_sum"] += metrics["signed_bias"] * pixels


def finish(accumulator: dict[str, float]) -> dict[str, float]:
    pixels = max(accumulator["pixels"], 1.0)
    return {
        "frames": int(accumulator["frames"]),
        "pixels": int(accumulator["pixels"]),
        "AbsRel": accumulator["absrel_sum"] / pixels,
        "RMSE": math.sqrt(accumulator["squared_sum"] / pixels),
        "MAE": accumulator["absolute_sum"] / pixels,
        "delta1": accumulator["delta1_count"] / pixels,
        "signed_bias": accumulator["signed_sum"] / pixels,
    }


def build_manifest(cache_root: Path, output: Path) -> Path:
    cache_manifest = cache_root / "frame_manifest.csv"
    source_rows = read_manifest(cache_manifest)
    if len(source_rows) != 30:
        raise RuntimeError(f"Expected 30 views, found {len(source_rows)}")
    scenes = tuple(sorted({row["scene"] for row in source_rows}))
    if scenes != tuple(sorted(EXPECTED_SCENES)):
        raise RuntimeError(f"Unexpected scene set: {scenes}")
    for scene in EXPECTED_SCENES:
        count = sum(row["scene"] == scene for row in source_rows)
        if count != 10:
            raise RuntimeError(f"{scene}: expected 10 views, found {count}")
    rows = []
    for row in source_rows:
        image = cache_root / row["image"]
        depth = cache_root / row["depth"]
        rows.append(
            {
                "scene": row["scene"],
                "image_id": row["image_id"],
                "image": row["image"],
                "depth": row["depth"],
                "valid_pixels_at_preprocessing": row["valid_pixels"],
                "image_sha256": sha256(image),
                "depth_npz_sha256": sha256(depth),
            }
        )
    manifest = output / "frame_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def freeze_protocol(
    cache_root: Path,
    output: Path,
    archive_root: Path,
    checkpoint: Path,
    adapter: Path,
    gate_model: Path,
) -> int:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest = build_manifest(cache_root, output)
    gate_payload = joblib.load(gate_model)
    archives = {
        path.name: sha256(path)
        for path in sorted(archive_root.glob("*.7z"))
        if path.name
        in {
            "multi_view_training_dslr_undistorted.7z",
            "multi_view_training_dslr_scan_eval.7z",
            "multi_view_training_dslr_occlusion.7z",
        }
    }
    if len(archives) != 3:
        raise RuntimeError("Expected three ETH3D source archives")
    protocol = {
        "version": "lora-visual-risk-gate-eth3d-blind-2026-12-03-v1",
        "status": (
            "predeclared before decoding ETH3D depth values against any "
            "model prediction or computing any model metric"
        ),
        "dataset": "ETH3D multi-view training, sparse laser evaluation",
        "source": "https://www.eth3d.net/datasets",
        "scenes": list(EXPECTED_SCENES),
        "views_per_scene": 10,
        "frames": 30,
        "test_design": {
            "external": True,
            "scene_equal": True,
            "independent_images": True,
            "temporal_smoothing": False,
            "gate_evaluation_window": 1,
            "gate_state_reset_per_image": True,
            "reason": (
                "ETH3D views are independent photographs; their file order "
                "does not define video time"
            ),
        },
        "preprocessing": {
            "resolution": "768 x 512",
            "crop": None,
            "ground_truth": (
                "laser scan transformed by scan_alignment.mlp, projected "
                "through COLMAP world-to-camera poses, then filtered by the "
                "occlusion proxy"
            ),
            "depth_units": "metres",
            "valid_depth_range_m": [0.05, 10.0],
            "valid_rule": (
                "mask == 1, finite GT, GT within range, and finite positive "
                "Base and LoRA predictions"
            ),
            "model_output_clip_m": [0.001, 10.0],
        },
        "methods": {
            "base": "UniDepthV2-Small",
            "raw_lora": "direct rank-4 LoRA",
            "center_half": "center-median log-scale shift plus 0.5 blend",
            "gate": "frozen v4 visual/OOD risk gate in independent-image mode",
        },
        "gate_config": {
            "window": int(gate_payload["window"]),
            "evaluation_window": 1,
            "quantile": gate_payload["quantile_key"],
            "margin": float(gate_payload["margin"]),
            "ood_cut": gate_payload["ood_cut"],
        },
        "runtime_environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
        "hashes": {
            "base_checkpoint": sha256(checkpoint / "model.safetensors"),
            "rank4_adapter": sha256(adapter),
            "gate_model": sha256(gate_model),
            "frame_manifest": sha256(manifest),
            "preprocessing_script": sha256(
                Path(__file__).with_name("prepare_eth3d_gate_test.py")
            ),
            "cache_metadata": sha256(cache_root / "metadata.json"),
            "cache_manifest": sha256(cache_root / "frame_manifest.csv"),
            "source_archives": archives,
        },
        "success_criteria": {
            "gate_absrel_improvement_at_least_0_10pp": True,
            "no_scene_absrel_degradation_above_0_25pp": True,
            "no_scene_rmse_degradation_above_0_005m": True,
            "no_scene_delta1_degradation_above_1pp": True,
        },
        "no_tuning_after_first_metric": True,
    }
    protocol_path = output / "ETH3D_BLIND_PROTOCOL.json"
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    digest = sha256(protocol_path)
    (output / "ETH3D_BLIND_PROTOCOL.sha256").write_text(
        digest + "\n",
        encoding="ascii",
    )
    print(
        json.dumps(
            {
                "status": "frozen",
                "protocol_sha256": digest,
                "frames": 30,
                "scenes": list(EXPECTED_SCENES),
                "gate_config": protocol["gate_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify_protocol(output: Path) -> tuple[dict, str]:
    path = output / "ETH3D_BLIND_PROTOCOL.json"
    digest = sha256(path)
    expected = (output / "ETH3D_BLIND_PROTOCOL.sha256").read_text(
        encoding="ascii"
    ).strip()
    if digest != expected:
        raise RuntimeError("Protocol hash mismatch")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if sha256(output / "frame_manifest.csv") != protocol["hashes"][
        "frame_manifest"
    ]:
        raise RuntimeError("Manifest hash mismatch")
    return protocol, digest


def verify_assets(
    args,
    protocol: dict,
) -> None:
    checks = {
        "base_checkpoint": sha256(args.checkpoint / "model.safetensors"),
        "rank4_adapter": sha256(args.adapter),
        "gate_model": sha256(args.gate_model),
    }
    for key, value in checks.items():
        if value != protocol["hashes"][key]:
            raise RuntimeError(f"Asset hash mismatch: {key}")
    for row in read_manifest(args.output / "frame_manifest.csv"):
        image = args.test_root / row["image"]
        depth = args.test_root / row["depth"]
        if sha256(image) != row["image_sha256"]:
            raise RuntimeError(f"Image hash mismatch: {image}")
        if sha256(depth) != row["depth_npz_sha256"]:
            raise RuntimeError(f"Depth NPZ hash mismatch: {depth}")


def load_model(repo: Path, checkpoint: Path, adapter_path: Path):
    sys.path.insert(0, str(repo))
    from unidepth.models import UniDepthV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniDepthV2.from_pretrained(str(checkpoint)).to(device)
    payload = torch.load(
        adapter_path,
        map_location="cpu",
        weights_only=False,
    )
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
    return model, device


def dry_run(
    test_root: Path,
    output: Path,
    model,
    gate: TemporalVisualRiskGate,
) -> int:
    result_path = output / "DRY_RUN_PASS.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    rows = read_manifest(output / "frame_manifest.csv")
    checks = []
    gate.window = 1
    captured = {}
    handle = model.pixel_encoder.register_forward_hook(
        lambda _module, _inputs, output: captured.__setitem__(
            "output",
            output,
        )
    )
    try:
        for scene in EXPECTED_SCENES:
            row = next(item for item in rows if item["scene"] == scene)
            rgb = read_image(test_root / row["image"], cv2.IMREAD_COLOR)
            set_lora_enabled(model, False)
            base, base_confidence, embedding = infer(
                model,
                rgb,
                captured,
            )
            set_lora_enabled(model, True)
            lora, lora_confidence, _ = infer(model, rgb)
            sequence_id = f"{row['scene']}/{row['image_id']}"
            gate.reset(sequence_id)
            prediction, expert, scores, ood_ratio = gate.update(
                sequence_id,
                base,
                lora,
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
                embedding,
                base_confidence,
                lora_confidence,
            )
            gate.reset(sequence_id)
            checks.append(
                {
                    "scene": scene,
                    "image_id": row["image_id"],
                    "rgb_shape": list(rgb.shape),
                    "base_shape": list(base.shape),
                    "lora_shape": list(lora.shape),
                    "gate_shape": list(prediction.shape),
                    "selected_expert": expert,
                    "ood_ratio": ood_ratio,
                    "gain_scores": scores,
                    "finite": bool(
                        np.isfinite(base).all()
                        and np.isfinite(lora).all()
                        and np.isfinite(prediction).all()
                    ),
                }
            )
    finally:
        handle.remove()
    result = {
        "status": "PASS" if all(item["finite"] for item in checks) else "FAIL",
        "depth_gt_decoded": False,
        "checks": checks,
    }
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


def run_final(
    test_root: Path,
    output: Path,
    model,
    gate: TemporalVisualRiskGate,
    protocol: dict,
    protocol_hash: str,
    device: torch.device,
) -> int:
    results = output / "FINAL_RUN_20261203"
    if results.exists():
        raise FileExistsError(results)
    results.mkdir()
    rows = read_manifest(output / "frame_manifest.csv")
    scenes = list(EXPECTED_SCENES)
    gate.window = 1
    captured = {}
    handle = model.pixel_encoder.register_forward_hook(
        lambda _module, _inputs, output: captured.__setitem__(
            "output",
            output,
        )
    )
    totals = {
        scene: {method: empty_sums() for method in METHODS}
        for scene in scenes
    }
    records = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for index, row in enumerate(rows):
            rgb = read_image(test_root / row["image"], cv2.IMREAD_COLOR)
            payload = load_npz(test_root / row["depth"])
            truth = payload["depth"]
            mask = payload["mask"].astype(bool)
            if rgb.shape[:2] != truth.shape:
                raise RuntimeError(
                    f"RGB/depth shape mismatch: {row['image']} "
                    f"{rgb.shape[:2]} vs {truth.shape}"
                )

            set_lora_enabled(model, False)
            base, base_confidence, embedding = infer(model, rgb, captured)
            set_lora_enabled(model, True)
            lora, lora_confidence, _ = infer(model, rgb)
            center, center_scale = center_prediction(base, lora)

            sequence_id = f"{row['scene']}/{row['image_id']}"
            gate.reset(sequence_id)
            prediction, expert, scores, ood_ratio = gate.update(
                sequence_id,
                base,
                lora,
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
                embedding,
                base_confidence,
                lora_confidence,
            )
            gate.reset(sequence_id)

            runtime_valid = (
                np.isfinite(base)
                & np.isfinite(lora)
                & np.isfinite(prediction)
                & (base > 0.001)
                & (lora > 0.001)
                & (prediction > 0.001)
            )
            truth_valid = (
                runtime_valid
                & mask
                & np.isfinite(truth)
                & (truth >= 0.05)
                & (truth <= 10.0)
            )
            outputs = {
                "base": base,
                "raw_lora": lora,
                "center_half": center,
                "gate": log_interpolate_depth(
                    base,
                    lora,
                    1.0 if expert == "raw" else 0.0,
                )
                if expert == "raw"
                else center
                if expert == "center"
                else base,
            }
            values = {
                method: frame_metrics(output, truth, truth_valid)
                for method, output in outputs.items()
            }
            for method, metrics in values.items():
                add_sums(totals[row["scene"]][method], metrics)
            records.append(
                {
                    "scene": row["scene"],
                    "image_id": row["image_id"],
                    "image": row["image"],
                    "valid_pixels": int(truth_valid.sum()),
                    "center_scale": center_scale,
                    "selected_expert": expert,
                    "raw_gain_score": scores["raw"],
                    "center_gain_score": scores["center"],
                    "ood_ratio": ood_ratio,
                    **{
                        f"{method}_{metric}": value
                        for method, metrics in values.items()
                        for metric, value in metrics.items()
                    },
                }
            )
            print(f"[eth3d] {index + 1}/{len(rows)}", flush=True)
    finally:
        handle.remove()

    with (results / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    per_scene = {
        scene: {
            method: finish(accumulator)
            for method, accumulator in methods.items()
        }
        for scene, methods in totals.items()
    }
    scene_equal = {
        method: {
            metric: float(
                np.mean(
                    [per_scene[scene][method][metric] for scene in scenes]
                )
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
        }
        for method in METHODS
    }
    changes = {
        metric: {
            scene: per_scene[scene]["gate"][metric]
            - per_scene[scene]["base"][metric]
            for scene in scenes
        }
        for metric in ("AbsRel", "RMSE", "delta1")
    }
    criteria = {
        "gate_absrel_improvement_pp": float(
            (
                scene_equal["base"]["AbsRel"]
                - scene_equal["gate"]["AbsRel"]
            )
            * 100.0
        ),
        "gate_absrel_improvement_at_least_0_10pp": bool(
            scene_equal["gate"]["AbsRel"]
            <= scene_equal["base"]["AbsRel"] - 0.001
        ),
        "absrel_changes_pp": {
            scene: value * 100.0
            for scene, value in changes["AbsRel"].items()
        },
        "rmse_changes_m": changes["RMSE"],
        "delta1_changes_pp": {
            scene: value * 100.0
            for scene, value in changes["delta1"].items()
        },
        "no_scene_absrel_degradation_above_0_25pp": bool(
            max(changes["AbsRel"].values()) <= 0.0025
        ),
        "no_scene_rmse_degradation_above_0_005m": bool(
            max(changes["RMSE"].values()) <= 0.005
        ),
        "no_scene_delta1_degradation_above_1pp": bool(
            min(changes["delta1"].values()) >= -0.01
        ),
    }
    criteria["overall_pass"] = bool(
        all(
            value
            for key, value in criteria.items()
            if isinstance(value, bool)
        )
    )
    summary = {
        "status": "FINAL",
        "protocol_sha256": protocol_hash,
        "frames": len(records),
        "scenes": scenes,
        "test_design": protocol["test_design"],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "gate_config": protocol["gate_config"],
        "scene_equal": scene_equal,
        "per_scene": per_scene,
        "selection_counts": {
            scene: {
                expert: int(
                    sum(
                        row["scene"] == scene
                        and row["selected_expert"] == expert
                        for row in records
                    )
                )
                for expert in ("base", "center", "raw")
            }
            for scene in scenes
        },
        "criteria": criteria,
    }
    (results / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "dry-run", "run"))
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gate-model", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings(
        "ignore",
        message=".*self.resolution_level not set.*",
    )
    if args.mode == "freeze":
        if args.archive_root is None:
            raise RuntimeError("--archive-root is required for freeze")
        return freeze_protocol(
            args.test_root.resolve(),
            args.output,
            args.archive_root.resolve(),
            args.checkpoint,
            args.adapter,
            args.gate_model,
        )
    protocol, protocol_hash = verify_protocol(args.output)
    verify_assets(args, protocol)
    model, device = load_model(
        args.unidepth_repo,
        args.checkpoint,
        args.adapter,
    )
    gate = TemporalVisualRiskGate.load(args.gate_model)
    if args.mode == "dry-run":
        return dry_run(
            args.test_root.resolve(),
            args.output,
            model,
            gate,
        )
    return run_final(
        args.test_root.resolve(),
        args.output,
        model,
        gate,
        protocol,
        protocol_hash,
        device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
