"""Freeze and evaluate the binary LoRA gate on DIODE indoor validation."""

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
import torch

from gate_features import TemporalLoRABenefitGate, log_interpolate_depth
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


METHODS = ("base", "raw_lora", "center_half", "gate")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def load_npy(path: Path, mmap_mode: str | None = None) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return np.load(source, mmap_mode=mmap_mode, allow_pickle=False)


def path_exists(path: Path) -> bool:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return os.path.isfile(source)


def infer(model, rgb_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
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
    return np.clip(depth, 0.001, 10.0).astype(np.float32), confidence


def frame_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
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


def enumerate_frames(root: Path) -> list[dict[str, str]]:
    split_root = root / "val" / "indoors"
    rows = []
    for image_path in sorted(split_root.rglob("*.png")):
        relative = image_path.relative_to(root / "val")
        stem = image_path.with_suffix("")
        depth_path = Path(str(stem) + "_depth.npy")
        mask_path = Path(str(stem) + "_depth_mask.npy")
        if not path_exists(depth_path) or not path_exists(mask_path):
            raise FileNotFoundError(
                f"Missing depth/mask pair for {image_path}"
            )
        group = str(Path(relative).parent)
        rows.append(
            {
                "group": group,
                "image": str(relative),
                "depth": str(depth_path.relative_to(root / "val")),
                "mask": str(mask_path.relative_to(root / "val")),
            }
        )
    return rows


def freeze_protocol(
    root: Path,
    output: Path,
    checkpoint: Path,
    adapter: Path,
    gate_model: Path,
) -> int:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    rows = enumerate_frames(root)
    manifest_path = output / "frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gate_payload = joblib.load(gate_model)
    protocol = {
        "version": "lora-gate-diode-indoor-blind-2026-12-02-v1",
        "status": (
            "predeclared before decoding any DIODE depth values or computing "
            "any metric"
        ),
        "dataset": "DIODE validation / indoors",
        "source": "http://diode-dataset.s3.amazonaws.com/val.tar.gz",
        "archive_md5": "5C895D09201B88973C8FE4552A67DD85",
        "frames": len(rows),
        "groups": len({row["group"] for row in rows}),
        "preprocessing": {
            "resolution": "native 1024 x 768",
            "crop": None,
            "depth_output_clip_m": [0.001, 10.0],
            "valid": "official depth mask > 0.5 and finite",
        },
        "temporal_smoothing": {
            "enabled": False,
            "reason": "DIODE is an independent-image benchmark; adjacent file ordering is not used as video time",
        },
        "methods": {
            "base": "UniDepthV2-Small",
            "raw_lora": "direct rank-4 LoRA",
            "center_half": "center-median scale alignment plus 0.5 blend",
            "gate": "frozen binary benefit gate without temporal smoothing",
        },
        "gate_config": {
            "trained_window": int(gate_payload["window"]),
            "evaluation_window": 1,
            "probability_threshold": float(
                gate_payload["probability_threshold"]
            ),
            "high_alpha": float(gate_payload["high_alpha"]),
            "feature_count": len(gate_payload["feature_names"]),
        },
        "hashes": {
            "base_checkpoint": sha256(checkpoint / "model.safetensors"),
            "rank4_adapter": sha256(adapter),
            "gate_model": sha256(gate_model),
            "frame_manifest": sha256(manifest_path),
        },
        "success_criteria": {
            "gate_absrel_below_base": True,
            "no_scan_absrel_degradation_above_0_25pp": True,
            "no_scan_rmse_degradation_above_0_005m": True,
            "no_scan_delta1_degradation_above_1pp": True,
        },
        "no_tuning_after_first_metric": True,
    }
    protocol_path = output / "DIODE_BLIND_PROTOCOL.json"
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    digest = sha256(protocol_path)
    (output / "DIODE_BLIND_PROTOCOL.sha256").write_text(
        digest + "\n",
        encoding="ascii",
    )
    print(
        json.dumps(
            {
                "status": "frozen",
                "protocol_sha256": digest,
                "frames": len(rows),
                "groups": protocol["groups"],
                "gate_config": protocol["gate_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify_protocol(output: Path) -> tuple[dict, str]:
    path = output / "DIODE_BLIND_PROTOCOL.json"
    digest = sha256(path)
    expected = (output / "DIODE_BLIND_PROTOCOL.sha256").read_text(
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


def load_model(
    repo: Path,
    checkpoint: Path,
    adapter_path: Path,
):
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
    root: Path,
    output: Path,
    model,
    gate: TemporalLoRABenefitGate,
) -> int:
    path = output / "DRY_RUN_PASS.json"
    if path.exists():
        raise FileExistsError(path)
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    first_by_group = {}
    for row in rows:
        first_by_group.setdefault(row["group"], row)
    checks = []
    for group, row in first_by_group.items():
        full_root = root / "val"
        rgb = read_image(full_root / row["image"], cv2.IMREAD_COLOR)
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        probability = gate.predict_probability(
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        checks.append(
            {
                "group": group,
                "rgb_shape": list(rgb.shape),
                "base_shape": list(base.shape),
                "lora_shape": list(lora.shape),
                "finite": bool(
                    np.isfinite(base).all() and np.isfinite(lora).all()
                ),
                "probability": probability,
            }
        )
    result = {
        "status": "PASS" if all(row["finite"] for row in checks) else "FAIL",
        "depth_values_decoded": False,
        "checks": checks,
    }
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


def run_final(
    root: Path,
    output: Path,
    model,
    gate: TemporalLoRABenefitGate,
    protocol: dict,
    protocol_hash: str,
    device: torch.device,
) -> int:
    results = output / "FINAL_RUN_20261202"
    if results.exists():
        raise FileExistsError(results)
    results.mkdir()
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups = sorted({row["group"] for row in rows})
    totals = {
        group: {method: empty_sums() for method in METHODS}
        for group in groups
    }
    records = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    full_root = root / "val"
    for index, row in enumerate(rows):
        rgb = read_image(full_root / row["image"], cv2.IMREAD_COLOR)
        depth = load_npy(
            full_root / row["depth"],
        ).astype(np.float32).squeeze()
        mask = load_npy(
            full_root / row["mask"],
        ).astype(np.float32).squeeze()
        if rgb.shape[:2] != depth.shape:
            raise RuntimeError(
                f"RGB/depth shape mismatch: {row['image']} "
                f"{rgb.shape[:2]} vs {depth.shape}"
            )
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(lora)
            & (mask > 0.5)
            & (base > 0.001)
            & (lora > 0.001)
        )
        height, width = base.shape
        yy, xx = np.indices(base.shape)
        center = (
            (yy >= height // 4)
            & (yy < 3 * height // 4)
            & (xx >= width // 4)
            & (xx < 3 * width // 4)
            & runtime_valid
        )
        center_scale = float(
            np.median(
                np.clip(
                    np.log(lora[center] / base[center]),
                    -0.3,
                    0.3,
                )
            )
        )
        center_prediction = np.clip(
            np.exp(
                np.log(base)
                + 0.5
                * (
                    np.log(lora)
                    - center_scale
                    - np.log(base)
                )
            ),
            0.001,
            10.0,
        ).astype(np.float32)
        probability = gate.predict_probability(
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        alpha = (
            gate.high_alpha
            if probability >= gate.probability_threshold
            else 0.0
        )
        gate_prediction = log_interpolate_depth(base, lora, alpha)
        truth_valid = (
            runtime_valid
            & np.isfinite(depth)
            & (depth >= 0.001)
            & (depth <= 10.0)
        )
        outputs = {
            "base": base,
            "raw_lora": lora,
            "center_half": center_prediction,
            "gate": gate_prediction,
        }
        values = {
            method: frame_metrics(output, depth, truth_valid)
            for method, output in outputs.items()
        }
        for method, metrics in values.items():
            add_sums(totals[row["group"]][method], metrics)
        records.append(
            {
                "group": row["group"],
                "image": row["image"],
                "pixels": values["base"]["pixels"],
                "center_scale": center_scale,
                "gate_probability": probability,
                "gate_alpha": alpha,
                **{
                    f"{method}_{metric}": value
                    for method, metrics in values.items()
                    for metric, value in metrics.items()
                },
            }
        )
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"[diode] {index + 1}/{len(rows)}", flush=True)
    with (results / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    per_group = {
        group: {
            method: finish(accumulator)
            for method, accumulator in methods.items()
        }
        for group, methods in totals.items()
    }
    sequence_equal = {
        method: {
            metric: float(
                np.mean(
                    [
                        per_group[group][method][metric]
                        for group in groups
                    ]
                )
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
        }
        for method in METHODS
    }
    changes = {}
    for metric in ("AbsRel", "RMSE", "delta1"):
        changes[metric] = {
            group: (
                per_group[group]["gate"][metric]
                - per_group[group]["base"][metric]
            )
            for group in groups
        }
    criteria = {
        "gate_absrel_improvement_pp": float(
            (
                sequence_equal["base"]["AbsRel"]
                - sequence_equal["gate"]["AbsRel"]
            )
            * 100.0
        ),
        "gate_absrel_below_base": bool(
            sequence_equal["gate"]["AbsRel"]
            < sequence_equal["base"]["AbsRel"]
        ),
        "absrel_changes_pp": {
            key: value * 100.0 for key, value in changes["AbsRel"].items()
        },
        "rmse_changes_m": changes["RMSE"],
        "delta1_changes_pp": {
            key: value * 100.0 for key, value in changes["delta1"].items()
        },
        "no_scan_absrel_degradation_above_0_25pp": bool(
            max(changes["AbsRel"].values()) <= 0.0025
        ),
        "no_scan_rmse_degradation_above_0_005m": bool(
            max(changes["RMSE"].values()) <= 0.005
        ),
        "no_scan_delta1_degradation_above_1pp": bool(
            min(changes["delta1"].values()) >= -0.01
        ),
    }
    summary = {
        "status": "FINAL",
        "protocol_sha256": protocol_hash,
        "frames": len(records),
        "groups": groups,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "gate_config": protocol["gate_config"],
        "sequence_equal": sequence_equal,
        "per_group": per_group,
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
    parser.add_argument("--diode-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        return freeze_protocol(
            args.diode_root.resolve(),
            args.output,
            args.checkpoint,
            args.adapter,
            args.gate_model,
        )
    protocol, protocol_hash = verify_protocol(args.output)
    expected = protocol["hashes"]
    check_hashes = {
        "base_checkpoint": sha256(args.checkpoint / "model.safetensors"),
        "rank4_adapter": sha256(args.adapter),
        "gate_model": sha256(args.gate_model),
    }
    for key, value in check_hashes.items():
        if value != expected[key]:
            raise RuntimeError(f"Asset hash mismatch: {key}")
    model, device = load_model(
        args.unidepth_repo,
        args.checkpoint,
        args.adapter,
    )
    gate = TemporalLoRABenefitGate.load(args.gate_model)
    gate.window = 1
    if args.mode == "dry-run":
        return dry_run(
            args.diode_root.resolve(),
            args.output,
            model,
            gate,
        )
    return run_final(
        args.diode_root.resolve(),
        args.output,
        model,
        gate,
        protocol,
        protocol_hash,
        device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
