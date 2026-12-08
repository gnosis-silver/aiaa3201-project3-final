"""Re-evaluate archived LoRA adapters and depth-bin blends on one frozen split.

The base prediction is cached once. Every adapter is then evaluated on exactly
the same RGB image, GT depth, crop, and valid mask.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
)


CROP = (slice(45, 471), slice(41, 601))
DEPTH_LIMITS = (0.0, 2.0, 4.0, 10.0001)
BIN_NAMES = ("near", "middle", "far")
LAMBDA_CHOICES = (0.0, 0.25, 0.5, 0.75, 1.0)


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def predict(model, rgb_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    prediction = (
        model.infer(tensor)["depth"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .squeeze()
    )
    if prediction.shape != (480, 640) or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid UniDepth prediction")
    return np.clip(prediction, 0.001, 10.0).astype(np.float32)


def metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    pred = prediction[valid]
    target = truth[valid]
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
    relative = np.abs(error) / target
    ratio = np.maximum(pred / target, target / pred)
    return {
        "pixels": int(valid.sum()),
        "AbsRel": float(relative.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }


def empty_accumulator() -> dict[str, float]:
    return {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        "signed": 0.0,
    }


def accumulate(accumulator: dict[str, float], values: dict[str, float]) -> None:
    pixels = float(values["pixels"])
    if pixels == 0:
        return
    accumulator["pixels"] += pixels
    accumulator["absrel"] += values["AbsRel"] * pixels
    accumulator["squared"] += values["RMSE"] ** 2 * pixels
    accumulator["absolute"] += values["MAE"] * pixels
    accumulator["delta1"] += values["delta1"] * pixels
    accumulator["signed"] += values["signed_bias"] * pixels


def finish(accumulator: dict[str, float], frames: int) -> dict[str, float]:
    pixels = max(accumulator["pixels"], 1.0)
    return {
        "frames": frames,
        "pixels": int(accumulator["pixels"]),
        "AbsRel": accumulator["absrel"] / pixels,
        "RMSE": math.sqrt(accumulator["squared"] / pixels),
        "MAE": accumulator["absolute"] / pixels,
        "delta1": accumulator["delta1"] / pixels,
        "signed_bias": accumulator["signed"] / pixels,
    }


def load_base_predictions(
    model,
    frames: list[dict[str, str]],
    sequence_root: Path,
    cache_path: Path,
) -> np.ndarray:
    expected_shape = (len(frames), 480, 640)
    if cache_path.is_file():
        cached = np.load(cache_path, mmap_mode="r")
        if cached.shape == expected_shape:
            print(f"[base] loaded cache {cache_path}", flush=True)
            return np.asarray(cached)
        raise RuntimeError(
            f"Unexpected cache shape {cached.shape}, expected {expected_shape}"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float16,
        shape=expected_shape,
    )
    for index, row in enumerate(frames):
        rgb = read_image(sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        output[index] = predict(model, rgb).astype(np.float16)
        if (index + 1) % 50 == 0 or index + 1 == len(frames):
            print(f"[base] {index + 1}/{len(frames)}", flush=True)
    output.flush()
    del output
    return np.asarray(np.load(cache_path, mmap_mode="r"))


def load_truths(
    frames: list[dict[str, str]],
    sequence_root: Path,
) -> np.ndarray:
    truths = np.empty((len(frames), 480, 640), dtype=np.float16)
    for index, row in enumerate(frames):
        raw = read_image(
            sequence_root / row["depth_file"],
            cv2.IMREAD_UNCHANGED,
        )
        truths[index] = (raw.astype(np.float32) / 5000.0).astype(np.float16)
        if (index + 1) % 100 == 0 or index + 1 == len(frames):
            print(f"[truth] {index + 1}/{len(frames)}", flush=True)
    return truths


def load_adapter_model(
    factory,
    checkpoint: Path,
    adapter_path: Path,
    device: torch.device,
):
    model = factory.from_pretrained(str(checkpoint)).to(device)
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
    return model, payload


def bin_index(depth: np.ndarray) -> np.ndarray:
    result = np.full(depth.shape, -1, dtype=np.int8)
    for index, (lower, upper) in enumerate(
        zip(DEPTH_LIMITS[:-1], DEPTH_LIMITS[1:])
    ):
        result[(depth >= lower) & (depth < upper)] = index
    return result


def parse_adapter(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Adapter must be NAME=PATH")
    name, path = value.split("=", 1)
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--frame-csv", type=Path, required=True)
    parser.add_argument(
        "--adapter",
        action="append",
        type=parse_adapter,
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--scale-clip", type=float, default=0.3)
    parser.add_argument("--center-blend", type=float, default=0.5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    if len({name for name, _ in args.adapter}) != len(args.adapter):
        raise ValueError("Adapter names must be unique")

    with args.frame_csv.open(encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    base_model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    set_eval_mode(base_model)
    base_predictions = load_base_predictions(
        base_model,
        frames,
        args.sequence_root,
        args.base_cache,
    )
    del base_model
    torch.cuda.empty_cache()
    truths = load_truths(frames, args.sequence_root)

    base_total = empty_accumulator()
    base_bin_totals = {
        bin_name: empty_accumulator() for bin_name in BIN_NAMES
    }
    for index in range(len(frames)):
        base = np.asarray(base_predictions[index], dtype=np.float32)[CROP]
        truth = np.asarray(truths[index], dtype=np.float32)[CROP]
        valid = (
            np.isfinite(base)
            & np.isfinite(truth)
            & (base > 0.001)
            & (truth >= 0.001)
            & (truth <= 10.0)
        )
        accumulate(base_total, metrics(base, truth, valid))
        base_bins = bin_index(base)
        for bin_number, bin_name in enumerate(BIN_NAMES):
            selected = valid & (base_bins == bin_number)
            accumulate(
                base_bin_totals[bin_name],
                metrics(base, truth, selected),
            )

    frame_csv_rows: list[dict[str, object]] = []
    adapter_summaries: dict[str, object] = {}
    for adapter_index, (name, adapter_path) in enumerate(args.adapter):
        model, payload = load_adapter_model(
            UniDepthV2,
            args.checkpoint,
            adapter_path,
            device,
        )
        config = payload["config"]
        print(
            f"[adapter] {name}: rank={config['rank']}, "
            f"epoch={payload['epoch']}",
            flush=True,
        )
        predictions = np.lib.format.open_memmap(
            args.output / f"{name}_predictions.npy",
            mode="w+",
            dtype=np.float16,
            shape=base_predictions.shape,
        )
        for index, row in enumerate(frames):
            rgb = read_image(
                args.sequence_root / row["rgb_file"],
                cv2.IMREAD_COLOR,
            )
            predictions[index] = predict(model, rgb).astype(np.float16)
            if (index + 1) % 50 == 0 or index + 1 == len(frames):
                print(
                    f"[{name}] infer {index + 1}/{len(frames)}",
                    flush=True,
                )
        predictions.flush()
        del model
        torch.cuda.empty_cache()

        totals = {
            "raw": empty_accumulator(),
            "scale_aligned": empty_accumulator(),
            "center_half": empty_accumulator(),
        }
        bin_totals = {
            method: {
                bin_name: empty_accumulator()
                for bin_name in BIN_NAMES
            }
            for method in (
                "base",
                "raw",
                "scale_aligned",
                "center_half",
            )
        }
        per_bin_lambda_totals = {
            bin_name: {
                f"{value:g}": empty_accumulator()
                for value in LAMBDA_CHOICES
            }
            for bin_name in BIN_NAMES
        }
        uniform_lambda_totals = {
            f"{value:g}": empty_accumulator()
            for value in LAMBDA_CHOICES
        }

        for index, row in enumerate(frames):
            base = np.asarray(base_predictions[index], dtype=np.float32)
            lora = np.asarray(predictions[index], dtype=np.float32)
            truth = np.asarray(truths[index], dtype=np.float32)
            base_crop = base[CROP]
            lora_crop = lora[CROP]
            truth_crop = truth[CROP]
            valid = (
                np.isfinite(base_crop)
                & np.isfinite(lora_crop)
                & np.isfinite(truth_crop)
                & (base_crop > 0.001)
                & (lora_crop > 0.001)
                & (truth_crop >= 0.001)
                & (truth_crop <= 10.0)
            )
            runtime_valid = (
                np.isfinite(base)
                & np.isfinite(lora)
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
            center_delta = np.clip(
                np.log(lora[center] / base[center]),
                -args.scale_clip,
                args.scale_clip,
            )
            center_scale = float(np.median(center_delta))
            aligned_log = np.log(lora) - center_scale
            base_log = np.log(base)
            aligned = np.clip(np.exp(aligned_log), 0.001, 10.0)
            center_output = np.clip(
                np.exp(
                    base_log
                    + args.center_blend * (aligned_log - base_log)
                ),
                0.001,
                10.0,
            )
            outputs = {
                "base": base_crop,
                "raw": lora_crop,
                "scale_aligned": aligned[CROP],
                "center_half": center_output[CROP],
            }
            values = {
                method: metrics(output, truth_crop, valid)
                for method, output in outputs.items()
            }
            for method in ("raw", "scale_aligned", "center_half"):
                accumulate(totals[method], values[method])

            base_bins = bin_index(base_crop)
            for bin_number, bin_name in enumerate(BIN_NAMES):
                selected = valid & (base_bins == bin_number)
                for method, output in outputs.items():
                    accumulate(
                        bin_totals[method][bin_name],
                        metrics(output, truth_crop, selected),
                    )

                for lambda_value in LAMBDA_CHOICES:
                    selected_base = base_log[CROP][selected]
                    selected_aligned = aligned_log[CROP][selected]
                    selected_output = np.exp(
                        selected_base
                        + lambda_value
                        * (selected_aligned - selected_base)
                    )
                    accumulate(
                        per_bin_lambda_totals[bin_name][
                            f"{lambda_value:g}"
                        ],
                        metrics(
                            selected_output,
                            truth_crop[selected],
                            np.ones(selected.sum(), dtype=bool),
                        ),
                    )

            for lambda_value in LAMBDA_CHOICES:
                uniform_output = np.clip(
                    np.exp(
                        base_log
                        + lambda_value * (aligned_log - base_log)
                    ),
                    0.001,
                    10.0,
                )
                accumulate(
                    uniform_lambda_totals[f"{lambda_value:g}"],
                    metrics(uniform_output[CROP], truth_crop, valid),
                )

            frame_csv_rows.append(
                {
                    "adapter": name,
                    "frame": row["frame"],
                    "rgb_time": row["rgb_time"],
                    "valid_fraction": float(valid.mean()),
                    "center_scale": center_scale,
                    "base_AbsRel": values["base"]["AbsRel"],
                    "raw_AbsRel": values["raw"]["AbsRel"],
                    "scale_aligned_AbsRel": values["scale_aligned"]["AbsRel"],
                    "center_half_AbsRel": values["center_half"]["AbsRel"],
                    "raw_signed_bias": values["raw"]["signed_bias"],
                    "center_half_signed_bias": values["center_half"][
                        "signed_bias"
                    ],
                }
            )
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(
                    f"[{name}] evaluate {index + 1}/{len(frames)}",
                    flush=True,
                )

        summary = {
            "adapter": str(adapter_path),
            "adapter_config": {
                key: config[key]
                for key in (
                    "rank",
                    "alpha",
                    "dropout",
                    "last_blocks",
                )
                if key in config
            },
            "adapter_epoch": int(payload["epoch"]),
            "methods": {
                method: finish(accumulator, len(frames))
                for method, accumulator in totals.items()
            },
            "distance_bins_by_base_prediction": {
                method: {
                    bin_name: finish(accumulator, len(frames))
                    for bin_name, accumulator in per_bin.items()
                }
                for method, per_bin in bin_totals.items()
            },
            "uniform_lambda_sweep": {
                value: finish(accumulator, len(frames))
                for value, accumulator in uniform_lambda_totals.items()
            },
            "per_bin_lambda_sweep": {
                bin_name: {
                    value: finish(accumulator, len(frames))
                    for value, accumulator in sweep.items()
                }
                for bin_name, sweep in per_bin_lambda_totals.items()
            },
        }
        adapter_summaries[name] = summary
        (args.output / f"{name}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        del predictions
        if adapter_index + 1 < len(args.adapter):
            print(f"[adapter] finished {name}", flush=True)

    with (args.output / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(frame_csv_rows[0]),
        )
        writer.writeheader()
        writer.writerows(frame_csv_rows)
    result = {
        "sequence": "fr1/desk",
        "manifest": str(args.frame_csv),
        "frames": len(frames),
        "crop": {
            "top": CROP[0].start,
            "bottom": CROP[0].stop,
            "left": CROP[1].start,
            "right": CROP[1].stop,
        },
        "scale_clip": args.scale_clip,
        "center_blend": args.center_blend,
        "distance_bins": {
            "basis": "base predicted depth, not GT",
            "near": list(DEPTH_LIMITS[:2]),
            "middle": list(DEPTH_LIMITS[1:3]),
            "far": list(DEPTH_LIMITS[2:]),
        },
        "base": {
            "methods": {
                "base": finish(base_total, len(frames)),
            },
            "distance_bins_by_base_prediction": {
                bin_name: finish(accumulator, len(frames))
                for bin_name, accumulator in base_bin_totals.items()
            },
        },
        "adapters": adapter_summaries,
    }
    (args.output / "all_adapters_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
