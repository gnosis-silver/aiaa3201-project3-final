from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


HEIGHT, WIDTH = 480, 640
ROW_START, ROW_STOP = 45, 471
COL_START, COL_STOP = 41, 601
MIN_DEPTH_M, MAX_DEPTH_M = 0.001, 10.0


def resize_prediction(prediction: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float32).squeeze()
    if prediction.ndim != 2:
        raise ValueError(f"prediction must be a 2D depth map, got shape {prediction.shape}")
    if not np.isfinite(prediction).all():
        raise ValueError("raw prediction contains NaN or Inf; record the sample as failed")
    if prediction.shape == (HEIGHT, WIDTH):
        return prediction
    return cv2.resize(prediction, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def evaluate_image(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    prediction = resize_prediction(prediction)
    ground_truth = np.asarray(ground_truth, dtype=np.float32).squeeze()
    if ground_truth.shape != (HEIGHT, WIDTH):
        raise ValueError(f"ground truth must have shape {(HEIGHT, WIDTH)}, got {ground_truth.shape}")

    prediction = prediction[ROW_START:ROW_STOP, COL_START:COL_STOP]
    ground_truth = ground_truth[ROW_START:ROW_STOP, COL_START:COL_STOP]
    valid = (
        np.isfinite(ground_truth)
        & (ground_truth >= MIN_DEPTH_M)
        & (ground_truth <= MAX_DEPTH_M)
    )
    if not np.any(valid):
        raise ValueError("ground truth has no valid pixels in the evaluation crop")

    pred = np.clip(prediction[valid], MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float64)
    gt = ground_truth[valid].astype(np.float64)
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "valid_pixels": int(valid.sum()),
        "AbsRel": float(np.mean(np.abs(pred - gt) / gt)),
        "RMSE": float(np.sqrt(np.mean(np.square(pred - gt)))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def summarize(per_image: list[dict[str, float | int]]) -> dict[str, float | int]:
    if not per_image:
        raise ValueError("cannot summarize an empty result set")
    metrics = ("AbsRel", "RMSE", "delta1")
    summary: dict[str, float | int] = {"image_count": len(per_image)}
    for metric in metrics:
        summary[metric] = float(np.mean([row[metric] for row in per_image]))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one saved NYUv2 raw prediction against GT.")
    parser.add_argument("--prediction", required=True, type=Path, help="raw prediction .npy")
    parser.add_argument("--ground-truth", required=True, type=Path, help="filled GT .npy in meters")
    parser.add_argument("--output", type=Path, help="optional JSON result path")
    args = parser.parse_args()

    result = evaluate_image(np.load(args.prediction), np.load(args.ground_truth))
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
