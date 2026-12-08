"""Retrain one NYUv2 fold from the shared label pack and pinned public assets."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from nyu_lora import rgb, train_fold
from nyu_lora_adapter import install, load_base, predict
from nyu_lora_scores import SPEC, STAGE
from nyu_lora_verify import read_json, sha256_file
from protocol import CI, dev_core


def verify_input(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"File does not match the recorded experiment: {path}")


def retrain(args):
    cfg = read_json(SPEC)[STAGE]
    run = read_json(args.run / "run.json")
    if run["stage"] != STAGE or run["status"] != "completed":
        raise ValueError("Expected a completed NYUv2 LoRA run")
    inputs = run["input_sha256"]
    for name in ("label-plan.json", "training-labels.npz", "training-evidence.json"):
        relative = next(key for key in run["output_sha256"] if Path(key).name == name)
        verify_input(args.run / name, run["output_sha256"][relative])
    verify_input(SPEC, run["source_sha256"]["tools/research_pilots_20261127/nyu_lora_spec.json"])
    verify_input(args.data, inputs["sources/datasets/nyuv2/nyu_depth_v2_labeled.mat"])
    verify_input(args.checkpoint / "config.json", inputs["sources/checkpoints/unidepth-v2-vits14/config.json"])
    evidence = read_json(args.run / "training-evidence.json")
    plan = read_json(args.run / "label-plan.json")[args.fold]
    assert plan["fold"] == args.fold and set(plan["train_scenes"]).isdisjoint(plan["held_scenes"])
    with np.load(args.run / "training-labels.npz", allow_pickle=False) as labels:
        ids, pixels, raw, truth = (labels[k][args.fold] for k in ("ids", "flat_indices", "raw", "truth"))
    np.testing.assert_array_equal(ids, plan["train_ids"])

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_base(args.repository, args.checkpoint, evidence["model_commit"], evidence["checkpoint_sha256"])
    adapter = install(model, cfg)
    adapter.enabled = False
    train = []
    with h5py.File(args.data, "r") as data:
        for image_id, index, expected, measured in zip(ids, pixels, raw, truth, strict=True):
            image = rgb(data, image_id)
            reference = data["depths"][image_id].T.astype(np.float32)[CI].ravel()[index]
            np.testing.assert_array_equal(reference, measured)
            prediction, _ = predict(model, image)
            dense = prediction.cpu().numpy()
            np.testing.assert_allclose(dense[CI].ravel()[index], expected, rtol=0,
                                       atol=cfg["baseline_prediction_tolerance_m"])
            if not train:
                baseline = dense
            train.append((image, torch.as_tensor(index, device="cuda", dtype=torch.long),
                          torch.as_tensor(measured, device="cuda")))

    args.output.mkdir(parents=True, exist_ok=False)
    log, training = train_fold(model, adapter, train, args.fold, "main", cfg, args.output, baseline)
    recorded = next(row for row in evidence["training"] if row["trial"] == "main" and row["fold"] == args.fold)
    dev_core.csvout(args.output / "training-epochs.csv", log)
    result = dict(training, archived_train_absrel_after=recorded["train_absrel_after"],
                  train_absrel_delta=training["train_absrel_after"] - recorded["train_absrel_after"])
    dev_core.dump(args.output / "training-evidence.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    retrain(parser.parse_args())


if __name__ == "__main__":
    main()
