"""Evaluate base UniDepth or a LoRA adapter on the packaged RGB-D dataset."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import UniDepthRGBDDataset
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


def scale_anchored_output(
    lora: torch.Tensor,
    base: torch.Tensor,
    valid: torch.Tensor,
    blend: float,
    clip: float,
) -> torch.Tensor:
    lora_log = torch.log(lora.clamp(min=0.001, max=10.0))
    base_log = torch.log(base.clamp(min=0.001, max=10.0))
    valid_float = valid.float()
    count = valid_float.flatten(1).sum(1).clamp(min=1)
    delta = (lora_log - base_log).clamp(-clip, clip)
    scale_offset = (delta * valid_float).flatten(1).sum(1) / count
    aligned_log = lora_log - scale_offset[:, None, None]
    return torch.exp(
        base_log + blend * (aligned_log - base_log)
    ).clamp(0.001, 10.0)


@torch.inference_mode()
def evaluate(
    model,
    loader,
    device,
    scale_anchor: bool = False,
    scale_blend: float = 0.5,
    scale_clip: float = 0.3,
):
    def empty_sums():
        return {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        }

    def add_sums(sums, error, absrel, ratio, selected):
        sums["pixels"] += selected.sum().item()
        sums["absrel"] += absrel[selected].sum().item()
        sums["squared"] += error[selected].square().sum().item()
        sums["absolute"] += error[selected].abs().sum().item()
        sums["delta1"] += (ratio[selected] < 1.25).sum().item()

    def finish(sums):
        pixels = max(sums["pixels"], 1.0)
        return {
            "pixels": int(sums["pixels"]),
            "AbsRel": sums["absrel"] / pixels,
            "RMSE": math.sqrt(sums["squared"] / pixels),
            "MAE": sums["absolute"] / pixels,
            "delta1": sums["delta1"] / pixels,
        }

    sums = empty_sums()
    group_sums = {}
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        target = batch["depth"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            set_lora_enabled(model, True)
            _, outputs = model.encode_decode({"image": images}, [])
            prediction = outputs["depth"].float().squeeze(1)
            if scale_anchor:
                set_lora_enabled(model, False)
                _, base_outputs = model.encode_decode({"image": images}, [])
                base = base_outputs["depth"].float().squeeze(1)
                runtime_valid = (
                    torch.isfinite(prediction)
                    & torch.isfinite(base)
                    & (prediction > 0.001)
                    & (base > 0.001)
                )
                set_lora_enabled(model, True)
                prediction = scale_anchored_output(
                    prediction,
                    base,
                    runtime_valid,
                    blend=scale_blend,
                    clip=scale_clip,
                )
        prediction = prediction.clamp(min=0.001, max=10.0)
        target = target.clamp(min=0.001, max=10.0)
        error = prediction - target
        absrel = error.abs() / target
        ratio = torch.maximum(prediction / target, target / prediction)
        add_sums(sums, error, absrel, ratio, valid)
        groups = list(batch["group"])
        for group in sorted(set(groups)):
            group_mask = torch.tensor(
                [name == group for name in groups],
                device=device,
                dtype=torch.bool,
            )[:, None, None]
            selected = valid & group_mask
            if group not in group_sums:
                group_sums[group] = empty_sums()
            add_sums(group_sums[group], error, absrel, ratio, selected)
    return {
        "overall": finish(sums),
        "per_group": {
            group: finish(values) for group, values in group_sums.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--groups", default="")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    adapter_epoch = None
    scale_anchor = False
    scale_blend = 0.5
    scale_clip = 0.3
    if args.adapter:
        payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
        config = payload["config"]
        inject_lora(
            model,
            rank=int(config["rank"]),
            alpha=float(config["alpha"]),
            dropout=float(config["dropout"]),
            last_blocks=int(config["last_blocks"]),
        )
        load_lora_state_dict(model, payload["lora"])
        adapter_epoch = int(payload["epoch"])
        scale_anchor = bool(
            config.get("scale_anchor", False)
            or config.get("scale_regularizer", False)
        )
        scale_blend = float(config.get("scale_blend", 0.5))
        scale_clip = float(config.get("scale_clip", 0.3))
    set_eval_mode(model)
    dataset = UniDepthRGBDDataset(args.data)
    requested_groups = {
        group.strip() for group in args.groups.split(",") if group.strip()
    }
    indices = [
        index
        for index, group in enumerate(dataset.groups)
        if not requested_groups or group in requested_groups
    ]
    if args.max_frames:
        indices = indices[: args.max_frames]
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    metrics = evaluate(
        model,
        loader,
        device,
        scale_anchor=scale_anchor,
        scale_blend=scale_blend,
        scale_clip=scale_clip,
    )
    result = {
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_epoch": adapter_epoch,
        "scale_anchor": scale_anchor,
        "scale_blend": scale_blend,
        "scale_clip": scale_clip,
        "groups": sorted(requested_groups) if requested_groups else "all",
        "frames": len(indices),
        "metrics": metrics["overall"],
        "per_group": metrics["per_group"],
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
