"""Train a rank-controlled LoRA adapter for UniDepthV2-Small."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from dataset import GroupBalancedBatchSampler, UniDepthRGBDDataset
from lora_utils import (
    inject_lora,
    lora_state_dict,
    mark_only_lora_trainable,
    set_eval_mode,
    set_lora_enabled,
    set_train_mode,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def depth_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if not valid.any():
        return prediction.sum() * 0.0
    prediction = prediction.clamp(min=0.001, max=10.0)
    target = target.clamp(min=0.001, max=10.0)
    pred = prediction[valid]
    gt = target[valid]
    error = pred - gt
    absrel = error.abs() / gt
    log_l1 = (torch.log(pred) - torch.log(gt)).abs()
    tail = F.relu(absrel - 0.1).square()
    return absrel.mean() + 0.5 * log_l1.mean() + 0.05 * tail.mean()


def frame_depth_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    prediction = prediction.clamp(min=0.001, max=10.0)
    target = target.clamp(min=0.001, max=10.0)
    error = prediction - target
    absrel = error.abs() / target
    log_l1 = (torch.log(prediction) - torch.log(target)).abs()
    tail = F.relu(absrel - 0.1).square()
    per_pixel = absrel + 0.5 * log_l1 + 0.05 * tail
    counts = valid.flatten(1).sum(1).clamp(min=1)
    return (per_pixel * valid).flatten(1).sum(1) / counts


def scale_anchored_prediction(
    lora: torch.Tensor,
    base: torch.Tensor,
    valid: torch.Tensor,
    blend: float,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align LoRA to base metric scale, then apply bounded local correction."""

    lora_log = torch.log(lora.clamp(min=0.001, max=10.0))
    base_log = torch.log(base.clamp(min=0.001, max=10.0))
    valid_float = valid.float()
    count = valid_float.flatten(1).sum(1).clamp(min=1)
    delta = (lora_log - base_log).clamp(-clip, clip)
    scale_offset = (delta * valid_float).flatten(1).sum(1) / count
    aligned_log = lora_log - scale_offset[:, None, None]
    final_log = base_log + blend * (aligned_log - base_log)
    return torch.exp(final_log).clamp(0.001, 10.0), scale_offset


def estimate_scale_offset(
    lora: torch.Tensor,
    base: torch.Tensor,
    valid: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    lora_log = torch.log(lora.clamp(min=0.001, max=10.0))
    base_log = torch.log(base.clamp(min=0.001, max=10.0))
    valid_float = valid.float()
    count = valid_float.flatten(1).sum(1).clamp(min=1)
    delta = (lora_log - base_log).clamp(-clip, clip)
    return (delta * valid_float).flatten(1).sum(1) / count


@torch.inference_mode()
def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
    scale_anchor: bool = False,
    scale_blend: float = 0.5,
    scale_clip: float = 0.3,
) -> dict[str, float]:
    set_eval_mode(model)
    total_absrel = 0.0
    total_squared = 0.0
    total_absolute = 0.0
    total_delta1 = 0.0
    total_pixels = 0.0
    total_frames = 0
    for batch_index, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        target = batch["depth"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            set_lora_enabled(model, True)
            _, outputs = model.encode_decode(
                {"image": images},
                image_metas=[],
            )
            prediction = outputs["depth"].float().squeeze(1)
            if scale_anchor:
                set_lora_enabled(model, False)
                _, base_outputs = model.encode_decode(
                    {"image": images},
                    image_metas=[],
                )
                base = base_outputs["depth"].float().squeeze(1)
                runtime_valid = (
                    torch.isfinite(prediction)
                    & torch.isfinite(base)
                    & (prediction > 0.001)
                    & (base > 0.001)
                )
                prediction, _ = scale_anchored_prediction(
                    prediction,
                    base,
                    runtime_valid,
                    blend=scale_blend,
                    clip=scale_clip,
                )
                set_lora_enabled(model, True)
        prediction = prediction.clamp(min=0.001, max=10.0)
        target = target.clamp(min=0.001, max=10.0)
        error = prediction - target
        absrel = error.abs() / target
        ratio = torch.maximum(
            prediction / target,
            target / prediction,
        )
        selected = valid
        total_absrel += absrel[selected].sum().item()
        total_squared += error[selected].square().sum().item()
        total_absolute += error[selected].abs().sum().item()
        total_delta1 += (ratio[selected] < 1.25).sum().item()
        total_pixels += selected.sum().item()
        total_frames += images.shape[0]
        if max_batches and batch_index + 1 >= max_batches:
            break
    if total_pixels == 0:
        return {
            "frames": float(total_frames),
            "pixels": 0.0,
            "AbsRel": float("nan"),
            "RMSE": float("nan"),
            "MAE": float("nan"),
            "delta1": float("nan"),
        }
    return {
        "frames": float(total_frames),
        "pixels": float(total_pixels),
        "AbsRel": total_absrel / total_pixels,
        "RMSE": math.sqrt(total_squared / total_pixels),
        "MAE": total_absolute / total_pixels,
        "delta1": total_delta1 / total_pixels,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--last-blocks", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--val-groups",
        default="nyu_fold_0,tum_fr1/desk,tum_fr3/structure_notexture_near",
    )
    parser.add_argument("--max-val-samples", type=int, default=180)
    parser.add_argument("--group-balanced", action="store_true")
    parser.add_argument("--steps-per-epoch", type=int, default=140)
    parser.add_argument("--harm-weight", type=float, default=1.0)
    parser.add_argument("--worst-group-weight", type=float, default=0.5)
    parser.add_argument("--raw-harm-margin", type=float, default=0.001)
    parser.add_argument("--scale-anchor", action="store_true")
    parser.add_argument("--scale-regularizer", action="store_true")
    parser.add_argument("--scale-blend", type=float, default=0.5)
    parser.add_argument("--scale-clip", type=float, default=0.3)
    parser.add_argument("--scale-penalty", type=float, default=0.01)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    args.output.mkdir(parents=True)
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("LoRA training requires CUDA")

    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(str(args.checkpoint))
    model.to(device)
    model.eval()
    replaced = inject_lora(
        model,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        last_blocks=args.last_blocks,
    )
    first_trainable_block = max(
        0,
        int(model.pixel_encoder.n_blocks) - args.last_blocks,
    )
    model.pixel_encoder.frozen_stages = first_trainable_block
    set_train_mode(model)
    trainable, total = mark_only_lora_trainable(model)
    set_train_mode(model)

    dataset = UniDepthRGBDDataset(args.data)
    val_groups = {
        group.strip()
        for group in args.val_groups.split(",")
        if group.strip()
    }
    train_indices = [
        index
        for index, group in enumerate(dataset.groups)
        if group not in val_groups
    ]
    val_indices = [
        index
        for index, group in enumerate(dataset.groups)
        if group in val_groups
    ]
    if not train_indices:
        raise RuntimeError("No training frames remain after split")
    group_counts = {}
    for index in train_indices:
        group = dataset.groups[index]
        group_counts[group] = group_counts.get(group, 0) + 1
    if args.group_balanced:
        batch_sampler = GroupBalancedBatchSampler(
            dataset.groups,
            train_indices,
            steps_per_epoch=args.steps_per_epoch,
            seed=args.seed,
        )
        train_loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    else:
        sample_weights = [
            1.0 / group_counts[dataset.groups[index]] for index in train_indices
        ]
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(train_indices),
            replacement=True,
        )
        train_loader = DataLoader(
            Subset(dataset, train_indices),
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.num_workers > 0,
        )
    val_loader = None
    if val_indices:
        if len(val_indices) > args.max_val_samples:
            positions = np.linspace(
                0,
                len(val_indices) - 1,
                args.max_val_samples,
                dtype=int,
            )
            val_indices = [val_indices[index] for index in positions]
        val_loader = DataLoader(
            Subset(dataset, val_indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.1,
    )
    config = {
        **vars(args),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "replaced_modules": replaced,
        "training_frames": len(train_indices),
        "validation_frames": len(val_indices),
        "groups": sorted(set(dataset.groups)),
        "device": torch.cuda.get_device_name(0),
    }
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.items()
    }
    (args.output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "trainable_parameters": trainable,
                "total_parameters": total,
                "trainable_fraction": trainable / total,
                "training_frames": len(train_indices),
                "validation_frames": len(val_indices),
            },
            indent=2,
        )
    )

    best_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        set_train_mode(model)
        model.pixel_encoder.frozen_stages = first_trainable_block
        mark_only_lora_trainable(model)
        set_train_mode(model)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            target = batch["depth"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                set_lora_enabled(model, True)
                _, outputs = model.encode_decode(
                    {"image": images},
                    image_metas=[],
                )
                lora_prediction = outputs["depth"].float().squeeze(1)
                base_prediction = None
                if (
                    args.group_balanced
                    or args.scale_anchor
                    or args.scale_regularizer
                ):
                    set_lora_enabled(model, False)
                    with torch.no_grad():
                        _, base_outputs = model.encode_decode(
                            {"image": images},
                            image_metas=[],
                        )
                    base_prediction = base_outputs["depth"].float().squeeze(1)
                    set_lora_enabled(model, True)
                scale_offset = None
                if args.scale_anchor:
                    runtime_valid = (
                        torch.isfinite(lora_prediction)
                        & torch.isfinite(base_prediction)
                        & (lora_prediction > 0.001)
                        & (base_prediction > 0.001)
                    )
                    prediction, scale_offset = scale_anchored_prediction(
                        lora_prediction,
                        base_prediction,
                        runtime_valid,
                        blend=args.scale_blend,
                        clip=args.scale_clip,
                    )
                else:
                    prediction = lora_prediction
                if args.scale_regularizer:
                    runtime_valid = (
                        torch.isfinite(lora_prediction)
                        & torch.isfinite(base_prediction)
                        & (lora_prediction > 0.001)
                        & (base_prediction > 0.001)
                    )
                    scale_offset = estimate_scale_offset(
                        lora_prediction,
                        base_prediction,
                        runtime_valid,
                        clip=args.scale_clip,
                    )
                loss = depth_loss(prediction, target, valid)
                if args.group_balanced and base_prediction is not None:
                    lora_frame_loss = frame_depth_loss(
                        prediction,
                        target,
                        valid,
                    )
                    base_frame_loss = frame_depth_loss(
                        base_prediction,
                        target,
                        valid,
                    )
                    harm = F.relu(
                        lora_frame_loss
                        - base_frame_loss
                        - args.raw_harm_margin
                    )
                    loss = (
                        loss
                        + args.harm_weight * harm.mean()
                        + args.worst_group_weight * harm.max()
                    )
                if scale_offset is not None:
                    loss = loss + args.scale_penalty * scale_offset.square().mean()
                loss = loss / args.grad_accumulation
            loss.backward()
            if (batch_index + 1) % args.grad_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item() * args.grad_accumulation
            batches += 1
            if args.max_train_steps and batches >= args.max_train_steps:
                break
            if batches % 10 == 0:
                print(
                    f"[epoch {epoch}] batch={batches} "
                    f"loss={running_loss / batches:.6f}",
                    flush=True,
                )
        if not args.max_train_steps:
            scheduler.step()
        train_loss = running_loss / max(batches, 1)
        validation = (
            evaluate(
                model,
                val_loader,
                device,
                scale_anchor=(args.scale_anchor or args.scale_regularizer),
                scale_blend=args.scale_blend,
                scale_clip=args.scale_clip,
            )
            if val_loader is not None
            else {}
        )
        validation_loss = float(validation.get("AbsRel", train_loss))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation": validation,
            }
        )
        print(
            json.dumps(history[-1], ensure_ascii=False),
            flush=True,
        )
        torch.save(
            {
                "format": "unidepth-v2-lora-v1",
                "epoch": epoch,
                "config": config,
                "lora": lora_state_dict(model),
            },
            args.output / "last_adapter.pt",
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            patience_count = 0
            torch.save(
                {
                    "format": "unidepth-v2-lora-v1",
                    "epoch": epoch,
                    "config": config,
                    "lora": lora_state_dict(model),
                },
                args.output / "best_adapter.pt",
            )
        else:
            patience_count += 1
            if val_loader is not None and patience_count >= args.patience:
                print("Early stopping", flush=True)
                break
        if args.max_train_steps:
            break
    result = {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "adapter": str(args.output / "best_adapter.pt"),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
