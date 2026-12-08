"""Dependency-free LoRA injection for UniDepthV2's DINOv2 attention layers."""

from __future__ import annotations

import math
import re
from collections import OrderedDict

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.adapter_enabled = True
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        if not self.adapter_enabled:
            return base_output
        adapter = self.dropout(inputs) @ self.lora_A.T @ self.lora_B.T
        return base_output + adapter * self.scaling


def _block_index(module_name: str) -> int | None:
    match = re.search(r"pixel_encoder\.blocks\.(\d+)\.", module_name)
    return int(match.group(1)) if match else None


def inject_lora(
    model: nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
    last_blocks: int = 6,
) -> list[str]:
    encoder = getattr(model, "pixel_encoder", None)
    if encoder is None:
        raise AttributeError("UniDepth model has no pixel_encoder")
    total_blocks = int(getattr(encoder, "n_blocks", 0))
    if total_blocks <= 0:
        raise AttributeError("Cannot determine DINOv2 block count")
    first_block = max(0, total_blocks - int(last_blocks))

    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not (
            name.endswith(".attn.qkv") or name.endswith(".attn.proj")
        ):
            continue
        block_index = _block_index(name)
        if block_index is not None and block_index >= first_block:
            targets.append((name, module))
    if not targets:
        raise RuntimeError("No DINOv2 attention projections matched")

    replaced = []
    for name, module in targets:
        parent_name, leaf_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        wrapped = LoRALinear(module, rank, alpha, dropout).to(
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        setattr(parent, leaf_name, wrapped)
        replaced.append(name)
        print(
            f"[LoRA] {name}: "
            f"{module.in_features}->{module.out_features}, rank={rank}"
        )
    return replaced


def mark_only_lora_trainable(model: nn.Module) -> tuple[int, int]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad = True
            module.lora_B.requires_grad = True
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total


def lora_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    result = OrderedDict()
    for name, parameter in model.named_parameters():
        if ".lora_A" in name or ".lora_B" in name:
            result[name] = parameter.detach().cpu()
    if not result:
        raise RuntimeError("No LoRA parameters found")
    return result


def load_lora_state_dict(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> None:
    current = model.state_dict()
    missing = [name for name in state_dict if name not in current]
    if missing:
        raise RuntimeError(
            f"Adapter keys do not match current model, examples: {missing[:5]}"
        )
    model.load_state_dict(state_dict, strict=False)


def set_train_mode(model: nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.train()


def set_eval_mode(model: nn.Module) -> None:
    model.eval()


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.adapter_enabled = bool(enabled)
