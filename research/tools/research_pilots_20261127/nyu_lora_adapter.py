"""Low-rank adapter for one linear depth projection in the pinned UniDepthV2."""

import hashlib
import os
import subprocess
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F


class DepthProjectionLoRA(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.original = original
        self.multiplier = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, original.in_features, device=original.weight.device))
        self.up = nn.Parameter(torch.zeros(original.out_features, rank, device=original.weight.device))
        self.enabled = True

    @torch.no_grad()
    def reset(self, seed):
        generator = torch.Generator().manual_seed(seed)
        weight = torch.empty(self.down.shape, dtype=self.down.dtype)
        nn.init.kaiming_uniform_(weight, a=5**.5, generator=generator)
        self.down.copy_(weight)
        self.up.zero_()
        self.enabled = True

    def forward(self, inputs):
        base = self.original(inputs)
        if self.enabled:
            base = base + self.multiplier * F.linear(F.linear(inputs, self.down), self.up)
        return base


def load_base(repository, checkpoint, commit, checkpoint_sha256):
    actual = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(repository), "status", "--porcelain"], text=True)
    if actual != commit or status.strip():
        raise ValueError("UniDepthV2 needs the pinned clean upstream checkout")
    with (checkpoint / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != checkpoint_sha256:
            raise ValueError("UniDepthV2 checkpoint digest differs from the pinned version")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(repository))
    from unidepth.models import UniDepthV2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the pinned UniDepthV2 inference path")
    return UniDepthV2.from_pretrained(str(checkpoint), local_files_only=True).cuda().eval()


def install(model, settings):
    model.requires_grad_(False)
    path = settings["layer"]
    original = model.get_submodule(path)
    rank = settings["rank"]
    if not isinstance(original, nn.Linear) or not 0 < rank < min(original.in_features, original.out_features):
        raise ValueError(f"Expected a linear depth projection admitting rank {rank}: {path}")
    parent, name = path.rsplit(".", 1)
    adapter = DepthProjectionLoRA(original, rank, settings["alpha"])
    setattr(model.get_submodule(parent), name, adapter)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {f"{path}.down", f"{path}.up"}
    return adapter


def save_adapter(path, adapter):
    save_file({k: getattr(adapter, k).detach().cpu() for k in ("down", "up")}, str(path))


@torch.no_grad()
def restore_adapter(path, adapter):
    state = load_file(str(path))
    if state.keys() != {"down", "up"}:
        raise ValueError("Adapter checkpoint does not contain the two LoRA factors")
    for key, value in state.items():
        target = getattr(adapter, key)
        if value.shape != target.shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid adapter tensor {key}")
        target.copy_(value)
    adapter.enabled = True


def image_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)


def predict(model, image, gradients=False):
    rgb = image_tensor(image)
    if gradients:
        # The pinned infer has no_grad as its outer decorator and CUDA autocast inside.
        # Keep the actual preprocessing, AMP, camera path and output postprocessing.
        prediction = type(model).infer.__wrapped__(model, rgb)
        assert prediction["depth"].requires_grad
    else:
        prediction = model.infer(rgb)
    return prediction["depth"][0, 0].float(), prediction["intrinsics"][0].float()
