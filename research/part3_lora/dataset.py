"""Memory-mapped RGB-D dataset for UniDepth LoRA training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class UniDepthRGBDDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        indices: list[int] | np.ndarray | None = None,
    ) -> None:
        self.root = Path(root)
        self.images = np.load(
            self.root / "images.npy",
            mmap_mode="r",
        )
        self.depths = np.load(
            self.root / "depths.npy",
            mmap_mode="r",
        )
        self.groups = read_lines(self.root / "groups.txt")
        self.names = read_lines(self.root / "names.txt")
        if len(self.images) != len(self.groups):
            raise RuntimeError("Dataset image and group counts differ")
        if indices is None:
            self.indices = np.arange(len(self.images), dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, object]:
        index = int(self.indices[item])
        image = torch.from_numpy(
            np.array(self.images[index], copy=True)
        ).float()
        depth = torch.from_numpy(
            np.array(self.depths[index], dtype=np.float32, copy=True)
        )
        image = (image / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        valid = (
            torch.isfinite(depth)
            & (depth >= 0.001)
            & (depth <= 10.0)
        )
        return {
            "image": image,
            "depth": depth,
            "valid": valid,
            "group": self.groups[index],
            "name": self.names[index],
            "index": index,
        }


class GroupBalancedBatchSampler(Sampler[list[int]]):
    """Yield batches containing one random frame from every training group."""

    def __init__(
        self,
        groups: list[str],
        indices: list[int],
        steps_per_epoch: int,
        seed: int,
    ) -> None:
        self.groups = sorted(set(groups[index] for index in indices))
        self.group_indices = {
            group: [index for index in indices if groups[index] == group]
            for group in self.groups
        }
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.steps_per_epoch):
            yield [
                int(rng.choice(self.group_indices[group]))
                for group in self.groups
            ]

    def __len__(self) -> int:
        return self.steps_per_epoch
