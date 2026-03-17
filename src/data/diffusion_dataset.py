from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class BoxCondition:
    box_min: np.ndarray  # shape [3]
    box_max: np.ndarray  # shape [3]

    @property
    def span(self) -> np.ndarray:
        return np.maximum(self.box_max - self.box_min, 1e-6)


def normalize_pos_to_box(pos_xyz: np.ndarray, box: BoxCondition) -> np.ndarray:
    return (pos_xyz - box.box_min) / box.span


def denormalize_pos_from_box(pos_norm: np.ndarray, box: BoxCondition) -> np.ndarray:
    return pos_norm * box.span + box.box_min


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def sample_augmented_box(
    segment_xyz: np.ndarray,
    rng: np.random.Generator,
    margin_scale_range: tuple[float, float] = (1.15, 2.0),
) -> BoxCondition:
    """
    Build a random box that fully contains the segment but varies in size/position.
    This teaches the model to condition on different box sizes (model_cond).
    """
    seg_min = segment_xyz.min(axis=0)
    seg_max = segment_xyz.max(axis=0)
    seg_span = np.maximum(seg_max - seg_min, 1e-4)

    scale = rng.uniform(margin_scale_range[0], margin_scale_range[1], size=3).astype(np.float32)
    box_span = seg_span * scale
    slack = np.maximum(box_span - seg_span, 0.0)
    shift = rng.uniform(0.0, 1.0, size=3).astype(np.float32) * slack

    box_min = (seg_min - shift).astype(np.float32)
    box_max = (box_min + box_span).astype(np.float32)
    return BoxCondition(box_min=box_min, box_max=box_max)


class DiffusionSegmentDataset(Dataset):
    """
    Returns fixed-length segments of deltas (normalized to an augmented box),
    with conditioning vector containing:
      - x0_norm: initial point in box frame
      - box_span: box size in world units (or optionally normalized)
    """

    def __init__(
        self,
        npz_path: Path,
        split: str,
        seed: int = 42,
    ) -> None:
        data = np.load(npz_path, allow_pickle=True)
        self.deltas = data[f"{split}_deltas"].astype(np.float32)  # [N,T,3] in box frame already
        self.x0 = data[f"{split}_x0"].astype(np.float32)  # [N,3] in box frame
        self.box_span = data[f"{split}_box_span"].astype(np.float32)  # [N,3] world units
        self.seed = seed

    def __len__(self) -> int:
        return int(self.deltas.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        deltas = torch.from_numpy(self.deltas[idx])  # [T,3]
        x0 = torch.from_numpy(self.x0[idx])  # [3]
        box_span = torch.from_numpy(self.box_span[idx])  # [3]
        cond = torch.cat([x0, box_span], dim=0)  # [6]
        return {"deltas": deltas, "cond": cond}

