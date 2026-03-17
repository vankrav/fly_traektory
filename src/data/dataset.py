from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "NormalizationStats":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )


def load_processed_dataset(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = [
        "trajectory_ids",
        "start_idx",
        "end_idx",
        "xyz",
        "timestep",
        "odor",
        "experiment_ids",
        "odor_states",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing keys in dataset: {missing}")
    return {k: data[k] for k in data.files}


def build_trajectories(dataset: dict[str, np.ndarray]) -> list[np.ndarray]:
    xyz = dataset["xyz"].astype(np.float32)
    starts = dataset["start_idx"].astype(np.int64)
    ends = dataset["end_idx"].astype(np.int64)
    return [xyz[s:e] for s, e in zip(starts, ends, strict=True)]


def split_trajectory_indices(
    n_trajectories: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n_trajectories)
    rng.shuffle(indices)

    n_train = int(n_trajectories * train_ratio)
    n_val = int(n_trajectories * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def compute_normalization(
    trajectories: list[np.ndarray], train_indices: np.ndarray
) -> NormalizationStats:
    train_points = np.concatenate([trajectories[i] for i in train_indices], axis=0)
    mean = train_points.mean(axis=0).astype(np.float32)
    std = train_points.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    return NormalizationStats(mean=mean, std=std)


class NextStepTrajectoryDataset(Dataset):
    def __init__(
        self,
        trajectories: list[np.ndarray],
        trajectory_indices: np.ndarray,
        history_len: int,
        norm_stats: NormalizationStats,
        max_windows: int | None = None,
    ) -> None:
        self.trajectories = trajectories
        self.trajectory_indices = trajectory_indices
        self.history_len = history_len
        self.norm = norm_stats
        self.samples: list[tuple[int, int]] = []

        for traj_idx in trajectory_indices:
            traj = trajectories[int(traj_idx)]
            length = len(traj)
            if length <= history_len:
                continue
            for start in range(0, length - history_len):
                self.samples.append((int(traj_idx), start))

        if max_windows is not None and len(self.samples) > max_windows:
            self.samples = self.samples[:max_windows]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        traj_idx, start = self.samples[index]
        traj = self.trajectories[traj_idx]

        history = traj[start : start + self.history_len]
        target = traj[start + self.history_len]

        history_norm = (history - self.norm.mean) / self.norm.std
        target_norm = (target - self.norm.mean) / self.norm.std

        return {
            "history": torch.tensor(history_norm, dtype=torch.float32),
            "target": torch.tensor(target_norm, dtype=torch.float32),
            "traj_idx": torch.tensor(traj_idx, dtype=torch.long),
            "start": torch.tensor(start, dtype=torch.long),
        }


def denormalize(points: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return points * stats.std + stats.mean


def normalize(points: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return (points - stats.mean) / stats.std


def save_split_indices(path: Path, splits: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **splits)


def load_split_indices(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def save_norm_stats(path: Path, stats: NormalizationStats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats.to_dict(), indent=2))


def load_norm_stats(path: Path) -> NormalizationStats:
    data = json.loads(path.read_text())
    return NormalizationStats.from_dict(data)
