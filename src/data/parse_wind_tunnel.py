from __future__ import annotations

import argparse
import bisect
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TRAJECTORY_INSERT_PREFIX = "INSERT INTO `trajectory` VALUES "
TIMEPOINT_INSERT_PREFIX = "INSERT INTO `timepoint` VALUES "


@dataclass
class TrajectoryMeta:
    trajectory_id: str
    start_timepoint_id: int
    end_timepoint_id: int
    experiment_id: str
    odor_state: str
    raw: int
    clean: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract fruitfly trajectories from split wind_tunnel SQL dumps."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Directory with wind_tunnel_db_a* files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/processed/fruitfly_trajectories.npz"),
        help="Output NPZ path.",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=1500,
        help="Limit number of trajectories for manageable first baseline.",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=30,
        help="Minimum number of points per trajectory after extraction.",
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Keep only trajectories marked as raw=1.",
    )
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="Keep only trajectories marked as clean=1.",
    )
    parser.add_argument(
        "--experiment-contains",
        type=str,
        default="fruitfly",
        help="Substring filter for experiment_id.",
    )
    return parser.parse_args()


def trajectory_files(dataset_dir: Path) -> list[Path]:
    files = sorted(dataset_dir.glob("wind_tunnel_db_a*"))
    if not files:
        raise FileNotFoundError(f"No wind_tunnel split files found in {dataset_dir}")
    return files


def parse_trajectory_rows(files: list[Path], args: argparse.Namespace) -> list[TrajectoryMeta]:
    row_re = re.compile(
        r"\('([^']+)',(\d+),(\d+),'([^']+)',([01]),([01]),'([^']+)'\)"
    )
    trajectories: list[TrajectoryMeta] = []

    for file_path in files:
        with file_path.open("r", errors="ignore") as handle:
            for line in handle:
                if not line.startswith(TRAJECTORY_INSERT_PREFIX):
                    continue
                for match in row_re.finditer(line):
                    tid, start_s, end_s, experiment_id, raw_s, clean_s, odor_state = match.groups()
                    if args.experiment_contains not in experiment_id:
                        continue
                    raw = int(raw_s)
                    clean = int(clean_s)
                    if args.raw_only and raw != 1:
                        continue
                    if args.clean_only and clean != 1:
                        continue
                    trajectories.append(
                        TrajectoryMeta(
                            trajectory_id=tid,
                            start_timepoint_id=int(start_s),
                            end_timepoint_id=int(end_s),
                            experiment_id=experiment_id,
                            odor_state=odor_state,
                            raw=raw,
                            clean=clean,
                        )
                    )

    trajectories.sort(key=lambda t: t.start_timepoint_id)
    if args.max_trajectories:
        trajectories = trajectories[: args.max_trajectories]
    if not trajectories:
        raise RuntimeError("No trajectories matched filters.")
    return trajectories


def trajectory_index(trajectories: list[TrajectoryMeta]) -> tuple[list[int], list[int]]:
    starts = [t.start_timepoint_id for t in trajectories]
    ends = [t.end_timepoint_id for t in trajectories]
    return starts, ends


def find_trajectory_idx(
    timepoint_id: int, starts: list[int], ends: list[int]
) -> int | None:
    idx = bisect.bisect_right(starts, timepoint_id) - 1
    if idx < 0:
        return None
    if timepoint_id <= ends[idx]:
        return idx
    return None


def extract_points(
    files: list[Path], trajectories: list[TrajectoryMeta]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts, ends = trajectory_index(trajectories)
    xyz: list[list[float]] = []
    timestep: list[int] = []
    odor: list[float] = []
    owner_idx: list[int] = []

    rows_seen = 0
    for file_path in files:
        with file_path.open("r", errors="ignore") as handle:
            for line in handle:
                if not line.startswith(TIMEPOINT_INSERT_PREFIX):
                    continue

                payload = line[len(TIMEPOINT_INSERT_PREFIX) :].strip()
                if payload.endswith(";"):
                    payload = payload[:-1]
                if payload.startswith("("):
                    payload = payload[1:]
                if payload.endswith(")"):
                    payload = payload[:-1]

                for row in payload.split("),("):
                    parts = row.split(",", 10)
                    if len(parts) < 9:
                        continue
                    try:
                        timepoint_id = int(parts[0])
                    except ValueError:
                        continue

                    traj_idx = find_trajectory_idx(timepoint_id, starts, ends)
                    if traj_idx is None:
                        continue

                    try:
                        ts = int(parts[1])
                        x = float(parts[2])
                        y = float(parts[3])
                        z = float(parts[4])
                        odor_value = float(parts[8])
                    except ValueError:
                        continue

                    rows_seen += 1
                    timestep.append(ts)
                    xyz.append([x, y, z])
                    odor.append(odor_value)
                    owner_idx.append(traj_idx)

    if not xyz:
        raise RuntimeError("No matching timepoints extracted for selected trajectories.")

    print(f"Extracted points: {len(xyz)}")
    print(f"Matched rows scanned: {rows_seen}")
    return (
        np.asarray(xyz, dtype=np.float32),
        np.asarray(timestep, dtype=np.int32),
        np.asarray(odor, dtype=np.float32),
        np.asarray(owner_idx, dtype=np.int32),
    )


def build_compact_representation(
    trajectories: list[TrajectoryMeta],
    xyz: np.ndarray,
    timestep: np.ndarray,
    odor: np.ndarray,
    owner_idx: np.ndarray,
    min_length: int,
) -> dict[str, np.ndarray]:
    order = np.argsort(owner_idx, kind="stable")
    xyz = xyz[order]
    timestep = timestep[order]
    odor = odor[order]
    owner_idx = owner_idx[order]

    counts = np.bincount(owner_idx, minlength=len(trajectories))
    kept_old_indices = [i for i, c in enumerate(counts) if int(c) >= min_length]
    if not kept_old_indices:
        raise RuntimeError("No trajectories left after min_length filtering.")

    remap = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_old_indices)}
    keep_mask = np.isin(owner_idx, np.asarray(kept_old_indices, dtype=np.int32))

    xyz = xyz[keep_mask]
    timestep = timestep[keep_mask]
    odor = odor[keep_mask]
    owner_idx = owner_idx[keep_mask]
    remapped_owner = np.vectorize(remap.get)(owner_idx).astype(np.int32)

    order2 = np.argsort(remapped_owner, kind="stable")
    xyz = xyz[order2]
    timestep = timestep[order2]
    odor = odor[order2]
    remapped_owner = remapped_owner[order2]

    kept_counts = np.bincount(remapped_owner, minlength=len(kept_old_indices))
    start_idx = np.zeros(len(kept_old_indices), dtype=np.int64)
    end_idx = np.zeros(len(kept_old_indices), dtype=np.int64)
    cursor = 0
    for i, c in enumerate(kept_counts):
        start_idx[i] = cursor
        cursor += int(c)
        end_idx[i] = cursor

    kept_ids: list[str] = []
    kept_experiments: list[str] = []
    kept_odor_states: list[str] = []
    kept_raw: list[int] = []
    kept_clean: list[int] = []
    for old_idx in kept_old_indices:
        meta = trajectories[old_idx]
        kept_ids.append(meta.trajectory_id)
        kept_experiments.append(meta.experiment_id)
        kept_odor_states.append(meta.odor_state)
        kept_raw.append(meta.raw)
        kept_clean.append(meta.clean)

    return {
        "trajectory_ids": np.asarray(kept_ids, dtype=object),
        "experiment_ids": np.asarray(kept_experiments, dtype=object),
        "odor_states": np.asarray(kept_odor_states, dtype=object),
        "raw_flags": np.asarray(kept_raw, dtype=np.int8),
        "clean_flags": np.asarray(kept_clean, dtype=np.int8),
        "start_idx": start_idx,
        "end_idx": end_idx,
        "xyz": xyz.astype(np.float32, copy=False),
        "timestep": timestep.astype(np.int32, copy=False),
        "odor": odor.astype(np.float32, copy=False),
    }


def main() -> None:
    args = parse_args()
    files = trajectory_files(args.dataset_dir)
    trajectories = parse_trajectory_rows(files, args)
    print(f"Selected trajectories: {len(trajectories)}")

    xyz, timestep, odor, owner_idx = extract_points(files, trajectories)
    packed = build_compact_representation(
        trajectories=trajectories,
        xyz=xyz,
        timestep=timestep,
        odor=odor,
        owner_idx=owner_idx,
        min_length=args.min_length,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **packed)

    n_traj = len(packed["trajectory_ids"])
    n_points = len(packed["xyz"])
    print(f"Saved: {args.output}")
    print(f"Trajectories kept: {n_traj}")
    print(f"Points kept: {n_points}")


if __name__ == "__main__":
    main()
