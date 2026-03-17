from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.dataset import build_trajectories, load_processed_dataset, split_trajectory_indices  # noqa: E402
from data.diffusion_dataset import BoxCondition, normalize_pos_to_box, sample_augmented_box  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create diffusion training segments from processed fruitfly data.")
    p.add_argument(
        "--processed-dataset",
        type=Path,
        default=Path("dataset/processed/fruitfly_trajectories.npz"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/processed/diffusion_segments_T512.npz"),
    )
    p.add_argument("--T", type=int, default=512, help="Segment length in steps.")
    p.add_argument("--stride", type=int, default=128, help="Stride between segment starts.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--max-segments", type=int, default=200000, help="Cap total segments across splits.")
    return p.parse_args()


def make_segments_for_split(
    trajectories: list[np.ndarray],
    traj_indices: np.ndarray,
    T: int,
    stride: int,
    rng: np.random.Generator,
    max_segments: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deltas_list = []
    x0_list = []
    span_list = []

    for traj_idx in traj_indices:
        traj = trajectories[int(traj_idx)].astype(np.float32)
        if len(traj) < T + 1:
            continue
        for start in range(0, len(traj) - (T + 1) + 1, stride):
            seg = traj[start : start + (T + 1)]  # positions length T+1
            box = sample_augmented_box(seg, rng=rng)
            seg_norm = normalize_pos_to_box(seg, box)
            seg_norm = np.clip(seg_norm, 0.0, 1.0)
            deltas = seg_norm[1:] - seg_norm[:-1]  # [T,3] in box frame
            x0 = seg_norm[0]  # [3] in box frame

            deltas_list.append(deltas.astype(np.float32))
            x0_list.append(x0.astype(np.float32))
            span_list.append(box.span.astype(np.float32))

            if max_segments is not None and len(deltas_list) >= max_segments:
                break
        if max_segments is not None and len(deltas_list) >= max_segments:
            break

    if not deltas_list:
        raise RuntimeError("No segments created for split. Try smaller T or different data.")

    return (
        np.stack(deltas_list, axis=0),
        np.stack(x0_list, axis=0),
        np.stack(span_list, axis=0),
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    ds = load_processed_dataset(args.processed_dataset)
    trajectories = build_trajectories(ds)
    splits = split_trajectory_indices(
        n_trajectories=len(trajectories),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    max_each = None
    if args.max_segments:
        max_each = max(1, args.max_segments // 3)

    train_d, train_x0, train_span = make_segments_for_split(
        trajectories, splits["train"], args.T, args.stride, rng, max_each
    )
    val_d, val_x0, val_span = make_segments_for_split(
        trajectories, splits["val"], args.T, args.stride, rng, max_each
    )
    test_d, test_x0, test_span = make_segments_for_split(
        trajectories, splits["test"], args.T, args.stride, rng, max_each
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        T=np.asarray([args.T], dtype=np.int32),
        stride=np.asarray([args.stride], dtype=np.int32),
        train_deltas=train_d,
        train_x0=train_x0,
        train_box_span=train_span,
        val_deltas=val_d,
        val_x0=val_x0,
        val_box_span=val_span,
        test_deltas=test_d,
        test_x0=test_x0,
        test_box_span=test_span,
    )

    print("Saved", args.output)
    print("train", train_d.shape, "val", val_d.shape, "test", test_d.shape)


if __name__ == "__main__":
    main()

