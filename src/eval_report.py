from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute basic trajectory metrics for real vs generated.")
    p.add_argument(
        "--real-npz",
        type=Path,
        default=Path("dataset/processed/fruitfly_trajectories.npz"),
    )
    p.add_argument(
        "--generated-csv",
        type=Path,
        required=True,
        help="CSV with sample_id,step,time_s,x,y,z",
    )
    p.add_argument("--speed-thresh", type=float, default=0.0005, help="Stall threshold on step speed.")
    p.add_argument("--out", type=Path, default=Path("outputs/report_metrics.json"))
    return p.parse_args()


def load_generated(csv_path: Path) -> list[np.ndarray]:
    by_sample: dict[int, list[tuple[int, float, float, float]]] = {}
    with csv_path.open("r") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            sample_id = int(parts[0])
            step = int(parts[1])
            x = float(parts[3])
            y = float(parts[4])
            z = float(parts[5])
            by_sample.setdefault(sample_id, []).append((step, x, y, z))

    out = []
    for sid in sorted(by_sample.keys()):
        pts = by_sample[sid]
        pts.sort(key=lambda t: t[0])
        arr = np.asarray([[p[1], p[2], p[3]] for p in pts], dtype=np.float32)
        out.append(arr)
    return out


def metrics_for_trajs(trajs: list[np.ndarray], speed_thresh: float) -> dict[str, float]:
    lengths = []
    speeds = []
    stall_ratios = []
    ranges = []

    for tr in trajs:
        if len(tr) < 2:
            continue
        lengths.append(len(tr))
        d = tr[1:] - tr[:-1]
        s = np.linalg.norm(d, axis=1)
        speeds.extend(s.tolist())
        stall_ratios.append(float(np.mean(s < speed_thresh)))
        ranges.append((float(tr[:, 0].ptp()), float(tr[:, 1].ptp()), float(tr[:, 2].ptp())))

    def safe_mean(x):
        return float(np.mean(x)) if x else float("nan")

    def safe_p95(x):
        return float(np.percentile(x, 95)) if x else float("nan")

    rmean = np.mean(np.asarray(ranges), axis=0) if ranges else np.array([np.nan, np.nan, np.nan])
    return {
        "n_traj": float(len(trajs)),
        "len_mean": safe_mean(lengths),
        "speed_mean": safe_mean(speeds),
        "speed_p95": safe_p95(speeds),
        "stall_ratio_mean": safe_mean(stall_ratios),
        "range_x_mean": float(rmean[0]),
        "range_y_mean": float(rmean[1]),
        "range_z_mean": float(rmean[2]),
    }


def load_real_npz(npz_path: Path, max_traj: int = 300) -> list[np.ndarray]:
    ds = np.load(npz_path, allow_pickle=True)
    xyz = ds["xyz"].astype(np.float32)
    starts = ds["start_idx"].astype(np.int64)
    ends = ds["end_idx"].astype(np.int64)
    out = []
    for s, e in zip(starts[:max_traj], ends[:max_traj], strict=True):
        out.append(xyz[int(s) : int(e)])
    return out


def main() -> None:
    args = parse_args()
    real = load_real_npz(args.real_npz)
    gen = load_generated(args.generated_csv)

    report = {
        "real": metrics_for_trajs(real, speed_thresh=args.speed_thresh),
        "generated": metrics_for_trajs(gen, speed_thresh=args.speed_thresh),
        "generated_csv": str(args.generated_csv),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()

