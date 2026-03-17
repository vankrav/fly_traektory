from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.dataset import build_trajectories, load_processed_dataset, load_split_indices  # noqa: E402
from models.lstm_predictor import LSTMTrajectoryPredictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic fruitfly trajectories.")
    parser.add_argument(
        "--processed-dataset",
        type=Path,
        default=Path("dataset/processed/fruitfly_trajectories.npz"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/baseline_lstm/artifacts/best_model.pt"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("outputs/baseline_lstm/artifacts/splits.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/generated"),
    )
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--generate-steps", type=int, default=200)
    parser.add_argument(
        "--sample-hz",
        type=float,
        default=100.0,
        help="Sampling frequency used to convert steps to timestamps (seconds).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=0.65,
        help="Stochastic detail factor. 0 disables extra high-frequency detail.",
    )
    parser.add_argument(
        "--noise-correlation",
        type=float,
        default=0.7,
        help="Temporal correlation of stochastic component in [0,1).",
    )
    parser.add_argument(
        "--jitter-scale",
        type=float,
        default=0.35,
        help="High-frequency local jitter factor for less smooth trajectories.",
    )
    return parser.parse_args()


def choose_seed_segments(
    trajectories: list[np.ndarray],
    candidate_indices: np.ndarray,
    history_len: int,
    num_samples: int,
    seed: int,
) -> list[np.ndarray]:
    rng = random.Random(seed)
    valid_indices = [int(i) for i in candidate_indices if len(trajectories[int(i)]) > history_len]
    if not valid_indices:
        raise RuntimeError("No trajectories long enough for seed windows.")

    seeds: list[np.ndarray] = []
    for _ in range(num_samples):
        traj_idx = rng.choice(valid_indices)
        traj = trajectories[traj_idx]
        max_start = len(traj) - history_len - 1
        start = rng.randint(0, max_start) if max_start > 0 else 0
        seeds.append(traj[start : start + history_len].copy())
    return seeds


def autoregressive_rollout(
    model: torch.nn.Module,
    seed_history_xyz: np.ndarray,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    steps: int,
    device: torch.device,
    rng: np.random.Generator,
    noise_scale: float,
    noise_correlation: float,
    jitter_scale: float,
) -> np.ndarray:
    history = seed_history_xyz.copy()
    generated = []
    prev_noise = np.zeros(3, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            hist_norm = (history - norm_mean) / norm_std
            inp = torch.tensor(hist_norm[None, ...], dtype=torch.float32, device=device)
            next_norm = model(inp).cpu().numpy()[0]
            next_xyz = next_norm * norm_std + norm_mean

            if noise_scale > 0.0:
                delta_model = next_xyz - history[-1]
                recent = history[-8:]
                if len(recent) >= 3:
                    local_deltas = recent[1:] - recent[:-1]
                    local_std = np.std(local_deltas, axis=0).astype(np.float32)
                else:
                    local_std = np.array([0.001, 0.001, 0.001], dtype=np.float32)
                local_std = np.clip(local_std, 1e-4, 0.02)

                white_noise = rng.normal(0.0, local_std * noise_scale, size=3).astype(np.float32)
                corr = float(np.clip(noise_correlation, 0.0, 0.99))
                stochastic = corr * prev_noise + (1.0 - corr) * white_noise
                jitter = rng.normal(0.0, local_std * jitter_scale, size=3).astype(np.float32)
                prev_noise = stochastic
                delta_total = delta_model + stochastic + jitter
                max_step = 0.05
                step_norm = float(np.linalg.norm(delta_total))
                if step_norm > max_step:
                    delta_total = delta_total * (max_step / step_norm)
                next_xyz = history[-1] + delta_total
                if not np.all(np.isfinite(next_xyz)):
                    next_xyz = history[-1] + np.clip(delta_model, -0.05, 0.05)

            generated.append(next_xyz)
            history = np.concatenate([history[1:], next_xyz[None, :]], axis=0)
    return np.asarray(generated, dtype=np.float32)


def write_csv(path: Path, trajectories: list[np.ndarray], sample_hz: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / max(sample_hz, 1e-6)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "step", "time_s", "x", "y", "z"])
        for sample_id, traj in enumerate(trajectories):
            for step, (x, y, z) in enumerate(traj):
                writer.writerow([sample_id, step, step * dt, float(x), float(y), float(z)])


def write_html(
    path: Path,
    trajectories: list[np.ndarray],
    sample_hz: float,
) -> None:
    fig = go.Figure()
    dt = 1.0 / max(sample_hz, 1e-6)
    for i, traj in enumerate(trajectories):
        steps = np.arange(len(traj), dtype=np.int32)
        times = steps.astype(np.float32) * dt
        custom_data = np.column_stack([steps, times])
        hovertemplate = (
            "sample=%{fullData.name}<br>"
            "step=%{customdata[0]}<br>"
            "time=%{customdata[1]:.2f}s<br>"
            "x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>"
        )
        fig.add_trace(
            go.Scatter3d(
                x=traj[:, 0],
                y=traj[:, 1],
                z=traj[:, 2],
                mode="lines",
                name=f"sample_{i}",
                line={"width": 4},
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=traj[:, 0],
                y=traj[:, 1],
                z=traj[:, 2],
                mode="markers",
                name=f"sample_{i}",
                showlegend=False,
                marker={"size": 3, "color": "rgba(0,0,0,0.02)"},
                customdata=custom_data,
                hovertemplate=hovertemplate,
            )
        )

    fig.update_layout(
        title="Generated fruitfly trajectories (3D)",
        scene={"xaxis_title": "x", "yaxis_title": "y", "zaxis_title": "z", "aspectmode": "data"},
        margin={"l": 0, "r": 0, "b": 0, "t": 40},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = checkpoint["model_config"]
    history_len = int(checkpoint["history_len"])
    norm_mean = np.asarray(checkpoint["norm_mean"], dtype=np.float32)
    norm_std = np.asarray(checkpoint["norm_std"], dtype=np.float32)

    model = LSTMTrajectoryPredictor(
        input_size=3,
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataset = load_processed_dataset(args.processed_dataset)
    trajectories = build_trajectories(dataset)
    splits = load_split_indices(args.splits)
    candidate_indices = splits["test"] if len(splits["test"]) > 0 else splits["val"]

    seeds = choose_seed_segments(
        trajectories=trajectories,
        candidate_indices=candidate_indices,
        history_len=history_len,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    generated = [
        autoregressive_rollout(
            model=model,
            seed_history_xyz=seed_hist,
            norm_mean=norm_mean,
            norm_std=norm_std,
            steps=args.generate_steps,
            device=device,
            rng=rng,
            noise_scale=args.noise_scale,
            noise_correlation=args.noise_correlation,
            jitter_scale=args.jitter_scale,
        )
        for seed_hist in seeds
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "generated_trajectories.csv"
    html_path = args.output_dir / "generated_trajectories_3d.html"
    write_csv(csv_path, generated, sample_hz=args.sample_hz)
    write_html(
        html_path,
        generated,
        sample_hz=args.sample_hz,
    )

    print(f"Saved CSV: {csv_path}")
    print(f"Saved HTML: {html_path}")
    print(
        f"Generation params: noise_scale={args.noise_scale}, "
        f"noise_correlation={args.noise_correlation}, "
        f"jitter_scale={args.jitter_scale}, "
        f"sample_hz={args.sample_hz}"
    )


if __name__ == "__main__":
    main()
