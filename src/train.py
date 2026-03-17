from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.dataset import (  # noqa: E402
    NextStepTrajectoryDataset,
    build_trajectories,
    compute_normalization,
    load_processed_dataset,
    save_norm_stats,
    save_split_indices,
    split_trajectory_indices,
)
from models.lstm_predictor import LSTMTrajectoryPredictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fruitfly trajectory baseline model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline_lstm.yaml"),
        help="Path to YAML config.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=None,
        help="Optional cap for train windows for faster smoke runs.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r") as handle:
        cfg = yaml.safe_load(handle)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_one_step(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    predict_delta: bool,
) -> float:
    model.eval()
    losses = []
    criterion = nn.MSELoss()
    for batch in loader:
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        pred_raw = model(history)
        if predict_delta:
            pred_target = history[:, -1, :] + pred_raw
        else:
            pred_target = pred_raw
        loss = criterion(pred_target, target)
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate_rollout(
    model: nn.Module,
    trajectories: list[np.ndarray],
    eval_indices: np.ndarray,
    history_len: int,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    device: torch.device,
    rollout_steps: int = 30,
    max_trajectories: int = 100,
    random_starts_per_traj: int = 3,
    stall_speed_thresh: float = 0.0005,
    seed: int = 42,
    predict_delta: bool = False,
) -> tuple[float, float, float]:
    model.eval()
    ade_values = []
    fde_values = []
    stall_ratios = []
    rng = np.random.default_rng(seed)

    for traj_idx in eval_indices[:max_trajectories]:
        traj = trajectories[int(traj_idx)]
        if len(traj) <= history_len + rollout_steps:
            continue

        max_start = len(traj) - history_len - rollout_steps
        if max_start <= 0:
            continue
        num_starts = min(max(1, random_starts_per_traj), max_start + 1)
        starts = rng.choice(max_start + 1, size=num_starts, replace=False)

        for start in starts:
            gt = traj[start + history_len : start + history_len + rollout_steps]
            hist = traj[start : start + history_len].copy()

            preds = []
            for _ in range(rollout_steps):
                hist_norm = (hist - norm_mean) / norm_std
                inp = torch.tensor(hist_norm[None, ...], dtype=torch.float32, device=device)
                out_norm = model(inp).cpu().numpy()[0]
                if predict_delta:
                    next_norm = hist_norm[-1] + out_norm
                else:
                    next_norm = out_norm
                next_xyz = next_norm * norm_std + norm_mean
                preds.append(next_xyz)
                hist = np.concatenate([hist[1:], next_xyz[None, :]], axis=0)

            pred_arr = np.asarray(preds, dtype=np.float32)
            dists = np.linalg.norm(pred_arr - gt, axis=1)
            step_speed = np.linalg.norm(pred_arr[1:] - pred_arr[:-1], axis=1)
            ade_values.append(float(np.mean(dists)))
            fde_values.append(float(dists[-1]))
            stall_ratios.append(float(np.mean(step_speed < stall_speed_thresh)))

    ade = float(np.mean(ade_values)) if ade_values else float("nan")
    fde = float(np.mean(fde_values)) if fde_values else float("nan")
    stall_ratio = float(np.mean(stall_ratios)) if stall_ratios else float("nan")
    return ade, fde, stall_ratio


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs

    set_seed(int(cfg["seed"]))

    data_path = Path(cfg["data"]["processed_dataset"])
    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_processed_dataset(data_path)
    trajectories = build_trajectories(dataset)

    splits = split_trajectory_indices(
        n_trajectories=len(trajectories),
        train_ratio=float(cfg["data"]["train_ratio"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        seed=int(cfg["seed"]),
    )
    save_split_indices(artifacts_dir / "splits.npz", splits)

    norm_stats = compute_normalization(trajectories, splits["train"])
    save_norm_stats(artifacts_dir / "norm_stats.json", norm_stats)

    history_len = int(cfg["data"]["history_len"])
    window_stride = int(cfg["data"].get("window_stride", 1))
    exclude_tail_ratio = float(cfg["data"].get("exclude_tail_ratio", 0.0))
    speed_balance_alpha = float(cfg["data"].get("speed_balance_alpha", 0.0))
    speed_epsilon = float(cfg["data"].get("speed_epsilon", 1e-4))
    train_ds = NextStepTrajectoryDataset(
        trajectories=trajectories,
        trajectory_indices=splits["train"],
        history_len=history_len,
        norm_stats=norm_stats,
        max_windows=args.max_train_windows or cfg["data"].get("max_train_windows"),
        window_stride=window_stride,
        exclude_tail_ratio=exclude_tail_ratio,
        speed_balance_alpha=speed_balance_alpha,
        speed_epsilon=speed_epsilon,
        seed=int(cfg["seed"]),
    )
    val_ds = NextStepTrajectoryDataset(
        trajectories=trajectories,
        trajectory_indices=splits["val"],
        history_len=history_len,
        norm_stats=norm_stats,
        max_windows=cfg["data"].get("max_val_windows"),
        window_stride=window_stride,
        exclude_tail_ratio=exclude_tail_ratio,
        speed_balance_alpha=0.0,
        speed_epsilon=speed_epsilon,
        seed=int(cfg["seed"]) + 1,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMTrajectoryPredictor(
        input_size=3,
        hidden_size=int(cfg["model"]["hidden_size"]),
        num_layers=int(cfg["model"]["num_layers"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)
    predict_delta = bool(cfg["model"].get("predict_delta", False))
    norm_mean_t = torch.tensor(norm_stats.mean, dtype=torch.float32, device=device)
    norm_std_t = torch.tensor(norm_stats.std, dtype=torch.float32, device=device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    best_val = float("inf")
    best_score = float("inf")
    best_stall_ratio = float("nan")
    best_epoch = -1
    patience = int(cfg["train"]["early_stopping_patience"])
    epochs_no_improve = 0
    log_rows = []

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        train_losses = []
        train_pos_losses = []
        train_vel_losses = []
        train_speed_losses = []
        loss_pos_w = float(cfg["train"].get("loss_pos_weight", 1.0))
        loss_vel_w = float(cfg["train"].get("loss_vel_weight", 0.4))
        loss_speed_w = float(cfg["train"].get("loss_speed_weight", 0.1))
        min_speed_thresh_norm = float(cfg["train"].get("min_speed_threshold_norm", 0.02))
        for batch in train_loader:
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            target_delta = batch["target_delta"].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_out = model(history)
            if predict_delta:
                pred_target = history[:, -1, :] + pred_out
                pred_delta_norm = pred_out
            else:
                pred_target = pred_out
                pred_delta_norm = pred_target - history[:, -1, :]
            pred_raw = pred_target * norm_std_t + norm_mean_t
            hist_last_raw = history[:, -1, :] * norm_std_t + norm_mean_t
            pred_delta = pred_raw - hist_last_raw
            loss_pos = criterion(pred_target, target)
            loss_vel = criterion(pred_delta, target_delta)
            pred_speed = torch.linalg.norm(pred_delta, dim=1)
            loss_speed = torch.relu(min_speed_thresh_norm - torch.linalg.norm(pred_delta_norm, dim=1)).mean()
            loss = (loss_pos_w * loss_pos) + (loss_vel_w * loss_vel) + (loss_speed_w * loss_speed)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
            train_pos_losses.append(float(loss_pos.item()))
            train_vel_losses.append(float(loss_vel.item()))
            train_speed_losses.append(float(loss_speed.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        train_pos_loss = float(np.mean(train_pos_losses)) if train_pos_losses else float("nan")
        train_vel_loss = float(np.mean(train_vel_losses)) if train_vel_losses else float("nan")
        train_speed_loss = float(np.mean(train_speed_losses)) if train_speed_losses else float("nan")
        val_loss = evaluate_one_step(model, val_loader, device, predict_delta=predict_delta)
        ade, fde, stall_ratio = evaluate_rollout(
            model=model,
            trajectories=trajectories,
            eval_indices=splits["val"],
            history_len=history_len,
            norm_mean=norm_stats.mean,
            norm_std=norm_stats.std,
            device=device,
            rollout_steps=int(cfg["eval"]["rollout_steps"]),
            max_trajectories=int(cfg["eval"]["max_rollout_trajectories"]),
            random_starts_per_traj=int(cfg["eval"].get("random_starts_per_traj", 3)),
            stall_speed_thresh=float(cfg["eval"].get("stall_speed_thresh", 0.0005)),
            seed=int(cfg["seed"]) + epoch,
            predict_delta=predict_delta,
        )

        stall_score_weight = float(cfg["train"].get("stall_score_weight", 0.0))
        stall_component = stall_ratio if np.isfinite(stall_ratio) else 1.0
        val_score = float(val_loss + stall_score_weight * stall_component)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_pos_mse": train_pos_loss,
            "train_vel_mse": train_vel_loss,
            "train_speed_penalty": train_speed_loss,
            "val_mse": val_loss,
            "val_ADE": ade,
            "val_FDE": fde,
            "val_stall_ratio": stall_ratio,
            "val_score": val_score,
        }
        log_rows.append(row)
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} "
            f"(pos={train_pos_loss:.6f} vel={train_vel_loss:.6f} speed={train_speed_loss:.6f}) "
            f"val_mse={val_loss:.6f} val_ADE={ade:.6f} val_FDE={fde:.6f} "
            f"val_stall={stall_ratio:.6f} val_score={val_score:.6f}"
        )

        if val_score < best_score:
            best_val = val_loss
            best_score = val_score
            best_stall_ratio = stall_ratio
            best_epoch = epoch
            epochs_no_improve = 0
            ckpt_path = artifacts_dir / "best_model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": cfg["model"],
                    "history_len": history_len,
                    "norm_mean": norm_stats.mean.tolist(),
                    "norm_std": norm_stats.std.tolist(),
                    "epoch": epoch,
                    "val_mse": val_loss,
                    "val_score": val_score,
                    "val_stall_ratio": stall_ratio,
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    (output_dir / "train_log.json").write_text(json.dumps(log_rows, indent=2))
    summary = {
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "best_val_score": best_score,
        "best_val_stall_ratio": best_stall_ratio,
        "history_len": history_len,
        "predict_delta": predict_delta,
        "window_stride": window_stride,
        "exclude_tail_ratio": exclude_tail_ratio,
        "speed_balance_alpha": speed_balance_alpha,
        "speed_epsilon": speed_epsilon,
        "num_train_windows": len(train_ds),
        "num_val_windows": len(val_ds),
        "num_trajectories_total": len(trajectories),
        "num_trajectories_train": int(len(splits["train"])),
        "num_trajectories_val": int(len(splits["val"])),
        "num_trajectories_test": int(len(splits["test"])),
    }
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved training log: {output_dir / 'train_log.json'}")
    print(f"Saved summary: {output_dir / 'metrics_summary.json'}")
    print(f"Best checkpoint: {artifacts_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
