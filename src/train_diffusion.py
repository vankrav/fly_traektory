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

from data.diffusion_dataset import DiffusionSegmentDataset  # noqa: E402
from models.diffusion_unet1d import UNet1DDenoiser  # noqa: E402
from models.ema import EMA  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train diffusion model for fruitfly deltas.")
    p.add_argument("--config", type=Path, default=Path("configs/diffusion.yaml"))
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        return yaml.safe_load(f)


def make_beta_schedule(steps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, steps, dtype=torch.float32)


def compute_stall_ratio(deltas: torch.Tensor, speed_thresh: float) -> float:
    # deltas: [B,T,3] in box-normalized units
    speeds = torch.linalg.norm(deltas, dim=-1)  # [B,T]
    stall = (speeds < speed_thresh).float().mean().item()
    return float(stall)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    betas: torch.Tensor,
    speed_thresh: float,
    num_batches: int,
) -> dict[str, float]:
    model.eval()
    mse = nn.MSELoss()
    losses = []
    stalls = []

    alphas = 1.0 - betas.to(device)
    alpha_bar = torch.cumprod(alphas, dim=0)

    for i, batch in enumerate(loader):
        if i >= num_batches:
            break
        x0 = batch["deltas"].to(device)  # [B,T,3]
        cond = batch["cond"].to(device)  # [B,6]

        B = x0.shape[0]
        t = torch.randint(0, betas.numel(), (B,), device=device, dtype=torch.long)
        eps = torch.randn_like(x0)

        a = alpha_bar[t].view(B, 1, 1)
        xt = torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * eps
        eps_hat = model(xt, t, cond)

        loss = mse(eps_hat, eps)
        losses.append(float(loss.item()))
        stalls.append(compute_stall_ratio(x0, speed_thresh=speed_thresh))

    return {
        "val_eps_mse": float(np.mean(losses)) if losses else float("nan"),
        "val_stall_ratio": float(np.mean(stalls)) if stalls else float("nan"),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs

    set_seed(int(cfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(cfg["train"]["output_dir"])
    artifacts_dir = output_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    betas = make_beta_schedule(
        steps=int(cfg["diffusion"]["steps"]),
        beta_start=float(cfg["diffusion"]["beta_start"]),
        beta_end=float(cfg["diffusion"]["beta_end"]),
    )

    train_ds = DiffusionSegmentDataset(
        npz_path=Path(cfg["data"]["segments_npz"]),
        split="train",
        seed=int(cfg["seed"]),
    )
    val_ds = DiffusionSegmentDataset(
        npz_path=Path(cfg["data"]["segments_npz"]),
        split="val",
        seed=int(cfg["seed"]),
    )

    train_loader = DataLoader(train_ds, batch_size=int(cfg["data"]["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["data"]["batch_size"]), shuffle=False, num_workers=0)

    model = UNet1DDenoiser(
        in_channels=3,
        base_channels=int(cfg["model"]["base_channels"]),
        levels=int(cfg["model"]["levels"]),
        dropout=float(cfg["model"]["dropout"]),
        cond_dim=6,
    ).to(device)

    ema = EMA(model, decay=float(cfg["train"]["ema_decay"]))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    mse = nn.MSELoss()

    alphas = 1.0 - betas.to(device)
    alpha_bar = torch.cumprod(alphas, dim=0)

    log_rows = []
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            x0 = batch["deltas"].to(device)  # [B,T,3]
            cond = batch["cond"].to(device)  # [B,6]
            B = x0.shape[0]

            t = torch.randint(0, betas.numel(), (B,), device=device, dtype=torch.long)
            eps = torch.randn_like(x0)
            a = alpha_bar[t].view(B, 1, 1)
            xt = torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * eps

            eps_hat = model(xt, t, cond)
            loss = mse(eps_hat, eps)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            opt.step()
            ema.update(model)

            epoch_losses.append(float(loss.item()))
            global_step += 1
            if global_step % int(cfg["train"]["log_every"]) == 0:
                print(f"step={global_step} train_eps_mse={np.mean(epoch_losses):.6f}")

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        val_metrics = evaluate(
            model=ema.ema_model,
            loader=val_loader,
            device=device,
            betas=betas,
            speed_thresh=float(cfg["eval"]["stall_speed_thresh"]),
            num_batches=int(cfg["eval"]["num_batches"]),
        )

        row = {"epoch": epoch, "train_eps_mse": train_loss, **val_metrics}
        log_rows.append(row)
        print(
            f"epoch={epoch} train_eps_mse={train_loss:.6f} "
            f"val_eps_mse={val_metrics['val_eps_mse']:.6f} "
            f"val_stall_ratio={val_metrics['val_stall_ratio']:.4f}"
        )

        (output_dir / "train_log_diffusion.json").write_text(json.dumps(log_rows, indent=2))
        torch.save(
            {
                "model_state": model.state_dict(),
                "ema_state": ema.state_dict(),
                "config": cfg,
                "betas": betas.cpu().numpy().tolist(),
                "epoch": epoch,
            },
            artifacts_dir / "last.pt",
        )

        if float(val_metrics["val_eps_mse"]) < best_val:
            best_val = float(val_metrics["val_eps_mse"])
            torch.save(
                {
                    "ema_state": ema.state_dict(),
                    "config": cfg,
                    "betas": betas.cpu().numpy().tolist(),
                    "epoch": epoch,
                    "val_eps_mse": best_val,
                },
                artifacts_dir / "best_ema.pt",
            )

    summary = {"best_val_eps_mse": best_val, "epochs": int(cfg["train"]["epochs"])}
    (output_dir / "metrics_summary_diffusion.json").write_text(json.dumps(summary, indent=2))
    print("Saved best EMA checkpoint:", artifacts_dir / "best_ema.pt")


if __name__ == "__main__":
    main()

