from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.diffusion_dataset import BoxCondition, denormalize_pos_from_box  # noqa: E402
from generate import add_walls  # noqa: E402
from models.diffusion_unet1d import UNet1DDenoiser  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate trajectories using diffusion model (conditioned on box size).")
    p.add_argument("--checkpoint", type=Path, default=Path("outputs/diffusion/artifacts/best_ema.pt"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/generated_diffusion"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-hz", type=float, default=100.0)
    p.add_argument("--duration-sec", type=float, default=300.0)
    p.add_argument("--num-samples", type=int, default=1)

    p.add_argument("--box-min", type=float, nargs=3, default=None)
    p.add_argument("--box-max", type=float, nargs=3, default=None)
    p.add_argument("--show-walls", action="store_true")

    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity (0=deterministic).")
    return p.parse_args()


def make_beta_schedule(steps: int, beta_start: float, beta_end: float, device: torch.device) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, steps, dtype=torch.float32, device=device)


@torch.no_grad()
def ddim_sample(
    model: torch.nn.Module,
    cond: torch.Tensor,  # [B,6]
    Tseq: int,
    betas: torch.Tensor,  # [N]
    ddim_steps: int,
    eta: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Returns deltas in box-normalized coordinates: [B, Tseq, 3]
    """
    N = betas.numel()
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    # Choose DDIM timesteps
    step_indices = torch.linspace(N - 1, 0, steps=ddim_steps, device=device).long()
    step_indices = torch.unique_consecutive(step_indices)

    x = torch.randn(cond.shape[0], Tseq, 3, device=device)

    for i in range(len(step_indices) - 1):
        t = step_indices[i]
        t_next = step_indices[i + 1]

        t_batch = torch.full((cond.shape[0],), int(t.item()), device=device, dtype=torch.long)
        eps_hat = model(x, t_batch, cond)

        a_t = alpha_bar[t].view(1, 1, 1)
        a_next = alpha_bar[t_next].view(1, 1, 1)

        x0_hat = (x - torch.sqrt(1.0 - a_t) * eps_hat) / torch.sqrt(a_t)
        # DDIM update
        sigma = eta * torch.sqrt((1 - a_next) / (1 - a_t)) * torch.sqrt(1 - a_t / a_next)
        noise = torch.randn_like(x) if sigma.item() > 0 else 0.0
        dir_xt = torch.sqrt(1.0 - a_next - sigma**2) * eps_hat
        x = torch.sqrt(a_next) * x0_hat + dir_xt + sigma * noise

    return x


def write_csv(path: Path, trajectories: list[np.ndarray], sample_hz: float) -> None:
    dt = 1.0 / max(sample_hz, 1e-6)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "step", "time_s", "x", "y", "z"])
        for sid, traj in enumerate(trajectories):
            for step, (x, y, z) in enumerate(traj):
                w.writerow([sid, step, step * dt, float(x), float(y), float(z)])


def write_html(
    path: Path,
    trajectories: list[np.ndarray],
    sample_hz: float,
    show_walls: bool,
    box: BoxCondition,
) -> None:
    dt = 1.0 / max(sample_hz, 1e-6)
    fig = go.Figure()
    for i, traj in enumerate(trajectories):
        steps = np.arange(len(traj), dtype=np.int32)
        times = steps.astype(np.float32) * dt
        custom = np.column_stack([steps, times])
        hovertemplate = (
            "sample=%{fullData.name}<br>"
            "step=%{customdata[0]}<br>"
            "time=%{customdata[1]:.2f}s<br>"
            "x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>"
        )
        # 3D hover is much more reliable on markers than on line segments.
        # Keep a clean line for visuals and a nearly-invisible marker trace for hover.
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
                customdata=custom,
                hovertemplate=hovertemplate,
            )
        )
    if show_walls:
        add_walls(fig, bounds_min=box.box_min, bounds_max=box.box_max)
    fig.update_layout(
        title="Diffusion-generated trajectories (3D)",
        scene={"xaxis_title": "x", "yaxis_title": "y", "zaxis_title": "z", "aspectmode": "data"},
        margin={"l": 0, "r": 0, "b": 0, "t": 40},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    betas = torch.tensor(ckpt["betas"], dtype=torch.float32, device=device)

    model_cfg = cfg["model"]
    model = UNet1DDenoiser(
        in_channels=3,
        base_channels=int(model_cfg["base_channels"]),
        levels=int(model_cfg["levels"]),
        dropout=float(model_cfg["dropout"]),
        cond_dim=6,
    ).to(device)
    # load EMA weights
    ema_state = ckpt["ema_state"]["ema_state"]
    model.load_state_dict(ema_state)
    model.eval()

    Tseq = int(cfg["data"]["T"])
    steps = int(args.duration_sec * args.sample_hz)
    if steps != Tseq:
        # for now, we generate fixed Tseq from training; user can re-make segments with desired T.
        steps = Tseq

    if args.box_min is None or args.box_max is None:
        # fallback box: use a reasonable cube in world units
        box_min = np.array([-0.8, -0.25, -0.3], dtype=np.float32)
        box_max = np.array([1.0, 0.18, 0.26], dtype=np.float32)
    else:
        box_min = np.array(args.box_min, dtype=np.float32)
        box_max = np.array(args.box_max, dtype=np.float32)
    box = BoxCondition(box_min=box_min, box_max=box_max)

    # condition: x0_norm (random in [0,1]) + box_span
    x0_norm = rng.uniform(0.1, 0.9, size=(args.num_samples, 3)).astype(np.float32)
    box_span = box.span.astype(np.float32)[None, :].repeat(args.num_samples, axis=0)
    cond = np.concatenate([x0_norm, box_span], axis=1)
    cond_t = torch.tensor(cond, dtype=torch.float32, device=device)

    deltas_norm = ddim_sample(
        model=model,
        cond=cond_t,
        Tseq=steps,
        betas=betas,
        ddim_steps=int(args.ddim_steps),
        eta=float(args.eta),
        device=device,
    ).cpu().numpy()

    trajectories = []
    for i in range(args.num_samples):
        pos_norm = np.concatenate([x0_norm[i : i + 1], x0_norm[i : i + 1] + np.cumsum(deltas_norm[i], axis=0)], axis=0)
        pos_norm = np.clip(pos_norm, 0.0, 1.0)
        pos_world = denormalize_pos_from_box(pos_norm, box)
        trajectories.append(pos_world.astype(np.float32))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"diffusion_trajectories_{stamp}.csv"
    html_path = args.output_dir / f"diffusion_trajectories_3d_{stamp}.html"
    write_csv(csv_path, trajectories, sample_hz=args.sample_hz)
    write_html(html_path, trajectories, sample_hz=args.sample_hz, show_walls=args.show_walls, box=box)

    meta = {
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "ddim_steps": args.ddim_steps,
        "eta": args.eta,
        "box_min": box_min.tolist(),
        "box_max": box_max.tolist(),
        "T": steps,
    }
    (args.output_dir / f"diffusion_meta_{stamp}.json").write_text(json.dumps(meta, indent=2))
    print("Saved", csv_path)
    print("Saved", html_path)


if __name__ == "__main__":
    main()

