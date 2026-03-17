from __future__ import annotations

import torch
from torch import nn

from models.embeddings import MLP, sinusoidal_timestep_embedding


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, cond_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.cond = nn.Linear(cond_dim, channels * 2)  # FiLM scale/shift

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        scale_shift = self.cond(cond)  # [B, 2C]
        scale, shift = scale_shift.chunk(2, dim=1)
        h = self.norm2(h)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(self.dropout(nn.functional.silu(h)))
        return x + h


class Downsample1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet1DDenoiser(nn.Module):
    """
    Temporal 1D U-Net denoiser that predicts epsilon for sequences of deltas.

    Input:  x_t [B, T, 3]
    Cond:   [B, cond_dim] = concat(x0_norm[3], box_span[3]) -> 6
    Time:   t [B] integer timesteps for diffusion steps
    Output: eps_hat [B, T, 3]
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        levels: int = 3,
        time_emb_dim: int = 128,
        cond_dim: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.time_mlp = MLP(time_emb_dim, base_channels)
        self.cond_mlp = MLP(cond_dim, base_channels)

        self.in_conv = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)

        self.levels = levels
        chs = [base_channels * (2**i) for i in range(levels)]

        self.down_res1 = nn.ModuleList([ResBlock1D(ch, cond_dim=ch, dropout=dropout) for ch in chs])
        self.down_res2 = nn.ModuleList([ResBlock1D(ch, cond_dim=ch, dropout=dropout) for ch in chs])
        self.downsample = nn.ModuleList(
            [Downsample1D(chs[i]) if i < levels - 1 else nn.Identity() for i in range(levels)]
        )
        self.down_to_next = nn.ModuleList(
            [nn.Conv1d(chs[i], chs[i + 1], kernel_size=1) if i < levels - 1 else nn.Identity() for i in range(levels)]
        )

        mid_ch = chs[-1]
        self.mid1 = ResBlock1D(mid_ch, cond_dim=mid_ch, dropout=dropout)
        self.mid2 = ResBlock1D(mid_ch, cond_dim=mid_ch, dropout=dropout)

        # For transitions i -> i-1 in the up path
        self.upsample = nn.ModuleList([Upsample1D(chs[i]) for i in range(levels - 1, 0, -1)])  # chs[L-1]..chs[1]
        self.up_to_prev = nn.ModuleList(
            [nn.Conv1d(chs[i], chs[i - 1], kernel_size=1) for i in range(levels - 1, 0, -1)]
        )
        self.up_res1 = nn.ModuleList([ResBlock1D(chs[i], cond_dim=chs[i], dropout=dropout) for i in range(levels - 1, -1, -1)])
        self.up_res2 = nn.ModuleList([ResBlock1D(chs[i], cond_dim=chs[i], dropout=dropout) for i in range(levels - 1, -1, -1)])

        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_conv = nn.Conv1d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        # x_t: [B,T,3] -> [B,3,T]
        x = x_t.transpose(1, 2)
        B = x.shape[0]

        time_emb = sinusoidal_timestep_embedding(t, self.time_emb_dim)  # [B, time_emb_dim]
        time_h = self.time_mlp(time_emb)  # [B, C]
        cond_h = self.cond_mlp(cond_vec)  # [B, C]
        global_cond = time_h + cond_h  # [B, C]

        h = self.in_conv(x)
        skips: list[torch.Tensor] = []

        # Down path
        for i in range(self.levels):
            cond = global_cond
            ch = h.shape[1]
            cond = cond[:, :ch] if cond.shape[1] > ch else nn.functional.pad(cond, (0, ch - cond.shape[1]))

            h = self.down_res1[i](h, cond)
            h = self.down_res2[i](h, cond)
            skips.append(h)
            h = self.downsample[i](h)
            h = self.down_to_next[i](h)

        # Mid
        ch = h.shape[1]
        cond_mid = global_cond
        if cond_mid.shape[1] != ch:
            cond_mid = cond_mid[:, :ch] if cond_mid.shape[1] > ch else nn.functional.pad(cond_mid, (0, ch - cond_mid.shape[1]))
        h = self.mid1(h, cond_mid)
        h = self.mid2(h, cond_mid)

        # Up path: go from levels-1 down to 0
        for level_rev, i in enumerate(range(self.levels - 1, -1, -1)):
            skip = skips.pop()
            if h.shape[-1] != skip.shape[-1]:
                min_len = min(h.shape[-1], skip.shape[-1])
                h = h[..., :min_len]
                skip = skip[..., :min_len]
            h = h + skip

            ch = h.shape[1]
            cond_u = global_cond
            cond_u = cond_u[:, :ch] if cond_u.shape[1] > ch else nn.functional.pad(cond_u, (0, ch - cond_u.shape[1]))
            h = self.up_res1[level_rev](h, cond_u)
            h = self.up_res2[level_rev](h, cond_u)

            if i > 0:
                # upsample and reduce channels for next level (i-1)
                up_idx = (self.levels - 1) - i  # 0..levels-2
                h = self.upsample[up_idx](h)
                h = self.up_to_prev[up_idx](h)

        out = self.out_conv(nn.functional.silu(self.out_norm(h)))
        return out.transpose(1, 2)  # [B,T,3]

