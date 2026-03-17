from __future__ import annotations

import torch
from torch import nn


class LSTMTrajectoryPredictor(nn.Module):
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """
        history: [batch, history_len, 3]
        return:  [batch, 3] (normalized next point)
        """
        output, _ = self.lstm(history)
        last_hidden = output[:, -1, :]
        return self.head(last_hidden)
