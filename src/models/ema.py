from __future__ import annotations

import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        msd = model.state_dict()
        esd = self.ema_model.state_dict()
        for k, v in esd.items():
            if k in msd:
                esd[k].copy_(esd[k] * self.decay + msd[k] * (1.0 - self.decay))

    def state_dict(self) -> dict:
        return {"decay": self.decay, "ema_state": self.ema_model.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state["decay"])
        self.ema_model.load_state_dict(state["ema_state"])

