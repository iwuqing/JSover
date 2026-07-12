from __future__ import annotations

import torch
from torch import nn


class SpectrumEstimator(nn.Module):
    def __init__(self, spectrum_library: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("spectrum_library", spectrum_library)
        self.logits = nn.Parameter(torch.ones((spectrum_library.shape[0], 1), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        weights = torch.softmax(self.logits, dim=0)
        return torch.sum(weights * self.spectrum_library, dim=0)
