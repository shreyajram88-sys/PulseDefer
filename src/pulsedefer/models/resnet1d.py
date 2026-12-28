"""Small 1D ResNet over one beat, optionally with a causal memory of past beats."""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, inp: int, out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(inp, out, 7, stride, 3, bias=False),
            nn.BatchNorm1d(out),
            nn.ReLU(),
            nn.Conv1d(out, out, 7, 1, 3, bias=False),
            nn.BatchNorm1d(out),
        )
        self.skip = nn.Sequential(nn.Conv1d(inp, out, 1, stride, bias=False), nn.BatchNorm1d(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.skip(x))


class BeatNet(nn.Module):
    """Classify every beat in a sequence.

    With memory=True a GRU carries information forward from earlier beats only, so the
    network can run live by keeping its state between beats. With typical=True a second
    channel holds the beat minus the patient's typical beat.
    """

    def __init__(self, memory: bool, typical: bool = False, width: int = 128, classes: int = 3):
        super().__init__()
        # Average pooling discards where a wave occurs, so position is a second channel.
        self.register_buffer("position", torch.linspace(-1, 1, 306)[None, None])
        self.shape = nn.Sequential(
            nn.Conv1d(3 if typical else 2, 32, 15, 2, 7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            Block(32, 64, 2),
            Block(64, width, 2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.timing = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.join = nn.Sequential(nn.Linear(width + 32, width), nn.ReLU(), nn.Dropout(0.3))
        self.memory = nn.GRU(width, width, batch_first=True) if memory else None
        self.head = nn.Linear(width, classes)

    def forward(
        self, window: torch.Tensor, rr: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """window (batch, beats, channels, 306) and rr (batch, beats, 4) to (batch, beats, 3)."""
        batch, beats, channels, samples = window.shape
        x = window.reshape(batch * beats, channels, samples)
        x = torch.cat([x, self.position.expand(len(x), 1, samples).to(x.dtype)], dim=1)
        shape = self.shape(x).view(batch, beats, -1)
        x = self.join(torch.cat([shape, self.timing(rr.clamp(0.1, 4).log())], dim=-1))
        if self.memory is not None:
            past, state = self.memory(x, state)
            x = x + past
        return self.head(x), state
