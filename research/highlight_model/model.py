## WHY: Small query-conditioned saliency scorer for QVHighlights clips
## WHAT: MLP/conv scorer that fuses CLIP video (+ optional SlowFast) with query vector
## RAISES: ValueError on bad shapes
## CHANGE HERE: Architecture depth/width, fusion mode
from __future__ import annotations

import torch
from torch import nn


class HighlightScorer(nn.Module):
    """Cosine-similarity prior + small conv head on [video, query, cosine]."""

    def __init__(self, video_dim: int = 512, text_dim: int = 512, d: int = 256,
                 n_layers: int = 2, use_sf: bool = False, sf_dim: int = 2304):
        super().__init__()
        self.use_sf = use_sf
        self.scale = nn.Parameter(torch.tensor(5.0))
        in_dim = 1 + d + (sf_dim if use_sf else 0) + text_dim * 2
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(n_layers):
            layers += [nn.Conv1d(dim, d, kernel_size=1), nn.ReLU()]
            dim = d
        layers.append(nn.Conv1d(dim, 1, kernel_size=1))
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(video_dim, d) if video_dim != d else nn.Identity()

    def forward(self, vid: torch.Tensor, text: torch.Tensor, sf: torch.Tensor | None = None) -> torch.Tensor:
        if vid.ndim != 3 or text.ndim != 2:
            raise ValueError(f"bad shapes vid={tuple(vid.shape)} text={tuple(text.shape)}")
        t = vid.shape[1]
        cos = nn.functional.cosine_similarity(vid, text[:, None, :].expand(-1, t, -1), dim=-1)
        txt = text[:, None, :].expand(-1, t, -1)
        parts = [cos[:, :, None], vid, self.proj(vid), txt]
        if self.use_sf:
            if sf is None:
                raise ValueError("use_sf=True but sf is None")
            parts.append(sf)
        x = torch.cat(parts, dim=-1).transpose(1, 2)
        return self.scale * cos + self.net(x).squeeze(1)
