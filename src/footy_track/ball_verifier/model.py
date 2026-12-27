"""The crop-stack CNN: P(this candidate is the ball)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from footy_track.ball_verifier.video import OFFSETS

INPUT = 96


class Net(nn.Module):
    """ResNet-18 over the stacked frames, with a full-resolution stem (the ball is ~15 px)
    and a head that sees both the whole crop and its centre."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18  # noqa: PLC0415

        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv = nn.Conv2d(3 * len(OFFSETS), 64, 7, 1, 3, bias=False)
        if pretrained:
            with torch.no_grad():
                conv.weight.copy_(
                    r.conv1.weight.repeat(1, len(OFFSETS), 1, 1) / len(OFFSETS)
                )
        self.stem = nn.Sequential(conv, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512 + 128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.l2(self.l1(self.stem(x)))  # 128 x 12 x 12
        h, w = a.shape[2] // 2, a.shape[3] // 2
        centre = a[:, :, h - 1 : h + 1, w - 1 : w + 1].mean((2, 3))
        g = self.l4(self.l3(a)).mean((2, 3))
        return self.head(torch.cat([g, centre], 1)).squeeze(1)


def to_input(crops: torch.Tensor) -> torch.Tensor:
    """``(n, frames, h, w, 3)`` uint8 BGR -> normalised ``(n, 3*frames, h, w)``."""
    n, k, h, w, _ = crops.shape
    x = crops.permute(0, 1, 4, 2, 3).reshape(n, 3 * k, h, w).float() / 255.0
    return (x - 0.45) / 0.225


def centre(crops: torch.Tensor) -> torch.Tensor:
    o = (crops.shape[2] - INPUT) // 2
    return crops[:, :, o : o + INPUT, o : o + INPUT]


@torch.inference_mode()
def logits(
    nets: list[Net], crops: np.ndarray, device: str, batch: int = 256
) -> np.ndarray:
    """Mean logit over ``nets`` and the horizontal flip."""
    out = []
    for i in range(0, len(crops), batch):
        x = to_input(centre(torch.from_numpy(crops[i : i + batch])).to(device))
        with torch.autocast(device_type=device.split(":")[0], enabled=device != "cpu"):
            z = sum(n(x) + n(x.flip(3)) for n in nets) / (2 * len(nets))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)
