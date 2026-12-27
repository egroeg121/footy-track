"""The crop-stack CNN: P(this candidate is the ball)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from footy_track.ball_verifier.video import OFFSETS


@dataclass(frozen=True)
class Config:
    """What the net reads and how it is trained; saved beside the weights."""

    arch: str = "resnet18"  # any torchvision basic-block or bottleneck ResNet
    crop: int = 96
    offsets: tuple[int, ...] = OFFSETS
    align: bool = True
    stem_stride: int = 1
    lr: float = 6e-4
    weight_decay: float = 0.05
    pos_weight: float = 3.0  # cap on the positive class weight
    negatives: int = 16  # most confident negatives kept per frame
    epochs: int = 12

    def save(self, model_dir: Path) -> None:
        (model_dir / "config.json").write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> Config:
        d = json.loads(path.read_text())
        return cls(**{**d, "offsets": tuple(d.get("offsets", OFFSETS))})


DEFAULT = Config()


class Net(nn.Module):
    """A ResNet over the stacked frames, with a full-resolution stem (the ball is ~15 px)
    and a head that sees both the whole crop and its centre."""

    def __init__(self, cfg: Config = DEFAULT, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import get_model  # noqa: PLC0415

        r = get_model(cfg.arch, weights="IMAGENET1K_V1" if pretrained else None)
        n = len(cfg.offsets)
        conv = nn.Conv2d(3 * n, 64, 7, cfg.stem_stride, 3, bias=False)
        if pretrained:
            with torch.no_grad():
                conv.weight.copy_(r.conv1.weight.repeat(1, n, 1, 1) / n)
        self.stem = nn.Sequential(conv, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        width = r.fc.in_features  # 512, or 2048 for bottleneck nets
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width + width // 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.l2(
            self.l1(self.stem(x))
        )  # stride 8 of the crop (16 with stem_stride 2)
        h, w = a.shape[2] // 2, a.shape[3] // 2
        centre = a[:, :, h - 1 : h + 1, w - 1 : w + 1].mean((2, 3))
        g = self.l4(self.l3(a)).mean((2, 3))
        return self.head(torch.cat([g, centre], 1)).squeeze(1)


def to_input(crops: torch.Tensor) -> torch.Tensor:
    """``(n, frames, h, w, 3)`` uint8 BGR -> normalised ``(n, 3*frames, h, w)``."""
    n, k, h, w, _ = crops.shape
    x = crops.permute(0, 1, 4, 2, 3).reshape(n, 3 * k, h, w).float() / 255.0
    return (x - 0.45) / 0.225


def centre(crops: torch.Tensor, size: int) -> torch.Tensor:
    o = (crops.shape[2] - size) // 2
    return crops[:, :, o : o + size, o : o + size]


@torch.inference_mode()
def logits(
    nets: list[Net], crops: np.ndarray, size: int, device: str, batch: int = 256
) -> np.ndarray:
    """Mean logit over ``nets`` and the horizontal flip."""
    out = []
    for i in range(0, len(crops), batch):
        part = torch.from_numpy(np.ascontiguousarray(crops[i : i + batch]))
        x = to_input(centre(part, size).to(device))
        with torch.autocast(device_type=device.split(":")[0], enabled=device != "cpu"):
            z = sum(n(x) + n(x.flip(3)) for n in nets) / (2 * len(nets))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)
