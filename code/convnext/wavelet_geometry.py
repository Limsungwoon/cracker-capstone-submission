
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.convnext_team.geometry_b import GeometryModifiedB


class HaarDWT(nn.Module):

    def __init__(self):

        super().__init__()

        filters = torch.tensor(
            [
                [[1, 1], [1, 1]],
                [[1, -1], [1, -1]],
                [[1, 1], [-1, -1]],
                [[1, -1], [-1, 1]],
            ],
            dtype=torch.float32
        ) / 2.0

        self.register_buffer(
            "filters",
            filters.unsqueeze(1)
        )

    def forward(self, x):

        b, c, h, w = x.shape

        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(
                "Haar DWT requires even H and W."
            )

        weight = self.filters.repeat(
            c, 1, 1, 1
        )

        y = F.conv2d(
            x,
            weight,
            stride=2,
            groups=c
        )

        y = y.reshape(
            b, c, 4, h // 2, w // 2
        )

        # Discard LL, retain LH/HL/HH.
        high = y[:, :, 1:, :, :]

        return high.reshape(
            b, c * 3, h // 2, w // 2
        )


class WaveletDetailBranch(nn.Module):

    def __init__(self, hidden=32):

        super().__init__()

        self.dwt = HaarDWT()

        self.detail_encoder = nn.Sequential(

            nn.Conv2d(
                9, hidden, 3, padding=1
            ),
            nn.GroupNorm(8, hidden),
            nn.GELU(),

            nn.Conv2d(
                hidden,
                hidden,
                3,
                padding=1,
                groups=hidden
            ),
            nn.Conv2d(
                hidden,
                hidden,
                1
            ),
            nn.GroupNorm(8, hidden),
            nn.GELU(),

        )

        self.rgb_encoder = nn.Sequential(

            nn.Conv2d(
                3, 16, 3, padding=1
            ),
            nn.GELU(),

            nn.Conv2d(
                16, 16, 3, padding=1
            ),
            nn.GELU(),

        )

        self.fusion = nn.Sequential(

            nn.Conv2d(
                hidden + 16 + 1,
                32,
                3,
                padding=1
            ),
            nn.GroupNorm(8, 32),
            nn.GELU(),

            nn.Conv2d(
                32, 16, 3, padding=1
            ),
            nn.GELU(),

            nn.Conv2d(
                16, 1, 1
            )

        )

    def forward(self, image, base_logits):

        high = self.dwt(image)

        high = self.detail_encoder(high)

        high = F.interpolate(
            high,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        rgb = self.rgb_encoder(image)

        x = torch.cat(
            [
                high,
                rgb,
                base_logits
            ],
            dim=1
        )

        return self.fusion(x)


class WaveletGeometryB(nn.Module):

    def __init__(self):

        super().__init__()

        self.base = GeometryModifiedB()

        self.wavelet = WaveletDetailBranch()

        # Zero initialization:
        # initial prediction equals Geometry B.
        self.alpha = nn.Parameter(
            torch.tensor(0.0)
        )

    def forward(self, x):

        output = self.base(x)

        if isinstance(output, (tuple, list)):

            base_logits = output[0]

            auxiliary = output[1:]

        else:

            base_logits = output

            auxiliary = ()

        if base_logits.shape[-2:] != x.shape[-2:]:

            raise RuntimeError(
                "Base model output size differs "
                "from input image size."
            )

        correction = self.wavelet(
            x,
            base_logits
        )

        final_logits = (
            base_logits
            + self.alpha * correction
        )

        if auxiliary:

            return (
                final_logits,
                *auxiliary
            )

        return final_logits
