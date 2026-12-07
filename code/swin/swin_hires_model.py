from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import SwinTransformer


STAGE_INDICES = (1, 3, 5, 7)
STAGE_CHANNELS = (96, 192, 384, 768)
WEIGHT_FILENAME = "swin_t-704ceda3.pth"


def pretrained_weight_path() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT_FILENAME


class ConvModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int | None = None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(value)))


class UPerHead(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        channels = 512
        self.pool_scales = (1, 2, 3, 6)
        self.psp_modules = nn.ModuleList(
            [nn.Sequential(nn.AdaptiveAvgPool2d(scale), ConvModule(768, channels, 1, 0)) for scale in self.pool_scales]
        )
        self.bottleneck = ConvModule(768 + len(self.pool_scales) * channels, channels, 3)
        self.laterals = nn.ModuleList([ConvModule(c, channels, 1, 0) for c in STAGE_CHANNELS[:3]])
        self.fpn_convs = nn.ModuleList([ConvModule(channels, channels, 3) for _ in range(3)])
        self.fpn_bottleneck = ConvModule(4 * channels, channels, 3)
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1, bias=True)
        nn.init.normal_(self.conv_seg.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.conv_seg.bias, 0.0)

    @staticmethod
    def _resize(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(value, size=size, mode="bilinear", align_corners=False)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        return self.conv_seg(self.forward_features(features))

    def forward_features(self, features: list[torch.Tensor]) -> torch.Tensor:
        """The 1/4-resolution 512-channel map that conv_seg classifies, after the same dropout."""
        laterals = [layer(feature) for layer, feature in zip(self.laterals, features[:3])]
        deepest = features[3]
        pooled = [deepest]
        for module in self.psp_modules:
            pooled.append(self._resize(module(deepest), deepest.shape[-2:]))
        laterals.append(self.bottleneck(torch.cat(pooled, dim=1)))

        for index in range(3, 0, -1):
            laterals[index - 1] = laterals[index - 1] + self._resize(
                laterals[index], laterals[index - 1].shape[-2:]
            )
        fpn = [conv(laterals[index]) for index, conv in enumerate(self.fpn_convs)]
        target_size = fpn[0].shape[-2:]
        fpn.append(laterals[3])
        fused = torch.cat([self._resize(level, target_size) for level in fpn], dim=1)
        return self.dropout(self.fpn_bottleneck(fused))


HEADS = ("uper", "hires_residual")


class HiResRefine(nn.Module):
    """UNETR-style full-resolution skip decoder added on top of the UperNet 1/4 prediction (residual refinement).
    Swin has no 1/2 or 1/1 features, so a shallow conv encoder on the input image supplies them (as the conv skip
    blocks of UNETR do):
      image 1/1: 3x3 3->32, 3x3 32->32                    (BN, ReLU)
      image 1/2: 3x3 s2 32->64, 3x3 64->64                (BN, ReLU)
      1/4: 1x1 512->128 on the UperNet fused feature
      1/2: up x2, concat image 1/2 -> 3x3 192->128, 3x3 128->96
      1/1: up x2, concat image 1/1 and the upsampled UperNet logits -> 3x3 130->48, 3x3 48->48, 1x1 48->2
    Output = bilinear x4 UperNet logits + the 1x1 output. The 1x1 is zero-initialised, so at initialisation the model
    output equals the vanilla model. No dropout or other random ops."""

    def __init__(self, in_channels: int = 512, num_classes: int = 2):
        super().__init__()
        self.image_full = nn.Sequential(ConvModule(3, 32, 3), ConvModule(32, 32, 3))
        self.image_half = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            ConvModule(64, 64, 3),
        )
        self.reduce = ConvModule(in_channels, 128, 1, 0)
        self.fuse_half = nn.Sequential(ConvModule(128 + 64, 128, 3), ConvModule(128, 96, 3))
        self.fuse_full = nn.Sequential(ConvModule(96 + 32 + num_classes, 48, 3), ConvModule(48, 48, 3))
        self.residual = nn.Conv2d(48, num_classes, kernel_size=1, bias=True)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    @staticmethod
    def _up(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(value, size=size, mode="bilinear", align_corners=False)

    def forward(self, quarter: torch.Tensor, coarse_logits: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        full = self.image_full(image)
        half = self.image_half(full)
        value = self.fuse_half(torch.cat([self._up(self.reduce(quarter), half.shape[-2:]), half], dim=1))
        coarse = self._up(coarse_logits, full.shape[-2:])
        value = self.fuse_full(torch.cat([self._up(value, full.shape[-2:]), full, coarse], dim=1))
        return coarse + self.residual(value)


class FCNHead(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv = ConvModule(384, 256, 3)
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(256, num_classes, kernel_size=1, bias=True)
        nn.init.normal_(self.conv_seg.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.conv_seg.bias, 0.0)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.conv_seg(self.dropout(self.conv(feature)))


class SwinUPerNet(nn.Module):
    def __init__(self, drop_path_rate: float = 0.3, require_pretrained: bool = True, head: str = "uper",
                 head_seed: int = 0):
        super().__init__()
        backbone = SwinTransformer(
            patch_size=[4, 4],
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=[7, 7],
            stochastic_depth_prob=float(drop_path_rate),
        )
        weight_path = pretrained_weight_path()
        self.pretrained_path = str(weight_path)
        if require_pretrained:
            if not weight_path.is_file():
                raise FileNotFoundError(
                    f"Required local ImageNet weights are missing: {weight_path}. Downloads are disabled."
                )
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
            if isinstance(state, Mapping) and "state_dict" in state:
                state = state["state_dict"]
            backbone.load_state_dict(state, strict=True)

        self.backbone = backbone.features
        self.norm0 = nn.LayerNorm(96)
        self.norm1 = nn.LayerNorm(192)
        self.norm2 = nn.LayerNorm(384)
        self.norm3 = nn.LayerNorm(768)
        self.decode_head = UPerHead(num_classes=2)
        self.auxiliary_head = FCNHead(num_classes=2)

        # Everything above is built exactly as in the vanilla model (same RNG draws). The refinement decoder is built
        # under a forked CPU RNG, so the global RNG state after model construction also matches the vanilla run.
        if head not in HEADS:
            raise ValueError(f"Unknown head {head!r}; expected one of {HEADS}")
        self.head = head
        if head == "hires_residual":
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(int(head_seed) + 1)  # CPU only; CUDA RNG untouched
                self.refine = HiResRefine(512, num_classes=2)

    def output_norms(self) -> tuple[nn.LayerNorm, nn.LayerNorm, nn.LayerNorm, nn.LayerNorm]:
        return self.norm0, self.norm1, self.norm2, self.norm3

    def extract_features(self, image: torch.Tensor) -> list[torch.Tensor]:
        value = image
        features: list[torch.Tensor] = []
        norms = self.output_norms()
        for index, layer in enumerate(self.backbone):
            value = layer(value)
            if index in STAGE_INDICES:
                normalized = norms[index // 2](value)
                features.append(normalized.permute(0, 3, 1, 2).contiguous())
        if len(features) != 4:
            raise RuntimeError(f"Expected four Swin stage outputs, got {len(features)}")
        return features

    def forward(self, image: torch.Tensor):
        features = self.extract_features(image)
        if self.head == "hires_residual":
            quarter = self.decode_head.forward_features(features)
            main_logits = self.refine(quarter, self.decode_head.conv_seg(quarter), image)
        else:
            main_logits = self.decode_head(features)
        if not self.training:
            return F.interpolate(main_logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        aux_logits = self.auxiliary_head(features[2])
        return main_logits, aux_logits

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            return self.forward(image)
        finally:
            self.train(was_training)


def build_model(config: dict | None = None, *, require_pretrained: bool = True) -> SwinUPerNet:
    drop_path = 0.3 if config is None else float(config["model"]["drop_path_rate"])
    head = "uper" if config is None else str(config["model"].get("head", "uper"))
    head_seed = 0 if config is None else int(config.get("seed", 0))
    return SwinUPerNet(drop_path_rate=drop_path, require_pretrained=require_pretrained, head=head, head_seed=head_seed)
