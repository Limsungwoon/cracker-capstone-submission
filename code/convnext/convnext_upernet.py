import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ============================================================
# Normalization
# Official MMSeg UPerNet configs commonly use SyncBN.
# Single-GPU 환경에서는 일반 BatchNorm2d로 동작시켜
# 우리 기존 PyTorch pipeline과 안정적으로 호환한다.
# ============================================================

def norm_layer(num_channels):
    return nn.BatchNorm2d(num_channels)


# ============================================================
# ConvModule
# Conv -> BN -> ReLU
# MMSegmentation ConvModule의 핵심 동작을 재현
# ============================================================

class ConvModule(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding=0,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

        self.bn = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x


# ============================================================
# ConvNeXt-T Backbone
# ImageNet-1K pretrained
#
# Output channels:
# stage 1 = 96
# stage 2 = 192
# stage 3 = 384
# stage 4 = 768
# ============================================================

class ConvNeXtEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=True,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

    def forward(self, x):

        f1, f2, f3, f4 = self.backbone(x)

        return f1, f2, f3, f4


# ============================================================
# PPM
# Pyramid Pooling Module
#
# Official UPerHead:
# pool_scales = (1, 2, 3, 6)
# ============================================================

class PPM(nn.Module):

    def __init__(
        self,
        in_channels,
        channels,
        pool_scales=(1, 2, 3, 6),
    ):
        super().__init__()

        self.pool_scales = pool_scales

        self.ppm_modules = nn.ModuleList()

        for scale in pool_scales:

            self.ppm_modules.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    ConvModule(
                        in_channels,
                        channels,
                        kernel_size=1,
                    ),
                )
            )

    def forward(self, x):

        ppm_outs = []

        for ppm in self.ppm_modules:

            y = ppm(x)

            y = F.interpolate(
                y,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            ppm_outs.append(y)

        return ppm_outs


# ============================================================
# UPerHead
#
# Official-style configuration:
# in_channels = [96, 192, 384, 768]
# channels = 512
# pool_scales = (1, 2, 3, 6)
# dropout_ratio = 0.1
# ============================================================

class UPerHead(nn.Module):

    def __init__(
        self,
        in_channels=(96, 192, 384, 768),
        channels=512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio=0.1,
        num_classes=1,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.channels = channels

        # ----------------------------------------------------
        # 1. Lateral connections
        # stage 1~3
        # ----------------------------------------------------

        self.lateral_convs = nn.ModuleList()

        for in_ch in in_channels[:-1]:

            self.lateral_convs.append(
                ConvModule(
                    in_ch,
                    channels,
                    kernel_size=1,
                )
            )

        # ----------------------------------------------------
        # 2. PPM on deepest feature
        # ----------------------------------------------------

        self.ppm = PPM(
            in_channels=in_channels[-1],
            channels=channels,
            pool_scales=pool_scales,
        )

        # PPM bottleneck
        self.psp_bottleneck = ConvModule(
            in_channels[-1]
            + len(pool_scales) * channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        # ----------------------------------------------------
        # 3. FPN convolutions
        # ----------------------------------------------------

        self.fpn_convs = nn.ModuleList()

        for _ in range(len(in_channels) - 1):

            self.fpn_convs.append(
                ConvModule(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=1,
                )
            )

        # ----------------------------------------------------
        # 4. Final FPN fusion
        # 4 levels × 512 channels
        # ----------------------------------------------------

        self.fpn_bottleneck = ConvModule(
            len(in_channels) * channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        # ----------------------------------------------------
        # 5. Segmentation classifier
        # ----------------------------------------------------

        self.dropout = nn.Dropout2d(
            p=dropout_ratio
        )

        self.cls_seg = nn.Conv2d(
            channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, features):

        f1, f2, f3, f4 = features

        # ====================================================
        # Lateral features
        # ====================================================

        laterals = [
            self.lateral_convs[0](f1),
            self.lateral_convs[1](f2),
            self.lateral_convs[2](f3),
        ]

        # ====================================================
        # PPM on deepest stage
        # ====================================================

        ppm_outs = [f4]

        ppm_outs.extend(
            self.ppm(f4)
        )

        psp_out = torch.cat(
            ppm_outs,
            dim=1,
        )

        psp_out = self.psp_bottleneck(
            psp_out
        )

        laterals.append(psp_out)

        # ====================================================
        # FPN top-down path
        #
        # level 4 -> 3 -> 2 -> 1
        # ====================================================

        for i in range(
            len(laterals) - 1,
            0,
            -1,
        ):

            prev_shape = (
                laterals[i - 1].shape[-2:]
            )

            laterals[i - 1] = (
                laterals[i - 1]
                + F.interpolate(
                    laterals[i],
                    size=prev_shape,
                    mode="bilinear",
                    align_corners=False,
                )
            )

        # ====================================================
        # FPN refinement
        # ====================================================

        fpn_outs = []

        for i in range(
            len(laterals) - 1
        ):

            fpn_outs.append(
                self.fpn_convs[i](
                    laterals[i]
                )
            )

        # deepest PSP feature
        fpn_outs.append(
            laterals[-1]
        )

        # ====================================================
        # Upsample all FPN levels to highest resolution
        # ====================================================

        target_size = (
            fpn_outs[0].shape[-2:]
        )

        for i in range(
            1,
            len(fpn_outs),
        ):

            fpn_outs[i] = F.interpolate(
                fpn_outs[i],
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

        # ====================================================
        # Multi-level feature fusion
        # ====================================================

        x = torch.cat(
            fpn_outs,
            dim=1,
        )

        x = self.fpn_bottleneck(x)

        x = self.dropout(x)

        x = self.cls_seg(x)

        return x


# ============================================================
# Auxiliary FCN Head
#
# Official UPerNet style:
# input = stage 3
# input channels = 384
# channels = 256
# num_convs = 1
# concat_input = False
# dropout = 0.1
# ============================================================

class AuxiliaryFCNHead(nn.Module):

    def __init__(
        self,
        in_channels=384,
        channels=256,
        dropout_ratio=0.1,
        num_classes=1,
    ):
        super().__init__()

        self.conv = ConvModule(
            in_channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        self.dropout = nn.Dropout2d(
            p=dropout_ratio
        )

        self.cls_seg = nn.Conv2d(
            channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.dropout(x)

        x = self.cls_seg(x)

        return x


# ============================================================
# ConvNeXt-T + UPerNet
# ============================================================

class ConvNeXtUPerNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = ConvNeXtEncoder()

        self.decode_head = UPerHead(
            in_channels=(96, 192, 384, 768),
            channels=512,
            pool_scales=(1, 2, 3, 6),
            dropout_ratio=0.1,
            num_classes=1,
        )

        self.auxiliary_head = AuxiliaryFCNHead(
            in_channels=384,
            channels=256,
            dropout_ratio=0.1,
            num_classes=1,
        )

    def forward(self, x):

        input_size = x.shape[-2:]

        # ----------------------------------------------------
        # Backbone
        # ----------------------------------------------------

        f1, f2, f3, f4 = self.encoder(x)

        features = (
            f1,
            f2,
            f3,
            f4,
        )

        # ----------------------------------------------------
        # Main UPerNet output
        # ----------------------------------------------------

        main_logits = self.decode_head(
            features
        )

        main_logits = F.interpolate(
            main_logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Training:
        # main + auxiliary output
        # ----------------------------------------------------

        if self.training:

            aux_logits = (
                self.auxiliary_head(f3)
            )

            aux_logits = F.interpolate(
                aux_logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

            return (
                main_logits,
                aux_logits,
            )

        # ----------------------------------------------------
        # Validation / Test:
        # main output only
        # ----------------------------------------------------

        return main_logits