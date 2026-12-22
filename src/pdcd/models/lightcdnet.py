"""LightCDNet (small), ported from the official Open-CD based implementation to plain PyTorch.

Source: https://github.com/NightSongs/LightCDNet (Apache License 2.0)
  - opencd/models/backbones/lightcdnet.py       -> LightCDNetBackbone (verbatim apart from imports)
  - opencd/models/necks/ds_fpn.py               -> DSFPN (norm_cfg=None, act_cfg=None, nearest upsampling)
  - opencd/models/decode_heads/ds_fpn_head.py   -> DSFPNHead
  - configs/_base_/models/lightcdnet.py         -> stage_repeat_num=[4, 8, 4], net_type="small",
                                                   FCN auxiliary head on the 1/2-scale fused feature (weight 0.4)
Paper: Xing et al., "LightCDNet: Lightweight Change Detection Network Based on VHR Images",
       IEEE Geoscience and Remote Sensing Letters, 2023.

Replaced dependencies:
- mmcv.ops.CrissCrossAttention -> CrissCrossAttention below (pure-PyTorch form of mmcv's operator:
  1x1 query/key at C/8 channels, value at C, softmax over the row and column with the duplicated
  centre masked, learnable output scale initialised to 0).
- mmcls LayerNorm2d -> LayerNorm2d below (LayerNorm over the channel dimension).
- mmcv ConvModule -> explicit Conv2d (+BN+ReLU where the config enables them).

Changes from the original:
- One output logit with BCE instead of two-class softmax CE (binary task, unified training recipe).
- The OHEM pixel sampler of the original config is not used (unified training recipe).

Kept on purpose: the backbone's `index_list` does not account for the CCA layers inserted after
each stage, so the multi-scale outputs are taken a few blocks early and the last blocks of
stage 3 (including its CCA) do not reach the output. This is how the official code behaves.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels for NCHW tensors (as in mmcls ConvNeXt)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


class CrissCrossAttention(nn.Module):
    """Criss-Cross Attention (CCNet), matching mmcv.ops.CrissCrossAttention."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        query, key, value = self.query_conv(x), self.key_conv(x), self.value_conv(x)
        neg_inf_diag = torch.diag(torch.full((h,), float("-inf"), device=x.device, dtype=query.dtype))
        energy_h = torch.einsum("bchw,bciw->bwhi", query, key) + neg_inf_diag
        energy_h = energy_h.transpose(1, 2)  # b h w h
        energy_w = torch.einsum("bchw,bchj->bhwj", query, key)
        attn = F.softmax(torch.cat([energy_h, energy_w], dim=-1), dim=-1)
        out = torch.einsum("bciw,bhwi->bchw", value, attn[..., :h])
        out = out + torch.einsum("bchj,bhwj->bchw", value, attn[..., h:])
        return self.gamma * out + x


class CCA(nn.Module):
    def __init__(self, channels, recurrence=2):
        super().__init__()
        self.recurrence = recurrence
        self.cca = CrissCrossAttention(channels)

    def forward(self, x):
        for _ in range(self.recurrence):
            x = self.cca(x)
        return x


def channel_shuffle(x, groups=2):
    bat_size, channels, w, h = x.shape
    group_c = channels // groups
    x = x.view(bat_size, groups, group_c, w, h)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(bat_size, -1, w, h)


class ShuffleBlock(nn.Module):
    def __init__(self, in_c, out_c, downsample=False):
        super().__init__()
        self.downsample = downsample
        half_c = out_c // 2
        if downsample:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_c, in_c, 3, 2, 1, groups=in_c, bias=False),
                nn.BatchNorm2d(in_c),
                nn.Conv2d(in_c, half_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(half_c),
                nn.ReLU(True),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_c, half_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(half_c),
                nn.ReLU(True),
                nn.Conv2d(half_c, half_c, 3, 2, 1, groups=half_c, bias=False),
                nn.BatchNorm2d(half_c),
                nn.Conv2d(half_c, half_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(half_c),
                nn.ReLU(True),
            )
        else:
            assert in_c == out_c
            self.branch2 = nn.Sequential(
                nn.Conv2d(half_c, half_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(half_c),
                nn.ReLU(True),
                nn.Conv2d(half_c, half_c, 3, 1, 1, groups=half_c, bias=False),
                nn.BatchNorm2d(half_c),
                nn.Conv2d(half_c, half_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(half_c),
                nn.ReLU(True),
            )

    def forward(self, x):
        if self.downsample:
            out = torch.cat((self.branch1(x), self.branch2(x)), 1)
        else:
            c = x.shape[1] // 2
            out = torch.cat((x[:, :c], self.branch2(x[:, c:])), 1)
        return channel_shuffle(out, 2)


class TimeAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        attn_channels = max(channels // 16, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, attn_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(attn_channels),
            nn.ReLU(),
            nn.Conv2d(attn_channels, channels * 2, kernel_size=1, bias=False),
        )

    def forward(self, x1, x2):
        y = self.mlp(self.avg_pool(torch.cat((x1, x2), dim=1)))
        b, c, h, w = y.size()
        x1_attn, x2_attn = y.reshape(b, 2, c // 2, h, w).transpose(0, 1)
        x1 = x1 * torch.sigmoid(x1_attn) + x1
        x2 = x2 * torch.sigmoid(x2_attn) + x2
        return x1, x2


class ShuffleFusion(nn.Module):
    def __init__(self, channels, block_num=2):
        super().__init__()
        stages = [nn.Sequential(nn.Conv2d(channels, channels * 4, kernel_size=1, bias=False),
                                nn.BatchNorm2d(channels * 4), nn.ReLU())]
        stages += [ShuffleBlock(channels * 4, channels * 4, downsample=False) for _ in range(block_num)]
        self.stages = nn.Sequential(*stages)
        self.single_conv = nn.Sequential(nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
                                         nn.BatchNorm2d(channels), nn.ReLU())
        self.time_attn = TimeAttention(channels)
        self.final_conv = nn.Sequential(nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                                        nn.BatchNorm2d(channels), nn.ReLU())

    def forward_single(self, x):
        return x + self.single_conv(self.stages(x))

    def forward(self, x1, x2):
        x1, x2 = self.time_attn(self.forward_single(x1), self.forward_single(x2))
        return self.final_conv(channel_shuffle(torch.cat((x1, x2), dim=1)))


class LightCDNetBackbone(nn.Module):
    def __init__(self, stage_repeat_num=(4, 8, 4), net_type="small"):
        super().__init__()
        index_list = list(stage_repeat_num)
        index_list[0] = index_list[0] - 1
        self.index_list = list(np.cumsum(index_list))
        self.out_channels, self.block_num = {
            "small": ([24, 48, 96, 192], 4),
            "base": ([24, 116, 232, 464], 8),
            "large": ([24, 176, 352, 704], 16),
        }[net_type]
        self.conv1 = nn.Sequential(nn.Conv2d(3, self.out_channels[0], 3, 2, 1, bias=False),
                                   LayerNorm2d(self.out_channels[0]), nn.GELU())
        self.fusion_conv = ShuffleFusion(self.out_channels[0], block_num=self.block_num)
        in_c = self.out_channels[0]
        stages = []
        for stage_idx, repeat_num in enumerate(stage_repeat_num):
            out_c = self.out_channels[1 + stage_idx]
            for i in range(repeat_num):
                stages.append(ShuffleBlock(in_c, out_c, downsample=True) if i == 0
                              else ShuffleBlock(in_c, in_c, downsample=False))
                in_c = out_c
            stages.append(CCA(channels=out_c, recurrence=2))
        self.stages = nn.Sequential(*stages)

    def forward(self, x1, x2):
        x = self.fusion_conv(self.conv1(x1), self.conv1(x2))
        outs = [x]
        for i in range(len(self.stages)):
            x = self.stages[i](x)
            if i in self.index_list:
                outs.append(x)
        return outs


class DSFPN(nn.Module):
    """FPN over all backbone levels (conv layers without norm/activation, as configured)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.fpn_convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels])
        for m in self.modules():  # init_cfg: Xavier uniform on Conv2d
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, inputs):
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], size=laterals[i - 1].shape[2:],
                                                              mode="nearest")
        outs = [conv(x) for conv, x in zip(self.fpn_convs, laterals)]
        return [inputs[0]] + outs  # low-level feature first, for the auxiliary head


def conv_bn_relu(cin, cout, k):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class DSFPNHead(nn.Module):
    def __init__(self, in_channels=(48, 48, 48, 48), channels=48, num_classes=1):
        super().__init__()
        self.scale_heads = nn.ModuleList([conv_bn_relu(c, channels, 1) for c in in_channels])
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)

    def forward(self, inputs):
        x = inputs[1:]  # drop the low-level feature used for deep supervision
        out = self.scale_heads[0](x[0])
        for i in range(1, len(x)):
            out = out + F.interpolate(self.scale_heads[i](x[i]), size=out.shape[2:], mode="bilinear",
                                      align_corners=False)
        return self.conv_seg(out)


class FCNAuxHead(nn.Module):
    def __init__(self, in_channels=24, channels=24, num_classes=1):
        super().__init__()
        self.conv = conv_bn_relu(in_channels, channels, 3)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)

    def forward(self, inputs):
        return self.conv_seg(self.conv(inputs[0]))


class LightCDNet(nn.Module):
    """Returns full-resolution logits; in training mode also the auxiliary logits."""

    aux_weight = 0.4

    def __init__(self, net_type="small"):
        super().__init__()
        self.backbone = LightCDNetBackbone((4, 8, 4), net_type)
        self.neck = DSFPN(self.backbone.out_channels, 48)
        self.decode_head = DSFPNHead((48, 48, 48, 48), 48)
        self.auxiliary_head = FCNAuxHead(self.backbone.out_channels[0], self.backbone.out_channels[0])

    def forward(self, x1, x2):
        size = x1.shape[2:]
        feats = self.neck(self.backbone(x1, x2))
        out = F.interpolate(self.decode_head(feats), size=size, mode="bilinear", align_corners=False)
        if self.training:
            aux = F.interpolate(self.auxiliary_head(feats), size=size, mode="bilinear", align_corners=False)
            return out, [aux]
        return out

    def inference_modules(self) -> list[nn.Module]:
        """Modules used at inference (the auxiliary head is training-only)."""
        return [self.backbone, self.neck, self.decode_head]
