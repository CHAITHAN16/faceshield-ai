"""Minimal DeepfakeBench Xception backbone used by the released checkpoint.

Layer names and structure follow SCLBD/DeepfakeBench v1.0.1. See README.md for
the upstream source and CC BY-NC 4.0 attribution and license details.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as functional


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size=1,
                 stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, dilation,
            groups=in_channels, bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, value):
        return self.pointwise(self.conv1(value))


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1,
                 start_with_relu=True, grow_first=True):
        super().__init__()
        self.skip = None
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)

        relu = nn.ReLU(inplace=True)
        layers = []
        filters = in_filters
        if grow_first:
            layers.extend((relu, SeparableConv2d(in_filters, out_filters, 3, padding=1, bias=False), nn.BatchNorm2d(out_filters)))
            filters = out_filters
        for _ in range(reps - 1):
            layers.extend((relu, SeparableConv2d(filters, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters)))
        if not grow_first:
            layers.extend((relu, SeparableConv2d(in_filters, out_filters, 3, padding=1, bias=False), nn.BatchNorm2d(out_filters)))
        if not start_with_relu:
            layers = layers[1:]
        elif layers:
            layers[0] = nn.ReLU(inplace=False)
        if strides != 1:
            layers.append(nn.MaxPool2d(3, strides, 1))
        self.rep = nn.Sequential(*layers)
        self.relu = relu

    def forward(self, value):
        residual = value if self.skip is None else self.skipbn(self.skip(value))
        return self.rep(value) + residual


class DeepfakeBenchXception(nn.Module):
    """Xception configured as DeepfakeBench v1.0.1, two class logits."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.block1 = Block(64, 128, 2, 2, start_with_relu=False)
        self.block2 = Block(128, 256, 2, 2)
        self.block3 = Block(256, 728, 2, 2)
        for index in range(4, 12):
            setattr(self, f"block{index}", Block(728, 728, 3))
        self.block12 = Block(728, 1024, 2, 2, grow_first=False)
        self.conv3 = SeparableConv2d(1024, 1536, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d(1536, 2048, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(2048)
        self.last_linear = nn.Linear(2048, 2)
        self.adjust_channel = nn.Sequential(
            nn.Conv2d(2048, 512, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, value):
        value = self.relu(self.bn1(self.conv1(value)))
        value = self.relu(self.bn2(self.conv2(value)))
        for index in range(1, 13):
            value = getattr(self, f"block{index}")(value)
        value = self.relu(self.bn3(self.conv3(value)))
        value = self.bn4(self.conv4(value))
        value = self.relu(value)
        value = functional.adaptive_avg_pool2d(value, (1, 1)).flatten(1)
        return self.last_linear(value)
