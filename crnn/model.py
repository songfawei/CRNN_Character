"""CRNN 识别网络：CNN 提特征 + BiLSTM 建模序列 + CTC 解码。

设计取舍（面向纯 CPU 训练与 ONNX 导出）：
- 输入固定 3×48×320，特征图宽度压到 40 个时间步，足够 10~12 个字符用；
- 不用任何动态控制流，forward 只做shape 变换，保证 torch.onnx.export 稳定；
- 参数量约 4M（15MB），单轮 CPU 训练几秒，比 Paddle 那套快一个数量级。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv3x3 + BN + ReLU。BN 用默认 eps 即可，输入已归一化。"""

    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride,
                              padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CRNN(nn.Module):
    def __init__(self, num_classes: int, img_h: int = 48, img_w: int = 320,
                 rnn_hidden: int = 256, rnn_layers: int = 2):
        super().__init__()
        self.num_classes = num_classes
        self.img_h = img_h
        self.img_w = img_w

        self.cnn = nn.Sequential(
            ConvBlock(3, 64), nn.MaxPool2d(2, 2),          # 24 × 160
            ConvBlock(64, 128), nn.MaxPool2d(2, 2),        # 12 × 80
            ConvBlock(128, 256), nn.MaxPool2d(2, 2),       # 6 × 40
            ConvBlock(256, 256),
            nn.MaxPool2d((6, 1)),                          # 1 × 40
            ConvBlock(256, 512, kernel=1, stride=1),       # 1 × 40 × 512
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if rnn_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    @property
    def time_steps(self) -> int:
        """输出序列长度，供 CTC 计算 input_lengths。"""
        return self.img_w // 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) → log_probs: (B, T, C)，已做 log_softmax。"""
        feat = self.cnn(x)                      # B, 512, 1, T
        feat = feat.squeeze(2)                  # B, 512, T
        feat = feat.permute(0, 2, 1)            # B, T, 512
        seq, _ = self.rnn(feat)                 # B, T, 2*hidden
        logits = self.fc(seq)                   # B, T, C
        return logits.log_softmax(dim=2)


def build_model(num_classes: int, **kwargs) -> CRNN:
    return CRNN(num_classes, **kwargs)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
